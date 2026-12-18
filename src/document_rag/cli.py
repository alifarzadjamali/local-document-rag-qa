"""Command-line interface for indexing PDFs and asking questions."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC
from pathlib import Path

from document_rag.config import Settings
from document_rag.document_loader import find_pdfs, load_and_split
from document_rag.graph import GraphConfig, ask, build_graph, open_checkpointer
from document_rag.llm import LLMConfigError, create_llm
from document_rag.rag import RAGPipeline
from document_rag.vector_store import (
    StoreRetriever,
    VectorStore,
    create_embeddings,
    open_vector_store,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="document-rag", description="Learn RAG by indexing PDFs and asking grounded questions."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Load, chunk, embed, and index PDF files.")
    ingest.add_argument("--documents", help="PDF directory (default: data/pdf).")

    files = subparsers.add_parser("files", help="List PDFs waiting in the document folder.")
    files.add_argument("--documents", help="PDF directory (default: data/pdf).")

    ask = subparsers.add_parser("ask", help="Ask a question about the indexed PDFs.")
    ask.add_argument("question", nargs="+", help="The question to ask.")
    ask.add_argument(
        "--agentic",
        action="store_true",
        help="Run the LangGraph agent: grade, rewrite and retry, then check grounding.",
    )
    ask.add_argument(
        "--thread",
        help="Conversation ID for the agent. Turns with the same ID share memory.",
    )
    ask.add_argument("--trace", action="store_true", help="Print the agent's decision variables.")
    ask.add_argument("--top-k", type=int, help="Number of chunks to retrieve.")

    search = subparsers.add_parser("search", help="Show retrieved passages without an LLM.")
    search.add_argument("question", nargs="+", help="Search terms or a question.")
    search.add_argument("--top-k", type=int, help="Number of chunks to show.")
    evaluate = subparsers.add_parser("eval", help="Score retrieval and the agent on a golden set.")
    evaluate.add_argument("--golden", default="eval/golden.jsonl", help="Golden JSONL file.")
    evaluate.add_argument("--out", help="Write the JSON report here.")
    evaluate.add_argument("--top-k", type=int, help="Chunks retrieved per question.")
    evaluate.add_argument(
        "--retrieval-only", action="store_true", help="Skip the LLM; score retrieval only."
    )
    evaluate.add_argument(
        "--judge",
        nargs="?",
        const="",
        metavar="OLLAMA_MODEL",
        help="Score faithfulness with an Ollama judge model (default: JUDGE_MODEL setting).",
    )
    evaluate.add_argument(
        "--min",
        action="append",
        default=[],
        metavar="METRIC=VALUE",
        help="Fail (exit 1) when a summary metric is below VALUE. Repeatable.",
    )
    return parser


def open_store(settings: Settings) -> VectorStore:
    try:
        return open_vector_store(
            settings.vector_backend,
            settings.vector_store_dir,
            settings.collection_name,
            create_embeddings(settings.embedding_model),
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()

    if args.command == "ingest":
        document_dir = settings.documents_dir if args.documents is None else Path(args.documents)
        try:
            chunks, page_count = load_and_split(
                document_dir, settings.chunk_size, settings.chunk_overlap
            )
        except (FileNotFoundError, ValueError) as error:
            raise SystemExit(str(error)) from None
        chunk_count = open_store(settings).rebuild(chunks)
        print(
            f"Indexed {chunk_count} chunks from {page_count} pages in {document_dir} "
            f"({settings.vector_backend})."
        )
        return 0

    if args.command == "files":
        document_dir = settings.documents_dir if args.documents is None else Path(args.documents)
        try:
            pdfs = find_pdfs(document_dir)
        except FileNotFoundError as error:
            raise SystemExit(str(error)) from None
        if not pdfs:
            print(f"No PDFs found in {document_dir}.")
        else:
            for pdf in pdfs:
                print(pdf.relative_to(document_dir).as_posix())
        return 0

    if args.command == "eval":
        return _evaluate(args, settings)

    if args.command == "ask" and args.thread and not args.agentic:
        raise SystemExit("--thread needs --agentic: only the agent keeps conversation memory.")

    top_k = settings.top_k if args.top_k is None else args.top_k
    if top_k < 1:
        raise SystemExit("--top-k must be at least 1")
    store = open_store(settings)
    if store.count() == 0:
        raise SystemExit("The index is empty. Run `document-rag ingest` first.")

    retriever = StoreRetriever(store, top_k)
    question = " ".join(args.question)
    if args.command == "search":
        documents = retriever.invoke(question)
        if not documents:
            print("No passages found. Try a different question or add more PDFs.")
        for number, document in enumerate(documents, start=1):
            page = document.metadata.get("page")
            source = document.metadata.get("source", "Unknown source")
            label = f"{source}, p. {int(page) + 1}" if page is not None else str(source)
            print(f"\n[{number}] {label}\n{document.page_content.strip()}")
        return 0

    try:
        llm = create_llm(
            settings.llm_provider, settings.llm_model, base_url=settings.ollama_base_url
        )
    except LLMConfigError as error:
        raise SystemExit(str(error)) from None
    try:
        if args.agentic:
            return _ask_agent(args, settings, llm, store, question, top_k)
        result = RAGPipeline(retriever, llm).ask(question)
    except Exception as error:  # provider SDKs raise their own connection and API errors
        raise SystemExit(f"{settings.llm_provider} request failed: {error}") from None

    print(f"\n{result.text}")
    if result.sources:
        print("\nSources:")
        for source in result.sources:
            print(f"- {source.label}")
    return 0


def _ask_agent(args, settings: Settings, llm, store, question: str, top_k: int) -> int:
    config = GraphConfig(
        top_k=top_k, min_score=settings.min_score, max_attempts=settings.max_attempts
    )
    checkpointer = open_checkpointer(settings.memory_path) if args.thread else None
    graph = build_graph(llm, store, config, checkpointer)
    result = ask(graph, question, args.thread)

    print(f"\n{result.text}")
    if result.citations:
        print("\nSources:")
        for citation in result.citations:
            page = citation["page"]
            label = (
                f"{citation['source']}, p. {page + 1}" if page is not None else citation["source"]
            )
            print(f"- [{citation['n']}] {label}")
    if args.trace:
        print("\nDecisions:")
        for key, value in result.trace.items():
            print(f"  {key}: {value}")
    return 0


def _parse_thresholds(pairs: list[str]) -> dict[str, float]:
    thresholds = {}
    for pair in pairs:
        metric, _, value = pair.partition("=")
        try:
            thresholds[metric.strip()] = float(value)
        except ValueError:
            raise SystemExit(f"--min expects METRIC=VALUE, got {pair!r}") from None
    return thresholds


def _evaluate(args, settings: Settings) -> int:
    import json
    from datetime import datetime

    from document_rag.evaluation import (
        check_gate,
        evaluate_agent,
        evaluate_retrieval,
        load_golden,
        summarise_agent,
    )

    thresholds = _parse_thresholds(args.min)
    top_k = settings.top_k if args.top_k is None else args.top_k
    items = load_golden(Path(args.golden))
    store = open_store(settings)
    if store.count() == 0:
        raise SystemExit("The index is empty. Run `document-rag ingest` first.")

    retrieval = evaluate_retrieval(store, items, top_k)
    summary = {f"retrieval_{key}": value for key, value in retrieval.items() if key != "ranks"}
    rows = []
    if not args.retrieval_only:
        try:
            llm = create_llm(
                settings.llm_provider, settings.llm_model, base_url=settings.ollama_base_url
            )
        except LLMConfigError as error:
            raise SystemExit(str(error)) from None
        config = GraphConfig(
            top_k=top_k, min_score=settings.min_score, max_attempts=settings.max_attempts
        )
        judge = None
        if args.judge is not None:
            judge_model = args.judge or settings.judge_model
            judge = create_llm("ollama", judge_model, base_url=settings.ollama_base_url)
        rows = evaluate_agent(build_graph(llm, store, config), items, judge)
        summary.update(summarise_agent(rows))

    report = {
        "config": {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "golden": Path(args.golden).as_posix(),
            "backend": settings.vector_backend,
            "embedding_model": settings.embedding_model,
            "llm": None if args.retrieval_only else f"{settings.llm_provider}:{settings.llm_model}",
            "judge": None
            if args.retrieval_only or args.judge is None
            else f"ollama:{args.judge or settings.judge_model}",
            "top_k": top_k,
            "min_score": settings.min_score,
            "max_attempts": settings.max_attempts,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "summary": summary,
        "retrieval_ranks": retrieval["ranks"],
        "items": rows,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    for metric, value in summary.items():
        print(f"{metric}: {value}")

    failures = check_gate(summary, thresholds)
    for failure in failures:
        print(f"GATE FAILED: {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
