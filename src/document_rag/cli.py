"""Command-line interface for indexing PDFs and asking questions."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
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


if __name__ == "__main__":
    raise SystemExit(main())
