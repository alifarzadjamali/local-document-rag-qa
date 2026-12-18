"""MCP server exposing the indexed documents as three tools.

Run over stdio with `document-rag-mcp`. Any MCP client can launch it with that command;
the server reads the same `.env` settings as the CLI.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from typing import Any

from mcp.server.fastmcp import FastMCP

from document_rag.config import Settings
from document_rag.graph import GraphConfig, ask, build_graph, open_checkpointer
from document_rag.vector_store import VectorStore


def create_server(store: VectorStore, graph: Any) -> FastMCP:
    """Build the server around an open store and a compiled agent graph."""
    server = FastMCP(
        "document-rag",
        instructions=(
            "Search and question a local PDF collection. Answers cite numbered excerpts; "
            "the agent refuses when the documents do not support an answer."
        ),
    )

    @server.tool()
    def search_documents(query: str, k: int = 4) -> list[dict[str, Any]]:
        """Return the k most similar chunks with source, page and cosine similarity."""
        k = max(1, min(k, 20))
        return [
            {
                "source": document.metadata.get("source"),
                "page": document.metadata.get("page"),
                "score": round(score, 4),
                "text": document.page_content,
            }
            for document, score in store.search(query, k)
        ]

    @server.tool()
    def answer_question(question: str, thread_id: str | None = None) -> dict[str, Any]:
        """Answer from the documents with citations. Reuse thread_id for follow-ups."""
        return asdict(ask(graph, question, thread_id))

    @server.tool()
    def list_sources() -> list[dict[str, Any]]:
        """List indexed source files with their chunk counts."""
        counts = Counter(store.sources())
        return [{"source": name, "chunks": counts[name]} for name in sorted(counts)]

    return server


def main() -> None:
    from document_rag.cli import open_store
    from document_rag.llm import create_llm

    settings = Settings.from_env()
    store = open_store(settings)
    llm = create_llm(settings.llm_provider, settings.llm_model, base_url=settings.ollama_base_url)
    config = GraphConfig(
        top_k=settings.top_k, min_score=settings.min_score, max_attempts=settings.max_attempts
    )
    graph = build_graph(llm, store, config, open_checkpointer(settings.memory_path))
    create_server(store, graph).run()


if __name__ == "__main__":
    main()
