import json
from pathlib import Path

import anyio
import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from mcp.shared.memory import create_connected_server_and_client_session

from document_rag.graph import GraphConfig, build_graph
from document_rag.mcp_server import create_server
from document_rag.vector_store import FaissStore

CHUNKS = [
    Document(
        page_content="The Transformer uses multi-head attention with eight parallel heads.",
        metadata={"source": "attention.pdf", "page": 4},
    ),
    Document(
        page_content="Positional encodings use sine and cosine functions.",
        metadata={"source": "attention.pdf", "page": 5},
    ),
    Document(
        page_content="Word embeddings map each token to a dense vector of real numbers.",
        metadata={"source": "embedding.pdf", "page": 0},
    ),
]


@pytest.fixture
def server(tmp_path: Path, embeddings):
    store = FaissStore(tmp_path, embeddings)
    store.rebuild(CHUNKS)
    llm = FakeListChatModel(responses=["RETRIEVE", "YES", "Eight heads [1].", "YES"])
    graph = build_graph(llm, store, GraphConfig(top_k=1, min_score=0.0))
    return create_server(store, graph)


def call(server, tool: str, arguments: dict):
    async def run():
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            listed = await client.list_tools()
            result = await client.call_tool(tool, arguments)
            return [t.name for t in listed.tools], result

    return anyio.run(run)


def payload(result) -> object:
    assert not result.isError, result.content
    if result.structuredContent is not None:
        return result.structuredContent.get("result", result.structuredContent)
    return json.loads(result.content[0].text)


def test_server_lists_three_tools(server) -> None:
    names, _ = call(server, "list_sources", {})
    assert sorted(names) == ["answer_question", "list_sources", "search_documents"]


def test_list_sources_counts_chunks(server) -> None:
    _, result = call(server, "list_sources", {})
    assert payload(result) == [
        {"source": "attention.pdf", "chunks": 2},
        {"source": "embedding.pdf", "chunks": 1},
    ]


def test_search_documents_returns_scored_chunks(server) -> None:
    _, result = call(server, "search_documents", {"query": "dense vector embeddings", "k": 2})
    hits = payload(result)
    assert len(hits) == 2
    assert hits[0]["source"] == "embedding.pdf"
    assert hits[0]["score"] >= hits[1]["score"]


def test_answer_question_returns_citations_and_trace(server) -> None:
    _, result = call(server, "answer_question", {"question": "How many attention heads?"})
    answer = payload(result)
    assert answer["outcome"] == "answered"
    assert answer["citations"] == [{"n": 1, "source": "attention.pdf", "page": 4}]
    assert answer["trace"]["attempts"] == 1
