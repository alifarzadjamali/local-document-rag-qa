from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver

from document_rag import cli
from document_rag.graph import GraphConfig, ask, build_graph, open_checkpointer
from document_rag.vector_store import FaissStore

CHUNKS = [
    Document(
        page_content="The Transformer uses multi-head attention with eight parallel heads.",
        metadata={"source": "attention.pdf", "page": 4},
    ),
    Document(
        page_content="Self-attention has a complexity per layer that is quadratic in length.",
        metadata={"source": "attention.pdf", "page": 5},
    ),
]

FIRST_TURN = ["RETRIEVE", "YES", "Eight heads [1].", "YES"]


@pytest.fixture
def store(tmp_path: Path, embeddings) -> FaissStore:
    store = FaissStore(tmp_path / "index", embeddings)
    store.rebuild(CHUNKS)
    return store


def test_follow_up_is_rewritten_from_memory(store) -> None:
    follow_up = [
        "What is the complexity per layer of self-attention?",  # standalone rewrite
        "RETRIEVE",
        "YES",
        "Quadratic in length [1].",
        "YES",
    ]
    llm = FakeListChatModel(responses=FIRST_TURN + follow_up)
    graph = build_graph(llm, store, GraphConfig(top_k=1, min_score=0.0), InMemorySaver())

    ask(graph, "How many heads does the Transformer use?", "t1")
    result = ask(graph, "And what about its complexity?", "t1")

    assert result.trace["standalone_question"] == follow_up[0]
    assert result.citations == [{"n": 1, "source": "attention.pdf", "page": 5}]
    messages = graph.get_state({"configurable": {"thread_id": "t1"}}).values["messages"]
    assert [m.content for m in messages][-2:] == [
        "And what about its complexity?",
        "Quadratic in length [1].",
    ]


def test_threads_do_not_share_memory(store) -> None:
    # The second thread has no history, so no standalone rewrite call is made.
    llm = FakeListChatModel(responses=FIRST_TURN + FIRST_TURN)
    graph = build_graph(llm, store, GraphConfig(top_k=1, min_score=0.0), InMemorySaver())

    ask(graph, "How many heads?", "a")
    result = ask(graph, "How many heads?", "b")

    assert result.trace["standalone_question"] == "How many heads?"
    assert result.outcome == "answered"


def test_sqlite_memory_survives_a_new_graph(tmp_path: Path, store) -> None:
    path = tmp_path / "memory.sqlite"
    graph = build_graph(
        FakeListChatModel(responses=FIRST_TURN),
        store,
        GraphConfig(top_k=1, min_score=0.0),
        open_checkpointer(path),
    )
    ask(graph, "How many heads?", "t1")

    reopened = build_graph(
        FakeListChatModel(responses=[]), store, checkpointer=open_checkpointer(path)
    )
    messages = reopened.get_state({"configurable": {"thread_id": "t1"}}).values["messages"]
    assert [m.content for m in messages] == ["How many heads?", "Eight heads [1]."]


def test_cli_agent_prints_citations_and_trace(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], store
) -> None:
    monkeypatch.setenv("MIN_SCORE", "0")
    monkeypatch.setattr(cli, "open_store", lambda settings: store)
    monkeypatch.setattr(cli, "create_llm", lambda *a, **k: FakeListChatModel(responses=FIRST_TURN))

    assert cli.main(["ask", "--agentic", "--trace", "How", "many", "heads?"]) == 0
    out = capsys.readouterr().out
    assert "[1] attention.pdf" in out
    assert "attempts: 1" in out


def test_cli_thread_requires_agent() -> None:
    with pytest.raises(SystemExit, match="--thread needs --agentic"):
        cli.main(["ask", "--thread", "t1", "hello"])
