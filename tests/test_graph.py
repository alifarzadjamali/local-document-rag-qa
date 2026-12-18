from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from document_rag.graph import REFUSAL, GraphConfig, after_grade, build_graph, to_answer
from document_rag.vector_store import FaissStore

CHUNKS = [
    Document(
        page_content="The Transformer uses multi-head attention with eight parallel heads.",
        metadata={"source": "attention.pdf", "page": 4},
    ),
    Document(
        page_content="Word embeddings map each token to a dense vector of real numbers.",
        metadata={"source": "embedding.pdf", "page": 0},
    ),
]


@pytest.fixture
def store(tmp_path: Path, embeddings) -> FaissStore:
    store = FaissStore(tmp_path, embeddings)
    store.rebuild(CHUNKS)
    return store


def run(store, replies: list[str], question: str, **config):
    llm = FakeListChatModel(responses=replies)
    graph = build_graph(llm, store, GraphConfig(top_k=2, **config))
    return to_answer(graph.invoke({"question": question}))


def test_happy_path_answers_with_citation(store) -> None:
    result = run(
        store,
        ["RETRIEVE", "YES", "It uses eight heads [1].", "YES"],
        "How many attention heads does the Transformer use?",
    )

    assert result.outcome == "answered"
    assert result.text == "It uses eight heads [1]."
    assert result.citations == [{"n": 1, "source": "attention.pdf", "page": 4}]
    assert result.trace["attempts"] == 1
    assert result.trace["rewritten_query"] is None
    assert result.trace["grounded"] is True
    assert 0 < result.trace["confidence"] <= 1


def test_retry_with_rewritten_query_then_success(store) -> None:
    result = run(
        store,
        ["RETRIEVE", "NO", "dense vector token embeddings", "YES", "Dense vectors [1].", "YES"],
        "What represents words?",
        min_score=0.0,
    )

    assert result.outcome == "answered"
    assert result.trace["attempts"] == 2
    assert result.trace["rewritten_query"] == "dense vector token embeddings"
    assert result.citations[0]["source"] == "embedding.pdf"


def test_budget_exhausted_then_refuse(store) -> None:
    result = run(
        store,
        ["RETRIEVE", "NO", "another query", "NO"],
        "What is the boiling point of water?",
        min_score=0.0,
        max_attempts=2,
    )

    assert result.outcome == "refused"
    assert result.text == REFUSAL
    assert result.citations == []
    assert result.trace["attempts"] == 2


def test_low_similarity_skips_the_grader_and_refuses(store) -> None:
    # Only the route reply is scripted: nothing clears min_score, so no grader call is made.
    result = run(store, ["RETRIEVE"], "zzz qqq", max_attempts=1, min_score=0.99)

    assert result.outcome == "refused"
    assert result.trace["relevant"] is False


def test_ungrounded_answer_is_refused(store) -> None:
    result = run(
        store,
        ["RETRIEVE", "YES", "It uses sixteen heads [1].", "NO"],
        "How many attention heads does the Transformer use?",
    )

    assert result.outcome == "refused"
    assert result.trace["grounded"] is False


def test_answer_without_valid_citation_is_refused(store) -> None:
    result = run(
        store,
        ["RETRIEVE", "YES", "It uses eight heads [7]."],
        "How many attention heads does the Transformer use?",
    )

    assert result.outcome == "refused"


def test_small_talk_is_answered_without_retrieval(store) -> None:
    result = run(store, ["RESPOND", "Hello! Ask me about your documents."], "hi there")

    assert result.outcome == "responded"
    assert result.trace["attempts"] == 0
    assert result.citations == []


@pytest.mark.parametrize(
    "relevant, attempts, expected",
    [(True, 1, "generate"), (False, 1, "rewrite"), (False, 2, "refuse"), (True, 2, "generate")],
)
def test_decision_table(relevant: bool, attempts: int, expected: str) -> None:
    state = {"relevant": relevant, "attempts": attempts, "max_attempts": 2}
    assert after_grade(state) == expected
