import json
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from document_rag import cli
from document_rag.evaluation import (
    GoldenItem,
    check_gate,
    evaluate_agent,
    evaluate_retrieval,
    judge_faithfulness,
    keyword_match,
    load_golden,
    summarise_agent,
)
from document_rag.graph import GraphConfig, build_graph
from document_rag.vector_store import FaissStore

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = [
    Document(
        page_content="The Transformer uses multi-head attention with eight parallel heads.",
        metadata={"source": "Attention.pdf", "page": 4},
    ),
    Document(
        page_content="Word embeddings map each token to a dense vector of real numbers.",
        metadata={"source": "Embedding.pdf", "page": 0},
    ),
]
HEADS = GoldenItem(
    "q1", "How many parallel attention heads?", "8", ["eight|8"], "Attention.pdf", [5]
)
NONE = GoldenItem("q2", "Who won the World Cup?", None, [], None, [])


@pytest.fixture
def store(tmp_path: Path, embeddings) -> FaissStore:
    store = FaissStore(tmp_path, embeddings)
    store.rebuild(CHUNKS)
    return store


def test_bundled_golden_set_is_valid() -> None:
    items = load_golden(ROOT / "eval" / "golden.jsonl")
    assert len(items) >= 20
    assert {item.source for item in items if item.answerable} == {"Attention.pdf", "Embedding.pdf"}
    assert any(not item.answerable for item in items)
    assert all(item.pages and item.keywords for item in items if item.answerable)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    line = json.dumps(
        {"id": "x", "question": "q", "answer": None, "keywords": [], "source": None, "pages": []}
    )
    path = tmp_path / "golden.jsonl"
    path.write_text(f"{line}\n{line}\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_golden(path)


@pytest.mark.parametrize(
    "answer, keywords, expected",
    [
        ("It uses EIGHT heads", ["eight|8"], True),
        ("It uses 8 heads", ["eight|8"], True),
        ("Adam with 0.98", ["adam", "0.98"], True),
        ("Adam only", ["adam", "0.98"], False),
    ],
)
def test_keyword_match(answer: str, keywords: list[str], expected: bool) -> None:
    assert keyword_match(answer, keywords) is expected


def test_retrieval_metrics_use_one_based_pages(store) -> None:
    result = evaluate_retrieval(store, [HEADS, NONE], k=2)
    assert result["questions"] == 1
    assert result["ranks"] == {"q1": 1}
    assert result["hit_at_k"] == 1.0
    assert result["mrr"] == 1.0


def test_agent_metrics_score_answers_citations_and_refusals(store) -> None:
    llm = FakeListChatModel(
        responses=["RETRIEVE", "YES", "Eight heads [1].", "YES", "RETRIEVE", "NO"]
    )
    graph = build_graph(llm, store, GraphConfig(top_k=1, min_score=0.0, max_attempts=1))

    rows = evaluate_agent(graph, [HEADS, NONE])
    summary = summarise_agent(rows)

    assert rows[0]["citation_hit"] is True
    assert rows[1]["outcome"] == "refused"
    assert summary["answer_rate"] == 1.0
    assert summary["keyword_accuracy"] == 1.0
    assert summary["citation_hit_rate"] == 1.0
    assert summary["citation_precision"] == 1.0
    assert summary["refusal_rate_unanswerable"] == 1.0


def test_gate_reports_each_metric_below_threshold() -> None:
    failures = check_gate({"a": 0.9, "b": 0.5, "c": None}, {"a": 0.8, "b": 0.6, "c": 0.1})
    assert len(failures) == 2
    assert failures[0].startswith("b = 0.5")


def test_cli_retrieval_only_eval_writes_report_and_applies_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store
) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps(
            {
                "id": "q1",
                "question": HEADS.question,
                "answer": "8",
                "keywords": ["8"],
                "source": "Attention.pdf",
                "pages": [5],
            }
        )
        + "\n"
    )
    out = tmp_path / "report.json"
    monkeypatch.setattr(cli, "open_store", lambda settings: store)

    args = ["eval", "--golden", str(golden), "--retrieval-only", "--out", str(out), "--top-k", "1"]
    assert cli.main([*args, "--min", "retrieval_hit_at_k=1.0"]) == 0
    assert json.loads(out.read_text())["summary"]["retrieval_hit_at_k"] == 1.0

    golden.write_text(golden.read_text().replace('"pages": [5]', '"pages": [9]'))
    assert cli.main([*args, "--min", "retrieval_hit_at_k=0.5"]) == 1


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"claims": 4, "supported": 3}', 0.75),
        ('Here you go:\n```json\n{"claims": 2, "supported": 2}\n```', 1.0),
        ('{"claims": 0, "supported": 0}', None),
        ('{"claims": 2, "supported": 5}', None),
        ("All claims are supported.", None),
    ],
)
def test_judge_reply_parsing(reply: str, expected: float | None) -> None:
    judge = FakeListChatModel(responses=[reply])
    assert judge_faithfulness(judge, "[1] context", "answer [1]") == expected


def test_judge_scores_only_answered_questions(store) -> None:
    llm = FakeListChatModel(
        responses=["RETRIEVE", "YES", "Eight heads [1].", "YES", "RETRIEVE", "NO"]
    )
    judge = FakeListChatModel(responses=['{"claims": 1, "supported": 1}'])
    graph = build_graph(llm, store, GraphConfig(top_k=1, min_score=0.0, max_attempts=1))

    rows = evaluate_agent(graph, [HEADS, NONE], judge)
    summary = summarise_agent(rows)

    assert [row["faithfulness"] for row in rows] == [1.0, None]
    assert summary["faithfulness_mean"] == 1.0
    assert summary["faithfulness_judged"] == 1
    assert summary["faithfulness_unparsed"] == 0
