"""Evaluation harness: retrieval quality, answer behaviour, citations and latency.

The golden set lives in `eval/golden.jsonl`. Each line has a question, the source file
and 1-based pages that contain the answer, and answer keywords. Questions with no
source are unanswerable from the documents; the agent should refuse them.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from document_rag.graph import ask
from document_rag.vector_store import VectorStore


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    answer: str | None
    keywords: list[str]
    source: str | None
    pages: list[int]

    @property
    def answerable(self) -> bool:
        return self.source is not None


def load_golden(path: Path) -> list[GoldenItem]:
    items = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                items.append(GoldenItem(**json.loads(line)))
    ids = [item.id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ids in {path}")
    return items


def _matches(item: GoldenItem, source: Any, page: Any) -> bool:
    """True when a chunk or citation points at the expected file and 1-based page."""
    if not item.answerable or source is None or page is None:
        return False
    return Path(str(source)).name == item.source and int(page) + 1 in item.pages


def keyword_match(answer: str, keywords: list[str]) -> bool:
    """Every keyword must appear; `a|b` accepts either alternative."""
    text = answer.lower()
    return all(any(option.lower() in text for option in kw.split("|")) for kw in keywords)


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def evaluate_retrieval(store: VectorStore, items: list[GoldenItem], k: int) -> dict[str, Any]:
    """hit@k and MRR: rank of the first chunk from the expected file and page."""
    rows = []
    for item in items:
        if not item.answerable:
            continue
        hits = store.search(item.question, k)
        rank = next(
            (
                position
                for position, (document, _) in enumerate(hits, start=1)
                if _matches(item, document.metadata.get("source"), document.metadata.get("page"))
            ),
            None,
        )
        rows.append({"id": item.id, "rank": rank})
    ranks = [row["rank"] for row in rows]
    return {
        "k": k,
        "questions": len(rows),
        "hit_at_k": _rate([rank is not None for rank in ranks]),
        "mrr": round(statistics.fmean([1 / r if r else 0.0 for r in ranks]), 4) if ranks else None,
        "ranks": {row["id"]: row["rank"] for row in rows},
    }


JUDGE_PROMPT = """You check whether an answer is faithful to source excerpts.
Split the answer into its separate factual claims. Ignore citation markers like [1].
Count how many claims are directly supported by the excerpts.
Reply with only JSON: {{"claims": <number of claims>, "supported": <number supported>}}

Excerpts:
{context}

Answer:
{answer}"""

JSON_OBJECT = re.compile(r"\{[^{}]*\}")


def judge_faithfulness(judge: BaseChatModel, context: str, answer: str) -> float | None:
    """Share of the answer's claims the judge finds supported; None if unparsable."""
    reply = str(
        judge.invoke(
            [HumanMessage(content=JUDGE_PROMPT.format(context=context, answer=answer))]
        ).content
    )
    for candidate in JSON_OBJECT.findall(reply):
        try:
            verdict = json.loads(candidate)
            claims, supported = int(verdict["claims"]), int(verdict["supported"])
        except (ValueError, KeyError, TypeError):
            continue
        if claims > 0 and 0 <= supported <= claims:
            return round(supported / claims, 4)
    return None


def evaluate_agent(
    graph: Any, items: list[GoldenItem], judge: BaseChatModel | None = None
) -> list[dict[str, Any]]:
    """Run every question through the agent in its own thread and score the result."""
    rows = []
    for item in items:
        started = time.perf_counter()
        result = ask(graph, item.question, thread_id=f"eval-{item.id}")
        latency = time.perf_counter() - started
        correct_citations = [
            c for c in result.citations if _matches(item, c.get("source"), c.get("page"))
        ]
        answered = result.outcome == "answered"
        faithfulness = (
            judge_faithfulness(judge, result.context, result.text)
            if judge is not None and answered
            else None
        )
        rows.append(
            {
                "id": item.id,
                "answerable": item.answerable,
                "outcome": result.outcome,
                "answer": result.text,
                "keyword_match": answered and keyword_match(result.text, item.keywords),
                "citations": result.citations,
                "citation_hit": bool(correct_citations),
                "citation_precision": (
                    len(correct_citations) / len(result.citations) if result.citations else None
                ),
                "judged": judge is not None and answered,
                "faithfulness": faithfulness,
                "latency_s": round(latency, 3),
                "trace": result.trace,
            }
        )
    return rows


def summarise_agent(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    answered = [row for row in answerable if row["outcome"] == "answered"]
    precisions = [row["citation_precision"] for row in answered if row["citation_precision"]]
    latencies = [row["latency_s"] for row in rows]
    judged = [row["faithfulness"] for row in rows if row["faithfulness"] is not None]
    return {
        "questions": len(rows),
        "answer_rate": _rate([row["outcome"] == "answered" for row in answerable]),
        "keyword_accuracy": _rate([row["keyword_match"] for row in answerable]),
        "citation_hit_rate": _rate([row["citation_hit"] for row in answered]),
        "citation_precision": round(statistics.fmean(precisions), 4) if precisions else None,
        "faithfulness_mean": round(statistics.fmean(judged), 4) if judged else None,
        "faithfulness_judged": len(judged),
        "faithfulness_unparsed": sum(
            1 for row in rows if row["judged"] and row["faithfulness"] is None
        ),
        "refusal_rate_unanswerable": _rate([row["outcome"] != "answered" for row in unanswerable]),
        "mean_attempts": round(statistics.fmean(row["trace"]["attempts"] for row in rows), 3)
        if rows
        else None,
        "latency_p50_s": round(statistics.median(latencies), 3) if latencies else None,
        "latency_mean_s": round(statistics.fmean(latencies), 3) if latencies else None,
    }


def check_gate(summary: dict[str, Any], thresholds: dict[str, float]) -> list[str]:
    """Return a failure message for every metric below its threshold (missing counts as 0)."""
    failures = []
    for metric, minimum in thresholds.items():
        value = summary.get(metric)
        if value is None or value < minimum:
            failures.append(f"{metric} = {value} is below the threshold {minimum}")
    return failures
