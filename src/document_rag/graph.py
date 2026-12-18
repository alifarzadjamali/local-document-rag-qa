"""Agentic RAG as an explicit LangGraph state machine.

route -> retrieve -> grade -> (rewrite -> retrieve)* -> generate -> check_grounding
      -> answer | refuse

Every decision the agent makes is written into the state, so a run can be inspected
afterwards and each branch can be tested with a scripted model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from document_rag.rag import SYSTEM_PROMPT, format_context, unique_sources
from document_rag.vector_store import VectorStore

REFUSAL = "I could not find support for an answer in the indexed documents."
CITATION = re.compile(r"\[(\d+)\]")

Route = Literal["retrieve", "respond"]
Outcome = Literal["answered", "refused", "responded"]


class RAGState(TypedDict, total=False):
    """Graph state. The fields below the first block are the agent's decision variables."""

    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    answer: str
    outcome: Outcome

    standalone_question: str  # question rewritten to stand alone, using earlier turns
    route: Route  # retrieve from documents, or reply without retrieval (greetings, thanks)
    search_query: str  # query sent to the vector store on the current attempt
    rewritten_query: str | None  # last LLM rewrite, None if the first query was kept
    docs: list[Document]  # chunks that passed grading on the current attempt
    scores: list[float]  # cosine similarity of those chunks
    retrieval_score: float  # best similarity on the current attempt
    relevant: bool  # grader verdict for the current attempt
    attempts: int  # retrieval attempts used so far
    max_attempts: int  # retry budget
    grounded: bool  # grounding check verdict for the draft answer
    confidence: float  # mean similarity of the chunks the answer cites, 0 when refused
    citations: list[dict[str, Any]]  # cited chunks: number, source, page


@dataclass(frozen=True)
class GraphConfig:
    top_k: int = 4
    min_score: float = 0.25  # cosine similarity below this is treated as noise
    max_attempts: int = 2
    history_turns: int = 3  # earlier question/answer pairs used to resolve follow-ups


@dataclass(frozen=True)
class GraphAnswer:
    text: str
    outcome: Outcome
    citations: list[dict[str, Any]]
    trace: dict[str, Any] = field(default_factory=dict)
    context: str = ""  # numbered excerpts the answer was generated from; empty if refused


def _ask(llm: BaseChatModel, prompt: str) -> str:
    return str(llm.invoke([HumanMessage(content=prompt)]).content).strip()


def _is_yes(reply: str) -> bool:
    return re.sub(r"[^A-Z]", "", reply.upper()).startswith("YES")


class RAGNodes:
    """Graph nodes. Each returns only the state keys it changes."""

    def __init__(self, llm: BaseChatModel, store: VectorStore, config: GraphConfig) -> None:
        self.llm = llm
        self.store = store
        self.config = config

    def route(self, state: RAGState) -> RAGState:
        standalone = self._standalone(state)
        reply = _ask(
            self.llm,
            "Decide how to handle a message sent to a document question-answering assistant.\n"
            "Reply RESPOND only for greetings, thanks or small talk that asks for no facts.\n"
            "Reply RETRIEVE for anything else.\n\n"
            f"Message: {state['question']}",
        )
        route: Route = "respond" if "RESPOND" in reply.upper() else "retrieve"
        # Reset every per-question decision variable; with memory enabled the
        # previous turn's values are still in the checkpointed state.
        return {
            "route": route,
            "standalone_question": standalone,
            "search_query": standalone,
            "rewritten_query": None,
            "docs": [],
            "scores": [],
            "retrieval_score": 0.0,
            "relevant": False,
            "attempts": 0,
            "max_attempts": state.get("max_attempts") or self.config.max_attempts,
            "grounded": False,
            "confidence": 0.0,
            "citations": [],
        }

    def _standalone(self, state: RAGState) -> str:
        """Resolve follow-ups such as "what about its cost?" against recent turns."""
        history = state.get("messages", [])[-2 * self.config.history_turns :]
        if not history:
            return state["question"]
        transcript = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
            for m in history
        )
        rewritten = _ask(
            self.llm,
            "Rewrite the user's latest message as a standalone question, replacing pronouns "
            "and references with what they refer to in the conversation. If it already "
            "stands alone, return it unchanged. Return only the question.\n\n"
            f"Conversation:\n{transcript}\n\nLatest message: {state['question']}",
        )
        return rewritten.strip().strip('"') or state["question"]

    def respond(self, state: RAGState) -> RAGState:
        reply = _ask(
            self.llm,
            "Reply in one short, friendly sentence. Do not state any facts.\n\n"
            f"Message: {state['question']}",
        )
        return {"answer": reply, "outcome": "responded", "citations": [], "confidence": 0.0}

    def retrieve(self, state: RAGState) -> RAGState:
        hits = self.store.search(state["search_query"], self.config.top_k)
        return {
            "docs": [document for document, _ in hits],
            "scores": [score for _, score in hits],
            "attempts": state.get("attempts", 0) + 1,
        }

    def grade(self, state: RAGState) -> RAGState:
        kept = [
            (document, score)
            for document, score in zip(state["docs"], state["scores"], strict=True)
            if score >= self.config.min_score
        ]
        best = max(state["scores"], default=0.0)
        if not kept:
            return {"docs": [], "scores": [], "retrieval_score": best, "relevant": False}
        docs = [document for document, _ in kept]
        reply = _ask(
            self.llm,
            "Do these excerpts contain information that helps answer the question? "
            "Reply with only YES or NO.\n\n"
            f"Question: {state['standalone_question']}\n\nExcerpts:\n{format_context(docs)}",
        )
        return {
            "docs": docs,
            "scores": [score for _, score in kept],
            "retrieval_score": best,
            "relevant": _is_yes(reply),
        }

    def rewrite(self, state: RAGState) -> RAGState:
        query = _ask(
            self.llm,
            "The search below found nothing useful. Write one different, concise "
            "semantic-search query for the question, using likely document wording. "
            "Return only the query.\n\n"
            f"Question: {state['standalone_question']}\nPrevious query: {state['search_query']}",
        )
        query = query.strip().strip('"') or state["standalone_question"]
        return {"search_query": query, "rewritten_query": query}

    def generate(self, state: RAGState) -> RAGState:
        response = self.llm.invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Document excerpts:\n\n{format_context(state['docs'])}\n\n"
                        f"Question: {state['standalone_question']}"
                    )
                ),
            ]
        )
        return {"answer": str(response.content).strip()}

    def check_grounding(self, state: RAGState) -> RAGState:
        docs, answer = state["docs"], state["answer"]
        cited = sorted({int(n) for n in CITATION.findall(answer) if 1 <= int(n) <= len(docs)})
        if not cited:
            return {"grounded": False, "citations": [], "confidence": 0.0}
        reply = _ask(
            self.llm,
            # The question is included and "support" is spelled out: without them small
            # models reject correct answers that paraphrase or use other notation.
            "You are checking an answer for hallucination.\n"
            f"Question: {state['standalone_question']}\n\n"
            f"Excerpts:\n{format_context(docs)}\n\nAnswer: {answer}\n\n"
            "Could a careful reader verify the answer's facts from the excerpts? Paraphrases, "
            "abbreviations and notation such as sqrt(dk) or √dk count as support. Reply NO "
            "only if the answer states something the excerpts do not say or contradict.\n"
            "Reply with only YES or NO.",
        )
        if not _is_yes(reply):
            return {"grounded": False, "citations": [], "confidence": 0.0}
        citations = []
        for number in cited:
            source = unique_sources([docs[number - 1]])[0]
            citations.append({"n": number, "source": source.filename, "page": source.page})
        confidence = sum(state["scores"][n - 1] for n in cited) / len(cited)
        return {"grounded": True, "citations": citations, "confidence": round(confidence, 4)}

    def finish(self, state: RAGState) -> RAGState:
        return {"outcome": "answered"}

    def refuse(self, state: RAGState) -> RAGState:
        return {"answer": REFUSAL, "outcome": "refused", "citations": [], "confidence": 0.0}

    def remember(self, state: RAGState) -> RAGState:
        """Append the turn to the conversation so follow-up questions can use it."""
        return {
            "messages": [
                HumanMessage(content=state["question"]),
                AIMessage(content=state["answer"]),
            ]
        }


def after_route(state: RAGState) -> str:
    return "respond" if state["route"] == "respond" else "retrieve"


def after_grade(state: RAGState) -> str:
    """Decision table: relevant -> generate; budget left -> rewrite; otherwise refuse."""
    if state["relevant"]:
        return "generate"
    if state["attempts"] < state["max_attempts"]:
        return "rewrite"
    return "refuse"


def after_grounding(state: RAGState) -> str:
    return "finish" if state["grounded"] else "refuse"


def build_graph(
    llm: BaseChatModel,
    store: VectorStore,
    config: GraphConfig | None = None,
    checkpointer: Any = None,
):
    """Compile the agent. Pass a LangGraph checkpointer to keep per-thread memory."""
    nodes = RAGNodes(llm, store, config or GraphConfig())
    graph = StateGraph(RAGState)
    for name in [
        "route",
        "respond",
        "retrieve",
        "grade",
        "rewrite",
        "generate",
        "check_grounding",
        "finish",
        "refuse",
        "remember",
    ]:
        graph.add_node(name, getattr(nodes, name))

    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", after_route, ["respond", "retrieve"])
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "refuse"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "check_grounding")
    graph.add_conditional_edges("check_grounding", after_grounding, ["finish", "refuse"])
    for name in ["respond", "finish", "refuse"]:
        graph.add_edge(name, "remember")
    graph.add_edge("remember", END)
    return graph.compile(checkpointer=checkpointer)


TRACE_KEYS = [
    "standalone_question",
    "route",
    "search_query",
    "rewritten_query",
    "attempts",
    "max_attempts",
    "retrieval_score",
    "relevant",
    "grounded",
    "confidence",
]


def open_checkpointer(path: Path):
    """SQLite checkpointer so conversations survive between CLI runs."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


def ask(graph, question: str, thread_id: str | None = None) -> GraphAnswer:
    """Run one turn. With a thread_id and a checkpointer, earlier turns are remembered."""
    config = {"configurable": {"thread_id": thread_id or "default"}}
    return to_answer(graph.invoke({"question": question}, config))


def to_answer(state: dict[str, Any]) -> GraphAnswer:
    return GraphAnswer(
        text=state["answer"],
        outcome=state["outcome"],
        citations=state.get("citations", []),
        trace={key: state.get(key) for key in TRACE_KEYS},
        context=format_context(state.get("docs", [])) if state["outcome"] == "answered" else "",
    )
