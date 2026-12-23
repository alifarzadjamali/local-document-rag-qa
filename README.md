# Agentic document RAG

[![CI](https://github.com/alifarzadjamali/agentic-document-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/alifarzadjamali/agentic-document-rag/actions/workflows/ci.yml)

Ask questions about a folder of PDFs and get answers with page citations, or a refusal when the
documents do not support an answer. Retrieval runs locally (Hugging Face embeddings with Chroma or
FAISS), the agent is a LangGraph state machine on a local Ollama model, conversations are
remembered per thread, the same tools are served over MCP, and an evaluation harness with a
regression gate checks retrieval quality in CI.

It started as a small RAG teaching project; the [teaching material](#teaching-material) is still
here.

## What it shows

- **LangGraph agent with explicit decision variables:** route, grade, rewrite and retry within a
  budget, then a grounding check that refuses unsupported answers.
- **Memory:** a SQLite checkpointer keyed by `thread_id`; follow-up questions are rewritten into
  standalone questions from earlier turns.
- **Two vector stores behind one interface:** Chroma and FAISS return the same cosine scores and,
  on the golden set, the same rankings.
- **MCP server:** `search_documents`, `answer_question` and `list_sources` for any MCP client.
- **Evaluation harness:** hit@k, MRR, answer and refusal rates, citation accuracy, LLM-judge
  faithfulness and latency, with a retrieval regression gate in CI.

## Quick start

You need Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/) and, for answers,
[Ollama](https://ollama.com) with one chat model.

```text
git clone https://github.com/alifarzadjamali/agentic-document-rag.git
cd agentic-document-rag
uv sync --frozen
uv run document-rag ingest
uv run document-rag search "What is attention in a transformer?"

ollama pull llama3.1:8b-instruct-q8_0
uv run document-rag ask --agentic --trace "How many attention heads does the Transformer use?"
uv run document-rag ask --agentic --thread demo "What is multi-head attention?"
uv run document-rag ask --agentic --thread demo "Why does it use several of them?"
```

`ingest` reads `data/pdf/` (two bundled papers), chunks the text and builds the index in
`data/vector_store/`. `search` shows retrieved passages without any language model. `--trace`
prints the agent's decisions; `--thread` keeps conversation memory in `data/memory.sqlite`.
Plain `ask` without `--agentic` is the one-shot baseline: retrieve once, then answer.

Settings live in `.env` (copy `.env.example`). Set `VECTOR_BACKEND=faiss` to switch stores and
ingest again. Set `LLM_PROVIDER=groq` and `GROQ_API_KEY` to use a hosted model instead of Ollama;
retrieved passages are then sent to Groq.

## Architecture

```mermaid
flowchart LR
    P[PDFs] --> L[Loader and chunker] --> E[HF embeddings] --> V{VectorStore}
    V --> C[(Chroma)]
    V --> F[(FAISS)]

    Q[Question] --> R[route]
    R -->|small talk| S[respond]
    R -->|retrieve| RT[retrieve] --> G[grade]
    G -->|relevant| GEN[generate] --> GC[check_grounding]
    G -->|weak, budget left| RW[rewrite] --> RT
    G -->|weak, budget spent| X[refuse]
    GC -->|supported| A[answer with citations]
    GC -->|not supported| X
    S & A & X --> M[remember turn]
    M --> CP[(SQLite checkpointer)]
    V -.-> RT
```

Read the code in this order: `graph.py` (state, nodes and edges), `vector_store.py`, `llm.py`,
`evaluation.py`, `mcp_server.py`, `cli.py`.

### Decision variables

The agent's state (`RAGState` in `graph.py`) records every decision, so a run can be inspected and
each branch is tested with a scripted model in `tests/test_graph.py`.

| Variable | Set by | Controls |
| --- | --- | --- |
| `standalone_question` | route | Follow-up resolved against the last 3 turns; used for grading and generation |
| `route` | route | `respond` skips retrieval for greetings and thanks; otherwise `retrieve` |
| `search_query`, `rewritten_query` | route, rewrite | Text sent to the vector store on this attempt |
| `scores`, `retrieval_score` | retrieve, grade | Chunks below `MIN_SCORE` (cosine, default 0.25) never reach the grader |
| `relevant` | grade | LLM verdict on the remaining chunks |
| `attempts`, `max_attempts` | retrieve, route | Retry budget (`MAX_ATTEMPTS`, default 2) |
| `grounded` | check_grounding | Valid `[n]` citations and an LLM check that the cited excerpts support the answer |
| `confidence` | check_grounding | Mean similarity of the cited chunks; 0 when refused |
| `citations` | check_grounding | Source file and page of each cited chunk |

| After `grade` | Next node |
| --- | --- |
| `relevant` | generate |
| not relevant and `attempts < max_attempts` | rewrite, then retrieve again |
| not relevant and budget spent | refuse |

## MCP server

`document-rag-mcp` serves the index over stdio with the settings from `.env`. A generic client
configuration:

```json
{
  "mcpServers": {
    "document-rag": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/agentic-document-rag", "document-rag-mcp"]
    }
  }
}
```

| Tool | Returns |
| --- | --- |
| `search_documents(query, k=4)` | Chunks with source, page, cosine score and text |
| `answer_question(question, thread_id=None)` | Answer, outcome, citations and decision trace; reuse `thread_id` for follow-ups |
| `list_sources()` | Indexed files with chunk counts |

## Evaluation

`eval/golden.jsonl` has 31 questions written from the two bundled papers: 27 with the source page
that answers them and 4 the documents cannot answer. Run it with:

```text
uv run document-rag eval --retrieval-only --out results/retrieval-chroma.json
uv run document-rag eval --judge --out results/eval-agent.json
```

Results from local runs on 18 December 2026: all-MiniLM-L6-v2 embeddings, 1,000-character chunks,
top-4, generator `llama3.1:8b-instruct-q8_0`, judge `gemma4:12b`, both through Ollama.

| Retrieval (27 answerable questions) | Chroma | FAISS |
| --- | ---: | ---: |
| hit@4 (expected page in top 4) | 0.778 | 0.778 |
| MRR | 0.639 | 0.639 |

Source: [`results/retrieval-chroma.json`](results/retrieval-chroma.json),
[`results/retrieval-faiss.json`](results/retrieval-faiss.json).

| Agent (Chroma) | Run 1 | Run 2 |
| --- | ---: | ---: |
| Answer rate, answerable questions | 0.481 | 0.704 |
| Keyword accuracy, answerable questions | 0.481 | 0.667 |
| Citation hit rate (answered; cites the expected page) | 0.923 | 0.895 |
| Citation precision (answered) | 1.000 | 1.000 |
| Faithfulness, LLM judge (answers judged) | 1.000 (13) | 0.965 (19) |
| Refusal rate, unanswerable questions | 1.000 | 1.000 |
| Mean retrieval attempts | 1.29 | 1.29 |
| Median latency per question | 1.2 s | 3.9 s |

Source: [`results/eval-agent-chroma-run1.json`](results/eval-agent-chroma-run1.json),
[`results/eval-agent-chroma-run2.json`](results/eval-agent-chroma-run2.json).

Run 1 exposed a grounding check that rejected correct answers: without the question and a
definition of support, the 8B model answered NO even to supported answers such as "√dk [1]".
Run 2 uses the revised prompt. Retrieval is now the main limit: 6 of the 8 answerable questions
the agent refused are exactly the 6 whose expected page was not in the top 4.

### Limitations

The agent still refuses 8 of the 27 answerable questions, mostly because fixed-size chunks and a
small embedding model miss the right page. The golden set covers two papers in one field, so the
numbers do not predict results on other documents.

What the metrics miss: hit@k checks the page, not whether the chunk holds the fact. Keyword
accuracy is strict about wording. The judge is itself a language model (a different one from the
generator, to avoid it grading its own answers). 31 questions is a small set, and both runs are
single runs of a stochastic system.

### Regression gate

CI (`.github/workflows/ci.yml`) runs ruff, the test suite with scripted fake models, then builds
both indexes and fails if retrieval on the golden set drops below hit@4 0.75 or MRR 0.60:

```text
uv run document-rag eval --retrieval-only --min retrieval_hit_at_k=0.75 --min retrieval_mrr=0.60
```

Any summary metric can be gated with `--min METRIC=VALUE`; the command exits 1 on a failure.

## Tests

```text
uv run pytest
uv run ruff check src tests
```

The tests need no network models. Graph paths (answer, retry then answer, budget spent then refuse,
ungrounded answer refused, small talk), memory across turns and threads, both vector backends, the
MCP tools through an in-process client and the evaluation metrics all run with scripted chat
models and a deterministic test embedding.

## Teaching material

The project began as a RAG exercise for students. The [mini lecture](MINI_LECTURE.md) explains
the idea, the [workshop](WORKSHOP.md) is a short hands-on exercise, and
[`student_handout/`](student_handout/) has a standalone notebook.

## License

The original code and documentation are under [MIT](LICENSE). The example PDFs in `data/pdf/` are
third-party reading material and are not licensed by this repository. Check the source documents'
own terms before redistributing them.
