from pathlib import Path

import pytest
from langchain_core.documents import Document

from document_rag.vector_store import (
    FaissStore,
    StoreRetriever,
    chunk_id,
    open_vector_store,
)

CHUNKS = [
    Document(
        page_content="Scaled dot-product attention divides by the square root of the key size.",
        metadata={"source": "attention.pdf", "page": 3, "start_index": 0},
    ),
    Document(
        page_content="Multi-head attention runs several attention layers in parallel.",
        metadata={"source": "attention.pdf", "page": 4, "start_index": 0},
    ),
    Document(
        page_content="Word embeddings map each token to a dense vector of real numbers.",
        metadata={"source": "embedding.pdf", "page": 0, "start_index": 0},
    ),
]


def test_chunk_ids_are_stable_and_content_sensitive() -> None:
    changed = Document(page_content="different", metadata=CHUNKS[0].metadata)
    assert chunk_id(CHUNKS[0]) == chunk_id(Document(**CHUNKS[0].model_dump()))
    assert chunk_id(CHUNKS[0]) != chunk_id(changed)


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_backend_rebuild_replaces_previous_chunks(backend: str, tmp_path: Path, embeddings) -> None:
    store = open_vector_store(backend, tmp_path, "test", embeddings)
    assert store.search("attention", 2) == []
    assert store.rebuild(CHUNKS) == 3
    assert sorted(store.sources()) == ["attention.pdf", "attention.pdf", "embedding.pdf"]
    assert store.rebuild(CHUNKS[2:]) == 1
    assert store.count() == 1
    assert store.rebuild([]) == 0
    assert store.search("attention", 2) == []


def test_backends_return_the_same_ranking_and_scores(tmp_path: Path, embeddings) -> None:
    chroma = open_vector_store("chroma", tmp_path, "test", embeddings)
    faiss = open_vector_store("faiss", tmp_path, "test", embeddings)
    chroma.rebuild(CHUNKS)
    faiss.rebuild(CHUNKS)

    for query in ["multi-head attention layers", "dense vector for each word"]:
        chroma_hits = chroma.search(query, 3)
        faiss_hits = faiss.search(query, 3)
        assert [d.page_content for d, _ in chroma_hits] == [d.page_content for d, _ in faiss_hits]
        for (_, chroma_score), (_, faiss_score) in zip(chroma_hits, faiss_hits, strict=True):
            assert chroma_score == pytest.approx(faiss_score, abs=1e-4)


def test_faiss_index_survives_reload(tmp_path: Path, embeddings) -> None:
    FaissStore(tmp_path, embeddings).rebuild(CHUNKS)
    reloaded = FaissStore(tmp_path, embeddings)

    assert reloaded.count() == 3
    best, score = reloaded.search("word embeddings dense vector", 1)[0]
    assert best.metadata == {"source": "embedding.pdf", "page": 0, "start_index": 0}
    assert 0 < score <= 1


def test_retriever_adapter_returns_documents_only(tmp_path: Path, embeddings) -> None:
    store = FaissStore(tmp_path, embeddings)
    store.rebuild(CHUNKS)
    assert len(StoreRetriever(store, 2).invoke("attention")) == 2


def test_unknown_backend_is_rejected(tmp_path: Path, embeddings) -> None:
    with pytest.raises(ValueError, match="Unknown vector store backend"):
        open_vector_store("pinecone", tmp_path, "test", embeddings)
