"""Vector store backends behind one small interface.

Both backends store L2-normalised embeddings and report cosine similarity, so retrieval
scores mean the same thing whichever backend is configured.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

BACKENDS = ("chroma", "faiss")


class VectorStore(Protocol):
    """What the RAG graph, CLI and MCP server need from a vector store."""

    def rebuild(self, documents: list[Document]) -> int:
        """Replace the whole index with these chunks and return the count indexed."""
        ...

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Return up to k chunks with cosine similarity, best first."""
        ...

    def count(self) -> int: ...

    def sources(self) -> list[str]:
        """Source file of every indexed chunk, one entry per chunk."""
        ...


class StoreRetriever:
    """Adapter exposing a store through the `invoke(query)` retriever interface."""

    def __init__(self, store: VectorStore, k: int) -> None:
        self.store = store
        self.k = k

    def invoke(self, input: str) -> list[Document]:
        return [document for document, _ in self.store.search(input, self.k)]


def create_embeddings(model_name: str) -> Embeddings:
    """Create the local Hugging Face embedding model shared by indexing and retrieval."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def chunk_id(document: Document) -> str:
    """Stable ID, so rebuilding the same chunks gives the same IDs in every backend."""
    identity = "|".join(
        [
            str(document.metadata.get("path", document.metadata.get("source", ""))),
            str(document.metadata.get("page", "")),
            str(document.metadata.get("start_index", "")),
            document.page_content,
        ]
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _normalise(vectors: list[list[float]]) -> np.ndarray:
    array = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.where(norms == 0, 1, norms)


class ChromaStore:
    """Persistent Chroma collection using cosine distance."""

    def __init__(self, directory: Path, collection: str, embeddings: Embeddings) -> None:
        from langchain_chroma import Chroma

        directory.mkdir(parents=True, exist_ok=True)
        self._store = Chroma(
            collection_name=collection,
            persist_directory=str(directory),
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )

    def rebuild(self, documents: list[Document]) -> int:
        # A full rebuild keeps the index in sync when a PDF is edited or removed.
        self._store.reset_collection()
        if documents:
            self._store.add_documents(documents=documents, ids=[chunk_id(d) for d in documents])
        return len(documents)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        if self.count() == 0:
            return []
        hits = self._store.similarity_search_with_score(query, k=k)
        # Chroma reports cosine distance; similarity is 1 - distance.
        return [(document, 1.0 - float(distance)) for document, distance in hits]

    def count(self) -> int:
        return len(self._store.get(include=[])["ids"])

    def sources(self) -> list[str]:
        metadatas = self._store.get(include=["metadatas"])["metadatas"]
        return [str((metadata or {}).get("source")) for metadata in metadatas]


class FaissStore:
    """Exact inner-product FAISS index saved as `index.faiss` plus a JSONL chunk file.

    Chunks are kept as JSON rather than pickle, so loading an index never runs code.
    """

    INDEX_FILE = "index.faiss"
    CHUNKS_FILE = "chunks.jsonl"

    def __init__(self, directory: Path, embeddings: Embeddings) -> None:
        self.directory = directory
        self.embeddings = embeddings
        self._index = None
        self._documents: list[Document] = []
        if (directory / self.INDEX_FILE).exists():
            self._load()

    def rebuild(self, documents: list[Document]) -> int:
        import faiss

        self._documents = list(documents)
        self._index = None
        if documents:
            vectors = _normalise(
                self.embeddings.embed_documents([d.page_content for d in documents])
            )
            self._index = faiss.IndexFlatIP(vectors.shape[1])
            self._index.add(vectors)
        self._save()
        return len(documents)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        if self._index is None or not self._documents:
            return []
        query_vector = _normalise([self.embeddings.embed_query(query)])
        scores, positions = self._index.search(query_vector, min(k, len(self._documents)))
        return [
            (self._documents[position], float(score))
            for score, position in zip(scores[0], positions[0], strict=True)
            if position >= 0
        ]

    def count(self) -> int:
        return len(self._documents)

    def sources(self) -> list[str]:
        return [str(document.metadata.get("source")) for document in self._documents]

    def _save(self) -> None:
        import faiss

        self.directory.mkdir(parents=True, exist_ok=True)
        index_path = self.directory / self.INDEX_FILE
        if self._index is None:
            index_path.unlink(missing_ok=True)
        else:
            faiss.write_index(self._index, str(index_path))
        with (self.directory / self.CHUNKS_FILE).open("w", encoding="utf-8") as handle:
            for document in self._documents:
                record = {"page_content": document.page_content, "metadata": document.metadata}
                handle.write(json.dumps(record) + "\n")

    def _load(self) -> None:
        import faiss

        self._index = faiss.read_index(str(self.directory / self.INDEX_FILE))
        with (self.directory / self.CHUNKS_FILE).open(encoding="utf-8") as handle:
            self._documents = [Document(**json.loads(line)) for line in handle if line.strip()]
        if self._index.ntotal != len(self._documents):
            raise ValueError(f"FAISS index and chunk file disagree in {self.directory}")


def open_vector_store(
    backend: str, directory: Path, collection: str, embeddings: Embeddings
) -> VectorStore:
    """Open the configured backend. Each backend keeps its files in its own subfolder."""
    if backend == "chroma":
        return ChromaStore(directory / "chroma", collection, embeddings)
    if backend == "faiss":
        return FaissStore(directory / "faiss" / collection, embeddings)
    raise ValueError(f"Unknown vector store backend {backend!r}; choose one of {BACKENDS}")
