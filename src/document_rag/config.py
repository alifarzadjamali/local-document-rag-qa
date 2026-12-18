"""Runtime settings kept in one place so examples stay uncluttered."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Configuration for ingestion, retrieval, and generation."""

    documents_dir: Path = Path("data/pdf")
    vector_store_dir: Path = Path("data/vector_store")
    collection_name: str = "documents"
    vector_backend: str = "chroma"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "ollama"
    ollama_model: str = "llama3.1:8b-instruct-q8_0"
    ollama_base_url: str = "http://127.0.0.1:11434"
    groq_model: str = "openai/gpt-oss-20b"
    judge_model: str = "gemma4:12b"
    chunk_size: int = 1_000
    chunk_overlap: int = 200
    top_k: int = 4
    min_score: float = 0.25
    max_attempts: int = 2
    memory_path: Path = Path("data/memory.sqlite")

    @property
    def llm_model(self) -> str:
        return self.groq_model if self.llm_provider == "groq" else self.ollama_model

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        return cls(
            documents_dir=Path(os.getenv("DOCUMENTS_DIR", "data/pdf")),
            vector_store_dir=Path(os.getenv("VECTOR_STORE_DIR", "data/vector_store")),
            collection_name=os.getenv("CHROMA_COLLECTION", "documents"),
            vector_backend=os.getenv("VECTOR_BACKEND", "chroma").lower(),
            embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            llm_provider=os.getenv("LLM_PROVIDER", "ollama").lower(),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            judge_model=os.getenv("JUDGE_MODEL", "gemma4:12b"),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
            top_k=int(os.getenv("TOP_K", "4")),
            min_score=float(os.getenv("MIN_SCORE", "0.25")),
            max_attempts=int(os.getenv("MAX_ATTEMPTS", "2")),
            memory_path=Path(os.getenv("MEMORY_PATH", "data/memory.sqlite")),
        )
