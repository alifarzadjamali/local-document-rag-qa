"""Chat model factory: local Ollama by default, hosted Groq as an option."""

from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel

PROVIDERS = ("ollama", "groq")


class LLMConfigError(ValueError):
    """Raised when the configured provider cannot be used."""


def create_llm(
    provider: str, model: str, *, base_url: str | None = None, temperature: float = 0.0
) -> BaseChatModel:
    """Build the chat model used by every node in the RAG graph."""
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        # reasoning=False keeps thinking models from spending the budget on hidden traces.
        return ChatOllama(
            model=model,
            base_url=base_url or "http://127.0.0.1:11434",
            temperature=temperature,
            reasoning=False,
        )
    if provider == "groq":
        if not os.getenv("GROQ_API_KEY"):
            raise LLMConfigError(
                "GROQ_API_KEY is missing. Copy .env.example to .env and add your key."
            )
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature)
    raise LLMConfigError(f"Unknown LLM provider {provider!r}; choose one of {PROVIDERS}")
