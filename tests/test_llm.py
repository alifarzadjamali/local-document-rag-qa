import pytest
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

from document_rag.config import Settings
from document_rag.llm import LLMConfigError, create_llm


def test_ollama_is_the_default_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ["LLM_PROVIDER", "OLLAMA_MODEL"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("document_rag.config.load_dotenv", lambda: None)
    settings = Settings.from_env()

    llm = create_llm(settings.llm_provider, settings.llm_model)

    assert isinstance(llm, ChatOllama)
    assert llm.model == settings.ollama_model
    assert llm.temperature == 0


def test_groq_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        create_llm("groq", "openai/gpt-oss-20b")


def test_groq_is_built_when_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert isinstance(create_llm("groq", "openai/gpt-oss-20b"), ChatGroq)


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(LLMConfigError, match="Unknown LLM provider"):
        create_llm("openai", "gpt")


def test_settings_pick_the_model_for_the_provider() -> None:
    assert Settings(llm_provider="groq").llm_model == Settings().groq_model
    assert Settings().llm_model == Settings().ollama_model
