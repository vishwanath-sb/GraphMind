"""Factory functions for LangChain chat and embedding models.

Resolves API keys and instantiates the configured provider (Gemini or OpenAI)
based on `Settings.llm_provider`. Exists so services stay provider-agnostic
and model construction logic is not duplicated across extraction, embedding,
and chat pipelines.
"""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.core.config import get_settings


def _resolve_google_api_key() -> str:
    settings = get_settings()
    key = settings.google_api_key or settings.gemini_api_key or settings.openai_api_key
    if not key:
        raise ValueError(
            "Google Gemini API key is not configured. Set GOOGLE_API_KEY in .env."
        )
    return key


def get_chat_model(temperature: float = 0.0) -> BaseChatModel:
    """Return a configured LangChain chat model for the active LLM_PROVIDER."""
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()

    if provider in {"gemini", "google"}:
        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=_resolve_google_api_key(),
            temperature=temperature,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured in .env.")
        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Supported: gemini, openai."
    )


def get_embeddings_model() -> Embeddings:
    """Return a configured LangChain embeddings model for the active LLM_PROVIDER."""
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()

    if provider in {"gemini", "google"}:
        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=_resolve_google_api_key(),
            output_dimensionality=settings.embedding_dimensions,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured in .env.")
        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Supported: gemini, openai."
    )
