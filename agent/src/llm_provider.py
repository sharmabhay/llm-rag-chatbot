"""Factory helpers for LLM and embedding instances (Ollama-only for now)."""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .config import settings

logger = logging.getLogger(__name__)


def _get_ollama_llm() -> BaseChatModel:
    from langchain_ollama import ChatOllama

    logger.debug(
        "Initializing ChatOllama model=%s base_url=%s",
        settings.ollama_llm_model,
        settings.ollama_base_url,
    )
    return ChatOllama(
        model=settings.ollama_llm_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        num_predict=settings.llm_max_tokens,
        timeout=settings.llm_request_timeout,
    )


def _get_ollama_embeddings() -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    logger.debug(
        "Initializing OllamaEmbeddings model=%s base_url=%s",
        settings.ollama_embedding_model,
        settings.ollama_base_url,
    )
    return OllamaEmbeddings(
        model=settings.ollama_embedding_model,
        base_url=settings.ollama_base_url,
    )


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """Return a chat model instance for the configured provider."""
    provider = settings.llm_provider.lower()
    if provider == "ollama":
        return _get_ollama_llm()
    raise NotImplementedError(
        f"LLM provider '{settings.llm_provider}' is not supported yet. "
        "Only 'ollama' is wired in this build."
    )


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """Return an embeddings instance for the configured provider."""
    provider = settings.llm_provider.lower()
    if provider == "ollama":
        return _get_ollama_embeddings()
    raise NotImplementedError(
        f"Embedding provider '{settings.llm_provider}' is not supported yet. "
        "Only 'ollama' is wired in this build."
    )
