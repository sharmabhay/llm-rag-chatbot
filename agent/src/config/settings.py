"""Application settings loaded from `agent/.env` via pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

AGENT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = AGENT_ROOT.parent
ENV_FILE = AGENT_ROOT / ".env"


class Settings(BaseSettings):
    """Typed configuration backed by environment variables and `agent/.env`."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM provider ---
    llm_provider: str = Field(default="ollama")
    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_llm_model: str = Field(default="llama3.1")
    ollama_embedding_model: str = Field(default="nomic-embed-text")

    openai_api_key: str = Field(default="")
    huggingfacehub_api_token: str = Field(default="")

    # --- Generation ---
    llm_temperature: float = Field(default=0.1)
    llm_max_tokens: int = Field(default=1024)
    llm_request_timeout: int = Field(default=120)

    # --- Chroma ---
    chroma_persist_dir: str = Field(default="./agent/chroma_db")
    chroma_collection_name: str = Field(default="hospital_rag")

    # --- Chunking ---
    parent_chunk_size: int = Field(default=2400)
    parent_chunk_overlap: int = Field(default=200)
    child_chunk_size: int = Field(default=500)
    child_chunk_overlap: int = Field(default=75)
    csv_rows_per_chunk: int = Field(default=25)

    # --- Retrieval ---
    top_k: int = Field(default=5)
    mmr_enabled: bool = Field(default=True)
    mmr_fetch_k: int = Field(default=25)

    # --- Summaries ---
    enable_summaries: bool = Field(default=True)
    summary_max_tokens: int = Field(default=300)

    # --- Paths ---
    data_dir: str = Field(default="./data")

    # --- Logging ---
    log_level: str = Field(default="INFO")

    def resolve_path(self, raw: str) -> Path:
        """Resolve a configured path against the repo root when relative."""
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (REPO_ROOT / path).resolve()
        return path

    @property
    def chroma_persist_path(self) -> Path:
        return self.resolve_path(self.chroma_persist_dir)

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def parent_store_path(self) -> Path:
        """Sidecar pickle file for parent documents used by the retriever."""
        return self.chroma_persist_path.parent / "parent_store.pkl"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached `Settings` instance."""
    return Settings()


settings = get_settings()
