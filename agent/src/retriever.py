"""Chroma-backed retriever with parent-document lookup.

Child chunks are stored in Chroma for similarity/MMR search; parent chunks
are persisted next to the vector store in a small pickle file. The
`ParentAwareRetriever` fetches child chunks, then substitutes their parents
(deduplicated) so the LLM sees richer context.
"""

from __future__ import annotations

# Chroma requires a modern sqlite. Swap in `pysqlite3` before anything imports
# `sqlite3` transitively (chromadb does this internally).
import sys as _sys

try:  # pragma: no cover - platform dependent
    import pysqlite3  # type: ignore

    _sys.modules["sqlite3"] = pysqlite3
except ModuleNotFoundError:
    pass

import logging
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from .config import settings
from .llm_provider import get_embeddings

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------- stores


def load_parent_store(path: Path | None = None) -> dict[str, Document]:
    """Load the parent-document map from disk (empty dict if missing)."""
    path = path or settings.parent_store_path
    if not path.exists():
        return {}
    try:
        with path.open("rb") as fp:
            return pickle.load(fp)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load parent store from %s: %s", path, exc)
        return {}


def save_parent_store(store: dict[str, Document], path: Path | None = None) -> None:
    """Persist the parent-document map to disk."""
    path = path or settings.parent_store_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        pickle.dump(store, fp)


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Return a Chroma vector store bound to the configured collection."""
    persist_dir = settings.chroma_persist_path
    persist_dir.mkdir(parents=True, exist_ok=True)
    logger.debug(
        "Opening Chroma collection '%s' at %s",
        settings.chroma_collection_name,
        persist_dir,
    )
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(persist_dir),
    )


def collection_is_empty() -> bool:
    """Return True when the underlying Chroma collection has no documents."""
    try:
        return get_vectorstore()._collection.count() == 0  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read collection size: %s", exc)
        return True


# ---------------------------------------------------------------- retriever


class ParentAwareRetriever(BaseRetriever):
    """Retrieve child chunks, then return their deduplicated parent documents."""

    child_retriever: BaseRetriever
    parent_store: dict[str, Document] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        children = self.child_retriever.invoke(query)
        return self._resolve_parents(children)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any,
    ) -> list[Document]:  # pragma: no cover - not used by the app
        children = await self.child_retriever.ainvoke(query)
        return self._resolve_parents(children)

    def _resolve_parents(self, children: list[Document]) -> list[Document]:
        seen: set[str] = set()
        resolved: list[Document] = []
        for child in children:
            parent_id = (child.metadata or {}).get("parent_id")
            parent = self.parent_store.get(parent_id) if parent_id else None
            if parent is not None:
                if parent_id in seen:
                    continue
                seen.add(parent_id)
                enriched = Document(
                    page_content=parent.page_content,
                    metadata={
                        **parent.metadata,
                        "matched_child_id": (child.metadata or {}).get("id"),
                    },
                )
                resolved.append(enriched)
            else:
                # Fall back to the raw child chunk so the chain never returns [].
                resolved.append(child)
        return resolved


def get_retriever(
    k: int | None = None,
    use_mmr: bool | None = None,
) -> ParentAwareRetriever:
    """Build a `ParentAwareRetriever` from the persisted Chroma collection."""
    vectorstore = get_vectorstore()
    top_k = k or settings.top_k
    mmr = settings.mmr_enabled if use_mmr is None else use_mmr

    search_kwargs: dict[str, Any] = {"k": top_k, "filter": {"doc_type": "child"}}
    if mmr:
        search_kwargs["fetch_k"] = settings.mmr_fetch_k

    child_retriever = vectorstore.as_retriever(
        search_type="mmr" if mmr else "similarity",
        search_kwargs=search_kwargs,
    )

    return ParentAwareRetriever(
        child_retriever=child_retriever,
        parent_store=load_parent_store(),
    )
