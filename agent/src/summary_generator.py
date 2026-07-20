"""LLM-driven summary generation for documents and CSV tables.

Summaries are stored in `Document.metadata['summary']` and prepended to child
chunks by :class:`HierarchicalChunker`. They give the retriever extra context
and reduce hallucination when the raw chunk on its own is ambiguous.
"""

from __future__ import annotations

import logging
from typing import Iterable

import pandas as pd
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from .config import settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You produce concise, factual summaries used as retrieval context for a "
    "hospital-data assistant. Focus on what the source is about, the entities "
    "mentioned (hospitals, physicians, patients, payers, visits, reviews), "
    "and any obvious patterns. Do not invent facts. Do not give medical advice."
)


def _clip(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


class SummaryGenerator:
    """Generate short summaries for individual documents or full CSV tables."""

    def __init__(
        self,
        llm: BaseChatModel,
        max_tokens: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.llm = llm
        self.max_tokens = max_tokens or settings.summary_max_tokens
        self.enabled = settings.enable_summaries if enabled is None else enabled
        # Rough char cap = ~4 chars per token, leaving headroom.
        self._char_cap = self.max_tokens * 4

    # ------------------------------------------------------------------ API

    def summarize_document(self, doc: Document) -> str:
        """Return a short summary for a single document (may be empty)."""
        if not self.enabled:
            return ""

        source = (doc.metadata or {}).get("source", "unknown")
        content = _clip(doc.page_content or "", 8000)
        if not content:
            return ""

        prompt = (
            f"Summarize the following document from '{source}' in at most "
            f"{self.max_tokens} tokens. Keep it factual and useful as "
            "retrieval context.\n\n---\n"
            f"{content}\n---"
        )
        try:
            response = self.llm.invoke(
                [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            summary = _clip(getattr(response, "content", str(response)), self._char_cap)
            logger.debug("Document summary for %s (%d chars).", source, len(summary))
            return summary
        except Exception as exc:  # noqa: BLE001
            logger.warning("Summary generation failed for %s: %s", source, exc)
            return ""

    def summarize_table(self, df: pd.DataFrame, table_name: str) -> str:
        """Return a short summary describing a CSV table's shape and contents."""
        if not self.enabled:
            return ""
        if df is None or df.empty:
            return f"Empty table '{table_name}'."

        schema_bits = [f"{col} ({dtype})" for col, dtype in df.dtypes.items()]
        sample_rows = df.head(3).to_dict(orient="records")
        prompt = (
            f"Describe the CSV table '{table_name}'. Cover its purpose, the "
            "meaning of its columns, and any obvious patterns. Cap the answer "
            f"at {self.max_tokens} tokens.\n\n"
            f"Row count: {len(df)}\n"
            f"Columns: {', '.join(schema_bits)}\n"
            f"Example rows: {sample_rows}"
        )
        try:
            response = self.llm.invoke(
                [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=prompt)]
            )
            summary = _clip(getattr(response, "content", str(response)), self._char_cap)
            logger.debug("Table summary for %s (%d chars).", table_name, len(summary))
            return summary
        except Exception as exc:  # noqa: BLE001
            logger.warning("Table summary generation failed for %s: %s", table_name, exc)
            return ""

    def annotate(self, docs: Iterable[Document]) -> list[Document]:
        """Attach a `summary` metadata field to each document, in-place."""
        annotated: list[Document] = []
        for doc in docs:
            if self.enabled and not (doc.metadata or {}).get("summary"):
                doc.metadata["summary"] = self.summarize_document(doc)
            annotated.append(doc)
        return annotated
