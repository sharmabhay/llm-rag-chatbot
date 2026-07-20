"""Unified hierarchical chunker for CSVs and unstructured text.

Two strategies live behind one interface:

* **CSV / structured data** – domain hierarchy ``dataset → table → row → field``.
  Each parent chunk groups ``CSV_ROWS_PER_CHUNK`` rows rendered as
  ``key: value`` lines. Each child chunk represents a single row as short
  prose that is friendlier for embedding-based retrieval.

* **PDF / TXT / MD / HTML / URL** – classic parent–child splitting using
  :class:`RecursiveCharacterTextSplitter`. Parents are large blocks for LLM
  context; children are small slices used for similarity search.

Every child carries ``parent_id`` metadata so a downstream retriever can look
its parent up and hand the LLM the richer context.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

logger = logging.getLogger(__name__)


@dataclass
class ChunkResult:
    """Container returned by :meth:`HierarchicalChunker.chunk`."""

    parents: list[Document] = field(default_factory=list)
    children: list[Document] = field(default_factory=list)


def _hash_id(*parts: str) -> str:
    payload = "||".join(parts).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def _tiktoken_len(text: str) -> int:
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:  # pragma: no cover - fallback when tiktoken unavailable
        return max(1, len(text) // 4)


class HierarchicalChunker:
    """Split documents into parent/child chunks with source-aware strategies."""

    def __init__(
        self,
        parent_chunk_size: int | None = None,
        parent_chunk_overlap: int | None = None,
        child_chunk_size: int | None = None,
        child_chunk_overlap: int | None = None,
        csv_rows_per_chunk: int | None = None,
    ) -> None:
        self.parent_chunk_size = parent_chunk_size or settings.parent_chunk_size
        self.parent_chunk_overlap = (
            parent_chunk_overlap
            if parent_chunk_overlap is not None
            else settings.parent_chunk_overlap
        )
        self.child_chunk_size = child_chunk_size or settings.child_chunk_size
        self.child_chunk_overlap = (
            child_chunk_overlap
            if child_chunk_overlap is not None
            else settings.child_chunk_overlap
        )
        self.csv_rows_per_chunk = csv_rows_per_chunk or settings.csv_rows_per_chunk

        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.parent_chunk_size,
            chunk_overlap=self.parent_chunk_overlap,
            length_function=_tiktoken_len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.child_chunk_size,
            chunk_overlap=self.child_chunk_overlap,
            length_function=_tiktoken_len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    # ------------------------------------------------------------------ API

    def chunk(self, documents: Iterable[Document]) -> ChunkResult:
        """Chunk a heterogeneous stream of documents."""
        result = ChunkResult()
        for doc in documents:
            source_type = (doc.metadata or {}).get("source_type", "text")
            if source_type == "csv_row":
                # Individual rows are aggregated later; skip here.
                continue
            if source_type == "csv_table":
                self._chunk_csv_table(doc, result)
            else:
                self._chunk_text(doc, result)
        return result

    def chunk_csv_dataframe(
        self, df: pd.DataFrame, table_name: str, source: str, summary: str = ""
    ) -> ChunkResult:
        """Convenience entry point when the caller already has a DataFrame."""
        result = ChunkResult()
        self._chunk_dataframe(df, table_name, source, summary, result)
        return result

    # ---------------------------------------------------------- CSV strategy

    def _chunk_csv_table(self, doc: Document, result: ChunkResult) -> None:
        df: pd.DataFrame | None = (doc.metadata or {}).get("dataframe")
        if df is None:
            logger.warning(
                "csv_table document '%s' has no 'dataframe' metadata; skipping.",
                doc.metadata.get("source"),
            )
            return
        table_name = doc.metadata.get("table") or "table"
        source = doc.metadata.get("source") or table_name
        summary = doc.metadata.get("summary", "")
        self._chunk_dataframe(df, table_name, source, summary, result)

    def _chunk_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
        source: str,
        summary: str,
        result: ChunkResult,
    ) -> None:
        rows_per_chunk = max(1, self.csv_rows_per_chunk)
        columns = list(df.columns)
        header = f"Table: {table_name}\nColumns: {', '.join(columns)}"
        summary_block = f"\nTable summary: {summary}\n" if summary else "\n"

        for start in range(0, len(df), rows_per_chunk):
            group = df.iloc[start : start + rows_per_chunk]
            parent_id = _hash_id(source, "parent", str(start))

            parent_lines = [header, summary_block.strip(), ""]
            for _, row in group.iterrows():
                parent_lines.append(self._render_row_kv(row))
                parent_lines.append("")
            parent_text = "\n".join(parent_lines).strip()

            parent_doc = Document(
                page_content=parent_text,
                metadata={
                    "id": parent_id,
                    "doc_type": "parent",
                    "source": source,
                    "source_type": "csv",
                    "table": table_name,
                    "row_start": int(start),
                    "row_end": int(start + len(group) - 1),
                    "summary": summary,
                },
            )
            result.parents.append(parent_doc)

            for offset, (_, row) in enumerate(group.iterrows()):
                row_index = int(start + offset)
                child_id = _hash_id(source, "child", str(row_index))
                prose = self._render_row_prose(row, table_name, columns)
                child_text = self._prepend_context(prose, table_name, summary)

                child_meta: dict = {
                    "id": child_id,
                    "parent_id": parent_id,
                    "doc_type": "child",
                    "source": source,
                    "source_type": "csv",
                    "table": table_name,
                    "row_id": row_index,
                }
                for key in (
                    "hospital_name",
                    "physician_name",
                    "patient_name",
                    "payer_name",
                    "visit_id",
                    "review_id",
                ):
                    if key in row and pd.notna(row[key]):
                        child_meta[key] = _coerce_scalar(row[key])

                result.children.append(
                    Document(page_content=child_text, metadata=child_meta)
                )

    @staticmethod
    def _render_row_kv(row: pd.Series) -> str:
        lines = []
        for col, val in row.items():
            if pd.isna(val):
                continue
            lines.append(f"- {col}: {_coerce_scalar(val)}")
        return "\n".join(lines)

    @staticmethod
    def _render_row_prose(row: pd.Series, table_name: str, columns: list[str]) -> str:
        pieces = [f"[{table_name}]"]
        for col in columns:
            if col not in row or pd.isna(row[col]):
                continue
            value = _coerce_scalar(row[col])
            pieces.append(f"{col}={value}")
        return " | ".join(pieces)

    @staticmethod
    def _prepend_context(text: str, table_name: str, summary: str) -> str:
        header = f"Source table: {table_name}."
        if summary:
            header = f"{header} Context: {summary.strip()}"
        return f"{header}\n{text}"

    # --------------------------------------------------------- Text strategy

    def _chunk_text(self, doc: Document, result: ChunkResult) -> None:
        source = (doc.metadata or {}).get("source", "unknown")
        source_type = (doc.metadata or {}).get("source_type", "text")
        summary = (doc.metadata or {}).get("summary", "")

        parent_texts = self._parent_splitter.split_text(doc.page_content or "")
        for p_idx, parent_text in enumerate(parent_texts):
            if not parent_text.strip():
                continue
            parent_id = _hash_id(source, "parent", str(p_idx))
            parent_meta = {
                **(doc.metadata or {}),
                "id": parent_id,
                "doc_type": "parent",
                "source": source,
                "source_type": source_type,
                "parent_index": p_idx,
            }
            parent_meta.pop("dataframe", None)
            result.parents.append(
                Document(page_content=parent_text, metadata=parent_meta)
            )

            child_texts = self._child_splitter.split_text(parent_text)
            for c_idx, child_text in enumerate(child_texts):
                if not child_text.strip():
                    continue
                child_id = _hash_id(source, "child", str(p_idx), str(c_idx))
                contextual = self._prepend_text_context(child_text, source, summary)
                child_meta = {
                    **(doc.metadata or {}),
                    "id": child_id,
                    "parent_id": parent_id,
                    "doc_type": "child",
                    "source": source,
                    "source_type": source_type,
                    "parent_index": p_idx,
                    "child_index": c_idx,
                }
                child_meta.pop("dataframe", None)
                result.children.append(
                    Document(page_content=contextual, metadata=child_meta)
                )

    @staticmethod
    def _prepend_text_context(text: str, source: str, summary: str) -> str:
        header = f"Source: {source}."
        if summary:
            header = f"{header} Context: {summary.strip()}"
        return f"{header}\n{text}"


def _coerce_scalar(value):
    """Render a scalar in a compact, embedding-friendly way."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()
