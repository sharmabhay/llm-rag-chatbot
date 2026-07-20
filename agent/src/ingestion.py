"""End-to-end ingestion pipeline: load → summarize → chunk → embed → persist."""

from __future__ import annotations

# See retriever.py – Chroma needs pysqlite3 on many Linux systems.
import sys as _sys

try:  # pragma: no cover - platform dependent
    import pysqlite3  # type: ignore

    _sys.modules["sqlite3"] = pysqlite3
except ModuleNotFoundError:
    pass

import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import urlparse

import pandas as pd
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from tqdm import tqdm

from .config import settings
from .hierarchical_chunker import ChunkResult, HierarchicalChunker
from .llm_provider import get_embeddings, get_llm
from .retriever import get_vectorstore, save_parent_store
from .summary_generator import SummaryGenerator

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
PDF_SUFFIXES = {".pdf"}
CSV_SUFFIXES = {".csv"}
HTML_SUFFIXES = {".html", ".htm"}


@dataclass
class IngestionReport:
    """Summary counts returned by :func:`run_ingestion`."""

    sources_processed: int = 0
    csv_tables: int = 0
    documents_loaded: int = 0
    parents: int = 0
    children: int = 0
    duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "sources_processed": self.sources_processed,
            "csv_tables": self.csv_tables,
            "documents_loaded": self.documents_loaded,
            "parents": self.parents,
            "children": self.children,
            "duration_seconds": round(self.duration_seconds, 2),
            "errors": self.errors,
        }


# ------------------------------------------------------------------ loaders


def _is_url(value: str) -> bool:
    parsed = urlparse(str(value))
    return parsed.scheme in {"http", "https"}


def _load_csv(path: Path) -> tuple[Document, pd.DataFrame]:
    df = pd.read_csv(path)
    table_name = path.stem
    doc = Document(
        page_content=f"CSV table '{table_name}' with {len(df)} rows.",
        metadata={
            "source": str(path),
            "source_type": "csv_table",
            "table": table_name,
            "dataframe": df,
        },
    )
    return doc, df


def _load_pdf(path: Path) -> list[Document]:
    docs = PyPDFLoader(str(path)).load()
    for doc in docs:
        doc.metadata.setdefault("source", str(path))
        doc.metadata["source_type"] = "pdf"
    return docs


def _load_text(path: Path) -> list[Document]:
    docs = TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()
    for doc in docs:
        doc.metadata.setdefault("source", str(path))
        doc.metadata["source_type"] = path.suffix.lstrip(".") or "text"
    return docs


def _load_url(url: str) -> list[Document]:
    docs = WebBaseLoader(url).load()
    for doc in docs:
        doc.metadata.setdefault("source", url)
        doc.metadata["source_type"] = "url"
    return docs


# ------------------------------------------------------------------ helpers


def _iter_supported_files(root: Path) -> Iterable[Path]:
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in CSV_SUFFIXES | PDF_SUFFIXES | TEXT_SUFFIXES | HTML_SUFFIXES:
            yield path


def _reset_stores() -> None:
    persist = settings.chroma_persist_path
    if persist.exists():
        shutil.rmtree(persist)
    parent_store = settings.parent_store_path
    if parent_store.exists():
        parent_store.unlink()
    logger.info("Wiped Chroma dir %s and parent store %s.", persist, parent_store)


def _persist_children(children: Sequence[Document]) -> None:
    if not children:
        return
    vectorstore: Chroma = get_vectorstore()
    ids = [doc.metadata["id"] for doc in children]
    # Batch to keep memory bounded and give tqdm progress.
    batch_size = 128
    for start in tqdm(range(0, len(children), batch_size), desc="Embedding batches"):
        chunk = list(children[start : start + batch_size])
        vectorstore.add_documents(chunk, ids=ids[start : start + batch_size])


# --------------------------------------------------------------------- API


def run_ingestion(
    sources: Sequence[Path | str] | None = None,
    reset: bool = False,
    enable_summaries: bool | None = None,
    csv_only: bool = False,
    docs_only: bool = False,
) -> IngestionReport:
    """Ingest the given sources (or every supported file under DATA_DIR)."""
    start = time.perf_counter()
    report = IngestionReport()

    if reset:
        _reset_stores()
        # Reset caches on the retriever so we open a fresh collection.
        get_vectorstore.cache_clear()

    resolved_sources = _resolve_sources(sources, csv_only=csv_only, docs_only=docs_only)
    if not resolved_sources:
        report.errors.append("No sources found to ingest.")
        report.duration_seconds = time.perf_counter() - start
        return report

    logger.info("Ingesting %d source(s).", len(resolved_sources))

    llm = get_llm()
    summarizer = SummaryGenerator(llm=llm, enabled=enable_summaries)
    chunker = HierarchicalChunker()

    all_docs: list[Document] = []
    for source in tqdm(resolved_sources, desc="Loading sources"):
        try:
            loaded = _dispatch_load(source)
        except Exception as exc:  # noqa: BLE001
            msg = f"Failed to load {source}: {exc}"
            logger.exception(msg)
            report.errors.append(msg)
            continue

        report.sources_processed += 1
        report.documents_loaded += len(loaded)
        for doc in loaded:
            if doc.metadata.get("source_type") == "csv_table":
                report.csv_tables += 1
                df: pd.DataFrame = doc.metadata["dataframe"]
                doc.metadata["summary"] = summarizer.summarize_table(
                    df, doc.metadata.get("table", "table")
                )
            else:
                doc.metadata["summary"] = summarizer.summarize_document(doc)
        all_docs.extend(loaded)

    logger.info("Chunking %d document(s).", len(all_docs))
    result: ChunkResult = chunker.chunk(all_docs)
    report.parents = len(result.parents)
    report.children = len(result.children)

    logger.info(
        "Persisting %d parent chunk(s) and %d child chunk(s).",
        report.parents,
        report.children,
    )
    parent_store = {p.metadata["id"]: p for p in result.parents}
    save_parent_store(parent_store)
    _persist_children(result.children)

    report.duration_seconds = time.perf_counter() - start
    logger.info("Ingestion complete: %s", report.as_dict())
    return report


def _resolve_sources(
    sources: Sequence[Path | str] | None,
    csv_only: bool,
    docs_only: bool,
) -> list[Path | str]:
    if sources:
        resolved: list[Path | str] = []
        for raw in sources:
            if isinstance(raw, str) and _is_url(raw):
                resolved.append(raw)
                continue
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = (settings.data_path / path).resolve() if not path.exists() else path.resolve()
            if path.is_dir():
                resolved.extend(_iter_supported_files(path))
            else:
                resolved.append(path)
    else:
        resolved = list(_iter_supported_files(settings.data_path))

    if csv_only:
        resolved = [p for p in resolved if isinstance(p, Path) and p.suffix.lower() in CSV_SUFFIXES]
    if docs_only:
        resolved = [
            p
            for p in resolved
            if _is_url(str(p))
            or (isinstance(p, Path) and p.suffix.lower() not in CSV_SUFFIXES)
        ]
    return resolved


def _dispatch_load(source: Path | str) -> list[Document]:
    if isinstance(source, str) and _is_url(source):
        return _load_url(source)
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in CSV_SUFFIXES:
        doc, _ = _load_csv(path)
        return [doc]
    if suffix in PDF_SUFFIXES:
        return _load_pdf(path)
    if suffix in TEXT_SUFFIXES:
        return _load_text(path)
    if suffix in HTML_SUFFIXES:
        return _load_text(path)
    raise ValueError(f"Unsupported source type: {source}")
