"""CLI entry point for the ingestion pipeline.

Usage examples::

    # Ingest every supported file under DATA_DIR
    python -m agent.scripts.ingest --all

    # Ingest specific files or a URL
    python -m agent.scripts.ingest --paths data/reviews.csv https://example.com

    # Reset the vector store first
    python -m agent.scripts.ingest --all --reset
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make the `agent` package importable when this file is run directly.
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent.src.config import settings  # noqa: E402
from agent.src.ingestion import run_ingestion  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ingest",
        description="Chunk, embed, and persist documents into the hospital RAG store.",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        default=None,
        help="Files, directories, or URLs to ingest. Overrides --all.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=f"Ingest every supported file under DATA_DIR ({settings.data_dir}).",
    )
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help="Restrict ingestion to .csv files.",
    )
    parser.add_argument(
        "--docs-only",
        action="store_true",
        help="Restrict ingestion to non-CSV documents (PDF/TXT/MD/HTML/URL).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Wipe the Chroma collection and parent store before ingesting.",
    )
    parser.add_argument(
        "--no-summaries",
        action="store_true",
        help="Disable LLM-generated summaries for this run.",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Override CHROMA_COLLECTION_NAME for this run.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    log_level = "DEBUG" if args.verbose else settings.log_level.upper()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("agent.ingest")

    if not args.paths and not args.all:
        parser.error("Provide either --paths or --all.")
    if args.csv_only and args.docs_only:
        parser.error("--csv-only and --docs-only are mutually exclusive.")

    if args.collection:
        settings.chroma_collection_name = args.collection
        logger.info("Overriding collection name to '%s'.", args.collection)

    sources = args.paths if args.paths else None
    enable_summaries = False if args.no_summaries else None

    try:
        report = run_ingestion(
            sources=sources,
            reset=args.reset,
            enable_summaries=enable_summaries,
            csv_only=args.csv_only,
            docs_only=args.docs_only,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Ingestion failed: %s", exc)
        return 1

    logger.info("Ingestion report: %s", report.as_dict())
    if report.errors:
        for err in report.errors:
            logger.error("- %s", err)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
