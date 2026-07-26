# 🏥 Hospital RAG Agent

Self-contained RAG chatbot for the hospital dataset under `data/`. Uses
Ollama for both LLM and embeddings, ChromaDB as the vector store, a
hierarchical chunker (domain hierarchy for CSVs, parent–child for
unstructured text), and Streamlit for the chat UI.

## Layout

```
agent/
├── requirements.txt          # Python dependencies for the agent
├── .env.template             # Copy to .env and edit
├── app.py                    # Streamlit chat UI
├── src/
│   ├── config/settings.py    # Pydantic settings loaded from .env
│   ├── chain.py              # LCEL RAG chain + system prompt
|   ├── check_chunks.py       # Disk space usage + chunk sizes
│   ├── hierarchical_chunker.py
│   ├── ingestion.py          # load → summarize → chunk → embed → persist
│   ├── llm_provider.py       # get_llm() / get_embeddings() (Ollama)
│   ├── retriever.py          # Chroma + parent-doc retriever
│   ├── summary_generator.py  # LLM-driven per-doc/table summaries
│   └── tools.py              # TBD for future enhancements
└── scripts/
    └── ingest.py             # CLI entry point for ingestion
```

## Quick start

Run all commands from the **repository root** (`llm-rag-chatbot/`).

```bash
# 1. Create and activate a virtualenv
python -m venv .venv
source .venv/bin/activate         # macOS / Linux
source .venv/bin/activate.fish    # WSL with fish
# .venv\Scripts\activate          # Windows

# 2. Install dependencies
pip install -r agent/requirements.txt

# 3. Configure environment variables
cp agent/.env.template agent/.env
# then edit agent/.env if needed

# 4. Make sure Ollama is running and the models are pulled
ollama serve                       # in a separate terminal
ollama pull llama3.1
ollama pull nomic-embed-text

# 5. Build the knowledge base (uses everything under data/)
python -m agent.scripts.ingest --all
python -m agent.src.check_chunks # (optional)

# 6. Launch the Streamlit UI
streamlit run agent/app.py
```

## CLI flags

```
python -m agent.scripts.ingest [--paths PATH ...] [--all]
                               [--csv-only | --docs-only]
                               [--reset] [--no-summaries]
                               [--collection NAME] [--verbose]
```

| Flag | Purpose |
|------|---------|
| `--paths` | Explicit files, directories, or URLs to ingest. |
| `--all` | Ingest every supported file under `DATA_DIR`. |
| `--csv-only` | Only load `.csv` files. |
| `--docs-only` | Only load non-CSV documents (PDF/TXT/MD/HTML/URL). |
| `--reset` | Wipe the Chroma collection and parent store first. |
| `--no-summaries` | Skip LLM-generated summaries for this run. |
| `--collection` | Override `CHROMA_COLLECTION_NAME`. |
| `--verbose` | DEBUG-level logging. |

## Notes

- `agent/chroma_db/` and `agent/parent_store.pkl` are gitignored and hold
  the persisted index; wipe them (or use `--reset`) whenever you change
  chunk sizes or the embedding model.
- On systems with an old `sqlite3` (common on Linux servers), the
  `pysqlite3-binary` package is swapped in automatically at import time.
- LangGraph is listed as a dependency but not wired into `chain.py` yet;
  the current chain is plain LCEL for simplicity.
