"""Streamlit UI for the hospital RAG chatbot."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Make the `agent` package importable when Streamlit runs this file directly.
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st  # noqa: E402

from agent.src.chain import build_rag_chain, format_docs  # noqa: E402
from agent.src.config import settings  # noqa: E402
from agent.src.retriever import collection_is_empty, get_retriever  # noqa: E402

logging.basicConfig(level=settings.log_level.upper())

st.set_page_config(
    page_title="Hospital RAG Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------- helpers


@st.cache_resource(show_spinner=False)
def _cached_retriever(top_k: int, use_mmr: bool):
    return get_retriever(k=top_k, use_mmr=use_mmr)


@st.cache_resource(show_spinner=False)
def _cached_chain(top_k: int, use_mmr: bool):
    retriever = _cached_retriever(top_k, use_mmr)
    return retriever, build_rag_chain(retriever=retriever)


def _reset_caches() -> None:
    _cached_retriever.clear()
    _cached_chain.clear()


# ----------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("⚙️ Settings")

    st.markdown(f"**Provider:** `{settings.llm_provider}`")
    st.markdown(f"**LLM model:** `{settings.ollama_llm_model}`")
    st.markdown(f"**Embeddings:** `{settings.ollama_embedding_model}`")
    st.markdown(f"**Ollama URL:** `{settings.ollama_base_url}`")

    st.divider()

    top_k = st.slider("Top-K retrieved chunks", 1, 20, settings.top_k)
    temperature = st.slider(
        "Response temperature",
        0.0,
        1.5,
        float(settings.llm_temperature),
        step=0.05,
    )
    use_mmr = st.toggle("Use MMR search", value=settings.mmr_enabled)

    st.divider()

    if st.button("🔄 Reload retriever", use_container_width=True):
        _reset_caches()
        st.success("Retriever cache cleared.")

    st.divider()
    st.caption(
        "**Vector store:** "
        f"`{settings.chroma_persist_path}`\n\n"
        "**Ingest data:**\n"
        "```bash\npython -m agent.scripts.ingest --all\n```"
    )


# ----------------------------------------------------------------- main pane

st.title("🏥 Hospital RAG Chatbot")
st.caption(
    "Ask questions about hospitals, physicians, patients, payers, visits, and "
    "patient reviews. Answers are grounded in the ingested knowledge base."
)

if collection_is_empty():
    st.warning(
        "The vector store is empty. Run ingestion first from the project root:\n\n"
        "```bash\npython -m agent.scripts.ingest --all\n```"
    )
    st.stop()

# Rebuild chain when knobs change.
retriever, chain = _cached_chain(top_k, use_mmr)
# Temperature adjustments post-instantiation.
try:
    chain_llm = chain.steps[-2]  # type: ignore[attr-defined]
    if hasattr(chain_llm, "temperature"):
        chain_llm.temperature = temperature
except Exception:  # noqa: BLE001
    pass

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                for i, src in enumerate(msg["sources"], start=1):
                    meta = src.get("metadata", {})
                    st.markdown(
                        f"**{i}. `{meta.get('source', 'unknown')}`** "
                        f"— *{meta.get('source_type', 'text')}*"
                        + (f" · table `{meta['table']}`" if meta.get("table") else "")
                    )
                    st.code(src.get("content", ""), language="markdown")

prompt = st.chat_input("Ask about hospitals, physicians, visits, reviews…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context…"):
            source_docs = retriever.invoke(prompt)
        placeholder = st.empty()
        collected: list[str] = []
        try:
            for chunk in chain.stream(prompt):
                collected.append(chunk)
                placeholder.markdown("".join(collected))
            answer_text = "".join(collected)
        except Exception as exc:  # noqa: BLE001
            answer_text = f"⚠️ Error while generating the answer: {exc}"
            placeholder.markdown(answer_text)

        with st.expander(f"📚 Sources ({len(source_docs)})"):
            for i, doc in enumerate(source_docs, start=1):
                meta = doc.metadata or {}
                st.markdown(
                    f"**{i}. `{meta.get('source', 'unknown')}`** "
                    f"— *{meta.get('source_type', 'text')}*"
                    + (f" · table `{meta['table']}`" if meta.get("table") else "")
                )
                st.code(doc.page_content, language="markdown")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "sources": [
                {"content": d.page_content, "metadata": d.metadata}
                for d in source_docs
            ],
        }
    )
