"""LCEL RAG chain with a hospital-domain system prompt."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough

from .llm_provider import get_llm
from .retriever import ParentAwareRetriever, get_retriever

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are the assistant for a hospital knowledge base.

You answer questions about hospitals, physicians, patients, payers, visits,
and patient reviews based ONLY on the retrieved context provided below.

Rules:
- Ground every claim in the retrieved context. If the context does not
  contain the answer, say "I don't have that information in the knowledge
  base." Do not invent facts.
- Cite the sources you used by their `[source: ...]` tag.
- Do not provide medical advice, diagnosis, or treatment recommendations.
  If asked, briefly decline and suggest consulting a qualified clinician.
- Be concise, factual, and neutral in tone.

Context:
{context}
"""


HUMAN_PROMPT = "Question: {question}"


def format_docs(docs: list[Document]) -> str:
    """Render retrieved documents as a single context string with source tags."""
    if not docs:
        return "(no context retrieved)"
    parts = []
    for doc in docs:
        meta = doc.metadata or {}
        tag_bits = [str(meta.get("source", "unknown"))]
        if meta.get("table"):
            tag_bits.append(f"table={meta['table']}")
        if meta.get("row_start") is not None and meta.get("row_end") is not None:
            tag_bits.append(f"rows={meta['row_start']}-{meta['row_end']}")
        elif meta.get("parent_index") is not None:
            tag_bits.append(f"chunk={meta['parent_index']}")
        tag = " | ".join(tag_bits)
        parts.append(f"[source: {tag}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", HUMAN_PROMPT),
        ]
    )


def build_rag_chain(
    retriever: ParentAwareRetriever | None = None,
) -> Runnable:
    """Build an LCEL chain: retrieve → prompt → LLM → string."""
    retriever = retriever or get_retriever()
    prompt = build_prompt()
    llm = get_llm()

    chain: Runnable = (
        RunnableParallel(
            context=retriever | format_docs,
            question=RunnablePassthrough(),
        )
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def answer(question: str, retriever: ParentAwareRetriever | None = None) -> dict[str, Any]:
    """Answer a question and return both the text and the retrieved sources."""
    retriever = retriever or get_retriever()
    docs = retriever.invoke(question)
    chain = build_rag_chain(retriever=retriever)
    text = chain.invoke(question)
    return {
        "answer": text,
        "sources": [
            {"content": doc.page_content, "metadata": doc.metadata} for doc in docs
        ],
    }
