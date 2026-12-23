"""
Memory-Enabled Doubt-Solving Flow using LangGraph.

Flow:
    START -> rewrite_followup -> retrieve -> generate -> END

Features:
    - Checkpointer keyed by session_id (MemorySaver).
    - Preserves short-term conversational context across user turns.
    - Rewrites ambiguous follow-up queries (e.g., "aage?", "aur samjhao") into standalone questions.
    - Reuses similarity_search and educator prompt helpers from app.rag.
    - Env-gated tracing (no-op when LANGCHAIN_TRACING_V2 / LANGSMITH keys are absent).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.query_norm import is_plain_ascii_english
from app.rag import (
    LOW_CONFIDENCE_MESSAGE,
    get_groq_client,
    get_min_confidence,
    get_system_prompt,
    similarity_search,
)
from app.test_generator import _call_gemini_json, _call_llm_json

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State Schema
# ---------------------------------------------------------------------------

class DoubtState(TypedDict, total=False):
    session_id: str
    query: str
    standalone_query: str
    normalized_query: str
    normalization: str
    collection_name: str
    course_name: Optional[str]
    class_filter: Optional[str]
    subject_filter: Optional[str]
    model: Optional[str]
    system_prompt: Optional[str]

    # Conversation history: list of {"role": "user"|"assistant", "content": str}
    history: List[Dict[str, str]]

    # Retrieval & generation outputs
    docs: List[Dict[str, Any]]
    answer: str
    sources: List[Dict[str, Any]]
    confidence: float
    latency_ms: int
    gated: bool
    meta: Dict[str, Any]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def node_rewrite_followup(state: DoubtState) -> Dict[str, Any]:
    query = state.get("query", "").strip()
    history = state.get("history") or []

    # Skip LLM when there is no history and the query is already plain ASCII English (>= 6 words)
    if not history and is_plain_ascii_english(query):
        return {
            "standalone_query": query,
            "normalized_query": query,
            "normalization": "skipped",
        }

    # Fold follow-up rewriting and Hinglish/typo normalization into a single LLM call
    recent_history = history[-12:]
    history_text = "\n".join(f"{h['role'].capitalize()}: {h['content']}" for h in recent_history)

    system_prompt = (
        "You are an intelligent query rewriter for an educational science assistant.\n"
        "Given the conversation history and the student's latest question, rewrite the latest question as "
        "one clear, plain-English standalone science question suitable for textbook retrieval.\n"
        "Rules:\n"
        "- When CONVERSATION HISTORY is NOT (none) and LATEST QUERY is a follow-up (e.g. 'aage?', 'aur batao', 'explain more', 'why?', 'next?'), "
        "you MUST resolve it using the science topic from the earlier user question(s) in CONVERSATION HISTORY into a full standalone science question.\n"
        "- If the question is in Hinglish, transliterated Hindi, or has typos, rewrite it into plain English.\n"
        "- ONLY if CONVERSATION HISTORY is (none) and the query is an ambiguous follow-up with no topic (e.g. 'aage?', 'more?'), return it as-is without inventing a topic.\n"
        "- Keep all science terms and the student's intent.\n"
        "- Do NOT answer the question and do NOT add any new facts.\n\n"
        "OUTPUT FORMAT — Respond ONLY with JSON:\n"
        '{"standalone_query": "<clear plain-English standalone science question>"}'
    )
    user_prompt = (
        f"CONVERSATION HISTORY:\n{history_text or '(none)'}\n\nLATEST QUERY:\n{query}"
    )

    try:
        explicit_norm_model = os.getenv("QUERY_NORM_MODEL") or state.get("model")
        fallback_norm_model = os.getenv("QUERY_NORM_FALLBACK_MODEL", "openai/gpt-oss-20b")
        if explicit_norm_model:
            raw_json = _call_llm_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=explicit_norm_model,
                max_tokens=256,
            )
        elif os.getenv("GEMINI_API_KEY"):
            try:
                raw_json = _call_gemini_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=256,
                )
            except Exception as gem_err:
                logger.warning("Gemini doubt rewrite failed (%s); falling back to %s.", gem_err, fallback_norm_model)
                raw_json = _call_llm_json(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=fallback_norm_model,
                    max_tokens=256,
                )
        else:
            raw_json = _call_llm_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=fallback_norm_model,
                max_tokens=256,
            )
        rewritten = raw_json.get("standalone_query") if isinstance(raw_json, dict) else ""
        standalone = rewritten.strip() if rewritten else ""
        if not standalone:
            logger.warning("Doubt rewrite/normalization returned empty; failing open.")
            return {
                "standalone_query": query,
                "normalized_query": query,
                "normalization": "failed",
            }
        logger.info("Doubt rewrite/norm [%s]: '%s' -> '%s'", state.get("session_id"), query, standalone)
        return {
            "standalone_query": standalone,
            "normalized_query": standalone,
            "normalization": "applied",
        }
    except Exception as exc:
        logger.warning("Query rewrite/normalization failed (%s); using original query.", exc)
        return {
            "standalone_query": query,
            "normalized_query": query,
            "normalization": "failed",
        }


def node_retrieve(state: DoubtState) -> Dict[str, Any]:
    search_query = state.get("normalized_query") or state.get("standalone_query") or state.get("query", "")
    collection = state.get("collection_name", "science_grade_7")

    docs = similarity_search(
        collection_name=collection,
        query=search_query,
        limit=4,
        class_filter=state.get("class_filter"),
        subject_filter=state.get("subject_filter"),
    )
    return {"docs": docs}


def node_generate(state: DoubtState) -> Dict[str, Any]:
    t0 = time.time()
    original_query = state.get("query", "")
    docs = state.get("docs") or []
    history = list(state.get("history") or [])

    chunks_retrieved = len(docs)
    confidence = (sum(d.get("score", 0.0) for d in docs) / len(docs)) if docs else 0.0
    min_confidence = get_min_confidence()
    gated = (chunks_retrieved == 0) or (confidence < min_confidence)
    chosen_model = state.get("model") or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    if gated:
        answer = LOW_CONFIDENCE_MESSAGE
    else:
        context = "\n\n".join(d.get("chunk_text", "") for d in docs if d.get("chunk_text"))[:3500]

        resolved_system_prompt = state.get("system_prompt") or get_system_prompt(
            course_name=state.get("course_name") or "",
            class_name=state.get("class_filter"),
            subject=state.get("subject_filter"),
        )
        user_prompt = f"Context (from textbook materials):\n{context}\n\nQuestion: {original_query}"

        messages = [{"role": "system", "content": resolved_system_prompt}]
        # Cap history included in answer prompt to the last 6 turns (12 messages)
        for h in history[-12:]:
            messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": user_prompt})

        groq = get_groq_client()

        try:
            completion = groq.chat.completions.create(
                model=chosen_model,
                temperature=0.2,
                max_tokens=1000,
                messages=messages,
            )
            answer = (completion.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.error("Doubt LLM completion failed: %s", exc)
            answer = f"Sorry, there was an error generating the answer: {exc}"

    # Update history with current turn and trim stored state to the last 12 messages (6 turns)
    history.append({"role": "user", "content": original_query})
    history.append({"role": "assistant", "content": answer})
    history = history[-12:]

    # Prepare sources and metadata
    sources = [{"chunk_text": d.get("chunk_text", ""), "score": d.get("score", 0.0)} for d in docs]
    latency_ms = int((time.time() - t0) * 1000)
    meta = {
        "latencyMs": latency_ms,
        "collection": state.get("collection_name", ""),
        "model": chosen_model,
        "chunks_retrieved": chunks_retrieved,
        "gated": gated,
        "min_confidence": min_confidence,
        "normalized_query": state.get("normalized_query") or original_query,
        "normalization": state.get("normalization") or "skipped",
    }

    return {
        "answer": answer,
        "history": history,
        "sources": sources,
        "confidence": round(confidence, 4),
        "latency_ms": latency_ms,
        "gated": gated,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Graph Compilation
# ---------------------------------------------------------------------------

def _build_doubt_graph():
    builder = StateGraph(DoubtState)

    builder.add_node("rewrite_followup", node_rewrite_followup)
    builder.add_node("retrieve", node_retrieve)
    builder.add_node("generate", node_generate)

    builder.add_edge(START, "rewrite_followup")
    builder.add_edge("rewrite_followup", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


doubt_graph_app = _build_doubt_graph()


def ask_doubt_with_memory(
    session_id: str,
    query: str,
    collection_name: str,
    class_filter: Optional[str] = None,
    subject_filter: Optional[str] = None,
    model: Optional[str] = None,
    course_name: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes a turn in the memory-enabled doubt-solving flow.
    Maintains session history across calls using session_id.
    """
    config = {"configurable": {"thread_id": session_id}}

    init_state: DoubtState = {
        "session_id": session_id,
        "query": query,
        "collection_name": collection_name,
        "course_name": course_name,
        "class_filter": class_filter,
        "subject_filter": subject_filter,
        "model": model,
        "system_prompt": system_prompt,
    }

    result = doubt_graph_app.invoke(init_state, config=config)
    return {
        "session_id": session_id,
        "original_query": query,
        "standalone_query": result.get("standalone_query", query),
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "confidence": result.get("confidence", 0.0),
        "latency_ms": result.get("latency_ms", 0),
        "meta": result.get("meta", {"gated": result.get("gated", False)}),
    }
