"""
LangGraph Test Generation Pipeline with Human-in-the-Loop Approval.

Flow:
    START -> fetch_chapter -> generate -> verify -> [repair loop max 2] -> post_process -> approval (interrupt) -> finalize -> END

Features:
    - In-memory checkpointer: test runs are held in memory and lost on server restart.
    - Thread ID = run_id (UUID4).
    - Hard recursion limit (25). On limit / unhandled error, returns partial draft with status 'degraded'.
    - Every node appends an audit event {node, timestamp, provider, latency_ms, summary} to state['events'].
    - LLM calls retry with exponential backoff on HTTP 429 / 503 (max 3 attempts).
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.test_generator import (
    _DEFAULT_GEMINI_MODEL,
    _DEFAULT_TEST_MODEL,
    _DEFAULT_VERIFIER_MODEL,
    _build_chapter_context,
    _call_gemini_for_test,
    _call_groq_for_test,
    _group_chunks_by_section,
    _slice_context_for_questions,
    fetch_full_chapter_chunks,
    post_process_test_data,
    regenerate_failed_questions,
    verify_questions_batch,
)
from app.test_schemas import (
    QuestionType,
    TestLatencyBreakdown,
    TestMetaInfo,
    VerificationInfo,
    VerificationItem,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State Schema
# ---------------------------------------------------------------------------

class TestGraphState(TypedDict, total=False):
    run_id: str
    status: Literal["awaiting_approval", "completed", "rejected", "degraded", "failed"]
    collection_name: str
    class_level: str
    subject: str
    chapter_number: str
    model: Optional[str]

    # Chapter retrieval artifacts
    chapter_context: str
    grouped_chunks: Dict[str, List[str]]

    # Question sets
    raw_test: Dict[str, Any]
    questions: List[Dict[str, Any]]
    unfixable_failed: List[Dict[str, Any]]
    issues_map: Dict[int, str]
    repair_round: int

    # Final outputs
    verification: Dict[str, Any]
    meta: Dict[str, Any]
    draft: Dict[str, Any]
    decision: Optional[Dict[str, Any]]

    # Audit events & latencies
    events: List[Dict[str, Any]]
    latencies: Dict[str, int]
    degraded: bool
    error: Optional[str]


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _retry_with_backoff(func, *args, max_attempts: int = 3, initial_delay: float = 1.0, **kwargs):
    """Retries LLM operations on 429 and 503 errors with exponential backoff."""
    delay = initial_delay
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            err_msg = str(exc)
            is_retriable = any(
                code in err_msg for code in ("429", "503", "Too Many Requests", "Service Unavailable", "rate_limit")
            )
            if is_retriable and attempt < max_attempts:
                logger.warning(
                    "LLM call hit %s on attempt %d/%d; retrying in %.1fs...",
                    err_msg[:80], attempt, max_attempts, delay,
                )
                time.sleep(delay)
                delay *= 2
            else:
                raise last_exc


def _record_event(
    events: List[Dict[str, Any]],
    node: str,
    summary: str,
    provider: str = "internal",
    latency_ms: int = 0,
) -> None:
    event = {
        "node": node,
        "timestamp": _now_iso(),
        "provider": provider,
        "latency_ms": latency_ms,
        "summary": summary,
    }
    events.append(event)
    logger.info("AUDIT [%s] (%s, %dms): %s", node, provider, latency_ms, summary)


# ---------------------------------------------------------------------------
# Node Functions
# ---------------------------------------------------------------------------

def node_fetch_chapter(state: TestGraphState) -> Dict[str, Any]:
    t0 = time.time()
    events = list(state.get("events") or [])
    latencies = dict(state.get("latencies") or {})

    chunks = fetch_full_chapter_chunks(
        collection_name=state["collection_name"],
        class_level=state["class_level"],
        subject=state["subject"],
        chapter_number=state["chapter_number"],
    )
    grouped = _group_chunks_by_section(chunks)
    context = _build_chapter_context(grouped)
    ms = int((time.time() - t0) * 1000)
    latencies["fetch"] = ms

    _record_event(
        events,
        node="fetch_chapter",
        summary=f"Retrieved {len(chunks)} chunks ({len(context)} chars, {len(grouped)} sections).",
        provider="qdrant",
        latency_ms=ms,
    )

    return {
        "grouped_chunks": grouped,
        "chapter_context": context,
        "events": events,
        "latencies": latencies,
        "repair_round": 0,
    }


def node_generate(state: TestGraphState) -> Dict[str, Any]:
    t0 = time.time()
    events = list(state.get("events") or [])
    latencies = dict(state.get("latencies") or {})
    degraded = bool(state.get("degraded", False))

    model = state.get("model")
    chapter_context = state["chapter_context"]
    grouped = state.get("grouped_chunks", {})
    gemini_key = os.getenv("GEMINI_API_KEY")
    is_groq_requested = model and any(tag in model.lower() for tag in ("openai/", "groq", "qwen", "llama"))

    provider = "gemini"
    gen_model = model or _DEFAULT_GEMINI_MODEL

    if gemini_key and not is_groq_requested:
        try:
            raw_json = _retry_with_backoff(
                _call_gemini_for_test,
                chapter_context=chapter_context,
                class_level=state["class_level"],
                subject=state["subject"],
                chapter_number=state["chapter_number"],
                model=model,
            )
        except Exception as gem_err:
            logger.warning("Gemini generation failed (%s); falling back to Groq...", gem_err)
            degraded = True
            provider = "groq"
            gen_model = _DEFAULT_TEST_MODEL
            if len(chapter_context) > 15000:
                logger.warning("Chapter context truncated from %d to 15000 chars for Groq fallback.", len(chapter_context))
            raw_json = _retry_with_backoff(
                _call_groq_for_test,
                chapter_context=_build_chapter_context(grouped, max_chars=15000),
                class_level=state["class_level"],
                subject=state["subject"],
                chapter_number=state["chapter_number"],
                model=_DEFAULT_TEST_MODEL,
            )
    else:
        provider = "groq"
        gen_model = model or _DEFAULT_TEST_MODEL
        if len(chapter_context) > 15000:
            logger.warning("Chapter context truncated from %d to 15000 chars for Groq fallback.", len(chapter_context))
            degraded = True
        raw_json = _retry_with_backoff(
            _call_groq_for_test,
            chapter_context=_build_chapter_context(grouped, max_chars=15000),
            class_level=state["class_level"],
            subject=state["subject"],
            chapter_number=state["chapter_number"],
            model=model,
        )

    ms = int((time.time() - t0) * 1000)
    latencies["generate"] = ms

    questions = raw_json.get("questions", [])
    _record_event(
        events,
        node="generate",
        summary=f"Generated {len(questions)} initial questions with {provider} ({gen_model}).",
        provider=provider,
        latency_ms=ms,
    )

    return {
        "raw_test": raw_json,
        "questions": questions,
        "events": events,
        "latencies": latencies,
        "degraded": degraded,
        "meta": {
            "generator_provider": provider,
            "generator_model": gen_model,
        },
    }


def node_verify(state: TestGraphState) -> Dict[str, Any]:
    t0 = time.time()
    events = list(state.get("events") or [])
    latencies = dict(state.get("latencies") or {})
    questions = list(state.get("questions") or [])
    chapter_context = state["chapter_context"]
    model = state.get("model")

    verifier_model = os.getenv("VERIFIER_MODEL") or model or _DEFAULT_VERIFIER_MODEL
    verifier_provider = "groq" if any(tag in verifier_model.lower() for tag in ("openai/", "groq", "qwen", "llama")) else "gemini"

    # Single batched verification call
    verifications = _retry_with_backoff(
        verify_questions_batch,
        questions=questions,
        chapter_context=chapter_context,
        model=model,
    )
    v_map = {v.question_number: v for v in verifications}

    q_map = {q.get("question_number", idx + 1): q for idx, q in enumerate(questions)}
    valid_blooms = {"REMEMBER", "UNDERSTAND", "APPLY", "ANALYZE", "EVALUATE", "CREATE"}

    corrected_count = 0
    unfixable: List[Dict[str, Any]] = []
    issues: Dict[int, str] = {}

    for q_num, q in q_map.items():
        v = v_map.get(q_num)
        if not v:
            continue

        if v.corrected_bloom_level:
            nb = str(v.corrected_bloom_level).strip().upper()
            if nb in valid_blooms and q.get("bloom_level") != nb:
                q["bloom_level"] = nb

        if v.verdict == "fail":
            issue_desc = v.issue or "Failed verification check"
            if v.corrected_answer:
                q["correct_answer"] = v.corrected_answer
                corrected_count += 1
            elif v.corrected_bloom_level and not any(k in issue_desc.lower() for k in ("fact", "answer", "support", "not present")):
                corrected_count += 1
            else:
                unfixable.append(q)
                issues[q_num] = issue_desc

    ms = int((time.time() - t0) * 1000)
    latencies["verify"] = latencies.get("verify", 0) + ms

    summary_counts = {
        "checked": len(questions),
        "corrected": corrected_count,
        "regenerated": 0,
        "dropped": 0,
    }

    _record_event(
        events,
        node="verify",
        summary=f"Verified {len(questions)} questions. Corrected: {corrected_count}, Unfixable: {len(unfixable)}.",
        provider=verifier_provider,
        latency_ms=ms,
    )

    meta = dict(state.get("meta") or {})
    meta["verifier_provider"] = verifier_provider
    meta["verifier_model"] = verifier_model

    return {
        "questions": list(q_map.values()),
        "unfixable_failed": unfixable,
        "issues_map": issues,
        "verification": summary_counts,
        "events": events,
        "latencies": latencies,
        "meta": meta,
    }


def node_repair(state: TestGraphState) -> Dict[str, Any]:
    t0 = time.time()
    events = list(state.get("events") or [])
    latencies = dict(state.get("latencies") or {})
    unfixable = list(state.get("unfixable_failed") or [])
    issues = dict(state.get("issues_map") or {})
    chapter_context = state["chapter_context"]
    model = state.get("model")
    round_num = state.get("repair_round", 0) + 1
    v_counts = dict(state.get("verification") or {"checked": 0, "corrected": 0, "regenerated": 0, "dropped": 0})

    if not unfixable:
        return {"repair_round": round_num}

    scoped_context = _slice_context_for_questions(unfixable, chapter_context, max_chars=12000)
    replacements = _retry_with_backoff(
        regenerate_failed_questions,
        failed_questions=unfixable,
        issues=issues,
        chapter_context=scoped_context,
        class_level=state["class_level"],
        subject=state["subject"],
        chapter_number=state["chapter_number"],
        model=model,
    )

    v_counts["regenerated"] = v_counts.get("regenerated", 0) + len(unfixable)
    rep_map = {r["question_number"]: r for r in replacements if "question_number" in r}

    questions = list(state.get("questions") or [])
    q_map = {q["question_number"]: q for q in questions if "question_number" in q}

    recheck_list: List[Dict[str, Any]] = []
    dropped_count = 0
    for orig_q in unfixable:
        num = orig_q["question_number"]
        if num in rep_map:
            q_map[num] = rep_map[num]
            recheck_list.append(rep_map[num])
        else:
            q_map.pop(num, None)
            dropped_count += 1

    # Re-verify replacements
    still_failed: List[Dict[str, Any]] = []
    if recheck_list:
        recheck_context = _slice_context_for_questions(recheck_list, chapter_context, max_chars=12000)
        re_verifications = _retry_with_backoff(
            verify_questions_batch,
            questions=recheck_list,
            chapter_context=recheck_context,
            model=model,
        )
        r2_map = {v.question_number: v for v in re_verifications}
        for rq in recheck_list:
            rq_num = rq["question_number"]
            v2 = r2_map.get(rq_num)
            if v2 and v2.verdict == "fail":
                if v2.corrected_answer:
                    rq["correct_answer"] = v2.corrected_answer
                    v_counts["corrected"] = v_counts.get("corrected", 0) + 1
                else:
                    still_failed.append(rq)
                    if round_num >= 2:
                        q_map.pop(rq_num, None)
                        dropped_count += 1

    v_counts["dropped"] = v_counts.get("dropped", 0) + dropped_count
    ms = int((time.time() - t0) * 1000)
    latencies["repair"] = latencies.get("repair", 0) + ms

    _record_event(
        events,
        node="repair",
        summary=f"Round {round_num} repaired {len(unfixable)} questions. Still failed: {len(still_failed)}, Dropped: {dropped_count}.",
        provider="repair_loop",
        latency_ms=ms,
    )

    return {
        "questions": list(q_map.values()),
        "unfixable_failed": still_failed if round_num < 2 else [],
        "repair_round": round_num,
        "verification": v_counts,
        "events": events,
        "latencies": latencies,
    }


def route_repair_condition(state: TestGraphState) -> str:
    unfixable = state.get("unfixable_failed") or []
    round_num = state.get("repair_round", 0)
    if unfixable and round_num < 2:
        return "repair"
    return "post_process"


def node_post_process(state: TestGraphState) -> Dict[str, Any]:
    t0 = time.time()
    events = list(state.get("events") or [])
    latencies = dict(state.get("latencies") or {})
    raw_test = dict(state.get("raw_test") or {})
    raw_test["questions"] = state.get("questions") or []

    v_counts = state.get("verification") or {}
    v_summary = VerificationInfo(**v_counts) if v_counts else None

    # Calculate total latency up to this point
    fetch_ms = latencies.get("fetch", 0)
    gen_ms = latencies.get("generate", 0)
    ver_ms = latencies.get("verify", 0)
    rep_ms = latencies.get("repair", 0)
    total_ms = fetch_ms + gen_ms + ver_ms + rep_ms

    latencies["total"] = total_ms

    meta_dict = state.get("meta") or {}
    meta_info = TestMetaInfo(
        generator_provider=meta_dict.get("generator_provider", "gemini"),
        generator_model=meta_dict.get("generator_model", _DEFAULT_GEMINI_MODEL),
        verifier_provider=meta_dict.get("verifier_provider", "gemini"),
        verifier_model=meta_dict.get("verifier_model", _DEFAULT_VERIFIER_MODEL),
        degraded=bool(state.get("degraded", False)),
        latency_ms=TestLatencyBreakdown(
            fetch=fetch_ms,
            generate=gen_ms,
            verify=ver_ms,
            repair=rep_ms,
            total=total_ms,
        ),
    )

    processed_test = post_process_test_data(raw_test, verification_info=v_summary, meta_info=meta_info)
    ms = int((time.time() - t0) * 1000)

    _record_event(
        events,
        node="post_process",
        summary=f"Processed test: {len(processed_test.get('questions', []))} questions, {processed_test.get('total_marks')} marks, {processed_test.get('duration_minutes')} min.",
        provider="deterministic",
        latency_ms=ms,
    )

    return {
        "draft": processed_test,
        "meta": meta_info.model_dump(),
        "events": events,
        "latencies": latencies,
        "status": "awaiting_approval",
    }


def node_approval(state: TestGraphState) -> Dict[str, Any]:
    """
    Human-in-the-loop approval checkpoint using LangGraph interrupt.
    Pauses execution until resumed with {approved: bool, feedback: str|null}.
    """
    events = list(state.get("events") or [])
    _record_event(
        events,
        node="approval",
        summary=f"Test run {state.get('run_id')} paused for human review.",
        provider="hitl",
    )

    decision = interrupt({
        "status": "awaiting_approval",
        "run_id": state.get("run_id"),
        "draft": state.get("draft"),
        "verification": state.get("verification"),
    })

    return {"decision": decision, "events": events}


def node_finalize(state: TestGraphState) -> Dict[str, Any]:
    events = list(state.get("events") or [])
    dec = state.get("decision") or {}
    approved = bool(dec.get("approved", False))
    feedback = dec.get("feedback")

    status = "completed" if approved else "rejected"
    _record_event(
        events,
        node="finalize",
        summary=f"Test run {state.get('run_id')} finalized as '{status}'. Feedback: {feedback or 'None'}.",
        provider="hitl",
    )

    return {"status": status, "events": events}


# ---------------------------------------------------------------------------
# Graph Compilation
# ---------------------------------------------------------------------------

def _build_test_graph():
    builder = StateGraph(TestGraphState)

    builder.add_node("fetch_chapter", node_fetch_chapter)
    builder.add_node("generate", node_generate)
    builder.add_node("verify", node_verify)
    builder.add_node("repair", node_repair)
    builder.add_node("post_process", node_post_process)
    builder.add_node("approval", node_approval)
    builder.add_node("finalize", node_finalize)

    builder.add_edge(START, "fetch_chapter")
    builder.add_edge("fetch_chapter", "generate")
    builder.add_edge("generate", "verify")

    builder.add_conditional_edges(
        "verify",
        route_repair_condition,
        {"repair": "repair", "post_process": "post_process"},
    )
    builder.add_conditional_edges(
        "repair",
        route_repair_condition,
        {"repair": "repair", "post_process": "post_process"},
    )

    builder.add_edge("post_process", "approval")
    builder.add_edge("approval", "finalize")
    builder.add_edge("finalize", END)

    # In-memory checkpointer: test runs are held in memory and lost on server restart.
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


test_graph_app = _build_test_graph()


# ---------------------------------------------------------------------------
# Public Execution APIs
# ---------------------------------------------------------------------------

def start_test_run(
    collection_name: str,
    class_level: str,
    subject: str,
    chapter_number: str,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Initializes and starts a LangGraph test generation pipeline run.
    Runs until the approval interrupt checkpoint.
    """
    run_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 25}

    init_state: TestGraphState = {
        "run_id": run_id,
        "status": "awaiting_approval",
        "collection_name": collection_name,
        "class_level": class_level,
        "subject": subject,
        "chapter_number": chapter_number,
        "model": model,
        "events": [],
        "latencies": {},
        "repair_round": 0,
    }

    try:
        test_graph_app.invoke(init_state, config=config)
    except Exception as exc:
        logger.error("Error executing test graph run %s: %s", run_id, exc)
        # Attempt to retrieve whatever state was saved
        saved = test_graph_app.get_state(config)
        vals = dict(saved.values) if saved and saved.values else {}
        vals["status"] = "degraded"
        vals["error"] = str(exc)
        return vals

    saved_state = test_graph_app.get_state(config)
    values = dict(saved_state.values) if saved_state and saved_state.values else {}
    values["run_id"] = run_id
    if not values.get("status"):
        values["status"] = "awaiting_approval"

    return values


def submit_test_run_decision(
    run_id: str,
    approved: bool,
    feedback: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Resumes a paused test run thread with the human approval/rejection decision.
    Returns None if run_id is not found in memory.
    """
    config = {"configurable": {"thread_id": run_id}}
    existing = test_graph_app.get_state(config)
    if not existing or not existing.values:
        return None

    try:
        test_graph_app.invoke(
            Command(resume={"approved": approved, "feedback": feedback}),
            config=config,
        )
    except Exception as exc:
        logger.error("Failed to resume run %s: %s", run_id, exc)
        # Return state with degraded status
        vals = dict(existing.values)
        vals["status"] = "degraded"
        vals["error"] = str(exc)
        return vals

    resumed = test_graph_app.get_state(config)
    return dict(resumed.values) if resumed and resumed.values else None


def get_test_run(run_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieves the current state snapshot for a given run_id.
    Returns None if run_id does not exist.
    """
    config = {"configurable": {"thread_id": run_id}}
    state = test_graph_app.get_state(config)
    if not state or not state.values:
        return None
    return dict(state.values)
