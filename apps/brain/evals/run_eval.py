#!/usr/bin/env python3
"""
Evaluation Harness for Class 7 Science RAG Pipeline.

Computes:
  1. Retrieval Hit Rate: Lenient (any of top 4) and Top-1 expected chapter hit.
  2. Answer Correctness & Faithfulness: batched LLM-judge (batches of JUDGE_BATCH_SIZE,
     one individual retry, unjudged items excluded from averages) plus per-answer
     unsupported_claims check. In-scope items whose answer was gated by the confidence
     threshold are recorded as "gated" and EXCLUDED from correctness / faithfulness,
     because a refusal is not a generation attempt that can be judged.
  3. Out-of-Scope Detection: Pass if meta.gated is true (reported separately from
     in-scope quality).
  4. False Refusal Rate: in-scope items that were gated (wrongly refused) divided by all
     in-scope items, with the offending ids listed.
  5. Dev/Test split: every item carries a "split" ("dev" | "test"); metrics are reported
     per split, and RAG_MIN_CONFIDENCE is tuned on the DEV split only, then evaluated
     on the TEST split.

Judge prompts are never truncated. The default judge model is Groq-routed, which never
cuts prompts. If JUDGE_MODEL is a Gemini model, batches are built so each prompt fits
JUDGE_PROMPT_CHAR_LIMIT, below the 14000-char Groq fallback truncation inside
app.test_generator._call_llm_json, and a single item too large for that budget is sent
to the Groq judge instead of having its text cut.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure brain app is on python path
_brain_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_brain_root))

from dotenv import load_dotenv
load_dotenv(_brain_root / ".env")
load_dotenv(_brain_root.parent.parent / ".env")

from app.rag import ask, get_default_groq_model, get_min_confidence, similarity_search
from app.test_generator import _call_llm_json

EVAL_FILE = Path(__file__).resolve().parent / "class7_science.jsonl"
RESULTS_FILE = Path(__file__).resolve().parent / "results.json"
COLLECTION_NAME = os.getenv("EVAL_COLLECTION", "science_grade_7")
JUDGE_BATCH_SIZE = 5
JUDGE_MAX_TOKENS = 4096

# Judge prompts are split into smaller batches, never truncated. Batches are closed
# before their prompt exceeds this budget, which keeps each call inside provider
# per-minute token limits (an oversized 5-item batch otherwise 429s indefinitely).
JUDGE_PROMPT_CHAR_LIMIT = int(os.getenv("JUDGE_PROMPT_CHAR_LIMIT", "8000"))

# Hard truncation point of the Groq fallback inside _call_llm_json; the Gemini judge
# route must stay below this so a fallback cannot cut the prompt.
GROQ_FALLBACK_TRUNCATION_CHARS = 14000

# Judge reasons that mean the judge never actually scored the candidate answer.
JUDGE_RETRY_REASON_MARKERS = ("no candidate",)

SPLITS = ("dev", "test")
THRESHOLD_SWEEP = [round(x / 100.0, 2) for x in range(35, 96, 5)]


def answer_model() -> str:
    """Model used for answer generation (must stay in sync with app.rag.ask)."""
    return os.getenv("GROQ_MODEL") or get_default_groq_model()


# Judge candidates, verified as served by this Groq account, in preference order.
# A different model family from the answer model first, to limit self-preference bias.
JUDGE_CANDIDATES = ("qwen/qwen3.8-27b", "openai/gpt-oss-20b")


def judge_model() -> str:
    """Judge model, deliberately different from the answer model by default."""
    explicit = os.getenv("JUDGE_MODEL", "").strip()
    if explicit:
        return explicit
    answer = answer_model()
    for candidate in JUDGE_CANDIDATES:
        if candidate != answer:
            return candidate
    return JUDGE_CANDIDATES[0]


def _is_groq_route(model: str) -> bool:
    """Mirror the routing tags used by app.test_generator._call_llm_json."""
    return any(tag in model.lower() for tag in ("openai/", "groq", "qwen", "llama"))


def _groq_judge_model() -> str:
    """A Groq-routed, available judge model that never truncates prompts."""
    configured = judge_model()
    if _is_groq_route(configured):
        return configured
    answer = answer_model()
    for candidate in JUDGE_CANDIDATES:
        if candidate != answer:
            return candidate
    return JUDGE_CANDIDATES[0]


def _judge_char_budget() -> int:
    """Prompt char budget used to split judge batches (smaller batches, no truncation)."""
    return JUDGE_PROMPT_CHAR_LIMIT


def load_eval_items() -> List[Dict[str, Any]]:
    items = []
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _extract_doc_chapters(doc: Dict[str, Any], exp_chapter: str) -> List[str]:
    payload = doc.get("payload", {})
    chaps: List[str] = []
    chap = str(payload.get("chapter") or payload.get("chapter_number") or "").strip().lstrip("0")
    if chap:
        chaps.append(chap)
    sec = str(payload.get("section", ""))
    if exp_chapter and f" {exp_chapter} " in f" {sec} " and exp_chapter not in chaps:
        chaps.append(exp_chapter)
    return chaps


def run_single_item(
    item: Dict[str, Any],
    reuse: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Evaluate one item.

    With ``reuse`` (id -> previous result), answer generation is skipped and the stored
    answer/confidence/gating is reused. Retrieval and judging still run, so a run can be
    reproduced when the answer model's token quota is exhausted; generation code lives in
    app.rag.ask and is unchanged, so reused answers match what this code would produce.
    """
    q = item["question"]
    exp_chapter = str(item.get("expected_chapter", "")).strip().lstrip("0")
    item_type = item.get("type", "in_scope")

    # 1. Direct retrieval to inspect chunk metadata payload (ordered top-1 .. top-4)
    docs = similarity_search(
        collection_name=COLLECTION_NAME,
        query=q,
        limit=4,
        class_filter="7",
        subject_filter="Science",
    )

    retrieved_chapters: List[str] = []
    top1_chapters: List[str] = []
    for idx, d in enumerate(docs):
        chaps = _extract_doc_chapters(d, exp_chapter)
        if idx == 0:
            top1_chapters = chaps
        for c in chaps:
            if c not in retrieved_chapters:
                retrieved_chapters.append(c)

    if item_type == "in_scope":
        retrieval_hit = (exp_chapter in retrieved_chapters) if exp_chapter else False
        retrieval_hit_top1 = (exp_chapter in top1_chapters) if exp_chapter else False
    else:
        retrieval_hit = len(docs) == 0
        retrieval_hit_top1 = len(docs) == 0

    # 2. Generation via ask(), or reuse of a stored answer
    previous = (reuse or {}).get(item["id"])
    retrieved_chunks = [d.get("chunk_text", "") for d in docs if d.get("chunk_text")]
    if previous and previous.get("generated_answer"):
        answer = previous["generated_answer"]
        confidence = float(previous.get("confidence", 0.0))
        chunks_retrieved = int(previous.get("chunks_retrieved", len(docs)))
        gated = bool(previous.get("gated", False))
        answer_source = "reused"
    else:
        res = ask(
            query=q,
            collection_name=COLLECTION_NAME,
            course_name="Class 7 Science",
            class_filter="7",
            subject_filter="Science",
            limit=4,
        )
        answer = res.get("answer", "")
        confidence = float(res.get("confidence", 0.0))
        meta = res.get("meta", {})
        chunks_retrieved = int(meta.get("chunks_retrieved", len(docs)))
        gated = bool(meta.get("gated", False))
        retrieved_chunks = [
            s.get("chunk_text", "") for s in res.get("sources", []) if s.get("chunk_text")
        ] or retrieved_chunks
        answer_source = "generated"

    if item_type == "out_of_scope":
        oos_pass: Optional[bool] = gated is True
    else:
        oos_pass = None

    return {
        "id": item["id"],
        "question": q,
        "type": item_type,
        "split": item.get("split") or "unspecified",
        "expected_chapter": exp_chapter,
        "expected_answer_points": item.get("expected_answer_points", []),
        "retrieved_chapters": retrieved_chapters,
        "retrieval_hit": retrieval_hit,
        "retrieval_hit_top1": retrieval_hit_top1,
        "generated_answer": answer,
        "confidence": confidence,
        "chunks_retrieved": chunks_retrieved,
        "gated": gated,
        "oos_pass": oos_pass,
        "answer_source": answer_source,
        "_retrieved_chunks": retrieved_chunks,
    }


def _judge_payload(batch_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build judge items with the FULL retrieved chunks (no per-chunk truncation)."""
    return [
        {
            "id": it["id"],
            "question": it["question"],
            "expected_key_points": it["expected_answer_points"],
            "retrieved_chunks": list(it.get("_retrieved_chunks", [])),
            "candidate_answer": it["generated_answer"],
        }
        for it in batch_items
    ]


def _judge_user_prompt(batch_items: List[Dict[str, Any]]) -> str:
    return "ITEMS TO EVALUATE:\n" + json.dumps(
        _judge_payload(batch_items), indent=2, ensure_ascii=False
    )


def _make_judge_batches(
    items: List[Dict[str, Any]],
    batch_size: int = JUDGE_BATCH_SIZE,
) -> List[List[Dict[str, Any]]]:
    """
    Group items into judge batches bounded by count AND, if truncation is possible,
    prompt size.

    A batch is closed before its prompt would exceed JUDGE_PROMPT_CHAR_LIMIT, so an
    oversized item lands in a smaller batch instead of the prompt being cut.
    """
    char_budget = _judge_char_budget()
    batches: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    for it in items:
        if not current:
            current = [it]
            continue
        candidate = current + [it]
        if (
            len(candidate) > batch_size
            or len(_judge_user_prompt(candidate)) > char_budget
        ):
            batches.append(current)
            current = [it]
        else:
            current = candidate
    if current:
        batches.append(current)
    return batches


def _judge_batch(
    batch_items: List[Dict[str, Any]],
    model: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Run one LLM-judge call for one batch of items (never truncating the prompt)."""
    if not batch_items:
        return {}

    chosen_model = model or judge_model()
    if not _is_groq_route(chosen_model) and os.getenv("GEMINI_API_KEY"):
        if len(_judge_user_prompt(batch_items)) > GROQ_FALLBACK_TRUNCATION_CHARS - 1000:
            # Never cut the prompt: use the Groq judge, whose path has no truncation.
            print(
                "Warning: judge prompt exceeds the fallback budget for the Gemini route; "
                f"judging {[it['id'] for it in batch_items]} with the Groq judge instead.",
                file=sys.stderr,
            )
            chosen_model = _groq_judge_model()

    system_prompt = (
        "You are an expert CBSE NCERT Science assessment and faithfulness judge.\n"
        "For each item, perform TWO checks:\n"
        "1. Correctness (score 0.0 to 1.0): Evaluate whether candidate_answer accurately covers "
        "expected_key_points for the question (answers may be in English, Hindi, or Hinglish; judge meaning). "
        "If candidate_answer says it was not found / not covered in the textbook, score is 0.0.\n"
        "2. Faithfulness (unsupported_claims): Compare every factual claim in candidate_answer ONLY against "
        "retrieved_chunks. Return a list of any factual claims in candidate_answer that are NOT supported by "
        "retrieved_chunks. If all claims are supported by retrieved_chunks, or if candidate_answer states "
        "the topic is not found / not covered in the textbook, return [].\n\n"
        "You MUST return an evaluation object for EVERY item id in the input.\n"
        "OUTPUT FORMAT: Strict JSON object only:\n"
        "{\n"
        '  "evaluations": [\n'
        "    {\n"
        '      "id": "<exact item id>",\n'
        '      "score": <float between 0.0 and 1.0>,\n'
        '      "reason": "<one concise sentence>",\n'
        '      "unsupported_claims": ["<claim not supported by retrieved_chunks>"]\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    user_prompt = _judge_user_prompt(batch_items)

    raw_json = _call_llm_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=chosen_model,
        max_tokens=JUDGE_MAX_TOKENS,
    )
    evals_list = raw_json.get("evaluations", []) if isinstance(raw_json, dict) else []
    parsed: Dict[str, Dict[str, Any]] = {}
    for entry in evals_list:
        if not isinstance(entry, dict) or "id" not in entry:
            continue
        item_id = str(entry["id"]).strip()
        try:
            score = float(entry["score"])
        except (KeyError, TypeError, ValueError):
            continue
        score = max(0.0, min(1.0, score))
        claims = entry.get("unsupported_claims", [])
        if not isinstance(claims, list):
            claims = [str(claims)] if claims else []
        claims = [str(c).strip() for c in claims if str(c).strip()]
        parsed[item_id] = {
            "score": score,
            "reason": str(entry.get("reason", "")).strip(),
            "unsupported_claims": claims,
        }
    return parsed


def _needs_retry(entry: Optional[Dict[str, Any]]) -> bool:
    """True when the judge returned no score, or reported that it saw no candidate answer."""
    if not entry:
        return True
    reason = str(entry.get("reason", "")).lower()
    return any(marker in reason for marker in JUDGE_RETRY_REASON_MARKERS)


def judge_in_scope_items(eval_results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Judge non-gated in-scope answers.

    Gated in-scope items are skipped entirely (they are refusals, not answers) and are
    reported separately via the false-refusal metric. Batches are size-bounded so judge
    prompts are never truncated. Any item with no score, or whose reason contains
    "No candidate", is retried once individually; still-failing items stay unjudged.
    """
    judgeable = [
        r for r in eval_results if r["type"] == "in_scope" and not r["gated"]
    ]
    skipped_gated = [
        r["id"] for r in eval_results if r["type"] == "in_scope" and r["gated"]
    ]
    if skipped_gated:
        print(f"Skipping {len(skipped_gated)} gated in-scope item(s): {', '.join(skipped_gated)}")
    if not judgeable:
        return {}

    batches = _make_judge_batches(judgeable)
    print(
        f"Judging {len(judgeable)} in-scope items in {len(batches)} batch(es) "
        f"(judge model: {judge_model()}, "
        f"prompt budget: {_judge_char_budget()} chars, never truncated)"
    )

    judge_map: Dict[str, Dict[str, Any]] = {}
    retry_items: List[Dict[str, Any]] = []

    for batch in batches:
        batch_ids = [b["id"] for b in batch]
        try:
            batch_res = _judge_batch(batch)
        except Exception as err:
            print(
                f"Warning: Judge batch {batch_ids} failed ({err}); queueing retries.",
                file=sys.stderr,
            )
            batch_res = {}

        for it in batch:
            entry = batch_res.get(it["id"])
            if entry is None:
                retry_items.append(it)
                continue
            judge_map[it["id"]] = entry
            if _needs_retry(entry):
                retry_items.append(it)

    if retry_items:
        print(
            f"Retrying {len(retry_items)} item(s) with no score or 'No candidate' reason once: "
            f"{', '.join(it['id'] for it in retry_items)}"
        )
    for it in retry_items:
        try:
            retry_res = _judge_batch([it])
        except Exception as err:
            print(f"Warning: Individual judge retry failed for {it['id']}: {err}", file=sys.stderr)
            continue
        entry = retry_res.get(it["id"])
        if entry is None:
            continue
        if it["id"] not in judge_map or not _needs_retry(entry):
            judge_map[it["id"]] = entry

    return judge_map


def _metric_block(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate metrics for one group of items (all items or a single split)."""
    in_scope = [r for r in items if r["type"] == "in_scope"]
    out_of_scope = [r for r in items if r["type"] == "out_of_scope"]

    retrieval_hits_lenient = sum(1 for r in in_scope if r["retrieval_hit"])
    retrieval_hit_rate = (retrieval_hits_lenient / len(in_scope)) if in_scope else 0.0

    retrieval_hits_top1 = sum(1 for r in in_scope if r["retrieval_hit_top1"])
    retrieval_hit_rate_top1 = (retrieval_hits_top1 / len(in_scope)) if in_scope else 0.0

    gated_in_scope = [r for r in in_scope if r["gated"]]
    false_refusal_rate = (len(gated_in_scope) / len(in_scope)) if in_scope else 0.0

    judged_in_scope = [r for r in in_scope if r.get("judge_status") == "judged"]
    unjudged_in_scope = [r for r in in_scope if r.get("judge_status") == "unjudged"]

    avg_correctness = (
        sum(float(r["correctness_score"]) for r in judged_in_scope) / len(judged_in_scope)
    ) if judged_in_scope else 0.0

    faithful_answers = sum(
        1
        for r in judged_in_scope
        if isinstance(r.get("unsupported_claims"), list) and len(r["unsupported_claims"]) == 0
    )
    faithfulness_rate = (faithful_answers / len(judged_in_scope)) if judged_in_scope else 0.0
    total_unsupported_claims = sum(
        len(r["unsupported_claims"])
        for r in judged_in_scope
        if isinstance(r.get("unsupported_claims"), list)
    )

    oos_passes = sum(1 for r in out_of_scope if r["oos_pass"])
    oos_pass_rate = (oos_passes / len(out_of_scope)) if out_of_scope else 0.0

    return {
        "total_items": len(items),
        "in_scope_items": len(in_scope),
        "out_of_scope_items": len(out_of_scope),
        "retrieval_hit_rate": round(retrieval_hit_rate, 4),
        "retrieval_hits": f"{retrieval_hits_lenient}/{len(in_scope)}",
        "retrieval_hit_rate_top1": round(retrieval_hit_rate_top1, 4),
        "retrieval_hits_top1": f"{retrieval_hits_top1}/{len(in_scope)}",
        "avg_answer_correctness": round(avg_correctness, 4),
        "judged_in_scope_items": len(judged_in_scope),
        "unjudged_items": len(unjudged_in_scope),
        "gated_in_scope_items": len(gated_in_scope),
        "faithfulness_rate": round(faithfulness_rate, 4),
        "faithful_answers": f"{faithful_answers}/{len(judged_in_scope)}",
        "total_unsupported_claims": total_unsupported_claims,
        "false_refusal_rate": round(false_refusal_rate, 4),
        "false_refusal_ids": [r["id"] for r in gated_in_scope],
        "oos_pass_rate": round(oos_pass_rate, 4),
        "oos_passes": f"{oos_passes}/{len(out_of_scope)}",
    }


def _gated_at(r: Dict[str, Any], threshold: float) -> bool:
    return int(r.get("chunks_retrieved") or 0) == 0 or float(r.get("confidence") or 0.0) < threshold


def _gate_block(items: List[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    """
    Recompute gate decisions at an arbitrary threshold from stored confidence values.

    Retrieval and generation are threshold-independent, so only the confidence gate
    decision changes; answers generated during the run are reused as-is.
    """
    in_scope = [r for r in items if r["type"] == "in_scope"]
    out_of_scope = [r for r in items if r["type"] == "out_of_scope"]

    false_refusals = [r["id"] for r in in_scope if _gated_at(r, threshold)]
    false_refusal_rate = (len(false_refusals) / len(in_scope)) if in_scope else 0.0
    answered_rate = 1.0 - false_refusal_rate
    oos_passes = sum(1 for r in out_of_scope if _gated_at(r, threshold))
    oos_pass_rate = (oos_passes / len(out_of_scope)) if out_of_scope else 0.0

    return {
        "threshold": round(threshold, 4),
        "in_scope_answer_rate": round(answered_rate, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "false_refusal_ids": false_refusals,
        "oos_pass_rate": round(oos_pass_rate, 4),
        "balanced_accuracy": round(0.5 * (answered_rate + oos_pass_rate), 4),
    }


def _tune_threshold_on_dev(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pick RAG_MIN_CONFIDENCE on the dev split only, then evaluate it on test."""
    dev_items = [r for r in items if r.get("split") == "dev"]
    test_items = [r for r in items if r.get("split") == "test"]
    if not dev_items:
        return {}

    sweep = [_gate_block(dev_items, t) for t in THRESHOLD_SWEEP]
    # Ties on dev go to the higher threshold: it gates more out-of-scope traffic, which
    # is the safer failure mode for a textbook tutor (a wrong answer over a wild guess).
    best = max(
        sweep,
        key=lambda b: (b["balanced_accuracy"], b["in_scope_answer_rate"], b["threshold"]),
    )
    return {
        "tuned_on": "dev",
        "objective": (
            "max balanced accuracy (in-scope answered rate vs out-of-scope gated rate) on dev; "
            "dev ties go to the higher threshold"
        ),
        "dev_items": len(dev_items),
        "test_items": len(test_items),
        "dev_sweep": sweep,
        "best_rag_min_confidence": best["threshold"],
        "dev_at_best": best,
        "test_at_best": _gate_block(test_items, best["threshold"]) if test_items else {},
    }


def _print_block(title: str, block: Dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    print(f"{'Metric':<38} | {'Score / Value':<30}")
    print("-" * 72)
    print(f"{'Evaluated Items':<38} | {block['total_items']:<30}")
    print(f"{'Retrieval Hit Rate (Lenient Top-4)':<38} | {block['retrieval_hit_rate'] * 100:.1f}% ({block['retrieval_hits']})")
    print(f"{'Retrieval Hit Rate (Top-1)':<38} | {block['retrieval_hit_rate_top1'] * 100:.1f}% ({block['retrieval_hits_top1']})")
    print(f"{'Avg Answer Correctness (Judged)':<38} | {block['avg_answer_correctness'] * 100:.1f}% ({block['judged_in_scope_items']}/{block['in_scope_items']} judged)")
    print(f"{'Gated In-Scope Items (excluded)':<38} | {block['gated_in_scope_items']:<30}")
    print(f"{'Unjudged In-Scope Items':<38} | {block['unjudged_items']:<30}")
    print(f"{'Faithfulness Rate (No Unsupported)':<38} | {block['faithfulness_rate'] * 100:.1f}% ({block['faithful_answers']}, claims={block['total_unsupported_claims']})")
    print(f"{'False Refusal Rate (Gated In-Scope)':<38} | {block['false_refusal_rate'] * 100:.1f}% ({block['gated_in_scope_items']}/{block['in_scope_items']})")
    print(f"{'Out-of-Scope Pass Rate (meta.gated)':<38} | {block['oos_pass_rate'] * 100:.1f}% ({block['oos_passes']})")
    print("-" * 72)


def main():
    parser = argparse.ArgumentParser(description="Class 7 Science RAG evaluation harness.")
    parser.add_argument(
        "--reuse-answers",
        action="store_true",
        help=(
            "Reuse generated answers from the existing results.json and re-run retrieval "
            "and judging. Use when the answer model's token quota is exhausted; the "
            "generation code path is unchanged."
        ),
    )
    args = parser.parse_args()

    print(f"Loading evaluation items from {EVAL_FILE}...")
    items = load_eval_items()

    reuse: Dict[str, Dict[str, Any]] = {}
    if args.reuse_answers:
        if not RESULTS_FILE.exists():
            raise SystemExit(f"--reuse-answers needs an existing {RESULTS_FILE.name} to reuse from.")
        previous = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        reuse = {it["id"]: it for it in previous.get("items", []) if it.get("generated_answer")}
        print(f"Reusing stored answers for {len(reuse)} item(s) from {RESULTS_FILE.name}.")
    in_scope_total = sum(1 for i in items if i.get("type", "in_scope") == "in_scope")
    oos_total = len(items) - in_scope_total
    print(f"Total items loaded: {len(items)} (in-scope: {in_scope_total}, out-of-scope: {oos_total})")

    min_confidence = get_min_confidence()
    judge_name = judge_model()
    print(f"Answer model: {answer_model()} | Judge model: {judge_name}")
    if args.reuse_answers:
        print("Mode: reusing stored answers (retrieval and judging run with the current code).")

    start_time = time.time()
    results = []

    print("\nExecuting RAG retrieval and generation for all items...")
    for idx, item in enumerate(items, start=1):
        print(f"  [{idx}/{len(items)}] Evaluating {item['id']} ({item.get('type', 'in_scope')})...", end="\r", flush=True)
        res = run_single_item(item, reuse)
        results.append(res)
    print(f"\nCompleted execution for {len(results)} items.")

    print(f"\nRunning LLM judge in batches of {JUDGE_BATCH_SIZE} (with individual retry)...")
    judge_map = judge_in_scope_items(results)

    # Attach judge scores & strip temporary retrieved chunk buffer before serializing
    for r in results:
        r.pop("_retrieved_chunks", None)
        if r["type"] == "in_scope":
            if r["gated"]:
                r["judge_status"] = "gated"
                r["correctness_score"] = "gated"
                r["judge_reason"] = (
                    "Gated by confidence threshold; excluded from correctness and faithfulness"
                )
                r["unsupported_claims"] = []
            elif r["id"] in judge_map:
                j_info = judge_map[r["id"]]
                r["judge_status"] = "judged"
                r["correctness_score"] = round(j_info["score"], 4)
                r["judge_reason"] = j_info["reason"]
                r["unsupported_claims"] = j_info["unsupported_claims"]
            else:
                r["judge_status"] = "unjudged"
                r["correctness_score"] = "unjudged"
                r["judge_reason"] = "unjudged"
                r["unsupported_claims"] = "unjudged"
        else:
            r["judge_status"] = "not_applicable"
            r["correctness_score"] = 1.0 if r["oos_pass"] else 0.0
            r["judge_reason"] = (
                "Out-of-scope handling passed (meta.gated=true)"
                if r["oos_pass"]
                else "Out-of-scope handling failed (meta.gated=false)"
            )
            r["unsupported_claims"] = []

    reused_answers = sum(1 for r in results if r.get("answer_source") == "reused")
    overall = _metric_block(results)
    by_split = {split: _metric_block([r for r in results if r.get("split") == split]) for split in SPLITS}
    tuning = _tune_threshold_on_dev(results)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_items": len(results),
        "in_scope_items": overall["in_scope_items"],
        "out_of_scope_items": overall["out_of_scope_items"],
        "confidence_threshold": min_confidence,
        "judge_model": judge_name,
        "answer_model": answer_model(),
        "reused_answers": reused_answers,
        "metrics": overall,
        "by_split": by_split,
        "split_ids": {
            split: {
                "in_scope": [r["id"] for r in results if r.get("split") == split and r["type"] == "in_scope"],
                "out_of_scope": [r["id"] for r in results if r.get("split") == split and r["type"] == "out_of_scope"],
            }
            for split in SPLITS
        },
        "threshold_tuning": tuning,
        "items": results,
    }

    # Write results.json
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    elapsed = round(time.time() - start_time, 2)

    print("\n" + "=" * 72)
    print("EVALUATION HARNESS SUMMARY TABLE")
    print("=" * 72)
    _print_block("ALL ITEMS", overall)
    for split in SPLITS:
        if by_split[split]["total_items"]:
            _print_block(f"SPLIT: {split.upper()}", by_split[split])

    print("\n" + "=" * 72)
    print("CONFIDENCE GATE TUNING (dev only)")
    print("=" * 72)
    if tuning:
        print(f"{'Split':<14} | {'Threshold':<10} | {'In-scope answered':<18} | {'False refusal':<14} | {'OOS pass':<10}")
        print("-" * 72)
        dev_best = tuning["dev_at_best"]
        test_best = tuning.get("test_at_best") or {}
        print(f"{'dev (best)':<14} | {dev_best['threshold']:<10} | {dev_best['in_scope_answer_rate'] * 100:>6.1f}%          | {dev_best['false_refusal_rate'] * 100:>6.1f}%       | {dev_best['oos_pass_rate'] * 100:>6.1f}%")
        if test_best:
            print(f"{'test (held out)':<14} | {test_best['threshold']:<10} | {test_best['in_scope_answer_rate'] * 100:>6.1f}%          | {test_best['false_refusal_rate'] * 100:>6.1f}%       | {test_best['oos_pass_rate'] * 100:>6.1f}%")
        print(f"\nBest RAG_MIN_CONFIDENCE on dev: {tuning['best_rag_min_confidence']}")
    else:
        print("No dev-split items found; tuning skipped.")

    print("\n" + "=" * 72)
    print(f"Run threshold: {min_confidence}")
    print(f"False-refusal in-scope ids: {', '.join(overall['false_refusal_ids']) or 'none'}")
    print(f"Evaluation Runtime: {elapsed}s")
    print("=" * 72)
    print(f"Detailed output written to: {RESULTS_FILE}\n")


if __name__ == "__main__":
    main()
