#!/usr/bin/env python3
"""
Retrieval-only Hinglish & Normalization Probe.

Evaluates gate confidence (Nomic embed + Qdrant query_points only; NO answer LLM calls)
across all 33 items in class7_science.jsonl under four variants:
  A: Baseline (original query via rag.similarity_search)
  B: Normalized query (via rag.similarity_search)
  C: Original query with explicit task_type="search_query"
  D: Normalized query with explicit task_type="search_query"

Prints a comparison table and writes evals/probe_results.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_brain_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_brain_root))

from dotenv import load_dotenv
load_dotenv(_brain_root / ".env")
load_dotenv(_brain_root.parent.parent / ".env")

from nomic import embed
from qdrant_client.http import models

from app.query_norm import normalize_query
from app.rag import (
    ensure_nomic_auth,
    get_embedding_model,
    get_min_confidence,
    get_qdrant_client,
    similarity_search,
)

EVAL_FILE = Path(__file__).resolve().parent / "class7_science.jsonl"
PROBE_RESULTS_FILE = Path(__file__).resolve().parent / "probe_results.json"
COLLECTION_NAME = os.getenv("EVAL_COLLECTION", "science_grade_7")


def load_eval_items() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _query_qdrant_with_task_type(
    query_text: str,
    task_type: str,
    limit: int = 4,
    class_filter: str = "7",
    subject_filter: str = "Science",
) -> Tuple[float, List[str]]:
    """Embed query_text with explicit task_type and query Qdrant; return (confidence, chapters)."""
    ensure_nomic_auth()
    out = embed.text(
        texts=[query_text],
        model=get_embedding_model(),
        task_type=task_type,
    )
    vec = out["embeddings"][0]

    subj_variants = list(dict.fromkeys([
        subject_filter,
        subject_filter.lower(),
        subject_filter.capitalize(),
        subject_filter.upper(),
    ]))
    q_filter = models.Filter(
        must=[
            models.Filter(
                should=[
                    models.FieldCondition(key="class_name", match=models.MatchValue(value=str(class_filter))),
                    models.FieldCondition(key="class", match=models.MatchValue(value=str(class_filter))),
                ]
            ),
            models.Filter(
                should=[
                    models.FieldCondition(key="subject", match=models.MatchValue(value=v))
                    for v in subj_variants
                ]
            ),
        ]
    )

    client = get_qdrant_client()
    res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        query_filter=q_filter,
        limit=limit,
        with_payload=True,
    )
    points = res.points
    scores = [float(p.score) if p.score is not None else 0.0 for p in points]
    confidence = (sum(scores) / len(scores)) if scores else 0.0
    chapters: List[str] = []
    for p in points:
        payload = p.payload or {}
        chap = str(payload.get("chapter") or payload.get("chapter_number") or "").strip().lstrip("0")
        if chap and chap not in chapters:
            chapters.append(chap)
    return confidence, chapters


def _compute_confidence_via_rag(query_text: str) -> Tuple[float, List[str]]:
    docs = similarity_search(
        collection_name=COLLECTION_NAME,
        query=query_text,
        limit=4,
        class_filter="7",
        subject_filter="Science",
    )
    confidence = (sum(d["score"] for d in docs) / len(docs)) if docs else 0.0
    chapters: List[str] = []
    for d in docs:
        payload = d.get("payload", {})
        chap = str(payload.get("chapter") or payload.get("chapter_number") or "").strip().lstrip("0")
        if chap and chap not in chapters:
            chapters.append(chap)
    return confidence, chapters


def _summarize_variant(
    items: List[Dict[str, Any]],
    scores_by_id: Dict[str, float],
    threshold: float,
) -> Dict[str, Any]:
    in_scope = [it for it in items if it.get("type") == "in_scope"]
    oos = [it for it in items if it.get("type") == "out_of_scope"]

    in_scores = [(it["id"], scores_by_id[it["id"]]) for it in in_scope]
    oos_scores = [(it["id"], scores_by_id[it["id"]]) for it in oos]

    min_in_id, min_in = min(in_scores, key=lambda x: x[1])
    max_oos_id, max_oos = max(oos_scores, key=lambda x: x[1])
    gap = min_in - max_oos

    false_refusals = [qid for qid, sc in in_scores if sc < threshold]
    oos_leaks = [qid for qid, sc in oos_scores if sc >= threshold]

    q26_30 = {
        qid: round(scores_by_id[qid], 4)
        for qid in ("q26", "q27", "q28", "q29", "q30")
        if qid in scores_by_id
    }

    return {
        "q26_q30_confidence": q26_30,
        "min_in_scope": round(min_in, 4),
        "min_in_scope_id": min_in_id,
        "max_out_of_scope": round(max_oos, 4),
        "max_out_of_scope_id": max_oos_id,
        "gap": round(gap, 4),
        "false_refusals_count": len(false_refusals),
        "false_refusal_ids": false_refusals,
        "oos_leaks_count": len(oos_leaks),
        "oos_leak_ids": oos_leaks,
    }


def main() -> None:
    items = load_eval_items()
    threshold = get_min_confidence()
    print(f"Loaded {len(items)} items (threshold={threshold}). Normalizing non-English items...")

    normalized_map: Dict[str, Tuple[str, str]] = {}
    for it in items:
        norm_q, norm_status = normalize_query(it["question"])
        normalized_map[it["id"]] = (norm_q, norm_status)
        if norm_status != "skipped":
            print(f"  [{it['id']}] ({norm_status}) {it['question']} -> {norm_q}")

    variants: Dict[str, Dict[str, float]] = {
        "A_baseline": {},
        "B_normalized": {},
        "C_orig_search_query": {},
        "D_norm_search_query": {},
    }
    item_records: List[Dict[str, Any]] = []

    print("\nProbing Qdrant gate confidence across 4 variants (retrieval-only)...")
    for idx, it in enumerate(items, start=1):
        qid = it["id"]
        orig_q = it["question"]
        norm_q, norm_status = normalized_map[qid]
        print(f"  [{idx}/{len(items)}] {qid}...", end="\r", flush=True)

        conf_a, chaps_a = _compute_confidence_via_rag(orig_q)
        if norm_q == orig_q:
            conf_b, chaps_b = conf_a, chaps_a
        else:
            conf_b, chaps_b = _compute_confidence_via_rag(norm_q)

        conf_c, chaps_c = _query_qdrant_with_task_type(orig_q, task_type="search_query")
        if norm_q == orig_q:
            conf_d, chaps_d = conf_c, chaps_c
        else:
            conf_d, chaps_d = _query_qdrant_with_task_type(norm_q, task_type="search_query")

        variants["A_baseline"][qid] = conf_a
        variants["B_normalized"][qid] = conf_b
        variants["C_orig_search_query"][qid] = conf_c
        variants["D_norm_search_query"][qid] = conf_d

        item_records.append({
            "id": qid,
            "type": it["type"],
            "expected_chapter": it.get("expected_chapter"),
            "question": orig_q,
            "normalized_query": norm_q,
            "normalization": norm_status,
            "A_baseline": {"confidence": round(conf_a, 4), "chapters": chaps_a},
            "B_normalized": {"confidence": round(conf_b, 4), "chapters": chaps_b},
            "C_orig_search_query": {"confidence": round(conf_c, 4), "chapters": chaps_c},
            "D_norm_search_query": {"confidence": round(conf_d, 4), "chapters": chaps_d},
        })

    print("\n")
    summaries = {
        name: _summarize_variant(items, scores, threshold)
        for name, scores in variants.items()
    }

    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "threshold": threshold,
        "total_items": len(items),
        "variants": summaries,
        "items": item_records,
    }
    with open(PROBE_RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Print formatted comparison table
    header = (
        f"{'Variant':<22} | {'q26':>6} {'q27':>6} {'q28':>6} {'q29':>6} {'q30':>6} | "
        f"{'MinIn':>6} {'MaxOOS':>6} {'Gap':>7} | {'FalseRef':>8} {'OOSLeak':>7}"
    )
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, s in summaries.items():
        q = s["q26_q30_confidence"]
        print(
            f"{name:<22} | "
            f"{q.get('q26', 0.0):>6.4f} {q.get('q27', 0.0):>6.4f} {q.get('q28', 0.0):>6.4f} "
            f"{q.get('q29', 0.0):>6.4f} {q.get('q30', 0.0):>6.4f} | "
            f"{s['min_in_scope']:>6.4f} {s['max_out_of_scope']:>6.4f} {s['gap']:>+7.4f} | "
            f"{s['false_refusals_count']:>8} {s['oos_leaks_count']:>7}"
        )
    print("=" * len(header))
    print(f"Wrote probe results to: {PROBE_RESULTS_FILE}")


if __name__ == "__main__":
    main()
