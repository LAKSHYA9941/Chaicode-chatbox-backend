"""Deterministic post-processing helpers for chapter tests."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Union

from app.test_schemas import TestMetaInfo, VerificationInfo

_STANDARD_ASSERTION_REASON_OPTIONS = [
    {"label": "A", "text": "Both Assertion and Reason are true, and Reason is the correct explanation of Assertion."},
    {"label": "B", "text": "Both Assertion and Reason are true, but Reason is NOT the correct explanation of Assertion."},
    {"label": "C", "text": "Assertion is true, but Reason is false."},
    {"label": "D", "text": "Assertion is false, but Reason is true."},
]


def _clean_chapter_title(title: str, chapter_number: Optional[str] = None) -> str:
    """
    Strip leading or embedded chapter numbers/prefixes from chapter_title in code.
    Examples:
      'Exploring 2 Substances' -> 'Exploring Substances'
      'Chapter 2: Exploring Substances' -> 'Exploring Substances'
      '2. Exploring Substances' -> 'Exploring Substances'
    """
    if not title:
        return ""
    # Strip leading 'Chapter X[: -]' or 'X. '
    cleaned = re.sub(r'^(?:chapter\s*\d+[\s:.-]*|\d+[\s:.-]+)', '', title, flags=re.IGNORECASE).strip()
    # Strip embedded chapter number if given, e.g. 'Exploring 2 Substances' -> 'Exploring Substances'
    if chapter_number:
        c_num = str(chapter_number).lstrip("0") or "0"
        cleaned = re.sub(rf'\b(?:chapter\s*)?0*{re.escape(c_num)}\b', '', cleaned, flags=re.IGNORECASE)
    else:
        cleaned = re.sub(r'\b(?:chapter\s*)?\d+\b', '', cleaned, flags=re.IGNORECASE)

    # Clean up double spaces and dangling punctuation
    cleaned = re.sub(r'\s{2,}', ' ', cleaned)
    cleaned = re.sub(r'^[\s:.-]+|[\s:.-]+$', '', cleaned)
    return cleaned.strip() or title.strip()


def post_process_test_data(
    raw_test: Dict[str, Any],
    verification_info: Optional[VerificationInfo] = None,
    meta_info: Optional[Union[TestMetaInfo, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Deterministic post-processing pass in plain Python (no LLM):
      1. Strips leading/embedded chapter numbers from chapter_title.
      2. Renumbers questions sequentially 1..N.
      3. Recomputes total_marks from question marks (including case study sub-questions).
      4. Computes duration_minutes based on question types and marks (rounded to nearest 5 min).
      5. Normalizes negative_marks: consistent 0.25 for MCQ and ASSERTION_REASON, 0 for others.
      6. Normalizes TRUE_FALSE casing and ensures Assertion-Reason options.
      7. Attaches verification summary metadata and execution meta.
    """
    # 1. Clean chapter title
    raw_title = raw_test.get("chapter_title", "")
    if raw_title:
        raw_test["chapter_title"] = _clean_chapter_title(raw_title, raw_test.get("chapter_number"))

    questions = raw_test.get("questions", [])
    if not isinstance(questions, list):
        return raw_test

    computed_total = 0.0
    raw_minutes = 0.0

    # 2. Renumber sequentially and clean up question fields
    for idx, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            continue
        q["question_number"] = idx

        # Auto-heal standard Assertion-Reason options if missing
        if q.get("question_type") == "ASSERTION_REASON" and (not q.get("options") or len(q["options"]) < 4):
            q["options"] = list(_STANDARD_ASSERTION_REASON_OPTIONS)

        # Normalize TRUE_FALSE correct_answer case ('TRUE' -> 'True')
        if q.get("question_type") == "TRUE_FALSE" and q.get("correct_answer"):
            q["correct_answer"] = str(q["correct_answer"]).strip().capitalize()

        # Ensure default explanation for CASE_STUDY parent if omitted
        if q.get("question_type") == "CASE_STUDY" and not q.get("explanation"):
            q["explanation"] = "Refer to individual sub-question explanations."

        # Calculate marks
        if q.get("question_type") == "CASE_STUDY" and q.get("sub_questions"):
            q_marks = sum(float(sq.get("marks", 0)) for sq in q["sub_questions"] if isinstance(sq, dict))
        else:
            q_marks = float(q.get("marks", 0))
        computed_total += q_marks

        # Calculate duration
        qtype = q.get("question_type")
        if qtype in ("MCQ", "FILL_IN_BLANKS", "TRUE_FALSE", "ASSERTION_REASON"):
            raw_minutes += q_marks * 1.5
        elif qtype in ("SHORT_ANSWER_1", "SHORT_ANSWER_2"):
            raw_minutes += q_marks * 2.0
        else:  # LONG_ANSWER, CASE_STUDY
            raw_minutes += q_marks * 2.5

        # Normalize negative marking
        if qtype in ("MCQ", "ASSERTION_REASON"):
            q["negative_marks"] = 0.25
        else:
            q["negative_marks"] = 0.0

    raw_test["total_marks"] = computed_total
    raw_test["duration_minutes"] = max(15, int(round(raw_minutes / 5.0) * 5))

    if verification_info is not None:
        raw_test["verification"] = verification_info.model_dump()

    if meta_info is not None:
        raw_test["meta"] = meta_info.model_dump() if hasattr(meta_info, "model_dump") else meta_info

    return raw_test
