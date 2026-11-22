"""
Chapter Test Generator Service Module.

Orchestrates two phases to produce a structured, curriculum-aligned test:

  Phase 1 – Qdrant Full-Chapter Retrieval:
      Uses metadata-filtered scroll pagination (NOT similarity search) to
      fetch 100% of chunks belonging to a chapter.  Avoids `top_k` entirely.

  Phase 2 – Groq LLM Structured Generation:
      Aggregates retrieved chunks by sub-topic, constructs a strict system
      prompt for a senior CBSE curriculum designer, calls Groq with JSON
      mode, and validates the response through Pydantic v2 models.

Dependencies:
    - qdrant-client >= 1.7
    - groq >= 1.0
    - pydantic >= 2.0
    - python-dotenv
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import find_dotenv, load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.rag import get_groq_client, get_qdrant_client
from app.test_schemas import (
    ChapterTestResponse,
    GenerateTestRequest,
    VerificationInfo,
    VerificationItem,
)

# Load environment variables
_env_file = find_dotenv(usecwd=True)
if not _env_file or not os.path.exists(_env_file):
    _curr = os.path.dirname(os.path.abspath(__file__))
    for _ in range(5):
        _target = os.path.join(_curr, ".env")
        if os.path.exists(_target):
            _env_file = _target
            break
        _curr = os.path.dirname(_curr)
load_dotenv(_env_file)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Maximum points returned per scroll() call — Qdrant hard-caps at 10 000
_SCROLL_BATCH_LIMIT: int = 256

# Default LLM models for test generation
_DEFAULT_TEST_MODEL: str = os.getenv("GROQ_TEST_MODEL") or os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
_DEFAULT_GEMINI_MODEL: str = os.getenv("GEMINI_TEST_MODEL") or "gemini-3.5-flash"
_DEFAULT_VERIFIER_MODEL: str = os.getenv("VERIFIER_MODEL") or _DEFAULT_GEMINI_MODEL

_STANDARD_ASSERTION_REASON_OPTIONS = [
    {"label": "A", "text": "Both Assertion and Reason are true, and Reason is the correct explanation of Assertion."},
    {"label": "B", "text": "Both Assertion and Reason are true, but Reason is NOT the correct explanation of Assertion."},
    {"label": "C", "text": "Assertion is true, but Reason is false."},
    {"label": "D", "text": "Assertion is false, but Reason is true."},
]

# LLM generation parameters
_LLM_TEMPERATURE: float = 0.3
_LLM_MAX_TOKENS: int = 1500
_GEMINI_MAX_TOKENS: int = 24576


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 1 — Qdrant Full-Chapter Retrieval via Scroll Pagination
# ═══════════════════════════════════════════════════════════════════════════

def _build_chapter_filter(
    class_level: str,
    subject: str,
    chapter_number: str,
) -> models.Filter:
    """
    Build a Qdrant metadata filter that matches all chunks for a specific
    chapter.  Uses OR-logic for field name variants (``class`` vs
    ``class_name``) and case variants for the subject to tolerate
    inconsistent ingestion metadata.

    Args:
        class_level: e.g. ``"7"``
        subject:     e.g. ``"Science"``
        chapter_number: e.g. ``"1"`` or ``"01"``

    Returns:
        A ``models.Filter`` with three ``must`` conditions.
    """
    class_val = str(class_level)
    chapter_val = str(chapter_number)

    # Subject case variants for fault-tolerant matching
    subj_variants: List[str] = list(dict.fromkeys([
        subject,
        subject.lower(),
        subject.capitalize(),
        subject.upper(),
        subject.title(),
    ]))

    must_conditions: List[Any] = [
        # Condition 1 — class level (tolerate both field names)
        models.Filter(
            should=[
                models.FieldCondition(
                    key="class_name",
                    match=models.MatchValue(value=class_val),
                ),
                models.FieldCondition(
                    key="class",
                    match=models.MatchValue(value=class_val),
                ),
            ],
        ),
        # Condition 2 — subject (case-insensitive via multiple variants)
        models.Filter(
            should=[
                models.FieldCondition(
                    key="subject",
                    match=models.MatchValue(value=variant),
                )
                for variant in subj_variants
            ],
        ),
        # Condition 3 — chapter number
        models.Filter(
            should=[
                models.FieldCondition(
                    key="chapter",
                    match=models.MatchValue(value=chapter_val),
                ),
                # Some ingestion pipelines store it as an integer string "01"
                models.FieldCondition(
                    key="chapter",
                    match=models.MatchValue(value=chapter_val.lstrip("0") or "0"),
                ),
            ],
        ),
    ]

    return models.Filter(must=must_conditions)


def fetch_full_chapter_chunks(
    collection_name: str,
    class_level: str,
    subject: str,
    chapter_number: str,
) -> List[Dict[str, Any]]:
    """
    Retrieve **every** chunk belonging to a chapter from Qdrant using
    metadata-filtered scroll pagination.

    This deliberately avoids similarity search (``query_points`` /
    ``search``) so that the entire chapter content is returned without
    any ranking cut-off.

    Strategy:
        1. Build a strict metadata filter on (class_level, subject, chapter_number).
        2. Use ``client.scroll()`` with ``with_vectors=False`` to conserve
           bandwidth — we only need payloads.
        3. Paginate via the ``offset`` cursor returned by each scroll call
           until the cursor becomes ``None`` (all points consumed).

    Args:
        collection_name: Qdrant collection name.
        class_level:     Class / grade level, e.g. ``"7"``.
        subject:         Subject name, e.g. ``"Science"``.
        chapter_number:  Chapter number string, e.g. ``"1"``.

    Returns:
        A list of dicts, each containing:
            - ``text``: the chunk's textual content
            - ``section``: the chunk's hierarchical section breadcrumb
            - ``metadata``: the full payload dict

    Raises:
        ValueError: If the collection yields zero chunks for the filter.
    """
    client: QdrantClient = get_qdrant_client()
    scroll_filter: models.Filter = _build_chapter_filter(
        class_level, subject, chapter_number,
    )

    all_chunks: List[Dict[str, Any]] = []
    offset: Optional[str | int] = None  # initial offset — start from the beginning
    page_count: int = 0

    logger.info(
        "Fetching chapter chunks — collection=%s, class=%s, subject=%s, chapter=%s",
        collection_name, class_level, subject, chapter_number,
    )

    while True:
        page_count += 1

        # Qdrant scroll() returns (points, next_offset)
        points, next_offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=_SCROLL_BATCH_LIMIT,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload: Dict[str, Any] = point.payload or {}
            text = (
                payload.get("page_content")
                or payload.get("text")
                or payload.get("content")
                or ""
            )
            section = payload.get("section", "General")

            if text.strip():
                all_chunks.append({
                    "text": text.strip(),
                    "section": section,
                    "metadata": payload,
                })

        logger.info(
            "  scroll page %d: received %d points (running total: %d)",
            page_count, len(points), len(all_chunks),
        )

        # If next_offset is None, we have exhausted all matching points
        if next_offset is None:
            break

        offset = next_offset

    if not all_chunks:
        raise ValueError(
            f"No chunks found for class={class_level}, subject={subject}, "
            f"chapter={chapter_number} in collection '{collection_name}'.  "
            "Verify that the chapter has been ingested with correct metadata."
        )

    logger.info(
        "Chapter retrieval complete: %d chunks across %d scroll pages.",
        len(all_chunks), page_count,
    )

    return all_chunks


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 2 — Groq LLM Structured Test Generation
# ═══════════════════════════════════════════════════════════════════════════

def _group_chunks_by_section(
    chunks: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """
    Group chunk texts by their ``section`` breadcrumb so that the LLM
    prompt presents content in a logically organised manner.

    Returns:
        An ordered dict mapping ``section_name → [chunk_text, ...]``.
    """
    grouped: Dict[str, List[str]] = defaultdict(list)
    for chunk in chunks:
        section = chunk.get("section", "General")
        grouped[section].append(chunk["text"])
    return dict(grouped)


def _build_chapter_context(
    grouped_chunks: Dict[str, List[str]],
    max_chars: int = 100000,
) -> str:
    """
    Serialize grouped chunks into a single context string suitable for
    the LLM prompt.  Each section is headed by its breadcrumb.
    """
    parts: List[str] = []
    current_chars = 0
    for section, texts in grouped_chunks.items():
        section_header = f"--- SECTION: {section} ---\n"
        section_body = "\n\n".join(texts)
        if current_chars + len(section_header) + len(section_body) > max_chars:
            remaining = max(200, max_chars - current_chars - len(section_header))
            parts.append(section_header + section_body[:remaining] + "\n...")
            break
        parts.append(section_header + section_body + "\n")
        current_chars += len(section_header) + len(section_body) + 1
    return "\n".join(parts)


def _build_system_prompt() -> str:
    """
    Construct the system prompt that frames the LLM as a senior CBSE
    curriculum designer.  The prompt enforces JSON output structure,
    question type distribution, difficulty ratios, and pedagogical
    quality requirements.
    """
    return """You are a Senior Class 7 CBSE Science Curriculum Designer and Assessment Expert with 20+ years of experience creating standardised tests for the National Council of Educational Research and Training (NCERT).

YOUR TASK:
Generate a comprehensive, curriculum-aligned chapter test based ONLY on the textbook content provided below.  Do NOT invent facts or concepts that are absent from the provided content.

OUTPUT FORMAT — Respond with a single, valid JSON object that conforms EXACTLY to this structure:

{
  "class_level": "<string>",
  "subject": "<string>",
  "chapter_number": "<string>",
  "chapter_title": "<string — infer from the content>",
  "total_marks": <number — must equal the sum of all question marks>,
  "duration_minutes": <integer>,
  "questions": [
    {
      "question_number": <int, 1-indexed sequential>,
      "question_type": "<MCQ | FILL_IN_BLANKS | TRUE_FALSE | ASSERTION_REASON | SHORT_ANSWER_1 | SHORT_ANSWER_2 | LONG_ANSWER | CASE_STUDY>",
      "question_text": "<string>",
      "options": [{"label": "A", "text": "..."}, ...] | null,
      "correct_answer": "<string>",
      "marks": <number>,
      "negative_marks": <number, 0 if none>,
      "difficulty": "<EASY | MEDIUM | HARD>",
      "bloom_level": "<REMEMBER | UNDERSTAND | APPLY | ANALYZE | EVALUATE | CREATE>",
      "topic": "<specific sub-topic from the chapter>",
      "step_wise_marking": ["step 1...", "step 2..."] | null,
      "explanation": "<student-friendly explanation>",
      "sub_questions": [
        {
          "sub_question_number": <int>,
          "question_text": "<string>",
          "question_type": "<MCQ | SHORT_ANSWER_1>",
          "options": [...] | null,
          "correct_answer": "<string>",
          "marks": <number>,
          "explanation": "<string>"
        }
      ] | null
    }
  ]
}

QUESTION TYPE DISTRIBUTION (generate ALL of these):
  • 5  MCQ questions (1 mark each, negative_marks = 0.25)
  • 3  FILL_IN_BLANKS questions (1 mark each)
  • 3  TRUE_FALSE questions (1 mark each)
  • 2  ASSERTION_REASON questions (1 mark each, 4 options)
  • 3  SHORT_ANSWER_1 questions (2 marks each — answer in 1-2 sentences)
  • 3  SHORT_ANSWER_2 questions (3 marks each — answer in 3-5 sentences, must include step_wise_marking)
  • 2  LONG_ANSWER questions (5 marks each — detailed paragraph, must include step_wise_marking)
  • 1  CASE_STUDY question (4 marks total — passage + at least 4 sub-questions of 1 mark each)

  Total: 22 questions, total_marks = 42 (sum of all question marks)

DIFFICULTY DISTRIBUTION:
  • EASY   ≈ 30% of questions (about 6-7 questions)
  • MEDIUM ≈ 50% of questions (about 10-11 questions)
  • HARD   ≈ 20% of questions (about 4-5 questions)

BLOOM'S TAXONOMY:
  • REMEMBER / UNDERSTAND — primarily for MCQ, FILL_IN_BLANKS, TRUE_FALSE
  • APPLY / ANALYZE       — primarily for SHORT_ANSWER_1, SHORT_ANSWER_2, ASSERTION_REASON
  • EVALUATE / CREATE     — primarily for LONG_ANSWER, CASE_STUDY

QUALITY RULES:
  1. Every question MUST be traceable to specific content in the provided textbook material.
  2. MCQ distractors must be plausible but clearly incorrect.
  3. Explanations must be written for a 12-13 year old student — simple, clear, encouraging.
  4. step_wise_marking must be provided for SHORT_ANSWER_2 and LONG_ANSWER types.
  5. CASE_STUDY passage should be a real-world scenario connecting to chapter concepts.
  6. For ASSERTION_REASON: options must be:
       A: Both Assertion and Reason are true, and Reason is the correct explanation.
       B: Both Assertion and Reason are true, but Reason is NOT the correct explanation.
       C: Assertion is true but Reason is false.
       D: Assertion is false but Reason is true.
  7. Ensure questions cover ALL major sub-topics from the chapter — do NOT cluster around a single section.
  8. NON-REDUNDANCY: Avoid testing the exact same fact or definition across multiple questions. Every question MUST test a distinct concept or fact.
  9. Respond ONLY with the JSON object. No markdown, no code fences, no additional text."""


def _build_user_prompt(
    class_level: str,
    subject: str,
    chapter_number: str,
    chapter_context: str,
) -> str:
    """
    Build the user prompt containing chapter metadata and the full
    textbook content grouped by sections.
    """
    return (
        f"Generate a complete chapter test for:\n"
        f"  Class: {class_level}\n"
        f"  Subject: {subject}\n"
        f"  Chapter Number: {chapter_number}\n\n"
        f"TEXTBOOK CONTENT (grouped by sections):\n"
        f"{'=' * 60}\n"
        f"{chapter_context}\n"
        f"{'=' * 60}\n\n"
        f"Now generate the JSON test object following ALL the rules in your system instructions."
    )


def _extract_json_from_response(raw_text: str) -> dict:
    """
    Robustly extract a JSON object from the LLM's raw response text.

    Handles common LLM quirks:
      - Response wrapped in markdown code fences (```json ... ```)
      - Leading/trailing whitespace or newlines
      - BOM characters

    Args:
        raw_text: The raw string returned by the LLM.

    Returns:
        A parsed Python dict.

    Raises:
        ValueError: If no valid JSON object can be extracted.
    """
    text = raw_text.strip()

    # Strip BOM if present
    if text.startswith("\ufeff"):
        text = text[1:]

    # Strip markdown code fences
    if text.startswith("```"):
        # Remove opening fence (with optional language tag)
        first_newline = text.index("\n") if "\n" in text else 3
        text = text[first_newline + 1:]
        # Remove closing fence
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3].rstrip()

    # Attempt direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: find the first { ... last } substring
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace: last_brace + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(
        "Failed to extract valid JSON from LLM response.  "
        f"Response preview (first 500 chars): {raw_text[:500]}"
    )


def _call_gemini_json(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    max_tokens: int = _GEMINI_MAX_TOKENS,
    temperature: float = _LLM_TEMPERATURE,
) -> dict:
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("GEMINI_API_KEY is not set.")

    chosen_model = model or _DEFAULT_GEMINI_MODEL
    if chosen_model.startswith("models/"):
        chosen_model = chosen_model[len("models/"):]

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent?key={gemini_key}"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "response_mime_type": "application/json",
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingBudget": 512},
        },
    }

    start = time.time()
    try:
        resp = requests.post(url, json=payload, timeout=120)
    except Exception as exc:
        raise RuntimeError(f"Gemini connection error: {exc}") from exc

    if resp.status_code != 200:
        err_body = resp.text
        if resp.status_code in (404, 503) and chosen_model != "gemini-3.8-flash":
            fallback = "gemini-3.8-flash"
            logger.warning(
                "Gemini model '%s' failed (HTTP %d); trying fallback '%s'...",
                chosen_model, resp.status_code, fallback,
            )
            return _call_gemini_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=fallback,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        raise RuntimeError(f"Gemini API call failed (HTTP {resp.status_code}): {err_body}")

    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("Gemini (%s) responded in %d ms.", chosen_model, elapsed_ms)

    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError("Gemini returned no candidates in response.")

    parts = candidates[0].get("content", {}).get("parts", [])
    if not parts or "text" not in parts[0]:
        raise ValueError("Gemini returned empty candidate content.")

    raw_content = parts[0]["text"].strip()
    return _extract_json_from_response(raw_content)


def _call_groq_json(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    max_tokens: int = _LLM_MAX_TOKENS,
    temperature: float = _LLM_TEMPERATURE,
) -> dict:
    groq = get_groq_client()
    chosen_model = model or _DEFAULT_TEST_MODEL

    start = time.time()
    try:
        completion = groq.chat.completions.create(
            model=chosen_model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception as exc:
        err_str = str(exc)
        if "json_validate_failed" in err_str or "Failed to validate JSON" in err_str:
            logger.warning("Groq strict JSON validation failed; retrying without response_format flag...")
            completion = groq.chat.completions.create(
                model=chosen_model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        elif "model_not_found" in err_str and chosen_model != _DEFAULT_TEST_MODEL:
            logger.warning("Model '%s' not found; falling back to default '%s'...", chosen_model, _DEFAULT_TEST_MODEL)
            return _call_groq_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=_DEFAULT_TEST_MODEL,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        else:
            raise RuntimeError(f"Groq API call failed for model '{chosen_model}': {exc}") from exc

    elapsed_ms = int((time.time() - start) * 1000)
    logger.info("Groq (%s) responded in %d ms.", chosen_model, elapsed_ms)

    raw_content = (completion.choices[0].message.content or "").strip()
    if not raw_content:
        raise ValueError("Groq returned an empty response — no content generated.")

    return _extract_json_from_response(raw_content)


def _call_llm_json(
    system_prompt: str,
    user_prompt: str,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> dict:
    gemini_key = os.getenv("GEMINI_API_KEY")
    is_groq = model and any(tag in model.lower() for tag in ("openai/", "groq", "qwen", "llama"))

    if gemini_key and not is_groq:
        try:
            return _call_gemini_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=model,
                max_tokens=max_tokens or _GEMINI_MAX_TOKENS,
            )
        except Exception as gem_err:
            logger.warning("Gemini call failed (%s); falling back to Groq...", gem_err)
            return _call_groq_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=_DEFAULT_TEST_MODEL,
                max_tokens=min(max_tokens or _LLM_MAX_TOKENS, _LLM_MAX_TOKENS),
            )
    return _call_groq_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=model or _DEFAULT_TEST_MODEL,
        max_tokens=min(max_tokens or _LLM_MAX_TOKENS, _LLM_MAX_TOKENS),
    )


def _call_gemini_for_test(
    chapter_context: str,
    class_level: str,
    subject: str,
    chapter_number: str,
    model: Optional[str] = None,
) -> dict:
    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(class_level, subject, chapter_number, chapter_context)
    return _call_gemini_json(system_prompt, user_prompt, model=model, max_tokens=_GEMINI_MAX_TOKENS)


def _call_groq_for_test(
    chapter_context: str,
    class_level: str,
    subject: str,
    chapter_number: str,
    model: Optional[str] = None,
) -> dict:
    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(class_level, subject, chapter_number, chapter_context)
    return _call_groq_json(system_prompt, user_prompt, model=model, max_tokens=_LLM_MAX_TOKENS)


# ═══════════════════════════════════════════════════════════════════════════
# VERIFICATION & REPAIR NODES (STANDALONE)
# ═══════════════════════════════════════════════════════════════════════════

def _format_questions_for_verification(questions: List[Dict[str, Any]]) -> str:
    """Format question list into a compact string representation for batch verification."""
    lines: List[str] = []
    for q in questions:
        q_num = q.get("question_number")
        q_type = q.get("question_type")
        q_text = q.get("question_text", "")
        options = q.get("options")
        opts_str = ""
        if options and isinstance(options, list):
            opts_str = " | Options: " + ", ".join(
                f"{opt.get('label')}: {opt.get('text')}"
                for opt in options if isinstance(opt, dict)
            )
        ans = q.get("correct_answer")
        expl = q.get("explanation", "")
        bloom = q.get("bloom_level", "")
        steps = q.get("step_wise_marking")
        steps_str = ""
        if steps and isinstance(steps, list):
            steps_str = " | StepMarking: " + "; ".join(str(s) for s in steps)
        sub_str = ""
        if q.get("sub_questions"):
            sub_str = " | SubQuestions: " + "; ".join(
                f"sq{sq.get('sub_question_number')}: {sq.get('question_text')} -> Answer: {sq.get('correct_answer')}"
                for sq in q["sub_questions"] if isinstance(sq, dict)
            )
        lines.append(
            f"Q{q_num} [{q_type}] ({q.get('marks')}m, Bloom: {bloom}): {q_text}{opts_str} | Given Answer: {ans} | Explanation: {expl}{steps_str}{sub_str}"
        )
    return "\n\n".join(lines)


def verify_questions_batch(
    questions: List[Dict[str, Any]],
    chapter_context: str,
    model: Optional[str] = None,
) -> List[VerificationItem]:
    """
    Batched assessment verifier node.
    Performs one LLM call checking (a) answer key correctness, (b) textbook support and factual presence,
    (c) ASSERTION_REASON logic, (d) unprovable negative questions, (e) marking scheme alignment,
    and (f) Bloom's cognitive level alignment.
    """
    if not questions:
        return []

    chosen_model = os.getenv("VERIFIER_MODEL") or model or _DEFAULT_VERIFIER_MODEL
    logger.info("Running batched verification on %d questions with model=%s...", len(questions), chosen_model)

    system_prompt = (
        "You are a rigorous CBSE Assessment Quality Verifier.\n"
        "Verify each question in the test paper against the provided chapter textbook content.\n\n"
        "MANDATORY CRITERIA FOR EVERY QUESTION:\n"
        "1. (a) Answer Key Correctness: Is the specified correct_answer factually, scientifically, and logically accurate?\n"
        "2. (b) Textbook Support & Factual Accuracy: Are all facts in the question and answer directly and unmistakably present in the provided chapter text? Flag any facts or claims not present in the chapter text.\n"
        "3. (c) ASSERTION_REASON Logic:\n"
        "   Options must strictly correspond to:\n"
        "     A: Both Assertion and Reason are true, and Reason is the correct explanation of Assertion.\n"
        "     B: Both Assertion and Reason are true, but Reason is NOT the correct explanation of Assertion.\n"
        "     C: Assertion is true, but Reason is false.\n"
        "     D: Assertion is false, but Reason is true.\n"
        "   The correct_answer must strictly match this logic (e.g. if Reason is true but not an explanation, it MUST be B).\n"
        "4. (d) Verifiability: Reject questions like 'Which of the following is NOT mentioned in the text?' where the negative cannot be verified factually from the chapter.\n"
        "5. (e) Marking Scheme Alignment: For questions with step_wise_marking, does the marking scheme strictly align with and cover the points in the model answer/correct_answer? Flag if step_wise_marking is missing, contradictory, or mismatches the answer.\n"
        "6. (f) Bloom's Taxonomy Level Alignment: Does the bloom_level match the cognitive action verb of the question?\n"
        "   - describe, explain, illustrate, classify -> UNDERSTAND\n"
        "   - state, name, define, list, recall, identify -> REMEMBER\n"
        "   - calculate, solve, apply, demonstrate -> APPLY\n"
        "   - compare, contrast, distinguish, analyze -> ANALYZE\n"
        "   - evaluate, justify, assess -> EVALUATE\n"
        "   - create, design, construct, formulate -> CREATE\n"
        "   If mismatched, provide the correct level in corrected_bloom_level.\n\n"
        "OUTPUT FORMAT — Respond ONLY with a JSON object conforming to this schema:\n"
        "{\n"
        '  "results": [\n'
        "    {\n"
        '      "question_number": <int>,\n'
        '      "verdict": "pass" | "fail",\n'
        '      "issue": "<concise description of issue if fail, else empty string>",\n'
        '      "corrected_answer": "<corrected answer string/label if factually clear, else null>",\n'
        '      "corrected_bloom_level": "<REMEMBER | UNDERSTAND | APPLY | ANALYZE | EVALUATE | CREATE | null>"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    formatted_questions = _format_questions_for_verification(questions)
    user_prompt = (
        f"TEXTBOOK CONTENT:\n{'=' * 60}\n{chapter_context}\n{'=' * 60}\n\n"
        f"QUESTIONS TO VERIFY:\n{formatted_questions}\n\n"
        "Evaluate every question now and return the JSON results array."
    )

    raw_json = _call_llm_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=chosen_model,
        max_tokens=8192,
    )

    results_raw = raw_json.get("results") if isinstance(raw_json, dict) else raw_json
    if not isinstance(results_raw, list):
        for val in (raw_json.values() if isinstance(raw_json, dict) else []):
            if isinstance(val, list):
                results_raw = val
                break

    items: List[VerificationItem] = []
    for raw_item in (results_raw or []):
        if isinstance(raw_item, dict):
            try:
                verdict_str = str(raw_item.get("verdict", "pass")).lower().strip()
                if verdict_str not in ("pass", "fail"):
                    verdict_str = "pass"
                raw_item["verdict"] = verdict_str
                items.append(VerificationItem.model_validate(raw_item))
            except Exception as parse_err:
                logger.warning("Could not parse verification item %s: %s", raw_item, parse_err)

    logger.info("Verification complete: %d items processed.", len(items))
    return items


def regenerate_failed_questions(
    failed_questions: List[Dict[str, Any]],
    issues: Dict[int, str],
    chapter_context: str,
    class_level: str,
    subject: str,
    chapter_number: str,
    model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Regenerate only the specific failed questions in a single batched LLM call,
    addressing the logged verification issues while maintaining question type and marks.
    """
    if not failed_questions:
        return []

    logger.info("Regenerating %d failed questions in batch...", len(failed_questions))

    system_prompt = (
        "You are a Senior CBSE Curriculum Designer. You are regenerating specific replacement questions "
        "for a test paper that failed verification. Each replacement question must be completely accurate, "
        "strictly supported by the provided textbook content, and must fix the identified issue.\n\n"
        "OUTPUT FORMAT — Respond ONLY with a JSON object:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question_number": <int matching original>,\n'
        '      "question_type": "<same question_type>",\n'
        '      "question_text": "<string>",\n'
        '      "options": [{"label": "A", "text": "..."}, ...] | null,\n'
        '      "correct_answer": "<string>",\n'
        '      "marks": <number matching original>,\n'
        '      "negative_marks": <number>,\n'
        '      "difficulty": "EASY" | "MEDIUM" | "HARD",\n'
        '      "bloom_level": "REMEMBER" | "UNDERSTAND" | "APPLY" | "ANALYZE" | "EVALUATE" | "CREATE",\n'
        '      "topic": "<string>",\n'
        '      "step_wise_marking": [...] | null,\n'
        '      "explanation": "<string>",\n'
        '      "sub_questions": [...] | null\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    req_details = []
    for q in failed_questions:
        q_num = q.get("question_number")
        q_type = q.get("question_type")
        q_marks = q.get("marks")
        issue = issues.get(q_num, "Factual inaccuracy or lack of textbook support")
        req_details.append(
            f"- Question #{q_num}: type={q_type}, marks={q_marks}. Previous failure reason: {issue}. "
            f"Generate a brand new, valid {q_type} question based on chapter text."
        )

    user_prompt = (
        f"TEXTBOOK CONTENT:\n{'=' * 60}\n{chapter_context}\n{'=' * 60}\n\n"
        f"REPLACE THESE SPECIFIC QUESTIONS:\n" + "\n".join(req_details) + "\n\n"
        "Generate the replacement questions in the requested JSON structure."
    )

    raw_json = _call_llm_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        model=model,
        max_tokens=8192,
    )

    new_questions = raw_json.get("questions", []) if isinstance(raw_json, dict) else []
    return [q for q in new_questions if isinstance(q, dict)]


def repair_and_verify_test(
    questions: List[Dict[str, Any]],
    chapter_context: str,
    class_level: str,
    subject: str,
    chapter_number: str,
    model: Optional[str] = None,
    max_rounds: int = 2,
) -> Tuple[List[Dict[str, Any]], VerificationInfo]:
    """
    Executes the repair loop across test questions:
      - Round 1: Verify all questions in batch.
      - Apply corrected_answer for fixable failures.
      - Regenerate unfixable failed questions in batch.
      - Round 2: Re-verify only the regenerated questions.
      - Drop any questions still failing after max_rounds.
      - Log every failure (question_number, issue, round).
    """
    total_checked = len(questions)
    corrected_count = 0
    regenerated_count = 0
    dropped_count = 0

    q_map: Dict[int, Dict[str, Any]] = {
        q["question_number"]: q for q in questions if "question_number" in q
    }

    # Round 1 Verification
    verifications_r1 = verify_questions_batch(questions, chapter_context, model=model)
    v_map = {v.question_number: v for v in verifications_r1}

    unfixable_failed: List[Dict[str, Any]] = []
    issues_map: Dict[int, str] = {}

    valid_blooms = {"REMEMBER", "UNDERSTAND", "APPLY", "ANALYZE", "EVALUATE", "CREATE"}

    for q_num, q in list(q_map.items()):
        v = v_map.get(q_num)
        if not v:
            continue

        # Apply corrected_bloom_level if provided
        if v.corrected_bloom_level:
            norm_bloom = str(v.corrected_bloom_level).strip().upper()
            if norm_bloom in valid_blooms and q.get("bloom_level") != norm_bloom:
                logger.info("Verification: Corrected Q%d bloom_level from '%s' to '%s'", q_num, q.get("bloom_level"), norm_bloom)
                q["bloom_level"] = norm_bloom

        if v.verdict != "fail":
            continue

        issue_desc = v.issue or "Failed verification check"
        logger.warning(
            "Verification FAIL Q%d (Round 1): issue='%s', corrected_answer='%s', corrected_bloom='%s'",
            q_num, issue_desc, v.corrected_answer, v.corrected_bloom_level,
        )

        if v.corrected_answer:
            q["correct_answer"] = v.corrected_answer
            corrected_count += 1
            logger.info("Verification: Corrected Q%d answer to '%s' (Issue: %s)", q_num, v.corrected_answer, issue_desc)
        elif v.corrected_bloom_level and not any(k in issue_desc.lower() for k in ("fact", "answer", "support", "not present")):
            corrected_count += 1
            logger.info("Verification: Corrected Q%d via bloom level adjustment", q_num)
        else:
            unfixable_failed.append(q)
            issues_map[q_num] = issue_desc

    # Regeneration & Round 2 (if any failed unfixable)
    if unfixable_failed and max_rounds >= 2:
        regenerated_count += len(unfixable_failed)
        logger.info("Regenerating %d unfixable failed questions...", len(unfixable_failed))

        replacements = regenerate_failed_questions(
            failed_questions=unfixable_failed,
            issues=issues_map,
            chapter_context=chapter_context,
            class_level=class_level,
            subject=subject,
            chapter_number=chapter_number,
            model=model,
        )

        rep_map = {r["question_number"]: r for r in replacements if "question_number" in r}

        recheck_list: List[Dict[str, Any]] = []
        for orig_q in unfixable_failed:
            orig_num = orig_q["question_number"]
            if orig_num in rep_map:
                q_map[orig_num] = rep_map[orig_num]
                recheck_list.append(rep_map[orig_num])
            else:
                logger.error("Verification FAIL Q%d (Round 2): Replacement missing. Dropping question.", orig_num)
                q_map.pop(orig_num, None)
                dropped_count += 1

        if recheck_list:
            verifications_r2 = verify_questions_batch(recheck_list, chapter_context, model=model)
            r2_map = {v.question_number: v for v in verifications_r2}

            for rq in recheck_list:
                rq_num = rq["question_number"]
                v2 = r2_map.get(rq_num)
                if not v2:
                    continue

                if v2.corrected_bloom_level:
                    norm_bloom2 = str(v2.corrected_bloom_level).strip().upper()
                    if norm_bloom2 in valid_blooms and rq.get("bloom_level") != norm_bloom2:
                        logger.info("Verification: Corrected regenerated Q%d bloom_level to '%s'", rq_num, norm_bloom2)
                        rq["bloom_level"] = norm_bloom2

                if v2.verdict == "fail":
                    issue_r2 = v2.issue or "Regenerated question failed verification"
                    logger.warning("Verification FAIL Q%d (Round 2): issue='%s'", rq_num, issue_r2)
                    if v2.corrected_answer:
                        rq["correct_answer"] = v2.corrected_answer
                        corrected_count += 1
                        logger.info("Verification: Corrected regenerated Q%d answer to '%s'", rq_num, v2.corrected_answer)
                    elif v2.corrected_bloom_level and not any(k in issue_r2.lower() for k in ("fact", "answer", "support", "not present")):
                        corrected_count += 1
                        logger.info("Verification: Corrected regenerated Q%d via bloom level adjustment", rq_num)
                    else:
                        logger.error("Verification FAIL Q%d (Final Round 2): %s. Dropping question.", rq_num, issue_r2)
                        q_map.pop(rq_num, None)
                        dropped_count += 1
    elif unfixable_failed:
        for fq in unfixable_failed:
            fq_num = fq["question_number"]
            logger.error("Verification FAIL Q%d (Round 1 final): %s. Dropping question.", fq_num, issues_map.get(fq_num))
            q_map.pop(fq_num, None)
            dropped_count += 1

    final_questions = list(q_map.values())
    summary = VerificationInfo(
        checked=total_checked,
        corrected=corrected_count,
        regenerated=regenerated_count,
        dropped=dropped_count,
    )
    logger.info(
        "Verification audit summary: checked=%d, corrected=%d, regenerated=%d, dropped=%d",
        summary.checked, summary.corrected, summary.regenerated, summary.dropped,
    )
    return final_questions, summary


def post_process_test_data(
    raw_test: Dict[str, Any],
    verification_info: Optional[VerificationInfo] = None,
) -> Dict[str, Any]:
    """
    Deterministic post-processing pass in plain Python (no LLM):
      1. Renumbers questions sequentially 1..N.
      2. Recomputes total_marks from question marks (including case study sub-questions).
      3. Computes duration_minutes based on question types and marks (rounded to nearest 5 min).
      4. Normalizes negative_marks: consistent 0.25 for MCQ and ASSERTION_REASON, 0 for others.
      5. Normalizes TRUE_FALSE casing and ensures Assertion-Reason options.
      6. Attaches verification summary metadata.
    """
    questions = raw_test.get("questions", [])
    if not isinstance(questions, list):
        return raw_test

    computed_total = 0.0
    raw_minutes = 0.0

    # 1. Renumber sequentially and clean up question fields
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

    return raw_test


# ═══════════════════════════════════════════════════════════════════════════
# PUBLIC API — Generate Chapter Test (end-to-end)
# ═══════════════════════════════════════════════════════════════════════════

def generate_chapter_test(
    collection_name: str,
    class_level: str,
    subject: str,
    chapter_number: str,
    model: Optional[str] = None,
) -> ChapterTestResponse:
    """
    End-to-end chapter test generation pipeline.

    Steps:
        1. Fetch 100% of chapter chunks from Qdrant via scroll pagination.
        2. Group chunks by sub-topic / section.
        3. Build a structured prompt and call LLM (Gemini with Groq fallback).
        4. Run batched verification pass and repair loop.
        5. Deterministic post-processing (duration, negative marks, renumbering).
        6. Parse and validate through Pydantic v2.
    """
    logger.info("=" * 70)
    logger.info(
        "TEST GENERATION START — class=%s, subject=%s, chapter=%s, collection=%s",
        class_level, subject, chapter_number, collection_name,
    )

    # Phase 1: Full-chapter retrieval
    chunks = fetch_full_chapter_chunks(
        collection_name=collection_name,
        class_level=class_level,
        subject=subject,
        chapter_number=chapter_number,
    )
    logger.info("Retrieved %d chunks from Qdrant.", len(chunks))

    # Group and build context
    grouped = _group_chunks_by_section(chunks)
    chapter_context = _build_chapter_context(grouped)
    logger.info(
        "Chapter context built: %d sections, %d characters.",
        len(grouped), len(chapter_context),
    )

    # Phase 2: LLM generation
    gemini_key = os.getenv("GEMINI_API_KEY")
    is_groq_requested = model and any(
        tag in model.lower() for tag in ("openai/", "groq", "qwen", "llama")
    )

    if gemini_key and not is_groq_requested:
        try:
            logger.info("Using Gemini as primary test generation provider...")
            raw_json = _call_gemini_for_test(
                chapter_context=chapter_context,
                class_level=class_level,
                subject=subject,
                chapter_number=chapter_number,
                model=model,
            )
        except Exception as gemini_err:
            logger.warning("Gemini generation failed: %s. Falling back to Groq...", gemini_err)
            raw_json = _call_groq_for_test(
                chapter_context=_build_chapter_context(grouped, max_chars=15000),
                class_level=class_level,
                subject=subject,
                chapter_number=chapter_number,
                model=_DEFAULT_TEST_MODEL,
            )
    else:
        raw_json = _call_groq_for_test(
            chapter_context=_build_chapter_context(grouped, max_chars=15000),
            class_level=class_level,
            subject=subject,
            chapter_number=chapter_number,
            model=model,
        )

    # Phase 3: Post-generation Verification & Repair Loop
    questions_list = raw_json.get("questions", [])
    if questions_list and isinstance(questions_list, list):
        verified_questions, v_summary = repair_and_verify_test(
            questions=questions_list,
            chapter_context=chapter_context,
            class_level=class_level,
            subject=subject,
            chapter_number=chapter_number,
            model=model,
            max_rounds=2,
        )
        raw_json["questions"] = verified_questions
    else:
        v_summary = VerificationInfo()

    # Phase 4: Deterministic Post-Processing
    raw_json = post_process_test_data(raw_json, verification_info=v_summary)

    # Phase 5: Pydantic validation
    try:
        test_response = ChapterTestResponse.model_validate(raw_json)
    except Exception as validation_err:
        logger.error(
            "Pydantic validation failed on LLM output: %s", validation_err,
        )
        logger.debug("Raw LLM JSON: %s", json.dumps(raw_json, indent=2)[:3000])
        raise ValueError(
            f"LLM generated structurally invalid test data: {validation_err}"
        ) from validation_err

    logger.info(
        "TEST GENERATION COMPLETE — %d questions, %s total marks, duration %d min.",
        len(test_response.questions),
        test_response.total_marks,
        test_response.duration_minutes,
    )
    logger.info("=" * 70)

    return test_response


def generate_chapter_test_from_request(
    request: GenerateTestRequest,
) -> ChapterTestResponse:
    """
    Convenience wrapper that accepts a ``GenerateTestRequest`` Pydantic
    model and delegates to ``generate_chapter_test()``.
    """
    return generate_chapter_test(
        collection_name=request.collection_name,
        class_level=request.class_level,
        subject=request.subject,
        chapter_number=request.chapter_number,
        model=request.model,
    )
