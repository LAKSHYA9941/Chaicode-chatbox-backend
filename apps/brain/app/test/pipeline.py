"""End-to-end chapter test generation pipeline orchestration."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

from app.test.context import _build_chapter_context, _group_chunks_by_section
from app.test.llm_json import (
    _DEFAULT_GEMINI_MODEL,
    _DEFAULT_TEST_MODEL,
    _DEFAULT_VERIFIER_MODEL,
    _call_gemini_for_test,
    _call_groq_for_test,
)
from app.test.postprocess import post_process_test_data
from app.test.retrieval import fetch_full_chapter_chunks
from app.test.verification import repair_and_verify_test
from app.test_schemas import (
    ChapterTestResponse,
    GenerateTestRequest,
    TestLatencyBreakdown,
    TestMetaInfo,
    VerificationInfo,
)

logger = logging.getLogger(__name__)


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

    t_total_start = time.time()

    # Phase 1: Full-chapter retrieval
    t_fetch_start = time.time()
    chunks = fetch_full_chapter_chunks(
        collection_name=collection_name,
        class_level=class_level,
        subject=subject,
        chapter_number=chapter_number,
    )
    fetch_latency_ms = int((time.time() - t_fetch_start) * 1000)
    logger.info("Retrieved %d chunks from Qdrant in %d ms.", len(chunks), fetch_latency_ms)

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
    degraded = False
    generator_provider = "gemini"
    generator_model = model or _DEFAULT_GEMINI_MODEL

    t_gen_start = time.time()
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
            degraded = True
            generator_provider = "groq"
            generator_model = _DEFAULT_TEST_MODEL
            if len(chapter_context) > 15000:
                logger.warning("Chapter context truncated from %d to 15000 chars for Groq fallback.", len(chapter_context))
            raw_json = _call_groq_for_test(
                chapter_context=_build_chapter_context(grouped, max_chars=15000),
                class_level=class_level,
                subject=subject,
                chapter_number=chapter_number,
                model=_DEFAULT_TEST_MODEL,
            )
    else:
        generator_provider = "groq"
        generator_model = model or _DEFAULT_TEST_MODEL
        if len(chapter_context) > 15000:
            logger.warning("Chapter context truncated from %d to 15000 chars for Groq fallback.", len(chapter_context))
            degraded = True
        raw_json = _call_groq_for_test(
            chapter_context=_build_chapter_context(grouped, max_chars=15000),
            class_level=class_level,
            subject=subject,
            chapter_number=chapter_number,
            model=model,
        )
    generate_latency_ms = int((time.time() - t_gen_start) * 1000)

    # Verifier settings
    verifier_model = os.getenv("VERIFIER_MODEL") or model or _DEFAULT_VERIFIER_MODEL
    verifier_provider = "groq" if any(tag in verifier_model.lower() for tag in ("openai/", "groq", "qwen", "llama")) else "gemini"

    # Phase 3: Post-generation Verification & Repair Loop
    questions_list = raw_json.get("questions", [])
    if questions_list and isinstance(questions_list, list):
        verified_questions, v_summary, verify_latency_ms, repair_latency_ms = repair_and_verify_test(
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
        verify_latency_ms = 0
        repair_latency_ms = 0

    total_latency_ms = int((time.time() - t_total_start) * 1000)
    meta_info = TestMetaInfo(
        generator_provider=generator_provider,
        generator_model=generator_model,
        verifier_provider=verifier_provider,
        verifier_model=verifier_model,
        degraded=degraded,
        latency_ms=TestLatencyBreakdown(
            fetch=fetch_latency_ms,
            generate=generate_latency_ms,
            verify=verify_latency_ms,
            repair=repair_latency_ms,
            total=total_latency_ms,
        ),
    )

    # Phase 4: Deterministic Post-Processing
    raw_json = post_process_test_data(raw_json, verification_info=v_summary, meta_info=meta_info)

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
