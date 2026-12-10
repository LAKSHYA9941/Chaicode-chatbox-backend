"""
Thin backward-compatibility re-export shim for chapter test generation.

The implementation now lives under ``app.test``:
  - ``app.test.retrieval``
  - ``app.test.context``
  - ``app.test.prompts``
  - ``app.test.llm_json``
  - ``app.test.verification``
  - ``app.test.postprocess``
  - ``app.test.pipeline``
"""

from app.test.context import (
    _build_chapter_context,
    _group_chunks_by_section,
    _slice_context_for_questions,
)
from app.test.llm_json import (
    _DEFAULT_GEMINI_MODEL,
    _DEFAULT_TEST_MODEL,
    _DEFAULT_VERIFIER_MODEL,
    _GEMINI_MAX_TOKENS,
    _LLM_MAX_TOKENS,
    _LLM_TEMPERATURE,
    _call_gemini_for_test,
    _call_gemini_json,
    _call_groq_for_test,
    _call_groq_json,
    _call_llm_json,
    _extract_json_from_response,
)
from app.test.pipeline import (
    generate_chapter_test,
    generate_chapter_test_from_request,
)
from app.test.postprocess import (
    _STANDARD_ASSERTION_REASON_OPTIONS,
    _clean_chapter_title,
    post_process_test_data,
)
from app.test.prompts import (
    _build_system_prompt,
    _build_user_prompt,
)
from app.test.retrieval import (
    _SCROLL_BATCH_LIMIT,
    _build_chapter_filter,
    fetch_full_chapter_chunks,
)
from app.test.verification import (
    _format_questions_for_verification,
    regenerate_failed_questions,
    repair_and_verify_test,
    verify_questions_batch,
)

__all__ = [
    "_SCROLL_BATCH_LIMIT",
    "_DEFAULT_TEST_MODEL",
    "_DEFAULT_GEMINI_MODEL",
    "_DEFAULT_VERIFIER_MODEL",
    "_STANDARD_ASSERTION_REASON_OPTIONS",
    "_LLM_TEMPERATURE",
    "_LLM_MAX_TOKENS",
    "_GEMINI_MAX_TOKENS",
    "_build_chapter_filter",
    "fetch_full_chapter_chunks",
    "_group_chunks_by_section",
    "_build_chapter_context",
    "_slice_context_for_questions",
    "_build_system_prompt",
    "_build_user_prompt",
    "_extract_json_from_response",
    "_call_gemini_json",
    "_call_groq_json",
    "_call_llm_json",
    "_call_gemini_for_test",
    "_call_groq_for_test",
    "_format_questions_for_verification",
    "verify_questions_batch",
    "regenerate_failed_questions",
    "repair_and_verify_test",
    "_clean_chapter_title",
    "post_process_test_data",
    "generate_chapter_test",
    "generate_chapter_test_from_request",
]
