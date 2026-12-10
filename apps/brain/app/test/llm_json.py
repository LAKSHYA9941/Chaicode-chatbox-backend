"""LLM JSON call helpers (Gemini primary with Groq fallback) and JSON extraction."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

import requests
from dotenv import find_dotenv, load_dotenv

from app.rag import get_groq_client
from app.test.prompts import _build_system_prompt, _build_user_prompt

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

# Default LLM models for test generation
_DEFAULT_TEST_MODEL: str = os.getenv("GROQ_TEST_MODEL") or os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
_DEFAULT_GEMINI_MODEL: str = os.getenv("GEMINI_TEST_MODEL") or "gemini-3.5-flash"
_DEFAULT_VERIFIER_MODEL: str = os.getenv("VERIFIER_MODEL") or _DEFAULT_GEMINI_MODEL

# LLM generation parameters
_LLM_TEMPERATURE: float = 0.3
_LLM_MAX_TOKENS: int = 1500
_GEMINI_MAX_TOKENS: int = 24576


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
        if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)) and chosen_model != "gemini-2.5-flash":
            fallback = "gemini-2.5-flash"
            logger.warning(
                "Gemini model '%s' connection/timeout error (%s); trying fallback '%s'...",
                chosen_model, exc, fallback,
            )
            return _call_gemini_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                model=fallback,
                max_tokens=max_tokens,
                temperature=temperature,
            )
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
            if len(user_prompt) > 14000:
                logger.warning("Prompt truncated from %d to 14000 chars for Groq fallback.", len(user_prompt))
            safe_prompt = user_prompt[:14000] if len(user_prompt) > 14000 else user_prompt
            return _call_groq_json(
                system_prompt=system_prompt,
                user_prompt=safe_prompt,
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
