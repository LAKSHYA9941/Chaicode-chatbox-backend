"""Lightweight query normalization for Hinglish, transliterated, and typo queries."""

from __future__ import annotations

import logging
import os
import re
from typing import Tuple

logger = logging.getLogger(__name__)

# Common Hinglish / Romanized Hindi & SMS shorthand tokens that indicate
# a query is not plain English even when written purely in ASCII.
_NON_PLAIN_ENGLISH_TOKENS = {
    "aage", "aata", "aati", "agar", "apna", "apne", "apni", "aur",
    "bacha", "banate", "banta", "bante", "banti", "batao", "bnate", "bnta", "bnti", "btao",
    "chahie", "chahiye", "chalta", "chalti", "cheez", "cheeze", "cheezein",
    "dale", "daale", "daalte", "dalte", "dekho", "din",
    "fayda",
    "garam",
    "h", "hai", "hain", "hawa", "ho", "hoga", "hogi", "honge", "hota", "hote", "hoti", "hua", "hui",
    "iska", "iske", "iski", "isliye", "isse",
    "jaise", "jati", "jaati", "jata", "jab", "jese",
    "k", "ka", "kab", "kaha", "kahan", "kaisa", "kaise", "kaisi", "kar", "karna", "karne", "karta", "karte", "karti", "kaun", "ke", "khana", "ki", "kitna", "kitne", "ko", "kr", "krna", "krte", "kya", "kyon", "kyu", "kyun",
    "lagta", "lagti", "lakdi", "lekin", "lgta", "liye", "lohe",
    "magar", "matlab", "mein", "mile", "milte", "mtlb",
    "na", "nahi", "nhi", "nikalta", "nikalte",
    "paani", "padta", "pani", "par", "pe", "plz", "pls",
    "raat", "rakh", "rakhe", "rok", "rokte",
    "sakta", "sakte", "sakti", "samjha", "samjhao", "samundar", "se", "skte", "smjhao",
    "thandi", "toh", "tum",
    "u", "ur", "usko",
    "wo", "woh",
    "ya", "yadi", "ye", "yeh",
    # Common student typos observed in science queries
    "breze", "chnage", "diffrence", "laterl", "miror", "oscilations", "papper", "pendulam", "peroid", "photosynthesiss",
}

NORMALIZE_SYSTEM_PROMPT = (
    "Rewrite the student's Hinglish, typo-filled, or transliterated question as one clear, "
    "plain-English standalone science question.\n"
    "Rules:\n"
    "- Keep all science terms and the student's exact intent.\n"
    "- Do NOT answer the question.\n"
    "- Do NOT add any facts.\n"
    'Return ONLY valid JSON: {"query": "<rewritten question>"}'
)


def is_plain_ascii_english(query: str) -> bool:
    """
    Return True when the query is plain ASCII English with at least 6 words
    and contains no obvious Hinglish/transliterated/typo markers.
    """
    text = (query or "").strip()
    if not text or not text.isascii():
        return False
    tokens = re.findall(r"[A-Za-z0-9']+", text)
    if len(tokens) < 6:
        return False
    lowered = {t.lower() for t in tokens}
    if lowered & _NON_PLAIN_ENGLISH_TOKENS:
        return False
    return True


def normalize_query(query: str) -> Tuple[str, str]:
    """
    Normalize a Hinglish/typo/transliterated query into plain English for retrieval.

    Returns:
        (normalized_query, status) where status is "skipped", "applied", or "failed".
    """
    if not query or not query.strip():
        return query, "skipped"

    if is_plain_ascii_english(query):
        return query, "skipped"

    try:
        from app.test.llm_json import _call_gemini_json, _call_llm_json

        explicit_model = os.getenv("QUERY_NORM_MODEL")
        fallback_model = os.getenv("QUERY_NORM_FALLBACK_MODEL", "openai/gpt-oss-20b")
        user_prompt = f"Question:\n{query.strip()}"

        if explicit_model:
            raw = _call_llm_json(
                system_prompt=NORMALIZE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=explicit_model,
                max_tokens=256,
            )
        elif os.getenv("GEMINI_API_KEY"):
            try:
                raw = _call_gemini_json(
                    system_prompt=NORMALIZE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    max_tokens=256,
                )
            except Exception as gem_err:
                logger.warning(
                    "Gemini query normalization failed (%s); falling back to %s.",
                    gem_err,
                    fallback_model,
                )
                raw = _call_llm_json(
                    system_prompt=NORMALIZE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    model=fallback_model,
                    max_tokens=256,
                )
        else:
            raw = _call_llm_json(
                system_prompt=NORMALIZE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=fallback_model,
                max_tokens=256,
            )

        rewritten = (raw.get("query") or "").strip() if isinstance(raw, dict) else ""
        if not rewritten:
            logger.warning("Query normalization returned empty query; failing open.")
            return query, "failed"
        return rewritten, "applied"
    except Exception as exc:
        logger.warning("Query normalization failed (%s); using original query.", exc)
        return query, "failed"
