"""Context grouping, serialization, and question-scoped slicing helpers."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List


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


def _slice_context_for_questions(
    questions: List[Dict[str, Any]],
    chapter_context: str,
    max_chars: int = 12000,
) -> str:
    """
    When regenerating or re-verifying a small subset of questions, select
    relevant section(s) based on question topic/text instead of sending
    the entire 30k+ character chapter context.
    """
    if len(chapter_context) <= max_chars or not questions:
        return chapter_context

    # Gather search keywords from question topics and text
    keywords = set()
    for q in questions:
        topic = str(q.get("topic") or "").lower()
        for word in re.findall(r"\w{4,}", topic):
            keywords.add(word)
        q_text = str(q.get("question_text") or "").lower()
        for word in re.findall(r"\w{5,}", q_text):
            keywords.add(word)

    # Split chapter_context by sections ("--- SECTION: ... ---")
    sections = re.split(r"(?=--- SECTION: )", chapter_context)
    if not sections or len(sections) <= 1:
        return chapter_context[:max_chars]

    # Score each section by keyword matches
    scored_sections = []
    for sec in sections:
        sec_lower = sec.lower()
        score = sum(1 for kw in keywords if kw in sec_lower)
        scored_sections.append((score, sec))

    # Sort descending by relevance score
    scored_sections.sort(key=lambda x: x[0], reverse=True)

    selected: List[str] = []
    total_len = 0
    for _, sec in scored_sections:
        if total_len + len(sec) > max_chars and selected:
            break
        selected.append(sec)
        total_len += len(sec)

    scoped = "\n".join(selected).strip()
    return scoped if scoped else chapter_context[:max_chars]
