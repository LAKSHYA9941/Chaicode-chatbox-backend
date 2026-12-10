"""Qdrant full-chapter retrieval helpers for chapter test generation."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.rag import get_qdrant_client

logger = logging.getLogger(__name__)

# Maximum points returned per scroll() call — Qdrant hard-caps at 10 000
_SCROLL_BATCH_LIMIT: int = 256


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
