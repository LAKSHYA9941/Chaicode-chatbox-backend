"""Verification and repair loop helpers for generated chapter tests."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from app.test.context import _slice_context_for_questions
from app.test.llm_json import _DEFAULT_VERIFIER_MODEL, _call_llm_json
from app.test_schemas import VerificationInfo, VerificationItem

logger = logging.getLogger(__name__)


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
    t_v0 = time.time()
    verifications_r1 = verify_questions_batch(questions, chapter_context, model=model)
    verify_ms = int((time.time() - t_v0) * 1000)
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
    repair_ms = 0
    if unfixable_failed and max_rounds >= 2:
        t_r0 = time.time()
        regenerated_count += len(unfixable_failed)
        logger.info("Regenerating %d unfixable failed questions...", len(unfixable_failed))

        regen_context = _slice_context_for_questions(unfixable_failed, chapter_context, max_chars=12000)
        replacements = regenerate_failed_questions(
            failed_questions=unfixable_failed,
            issues=issues_map,
            chapter_context=regen_context,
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
            recheck_context = _slice_context_for_questions(recheck_list, chapter_context, max_chars=12000)
            verifications_r2 = verify_questions_batch(recheck_list, recheck_context, model=model)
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
        repair_ms = int((time.time() - t_r0) * 1000)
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
    return final_questions, summary, verify_ms, repair_ms
