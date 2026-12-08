"""
Exam Answer Evaluator for SYNAPSE AI
====================================
Evaluates a student's written exam answer against uploaded notes, an optional
reference/marking scheme, and a configurable rubric.
- Recognizes valid alternative explanations (does not penalize paraphrasing).
- Returns strengths, missing_points, incorrect_statements, suggested_improvements,
  criteria breakdown, and an indicative non-official score.
"""

import json
import uuid
from typing import Any, Dict, List, Optional

import db


DEFAULT_RUBRIC = {
    "conceptual_correctness": 30,
    "important_points": 25,
    "explanation_quality": 20,
    "structure_presentation": 15,
    "missing_concepts": 10,
}


def normalize_rubric(raw_rubric: Optional[Dict[str, Any]]) -> Dict[str, int]:
    """Normalize custom rubric weights to positive integers summing cleanly."""
    if not isinstance(raw_rubric, dict) or not raw_rubric:
        return dict(DEFAULT_RUBRIC)
    cleaned: Dict[str, int] = {}
    for k, default_v in DEFAULT_RUBRIC.items():
        try:
            v = int(raw_rubric.get(k, default_v))
            cleaned[k] = max(0, min(100, v))
        except (TypeError, ValueError):
            cleaned[k] = default_v
    if sum(cleaned.values()) <= 0:
        return dict(DEFAULT_RUBRIC)
    return cleaned


def evaluate_written_answer(
    subject_id: str,
    question_text: str,
    student_answer: str,
    context_str: str,
    sources: List[Dict[str, Any]],
    groq_fn,
    client,
    model: str,
    safe_parse_json_fn,
    reference_answer: str = "",
    rubric: Optional[Dict[str, Any]] = None,
    topic_label: str = "",
    max_score: float = 10.0,
    student_id: str = db.DEFAULT_STUDENT_ID,
) -> Dict[str, Any]:
    """Evaluate a written student answer with a configurable rubric and persist the result."""
    norm_rubric = normalize_rubric(rubric)
    max_pts = max(1.0, min(100.0, float(max_score or 10.0)))

    rubric_desc = ", ".join(f"{k.replace('_', ' ')}: {w}%" for k, w in norm_rubric.items())
    ref_block = f"\nReference / Marking Scheme:\n{reference_answer.strip()}\n" if reference_answer.strip() else ""

    sys_prompt = (
        "You are a fair, rigorous university engineering examiner.\n"
        f"Evaluate the student's written answer using this rubric ({rubric_desc}) out of {max_pts} total marks.\n"
        "Strict Evaluation Rules:\n"
        "1. Base technical accuracy on the uploaded course notes excerpts (and reference answer if provided).\n"
        "2. Do NOT penalize valid alternative explanations or different phrasing if the core concept is accurate.\n"
        "3. Identify exact strengths, missing key points, any incorrect statements, and concrete improvements.\n"
        "4. Explicitly treat the numeric score as an INDICATIVE estimate, never an official university grade.\n\n"
        "Output MUST be valid JSON with this exact schema:\n"
        "{\n"
        '  "strengths": ["..."],\n'
        '  "missing_points": ["..."],\n'
        '  "incorrect_statements": ["..."],\n'
        '  "suggested_improvements": ["..."],\n'
        '  "criteria_breakdown": {\n'
        '    "conceptual_correctness": {"score": 0, "comment": "..."},\n'
        '    "important_points": {"score": 0, "comment": "..."},\n'
        '    "explanation_quality": {"score": 0, "comment": "..."},\n'
        '    "structure_presentation": {"score": 0, "comment": "..."},\n'
        '    "missing_concepts": {"score": 0, "comment": "..."}\n'
        "  },\n"
        f'  "indicative_score": 0.0,\n'
        f'  "max_score": {max_pts}\n'
        "}"
    )

    user_msg = (
        f"Question: {question_text.strip()}\n"
        f"{ref_block}"
        f"\nUploaded Course Notes Context:\n{context_str or 'No uploaded notes matched directly.'}\n\n"
        f"Student's Written Answer:\n{student_answer.strip()}"
    )

    raw = groq_fn(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=1400,
        temperature=0.1,
        response_format={"type": "json_object"},
    )

    parsed = safe_parse_json_fn(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Invalid evaluation JSON returned by AI.")

    try:
        ind_score = round(max(0.0, min(max_pts, float(parsed.get("indicative_score", 0.0)))), 1)
    except (TypeError, ValueError):
        ind_score = 0.0

    result = {
        "strengths": [str(x) for x in (parsed.get("strengths") or [])],
        "missing_points": [str(x) for x in (parsed.get("missing_points") or [])],
        "incorrect_statements": [str(x) for x in (parsed.get("incorrect_statements") or [])],
        "suggested_improvements": [str(x) for x in (parsed.get("suggested_improvements") or [])],
        "criteria_breakdown": parsed.get("criteria_breakdown") or {},
        "indicative_score": ind_score,
        "max_score": max_pts,
        "rubric": norm_rubric,
        "sources": sources,
        "disclaimer": "Indicative AI rubric evaluation for self-assessment only — not official university marks.",
    }

    eval_id = f"eval_{uuid.uuid4().hex[:10]}"
    now = db.utc_now_iso()
    db.init_db()
    with db.get_conn() as conn:
        sid = db._ensure_student_in_conn(conn, student_id or db.DEFAULT_STUDENT_ID)
        conn.execute(
            """
            INSERT INTO answer_evaluations (
                id, student_id, subject_id, topic_label, question_text, student_answer,
                reference_answer, rubric_json, result_json, indicative_score, max_score, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_id,
                sid,
                subject_id,
                topic_label.strip(),
                question_text.strip(),
                student_answer.strip(),
                reference_answer.strip(),
                json.dumps(norm_rubric),
                json.dumps(result),
                ind_score,
                max_pts,
                now,
            ),
        )

    result["id"] = eval_id
    result["created_at"] = now
    return result


def get_evaluation_history(subject_id: str, limit: int = 15, student_id: Optional[str] = None) -> List[Dict[str, Any]]:
    db.init_db()
    with db.get_conn() as conn:
        if student_id:
            rows = conn.execute(
                "SELECT * FROM answer_evaluations WHERE subject_id = ? AND student_id = ? ORDER BY created_at DESC LIMIT ?",
                (subject_id, student_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM answer_evaluations WHERE subject_id = ? ORDER BY created_at DESC LIMIT ?",
                (subject_id, limit),
            ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["result"] = json.loads(d.pop("result_json", "{}"))
        except Exception:
            d["result"] = {}
        out.append(d)
    return out
