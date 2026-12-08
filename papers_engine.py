"""
Previous Question Paper Intelligence Engine for SYNAPSE AI
==========================================================
- Extracts real questions from uploaded previous university exam papers (preserving page, year, paper).
- Categorizes questions against syllabus topics / outline with confidence scores.
- Flags low-confidence questions for manual review instead of guessing.
- Computes verified topic frequency backed strictly by uploaded papers and years.
- Identifies high-frequency syllabus topics not yet practised by the student.
- Never invents historical questions or predicts guaranteed exam questions.
"""

import hashlib
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import db


QUESTION_START_RE = re.compile(
    r"^(?:Q\.?\s*\d+[a-zA-Z]?[.)]?|\d+\s*[.)]|\([a-zA-Z]\)|[a-zA-Z]\))\s+(.+)$"
)
MARKS_RE = re.compile(r"[\[(]\s*(\d{1,2}\s*(?:marks?|m))\s*[\])]", re.IGNORECASE)


def extract_questions_from_pages(pages: List[Tuple[int, str]]) -> List[Dict[str, Any]]:
    """
    Extract real questions from (page_number, text) pairs.
    Preserves exact 1-based page number and optional mark weightings.
    """
    extracted: List[Dict[str, Any]] = []
    current_q: Optional[Dict[str, Any]] = None

    def flush_current():
        nonlocal current_q
        if current_q:
            txt = " ".join(current_q["lines"]).strip()
            if len(txt) >= 12 and not re.fullmatch(r"(section|part|module|unit|usn|semester|max\.?\s*marks).*", txt, re.I):
                m_marks = MARKS_RE.search(txt)
                marks = m_marks.group(1) if m_marks else ""
                extracted.append({
                    "question_text": txt,
                    "page_number": current_q["page_number"],
                    "marks": marks,
                })
            current_q = None

    for page_num, page_text in pages:
        for raw_line in (page_text or "").splitlines():
            line = raw_line.strip()
            if not line or len(line) < 4:
                continue
            if re.fullmatch(r"(or|p\.?t\.?o\.?|page\s*\d+.*|b\.?e\.?/b\.?tech.*|usn.*)", line, re.I):
                flush_current()
                continue

            m_start = QUESTION_START_RE.match(line)
            if m_start:
                flush_current()
                current_q = {"lines": [m_start.group(1).strip()], "page_number": page_num}
            elif line.endswith("?") and current_q is None and len(line) >= 15:
                extracted.append({
                    "question_text": line,
                    "page_number": page_num,
                    "marks": (MARKS_RE.search(line).group(1) if MARKS_RE.search(line) else ""),
                })
            elif current_q is not None:
                # Append continuation line if question spans lines
                if len(" ".join(current_q["lines"])) < 450:
                    current_q["lines"].append(line)

        flush_current()

    return extracted


def categorize_question(
    question_text: str,
    topic_candidates: List[Dict[str, Any]],
    confidence_threshold: float = 0.16,
) -> Dict[str, Any]:
    """
    Categorize an extracted question against known syllabus/outline topics.
    If confidence < threshold or no match exists, flag for manual review rather than guessing.
    """
    if not topic_candidates or not question_text.strip():
        return {
            "topic_id": "",
            "topic_label": "Needs Manual Review",
            "module_name": "",
            "confidence": 0.0,
            "needs_manual_review": True,
        }

    q_lower = question_text.lower()
    q_tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", q_lower))

    corpus = []
    for t in topic_candidates:
        subs = " ".join(t.get("subtopics") or [])
        corpus.append(f"{t.get('title', '')} {subs}".strip())

    sims = [0.0] * len(topic_candidates)
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform(corpus + [question_text])
        sims = cosine_similarity(mat[-1], mat[:-1]).flatten().tolist()
    except Exception:
        pass

    best_idx = -1
    best_conf = 0.0
    for idx, t in enumerate(topic_candidates):
        title = (t.get("title") or "").strip()
        if not title:
            continue
        t_lower = title.lower()
        t_tokens = set(re.findall(r"[a-zA-Z0-9]{3,}", t_lower))
        overlap_ratio = (len(q_tokens & t_tokens) / len(t_tokens)) if t_tokens else 0.0
        phrase_boost = 0.65 if (len(t_lower) >= 4 and t_lower in q_lower) else 0.0
        conf = max(float(sims[idx]), overlap_ratio * 0.6, phrase_boost)
        if conf > best_conf:
            best_conf = conf
            best_idx = idx

    if best_idx < 0 or best_conf < confidence_threshold:
        return {
            "topic_id": "",
            "topic_label": "Needs Manual Review",
            "module_name": "",
            "confidence": round(best_conf, 3),
            "needs_manual_review": True,
        }

    chosen = topic_candidates[best_idx]
    return {
        "topic_id": chosen.get("id", ""),
        "topic_label": chosen.get("title", "Unclassified"),
        "module_name": chosen.get("module_title", ""),
        "confidence": round(min(1.0, best_conf), 3),
        "needs_manual_review": False,
    }


def save_question_paper(
    subject_id: str,
    filename: str,
    file_bytes: bytes,
    exam_year: str,
    session_label: str,
    pages: List[Tuple[int, str]],
    topic_candidates: List[Dict[str, Any]],
    student_id: str = db.DEFAULT_STUDENT_ID,
) -> Dict[str, Any]:
    """Extract, categorize, and persist a previous university question paper."""
    db.init_db()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    now = db.utc_now_iso()

    with db.get_conn() as conn:
        dup = conn.execute(
            "SELECT filename FROM question_papers WHERE subject_id = ? AND file_hash = ? LIMIT 1",
            (subject_id, file_hash),
        ).fetchone()
        if dup:
            raise ValueError(f"Duplicate question paper: '{dup['filename']}' with identical content is already uploaded.")

    raw_questions = extract_questions_from_pages(pages)
    if not raw_questions:
        raise ValueError("No numbered or recognizable examination questions could be extracted from this file.")

    paper_id = f"paper_{uuid.uuid4().hex[:10]}"
    saved_questions = []

    with db.get_conn() as conn:
        sid = db._ensure_student_in_conn(conn, student_id or db.DEFAULT_STUDENT_ID)
        conn.execute(
            """
            INSERT INTO question_papers (
                id, student_id, subject_id, filename, file_hash, exam_year, session_label, pages_total, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (paper_id, sid, subject_id, filename, file_hash, exam_year.strip(), session_label.strip(), len(pages), now),
        )

        for q in raw_questions:
            cat = categorize_question(q["question_text"], topic_candidates)
            qid = f"pq_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO extracted_questions (
                    id, paper_id, subject_id, question_text, module_name, topic_id,
                    topic_label, confidence, needs_manual_review, marks, page_number, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    qid,
                    paper_id,
                    subject_id,
                    q["question_text"],
                    cat["module_name"],
                    cat["topic_id"],
                    cat["topic_label"],
                    cat["confidence"],
                    1 if cat["needs_manual_review"] else 0,
                    q.get("marks", ""),
                    int(q.get("page_number", 1)),
                    now,
                ),
            )
            saved_questions.append({
                "id": qid,
                "paper_id": paper_id,
                "question_text": q["question_text"],
                "module_name": cat["module_name"],
                "topic_id": cat["topic_id"],
                "topic_label": cat["topic_label"],
                "confidence": cat["confidence"],
                "needs_manual_review": cat["needs_manual_review"],
                "marks": q.get("marks", ""),
                "page_number": int(q.get("page_number", 1)),
                "source_type": "extracted_from_paper",
            })

    return {
        "paper": {
            "id": paper_id,
            "filename": filename,
            "exam_year": exam_year.strip(),
            "session_label": session_label.strip(),
            "pages_total": len(pages),
            "questions_count": len(saved_questions),
        },
        "questions": saved_questions,
        "manual_review_count": sum(1 for q in saved_questions if q["needs_manual_review"]),
    }


def update_extracted_question_topic(
    question_id: str,
    subject_id: str,
    topic_label: str,
    topic_id: str = "",
    module_name: str = "",
) -> Optional[Dict[str, Any]]:
    """Allow students to manually categorize or correct an extracted question's topic."""
    db.init_db()
    with db.get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM extracted_questions WHERE id = ? AND subject_id = ?",
            (question_id, subject_id),
        ).fetchone()
        if not row:
            return None
        clean_label = topic_label.strip() or row["topic_label"]
        conn.execute(
            """
            UPDATE extracted_questions
            SET topic_id = ?, topic_label = ?, module_name = ?, confidence = 1.0, needs_manual_review = 0
            WHERE id = ?
            """,
            (topic_id.strip(), clean_label, module_name.strip(), question_id),
        )
        updated = conn.execute("SELECT * FROM extracted_questions WHERE id = ?", (question_id,)).fetchone()
        return dict(updated) if updated else None


def delete_question_paper(paper_id: str, subject_id: str) -> bool:
    db.init_db()
    with db.get_conn() as conn:
        conn.execute("DELETE FROM extracted_questions WHERE paper_id = ? AND subject_id = ?", (paper_id, subject_id))
        cur = conn.execute("DELETE FROM question_papers WHERE id = ? AND subject_id = ?", (paper_id, subject_id))
        return cur.rowcount > 0


def get_papers_intelligence(
    subject_id: str,
    outline_topics: List[Dict[str, Any]],
    student_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Return uploaded papers, extracted questions (with exact paper/year/page citations),
    honest topic appearance frequency backed strictly by uploaded papers, and unpractised topics.
    """
    db.init_db()
    with db.get_conn() as conn:
        papers = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM question_papers WHERE subject_id = ? ORDER BY exam_year DESC, uploaded_at DESC",
                (subject_id,),
            ).fetchall()
        ]
        questions = [
            dict(r)
            for r in conn.execute(
                """
                SELECT eq.*, qp.filename AS paper_filename, qp.exam_year, qp.session_label
                FROM extracted_questions eq
                JOIN question_papers qp ON eq.paper_id = qp.id
                WHERE eq.subject_id = ?
                ORDER BY qp.exam_year DESC, eq.page_number ASC
                """,
                (subject_id,),
            ).fetchall()
        ]
        if student_id:
            practised_rows = conn.execute(
                "SELECT DISTINCT lower(topic_tag) AS t FROM question_attempts WHERE subject_id = ? AND student_id = ?",
                (subject_id, student_id),
            ).fetchall()
        else:
            practised_rows = conn.execute(
                "SELECT DISTINCT lower(topic_tag) AS t FROM question_attempts WHERE subject_id = ?",
                (subject_id,),
            ).fetchall()

    practised_raw = {r["t"] for r in practised_rows if r["t"]}
    practised_norm = {db._normalize_outline_topic_key(r) for r in practised_raw if r}
    q_counts_by_paper: Dict[str, int] = {}
    freq_map: Dict[str, Dict[str, Any]] = {}

    for q in questions:
        q["source_type"] = "extracted_from_paper"
        q["needs_manual_review"] = bool(q.get("needs_manual_review"))
        pid = q["paper_id"]
        q_counts_by_paper[pid] = q_counts_by_paper.get(pid, 0) + 1

        if q["needs_manual_review"] or q["topic_label"] == "Needs Manual Review":
            continue
        t_label = q["topic_label"]
        t_key = t_label.lower()
        t_norm = db._normalize_outline_topic_key(t_label)
        if t_key not in freq_map:
            is_practised = (t_key in practised_raw) or (bool(t_norm) and t_norm in practised_norm)
            freq_map[t_key] = {
                "topic": t_label,
                "topic_id": q.get("topic_id", ""),
                "module_name": q.get("module_name", ""),
                "question_count": 0,
                "papers": set(),
                "years": set(),
                "practised": is_practised,
            }
        freq_map[t_key]["question_count"] += 1
        paper_ref = q.get("paper_filename") or "Paper"
        freq_map[t_key]["papers"].add(paper_ref)
        if q.get("exam_year"):
            freq_map[t_key]["years"].add(q["exam_year"])

    for p in papers:
        p["questions_count"] = q_counts_by_paper.get(p["id"], 0)

    topic_frequencies = []
    for data in freq_map.values():
        topic_frequencies.append({
            "topic": data["topic"],
            "topic_id": data["topic_id"],
            "module_name": data["module_name"],
            "question_count": data["question_count"],
            "paper_count": len(data["papers"]),
            "papers": sorted(data["papers"]),
            "years": sorted(data["years"], reverse=True),
            "practised": data["practised"],
        })
    topic_frequencies.sort(key=lambda x: (x["question_count"], x["paper_count"]), reverse=True)

    unpractised_topics = [t for t in topic_frequencies if not t["practised"]]

    return {
        "papers": papers,
        "questions": questions,
        "topic_frequencies": topic_frequencies,
        "unpractised_topics": unpractised_topics,
        "manual_review_count": sum(1 for q in questions if q["needs_manual_review"]),
        "disclaimer": (
            "Frequency counts reflect ONLY the previous question papers you uploaded here. "
            "SYNAPSE AI does not invent historical statistics or predict guaranteed exam questions."
        ),
    }
