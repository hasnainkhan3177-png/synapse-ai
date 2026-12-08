"""
Syllabus-to-Readiness Engine for SYNAPSE AI
===========================================
1. Extracts structured Modules -> Topics -> Subtopics from an uploaded syllabus PDF/TXT or raw text.
2. Maps uploaded note chunks to official syllabus topics using TF-IDF + keyword overlap.
3. Identifies which syllabus topics have supporting notes vs. missing notes.
4. Supports full student review/editing of modules and topics.
"""

import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import db


MODULE_HEADER_RE = re.compile(
    r"^(?:MODULE|UNIT|CHAPTER|PART)\s*[-–:]?\s*([0-9]+|[IVX]+)\s*[-–:.]?\s*(.*)$",
    re.IGNORECASE,
)


def parse_syllabus_deterministic(raw_text: str) -> List[Dict[str, Any]]:
    """
    Parse university engineering syllabus text into structured modules and topics.
    Supports patterns like:
      - Module 1: Introduction to Operating Systems
      - UNIT I - Process Management: Processes, Threads, CPU Scheduling
      - Bullet/numbered topics and comma/semicolon separated subtopics.
    """
    lines = [l.strip() for l in (raw_text or "").splitlines() if l.strip()]
    modules: List[Dict[str, Any]] = []
    current_mod: Optional[Dict[str, Any]] = None

    def ensure_module(num: str = "1", title: str = "Core Syllabus") -> Dict[str, Any]:
        mod = {"module_number": str(num), "title": title.strip() or f"Module {num}", "topics": []}
        modules.append(mod)
        return mod

    for line in lines:
        # Ignore common university header noise
        if re.fullmatch(r"(syllabus|course outcomes|textbooks|reference books|page\s+\d+.*)", line, re.I):
            continue

        m_mod = MODULE_HEADER_RE.match(line)
        if m_mod:
            mod_num = m_mod.group(1).strip()
            mod_rest = m_mod.group(2).strip(" :-–")
            # Sometimes line is "Module 1: Process Management: States, PCB, Scheduling"
            if ":" in mod_rest and len(mod_rest.split(":", 1)[1]) > 12:
                mod_title, inline_topics = mod_rest.split(":", 1)
                current_mod = ensure_module(mod_num, mod_title.strip())
                for part in re.split(r"[;,]", inline_topics):
                    t_clean = part.strip(" •-*0123456789.)")
                    if len(t_clean) >= 3:
                        current_mod["topics"].append({"title": t_clean, "subtopics": []})
            else:
                current_mod = ensure_module(mod_num, mod_rest or f"Module {mod_num}")
            continue

        if current_mod is None:
            current_mod = ensure_module("1", "Module 1")

        # Clean bullet or numbering prefix
        cleaned = re.sub(r"^(?:[-•*]|\d+(?:\.\d+)*[.)])\s+", "", line).strip()
        if not cleaned or len(cleaned) < 3:
            continue

        # Pattern: "Topic Title: subtopic 1, subtopic 2, subtopic 3"
        if ":" in cleaned:
            head, tail = cleaned.split(":", 1)
            head = head.strip()
            subs = [s.strip(" .") for s in re.split(r"[,;]", tail) if len(s.strip()) >= 2]
            if len(head) >= 3 and len(head) <= 100:
                current_mod["topics"].append({"title": head, "subtopics": subs[:12]})
                continue

        # Semicolon-separated list of topics on one line
        if ";" in cleaned:
            for part in cleaned.split(";"):
                p = part.strip(" .")
                if len(p) >= 3:
                    current_mod["topics"].append({"title": p, "subtopics": []})
            continue

        # Comma-separated short topics
        if cleaned.count(",") >= 2 and len(cleaned) > 40:
            parts = [p.strip(" .") for p in cleaned.split(",") if len(p.strip()) >= 3]
            if len(parts) >= 2:
                for p in parts:
                    current_mod["topics"].append({"title": p, "subtopics": []})
                continue

        if len(cleaned) <= 140:
            current_mod["topics"].append({"title": cleaned.rstrip("."), "subtopics": []})

    # Deduplicate topics within each module (case-insensitive) and filter out empty modules
    cleaned_modules = []
    for m in modules:
        if not m["topics"]:
            continue
        seen_t = set()
        uniq_t = []
        for t in m["topics"]:
            key = t["title"].strip().lower()
            if key and key not in seen_t:
                seen_t.add(key)
                uniq_t.append(t)
        if uniq_t:
            m["topics"] = uniq_t
            cleaned_modules.append(m)
    return cleaned_modules


def parse_syllabus_with_optional_llm(
    raw_text: str,
    groq_fn=None,
    client=None,
    model: str = "",
) -> List[Dict[str, Any]]:
    """
    Use deterministic parser first; if structure is sparse and LLM callback is provided,
    refine into clean Modules -> Topics -> Subtopics JSON.
    """
    det_modules = parse_syllabus_deterministic(raw_text)
    if det_modules and sum(len(m["topics"]) for m in det_modules) >= 2:
        return det_modules

    if groq_fn and client and raw_text.strip():
        prompt = (
            "Extract the official university course syllabus into Modules, Topics, and Subtopics.\n"
            "Do NOT invent topics that are not in the syllabus text.\n"
            "Output strict JSON:\n"
            '{"modules": [{"module_number": "1", "title": "Module Title", '
            '"topics": [{"title": "Topic Name", "subtopics": ["Subtopic A", "Subtopic B"]}]}]}'
        )
        try:
            raw = groq_fn(
                client=client,
                model=model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": raw_text[:4000]},
                ],
                max_tokens=1400,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(raw)
            mods = parsed.get("modules") or []
            if isinstance(mods, list) and mods:
                cleaned_mods = []
                for idx, m in enumerate(mods, 1):
                    topics_out = []
                    for t in m.get("topics") or []:
                        t_title = str(t.get("title", "")).strip()
                        if t_title:
                            subs = [str(s).strip() for s in (t.get("subtopics") or []) if str(s).strip()]
                            topics_out.append({"title": t_title, "subtopics": subs})
                    if topics_out:
                        cleaned_mods.append({
                            "module_number": str(m.get("module_number") or idx),
                            "title": str(m.get("title") or f"Module {idx}").strip(),
                            "topics": topics_out,
                        })
                if cleaned_mods:
                    return cleaned_mods
        except Exception:
            pass

    return det_modules


def save_syllabus_structure(
    subject_id: str,
    modules: List[Dict[str, Any]],
    student_id: str = db.DEFAULT_STUDENT_ID,
    replace: bool = True,
) -> List[Dict[str, Any]]:
    """Persist structured syllabus modules and topics into SQLite."""
    db.init_db()
    now = db.utc_now_iso()
    saved_modules = []

    with db.get_conn() as conn:
        sid = db._ensure_student_in_conn(conn, student_id or db.DEFAULT_STUDENT_ID)
        if replace:
            conn.execute("DELETE FROM note_topic_mappings WHERE subject_id = ?", (subject_id,))
            conn.execute("DELETE FROM syllabus_topics WHERE subject_id = ?", (subject_id,))
            conn.execute("DELETE FROM syllabus_modules WHERE subject_id = ?", (subject_id,))

        for m_idx, mod in enumerate(modules, 1):
            mod_id = f"mod_{uuid.uuid4().hex[:10]}"
            mod_num = str(mod.get("module_number") or m_idx)
            mod_title = str(mod.get("title") or f"Module {mod_num}").strip()
            conn.execute(
                """
                INSERT INTO syllabus_modules (id, student_id, subject_id, module_number, title, sort_order, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mod_id, sid, subject_id, mod_num, mod_title, m_idx, now),
            )
            topics_saved = []
            seen_mod_titles = set()
            for t_idx, t in enumerate(mod.get("topics") or [], 1):
                t_title = str(t.get("title", "")).strip()
                if not t_title:
                    continue
                norm_title = t_title.lower()
                if norm_title in seen_mod_titles:
                    continue
                seen_mod_titles.add(norm_title)
                subs = list(dict.fromkeys(str(s).strip() for s in (t.get("subtopics") or []) if str(s).strip()))
                tid = f"stop_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO syllabus_topics (
                        id, student_id, subject_id, module_id, title, subtopics_json,
                        mapped_chunks_count, has_notes, is_verified, sort_order
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, 0, 1, ?)
                    """,
                    (tid, sid, subject_id, mod_id, t_title, json.dumps(subs), t_idx),
                )
                topics_saved.append({
                    "id": tid,
                    "module_id": mod_id,
                    "title": t_title,
                    "subtopics": subs,
                    "mapped_chunks_count": 0,
                    "has_notes": False,
                })
            saved_modules.append({
                "id": mod_id,
                "module_number": mod_num,
                "title": mod_title,
                "topics": topics_saved,
            })

    return saved_modules


def map_notes_to_syllabus(subject_id: str, chunks: List[Dict[str, Any]], threshold: float = 0.08) -> Dict[str, Any]:
    """
    Map uploaded note chunks to official syllabus topics using TF-IDF cosine similarity
    plus direct keyword overlap, updating mapped_chunks_count & has_notes in SQLite.
    """
    db.init_db()
    now = db.utc_now_iso()

    with db.get_conn() as conn:
        topics = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM syllabus_topics WHERE subject_id = ? ORDER BY sort_order ASC",
                (subject_id,),
            ).fetchall()
        ]
        conn.execute("DELETE FROM note_topic_mappings WHERE subject_id = ?", (subject_id,))

        if not topics:
            return {"mapped_topics": 0, "total_topics": 0, "mappings_created": 0}

        if not chunks:
            conn.execute(
                "UPDATE syllabus_topics SET mapped_chunks_count = 0, has_notes = 0 WHERE subject_id = ?",
                (subject_id,),
            )
            return {"mapped_topics": 0, "total_topics": len(topics), "mappings_created": 0}

        corpus = [(c.get("text") or "").strip() for c in chunks]
        topic_queries = []
        for t in topics:
            try:
                subs = json.loads(t.get("subtopics_json") or "[]")
            except Exception:
                subs = []
            topic_queries.append(f"{t['title']} {' '.join(subs)}".strip())

        sim_matrix = None
        try:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            doc_mat = vec.fit_transform(corpus)
            q_mat = vec.transform(topic_queries)
            sim_matrix = cosine_similarity(q_mat, doc_mat)
        except Exception:
            sim_matrix = None

        mappings_created = 0
        mapped_topics_count = 0

        for t_idx, t in enumerate(topics):
            subs = []
            try:
                subs = json.loads(t.get("subtopics_json") or "[]")
            except Exception:
                pass
            kw_tokens = {w for w in re.findall(r"[a-zA-Z0-9]{3,}", f"{t['title']} {' '.join(subs)}".lower())}
            matched_chunks: List[Tuple[int, Dict[str, Any], float]] = []

            for c_idx, c in enumerate(chunks):
                score = float(sim_matrix[t_idx][c_idx]) if sim_matrix is not None else 0.0
                c_text_lower = (c.get("text") or "").lower()
                phrase_hit = t["title"].lower() in c_text_lower
                token_hits = sum(1 for w in kw_tokens if w in c_text_lower)
                kw_ratio = (token_hits / len(kw_tokens)) if kw_tokens else 0.0
                combined = max(score, 0.35 if phrase_hit else (0.15 if kw_ratio >= 0.5 else 0.0))
                if combined >= threshold:
                    matched_chunks.append((c_idx, c, round(combined, 4)))

            matched_chunks.sort(key=lambda x: x[2], reverse=True)
            top_matches = matched_chunks[:8]
            for c_idx, c, sc in top_matches:
                conn.execute(
                    """
                    INSERT INTO note_topic_mappings (subject_id, chunk_index, file, page, topic_id, similarity_score, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (subject_id, int(c.get("id") or (c_idx + 1)), c.get("file", "notes"), int(c.get("page", 1)), t["id"], sc, now),
                )
                mappings_created += 1

            has_notes = 1 if top_matches else 0
            if has_notes:
                mapped_topics_count += 1
            conn.execute(
                "UPDATE syllabus_topics SET mapped_chunks_count = ?, has_notes = ? WHERE id = ?",
                (len(top_matches), has_notes, t["id"]),
            )

    return {
        "mapped_topics": mapped_topics_count,
        "total_topics": len(topics),
        "mappings_created": mappings_created,
    }


def get_full_syllabus(subject_id: str, outline: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Return structured official syllabus modules + topics enriched with mapped source pages
    and real quiz assessment status (NEVER marking mastered just from notes).
    """
    db.init_db()
    with db.get_conn() as conn:
        mods = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM syllabus_modules WHERE subject_id = ? ORDER BY sort_order ASC, created_at ASC",
                (subject_id,),
            ).fetchall()
        ]
        topics = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM syllabus_topics WHERE subject_id = ? ORDER BY sort_order ASC",
                (subject_id,),
            ).fetchall()
        ]
        mappings = [
            dict(r)
            for r in conn.execute(
                "SELECT topic_id, file, page, similarity_score FROM note_topic_mappings WHERE subject_id = ? ORDER BY similarity_score DESC",
                (subject_id,),
            ).fetchall()
        ]

    if not mods:
        return {"has_official_syllabus": False, "modules": [], "topics_total": 0, "topics_with_notes": 0}

    maps_by_topic: Dict[str, List[Dict[str, Any]]] = {}
    for m in mappings:
        tid = m["topic_id"]
        maps_by_topic.setdefault(tid, [])
        if not any(x["file"] == m["file"] and x["page"] == m["page"] for x in maps_by_topic[tid]):
            maps_by_topic[tid].append({"file": m["file"], "page": m["page"], "score": m["similarity_score"]})

    topic_inputs = [{"id": t["id"], "title": t["title"], "topic": t["title"]} for t in topics]
    stats_list = db.compute_topic_stats(subject_id, topic_inputs)
    stats_by_id = {s["id"]: s for s in stats_list}

    topics_by_mod: Dict[str, List[Dict[str, Any]]] = {}
    topics_with_notes = 0
    for t in topics:
        try:
            subs = json.loads(t.get("subtopics_json") or "[]")
        except Exception:
            subs = []
        has_notes = bool(t.get("has_notes"))
        if has_notes:
            topics_with_notes += 1
        st = stats_by_id.get(t["id"], {})
        topics_by_mod.setdefault(t["module_id"], []).append({
            "id": t["id"],
            "module_id": t["module_id"],
            "title": t["title"],
            "subtopics": subs,
            "has_notes": has_notes,
            "mapped_chunks_count": int(t.get("mapped_chunks_count") or 0),
            "mapped_sources": maps_by_topic.get(t["id"], [])[:5],
            "status": st.get("status", "Not assessed"),
            "accuracy_pct": st.get("accuracy_pct"),
            "attempts": st.get("total", 0),
            "last_revision_date": st.get("last_revision_date", ""),
        })

    result_mods = []
    for m in mods:
        m_topics = topics_by_mod.get(m["id"], [])
        result_mods.append({
            "id": m["id"],
            "module_number": m.get("module_number", ""),
            "title": m["title"],
            "topics": m_topics,
        })

    return {
        "has_official_syllabus": True,
        "modules": result_mods,
        "topics_total": len(topics),
        "topics_with_notes": topics_with_notes,
        "topics_missing_notes": len(topics) - topics_with_notes,
    }


def add_syllabus_topic(
    subject_id: str,
    module_id: str,
    title: str,
    subtopics: Optional[List[str]] = None,
    student_id: str = db.DEFAULT_STUDENT_ID,
) -> Optional[Dict[str, Any]]:
    db.init_db()
    tid = f"stop_{uuid.uuid4().hex[:10]}"
    clean_title = title.strip()
    subs = list(dict.fromkeys(str(s).strip() for s in (subtopics or []) if str(s).strip()))
    with db.get_conn() as conn:
        sid = db._ensure_student_in_conn(conn, student_id or db.DEFAULT_STUDENT_ID)
        mod = conn.execute("SELECT id FROM syllabus_modules WHERE id = ? AND subject_id = ?", (module_id, subject_id)).fetchone()
        if not mod:
            return None
        dup = conn.execute(
            "SELECT id, module_id, title, subtopics_json FROM syllabus_topics WHERE subject_id = ? AND lower(title) = lower(?) LIMIT 1",
            (subject_id, clean_title),
        ).fetchone()
        if dup:
            raise ValueError(f"Duplicate topic '{clean_title}' already exists in this syllabus.")
        max_ord = conn.execute("SELECT COALESCE(MAX(sort_order), 0) FROM syllabus_topics WHERE module_id = ?", (module_id,)).fetchone()[0]
        conn.execute(
            """
            INSERT INTO syllabus_topics (id, student_id, subject_id, module_id, title, subtopics_json, mapped_chunks_count, has_notes, is_verified, sort_order)
            VALUES (?, ?, ?, ?, ?, ?, 0, 0, 1, ?)
            """,
            (tid, sid, subject_id, module_id, clean_title, json.dumps(subs), int(max_ord) + 1),
        )
    return {"id": tid, "module_id": module_id, "title": clean_title, "subtopics": subs}


def update_syllabus_topic(topic_id: str, subject_id: str, title: Optional[str] = None, subtopics: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    db.init_db()
    with db.get_conn() as conn:
        row = conn.execute("SELECT * FROM syllabus_topics WHERE id = ? AND subject_id = ?", (topic_id, subject_id)).fetchone()
        if not row:
            return None
        new_title = title.strip() if (title and title.strip()) else row["title"]
        if subtopics is not None:
            new_subs_json = json.dumps([str(s).strip() for s in subtopics if str(s).strip()])
        else:
            new_subs_json = row["subtopics_json"]
        conn.execute(
            "UPDATE syllabus_topics SET title = ?, subtopics_json = ?, is_verified = 1 WHERE id = ?",
            (new_title, new_subs_json, topic_id),
        )
        updated = conn.execute("SELECT * FROM syllabus_topics WHERE id = ?", (topic_id,)).fetchone()
        d = dict(updated)
        d["subtopics"] = json.loads(d.get("subtopics_json") or "[]")
        return d


def delete_syllabus_topic(topic_id: str, subject_id: str) -> bool:
    db.init_db()
    with db.get_conn() as conn:
        conn.execute("DELETE FROM note_topic_mappings WHERE topic_id = ? AND subject_id = ?", (topic_id, subject_id))
        cur = conn.execute("DELETE FROM syllabus_topics WHERE id = ? AND subject_id = ?", (topic_id, subject_id))
        return cur.rowcount > 0
