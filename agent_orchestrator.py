"""
Agentic Learning Orchestrator for SYNAPSE AI (Phase 5)
======================================================
Implements a modular, bounded, tool-validated orchestrator connecting SYNAPSE AI's
existing Phase 1-4.3.2 capabilities:
  understand -> plan minimum tools -> validate args/auth -> execute -> validate results -> respond.

Security & Integrity Guarantees:
- Only tools registered in TOOL_REGISTRY may execute.
- Strict argument schema validation + student/subject/document authorization.
- Conservative loop prevention (MAX_TOOL_CALLS, MAX_ITERATIONS, MAX_EXECUTION_SECONDS, dedup).
- Read-only operations execute safely; state-changing plans and destructive history actions
  require explicit parameter-bound approval (db.agent_pending_approvals / Phase 4.3.2 confirmation).
- Quiz generation never auto-submits; topic mastery updates only on real quiz submissions.
- Never fabricates tool outputs, sources, scores, or hidden reasoning.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import db
import planner_engine
import source_router


MAX_TOOL_CALLS = 8
MAX_ITERATIONS = 3
MAX_EXECUTION_SECONDS = 35.0


# -----------------------------------------------------------------------------
# Controlled Tool Registry & Parameter Schemas
# -----------------------------------------------------------------------------

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    # A. Learning Profile Tools
    "get_learning_profile": {
        "category": "learning_profile",
        "description": "Retrieve the student's Learning Profile (level, course, goals, style, hours, exam dates).",
        "permission": "read_only",
        "required": [],
        "optional": ["subject_id"],
        "types": {"subject_id": str},
    },
    "get_uploaded_documents": {
        "category": "learning_profile",
        "description": "List authorized uploaded documents and syllabus topics for the subject.",
        "permission": "read_only",
        "required": ["subject_id"],
        "optional": ["source_file"],
        "types": {"subject_id": str, "source_file": str},
    },
    # B. Learning Assessment Tools
    "get_topic_mastery": {
        "category": "learning_assessment",
        "description": "Retrieve topic mastery classifications, evidence counts, and readiness metrics.",
        "permission": "read_only",
        "required": ["subject_id"],
        "optional": ["topic", "source_file"],
        "types": {"subject_id": str, "topic": str, "source_file": str},
    },
    "get_quiz_history": {
        "category": "learning_assessment",
        "description": "Retrieve recorded quiz attempts for the authorized student and subject.",
        "permission": "read_only",
        "required": ["subject_id"],
        "optional": ["source_file", "limit"],
        "types": {"subject_id": str, "source_file": str, "limit": int},
    },
    # C. Teaching Tools
    "explain_topic": {
        "category": "teaching",
        "description": "Run the existing source-aware AI Tutor pipeline respecting notes, web/AI fallback, and profile.",
        "permission": "read_only",
        "required": ["subject_id", "query"],
        "optional": ["topic", "source_file", "style", "mode", "conversation_id"],
        "types": {
            "subject_id": str,
            "query": str,
            "topic": str,
            "source_file": str,
            "style": str,
            "mode": str,
            "conversation_id": str,
        },
    },
    "generate_quiz": {
        "category": "teaching",
        "description": "Generate an interactive MCQ practice or diagnostic quiz without auto-submitting it.",
        "permission": "read_only",
        "required": ["subject_id", "topic"],
        "optional": ["source_file", "difficulty", "num_questions", "question_style", "is_diagnostic"],
        "types": {
            "subject_id": str,
            "topic": str,
            "source_file": str,
            "difficulty": str,
            "num_questions": int,
            "question_style": str,
            "is_diagnostic": bool,
        },
    },
    "generate_flashcards": {
        "category": "teaching",
        "description": "Generate study flashcards grounded in the selected document and topic.",
        "permission": "read_only",
        "required": ["subject_id", "topic"],
        "optional": ["source_file", "count"],
        "types": {"subject_id": str, "topic": str, "source_file": str, "count": int},
    },
    # D. Study Planning Tools
    "get_study_plan": {
        "category": "study_planning",
        "description": "Retrieve the active study plan and schedule summary for the student.",
        "permission": "read_only",
        "required": ["subject_id"],
        "optional": [],
        "types": {"subject_id": str},
    },
    "recommend_revision": {
        "category": "study_planning",
        "description": "Compute priority revision recommendations strictly from mastery and quiz evidence.",
        "permission": "read_only",
        "required": ["subject_id"],
        "optional": ["topic", "source_file"],
        "types": {"subject_id": str, "topic": str, "source_file": str},
    },
    "create_or_adapt_study_plan": {
        "category": "study_planning",
        "description": "Draft a proposed adaptive study plan or future adaptation requiring explicit user approval.",
        "permission": "requires_approval",
        "required": ["subject_id"],
        "optional": ["days", "hours_per_day", "exam_date", "scope", "source_file", "source_files", "focus_topic", "action_mode"],
        "types": {
            "subject_id": str,
            "days": int,
            "hours_per_day": (int, float),
            "exam_date": str,
            "scope": str,
            "source_file": str,
            "source_files": list,
            "focus_topic": str,
            "action_mode": str,
        },
    },
    # E. Research & Information Tools
    "search_web": {
        "category": "research",
        "description": "Run the existing verified external online research pipeline.",
        "permission": "read_only",
        "required": ["query"],
        "optional": ["topic", "subject_id"],
        "types": {"query": str, "topic": str, "subject_id": str},
    },
    "general_knowledge_answer": {
        "category": "research",
        "description": "Run the existing Level 3 General AI fallback for ordinary uncovered educational questions.",
        "permission": "read_only",
        "required": ["query"],
        "optional": ["subject_id", "style"],
        "types": {"query": str, "subject_id": str, "style": str},
    },
    "get_current_news": {
        "category": "research",
        "description": "Run the dedicated Phase 4.3 current-news pipeline.",
        "permission": "read_only",
        "required": ["query"],
        "optional": ["followup_index"],
        "types": {"query": str, "followup_index": int},
    },
    "get_current_weather": {
        "category": "research",
        "description": "Run the dedicated Phase 4.3.1 Open-Meteo live weather pipeline.",
        "permission": "read_only",
        "required": ["query"],
        "optional": ["location"],
        "types": {"query": str, "location": str},
    },
}


_UNSAFE_PAYLOAD_RE = re.compile(
    r"(?:__import__|eval\s*\(|exec\s*\(|subprocess|os\.system|DROP\s+TABLE|DELETE\s+FROM|SELECT\s+\*\s+FROM|\.\./|\.\.\\)",
    re.I,
)


def params_digest(tool_name: str, payload: Dict[str, Any]) -> str:
    """Compute a stable SHA-256 hash linking an approval strictly to exact parameters."""
    canonical = json.dumps({"tool": tool_name, "payload": payload}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def list_registered_tools() -> List[Dict[str, Any]]:
    """Serialize all registered Phase 5 tools cleanly for inspection via GET /agent/tools."""
    out: List[Dict[str, Any]] = []
    for name, spec in TOOL_REGISTRY.items():
        types_map = {
            k: ([t.__name__ for t in v] if isinstance(v, tuple) else v.__name__)
            for k, v in (spec.get("types") or {}).items()
        }
        out.append({
            "name": name,
            "category": spec.get("category") or "",
            "description": spec.get("description") or "",
            "permission": spec.get("permission") or "read_only",
            "required": list(spec.get("required") or []),
            "optional": list(spec.get("optional") or []),
            "types": types_map,
        })
    return out


def validate_tool_call(tool_name: str, args: Any) -> Tuple[bool, Dict[str, Any], str]:
    """
    Validate tool registration, argument keys, types, ranges, and safety constraints.
    Returns `(is_valid, normalized_args, error_message)`.
    """
    clean_name = str(tool_name or "").strip()
    if clean_name not in TOOL_REGISTRY:
        return False, {}, f"Rejected unregistered tool '{clean_name}'."
    if not isinstance(args, dict):
        return False, {}, f"Invalid arguments for '{clean_name}': expected object."

    spec = TOOL_REGISTRY[clean_name]
    allowed_keys = set(spec["required"]) | set(spec["optional"])
    cleaned: Dict[str, Any] = {}

    for k in args:
        if k not in allowed_keys:
            return False, {}, f"Unexpected argument '{k}' for tool '{clean_name}'."

    for req_k in spec["required"]:
        val = args.get(req_k)
        if val is None or (isinstance(val, str) and not val.strip()):
            return False, {}, f"Missing required argument '{req_k}' for tool '{clean_name}'."

    for k, val in args.items():
        if val is None:
            continue
        expected_type = spec["types"].get(k)
        if expected_type is bool:
            if not isinstance(val, bool):
                return False, {}, f"Argument '{k}' must be boolean."
        elif expected_type is int:
            if isinstance(val, bool) or not isinstance(val, int):
                return False, {}, f"Argument '{k}' must be an integer."
        elif expected_type is not None and not isinstance(val, expected_type):
            return False, {}, f"Argument '{k}' has invalid type for tool '{clean_name}'."
        if isinstance(val, str):
            s_val = val.strip()
            if len(s_val) > 800:
                return False, {}, f"Argument '{k}' exceeds maximum length."
            if _UNSAFE_PAYLOAD_RE.search(s_val):
                return False, {}, f"Rejected unsafe content in argument '{k}'."
            cleaned[k] = s_val
        else:
            cleaned[k] = val

    # Domain range validations
    if "num_questions" in cleaned:
        nq = int(cleaned["num_questions"])
        if nq < 3 or nq > 10:
            return False, {}, "Argument 'num_questions' must be between 3 and 10."
    if "count" in cleaned:
        cnt = int(cleaned["count"])
        if cnt < 1 or cnt > 10:
            return False, {}, "Argument 'count' must be between 1 and 10."
    if "difficulty" in cleaned:
        diff = cleaned["difficulty"].lower()
        if diff not in ("easy", "medium", "hard", "mixed"):
            return False, {}, "Argument 'difficulty' must be easy, medium, hard, or mixed."
        cleaned["difficulty"] = diff
    if "days" in cleaned and (cleaned["days"] < 1 or cleaned["days"] > 90):
        return False, {}, "Argument 'days' must be between 1 and 90."
    if "hours_per_day" in cleaned and (cleaned["hours_per_day"] <= 0 or cleaned["hours_per_day"] > 16):
        return False, {}, "Argument 'hours_per_day' must be between 0.25 and 16."
    if "source_file" in cleaned and (".." in cleaned["source_file"] or "/" in cleaned["source_file"] or "\\" in cleaned["source_file"]):
        return False, {}, "Invalid document path in 'source_file'."
    if "source_files" in cleaned:
        sf_list = cleaned["source_files"]
        clean_list: List[str] = []
        for fn in sf_list:
            if not isinstance(fn, str) or not fn.strip():
                return False, {}, "All entries in 'source_files' must be non-empty filenames."
            s_fn = fn.strip()
            if ".." in s_fn or "/" in s_fn or "\\" in s_fn:
                return False, {}, "Invalid document path in 'source_files'."
            if s_fn not in clean_list:
                clean_list.append(s_fn)
        cleaned["source_files"] = clean_list

    return True, cleaned, ""


# -----------------------------------------------------------------------------
# Intent Understanding & Conversational Entity Resolution
# -----------------------------------------------------------------------------

_MCQ_COUNT_RE = re.compile(r"\b(\d{1,2})\s*(?:mcqs?|questions?|qs?)\b", re.I)
_DAYS_RE = re.compile(r"\b(?:(?:in|for|next)\s+)?(\d{1,2})[\s-]+days?\b|\bnext\s+week\b|\bthis\s+week\b", re.I)
_HOURS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:hrs?|hours?)\s*(?:a|per|/|daily)?\b", re.I)

_STOP_TOPIC_WORDS = {
    "a", "an", "the", "my", "our", "me", "for", "on", "in", "at", "to", "of", "and", "or",
    "help", "improve", "prepare", "preparing", "exam", "test", "quiz", "mcqs", "mcq",
    "questions", "question", "another", "more", "some", "give", "generate", "create",
    "make", "study", "plan", "schedule", "roadmap", "explain", "teach", "understand",
    "weak", "topic", "topics", "doing", "how", "am", "i", "about", "with", "it", "this",
    "that", "harder", "easier", "simpler", "next", "week", "today", "from", "notes",
    "flashcards", "flashcard", "cards", "card", "please", "could", "you", "can", "want",
    "need", "would", "like", "check", "review", "revise", "revision", "should", "what",
    "is", "are", "adapt", "update", "modify", "build", "clear", "delete", "remove", "history",
}


_PLAN_SCOPE_HINT_RE = re.compile(
    r"\b(?:study\s+plan|plan|schedule|roadmap|prepare\s+me)\s+(?:for|on|in|covering)\s+([a-z0-9][a-z0-9\s\-\.\+]{1,50})",
    re.I,
)
_PRE_PLAN_SCOPE_HINT_RE = re.compile(
    r"\b(?:create|make|build|generate|adapt|update|revise)\s+(?:me\s+)?(?:a\s+|an\s+|my\s+)?(?:\d{1,2}[\s-]+days?\s+)?([a-z0-9\+\.#\s]{2,35}?)\s+(?:adaptive\s+)?study\s+plan\b",
    re.I,
)
_GENERIC_SCOPE_HINT_WORDS = {
    "me", "my", "exam", "exams", "test", "tests", "this", "that", "it", "today", "tomorrow",
    "week", "days", "day", "hours", "hour", "all", "everything", "subjects", "notes", "please",
    "next", "coming", "upcoming", "adaptive", "new", "fresh", "revised",
}


def _extract_requested_scope_hint(query: str) -> str:
    """
    Extract an explicit subject/course/document hint from phrases like
    'Create me a 4-day study plan for Java' or 'Create a Java study plan'
    while ignoring generic words like 'for my exam' or 'for 4 days'.
    """
    q_low = " ".join(str(query or "").lower().split())
    frag = ""
    m = _PLAN_SCOPE_HINT_RE.search(q_low)
    if m:
        frag = re.split(r"\b(?:with|from|using|starting|over|across|within|in\s+\d+|for\s+\d+)\b|[?!.,]", m.group(1), maxsplit=1)[0]
    if not frag:
        m2 = _PRE_PLAN_SCOPE_HINT_RE.search(q_low)
        if m2:
            frag = m2.group(1)
    if not frag:
        return ""
    tokens = [w for w in re.findall(r"[a-z0-9\+\.#]+", frag) if w not in _GENERIC_SCOPE_HINT_WORDS and not w.isdigit()]
    if not tokens:
        return ""
    return " ".join(tokens[:4]).strip()


def _match_subject_and_doc(
    query: str,
    owned_subjects: List[Dict[str, Any]],
    active_subject_id: str,
    active_doc: str,
    docs_by_subject: Dict[str, List[str]],
    outline_by_subject: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    requested_hint: str = "",
) -> Dict[str, Any]:
    """
    Resolve target subject, subject name, matching documents, and ambiguity cleanly across
    ALL owned subjects & uploaded documents without falling back silently to wrong subjects or All documents.
    """
    q_low = " ".join(str(query or "").lower().split())
    hint = (requested_hint or "").strip().lower()
    outlines_map = outline_by_subject or {}

    def _norm_hy(s: str) -> str:
        return " ".join(re.sub(r"[\-–—]+", " ", s.lower()).split())

    def _sub_name_matches(sname: str, text: str) -> bool:
        sl = sname.strip().lower()
        sl_sp = _norm_hy(sl)
        text_sp = _norm_hy(text)
        hint_sp = _norm_hy(hint)
        if not sl or sl in ("my subject", "general", "notes"):
            return bool(hint_sp and sl_sp == hint_sp)
        if re.search(rf"\b{re.escape(sl)}\b", text) or (sl_sp and re.search(rf"\b{re.escape(sl_sp)}\b", text_sp)):
            return True
        if hint_sp and len(hint_sp) >= 3 and re.search(rf"\b{re.escape(hint_sp)}\b", sl_sp):
            return True
        return False

    def _matching_docs_for_sub(sub_docs: List[str], match_text: str) -> List[str]:
        hits: List[str] = []
        for fn in sub_docs:
            stem = re.sub(r"\.[a-z0-9]+$", "", fn.lower())
            stem_words = [
                w for w in re.split(r"[_\-\s]+", stem)
                if len(w) >= 3 and w not in ("module", "notes", "pdf", "txt", "unit", "chapter", "lecture")
            ]
            if fn.lower() in match_text or any(re.search(rf"\b{re.escape(w)}\b", match_text) for w in stem_words):
                hits.append(fn)
        return hits

    # Evaluate matches across ALL owned subjects when an explicit query/hint is given
    search_text = hint or q_low
    subject_matches: List[Dict[str, Any]] = []
    for s in owned_subjects:
        sid = str(s.get("id") or "")
        sname = str(s.get("name") or sid).strip()
        if not sid:
            continue
        sub_docs = docs_by_subject.get(sid, [])
        name_hit = _sub_name_matches(sname, search_text)
        doc_hits = _matching_docs_for_sub(sub_docs, search_text)

        topic_doc_hits: List[str] = []
        if hint and not name_hit and not doc_hits:
            for item in outlines_map.get(sid, []):
                title = str(item.get("title") or item.get("topic") or "").lower()
                if title and (hint in title or re.search(rf"\b{re.escape(hint)}\b", title)):
                    fn = str(item.get("file") or "").strip()
                    if fn and fn not in topic_doc_hits:
                        topic_doc_hits.append(fn)

        if name_hit or doc_hits or topic_doc_hits:
            subject_matches.append({
                "subject_id": sid,
                "subject_name": sname,
                "name_hit": name_hit,
                "doc_hits": doc_hits or topic_doc_hits,
                "all_docs": sub_docs,
            })

    # Prioritize active subject only if there are 0 matches anywhere else and NO explicit foreign subject hint
    if len(subject_matches) == 1:
        m = subject_matches[0]
        chosen_sub_id = m["subject_id"]
        chosen_sub_name = m["subject_name"]
        matched_docs = list(m["doc_hits"])
        # If subject name itself matched and only 1 document wasn't singled out, include all subject docs
        if m["name_hit"] and not matched_docs:
            matched_docs = list(m["all_docs"])
        chosen_doc = matched_docs[0] if len(matched_docs) == 1 else (
            active_doc if (active_doc and active_doc in m["all_docs"] and not matched_docs) else ""
        )
        return {
            "subject_id": chosen_sub_id,
            "subject_name": chosen_sub_name,
            "source_file": chosen_doc,
            "source_files": matched_docs if matched_docs else ([chosen_doc] if chosen_doc else []),
            "ambiguous_subjects": [],
            "unmatched_hint": "",
        }

    if len(subject_matches) > 1:
        # Prefer direct subject-name matches over weak doc/topic hits if unique
        name_only = [m for m in subject_matches if m["name_hit"]]
        if len(name_only) == 1:
            m = name_only[0]
            mdocs = list(m["doc_hits"]) or list(m["all_docs"])
            return {
                "subject_id": m["subject_id"],
                "subject_name": m["subject_name"],
                "source_file": mdocs[0] if len(mdocs) == 1 else "",
                "source_files": mdocs,
                "ambiguous_subjects": [],
                "unmatched_hint": "",
            }
        # Truly ambiguous across multiple owned subjects
        return {
            "subject_id": active_subject_id,
            "subject_name": next((str(s.get("name") or "") for s in owned_subjects if s.get("id") == active_subject_id), active_subject_id),
            "source_file": "",
            "source_files": [],
            "ambiguous_subjects": [m["subject_name"] for m in subject_matches],
            "unmatched_hint": "",
        }

    # No explicit cross-subject match: check if user asked specifically for an unknown subject hint
    chosen_sub_id = active_subject_id
    chosen_sub_name = next((str(s.get("name") or chosen_sub_id) for s in owned_subjects if s.get("id") == chosen_sub_id), chosen_sub_id)
    sub_docs = docs_by_subject.get(chosen_sub_id, [])
    chosen_doc = (active_doc or "").strip()
    if chosen_doc and chosen_doc not in sub_docs:
        chosen_doc = ""

    return {
        "subject_id": chosen_sub_id,
        "subject_name": chosen_sub_name or chosen_sub_id,
        "source_file": chosen_doc,
        "source_files": [chosen_doc] if chosen_doc else [],
        "ambiguous_subjects": [],
        "unmatched_hint": hint,
    }


def _extract_target_topic(
    query: str,
    outline: List[Dict[str, Any]],
    entity_context: Dict[str, Any],
    topic_memory: List[str],
    docs_by_subject: Optional[List[str]] = None,
) -> Tuple[str, str, bool]:
    """
    Extract `(topic, matched_doc_from_outline, needs_clarification)` from user query or
    active conversation context.
    """
    q_low = " ".join(str(query or "").lower().split())
    best_title = ""
    best_doc = ""
    best_score = 0

    for item in outline or []:
        title = str(item.get("title") or item.get("topic") or "").strip()
        if not title:
            continue
        t_low = re.sub(r"^\d+[\.\)]\s*", "", title).strip().lower()
        t_words = [w for w in re.findall(r"[a-z0-9]{3,}", t_low) if w not in _STOP_TOPIC_WORDS]
        if t_low and len(t_low) >= 3 and re.search(rf"\b{re.escape(t_low)}\b", q_low):
            score = len(t_low) + 100
        else:
            hits = sum(1 for w in t_words if re.search(rf"\b{re.escape(w)}\b", q_low))
            score = hits * 10 if hits > 0 else 0
        if score > best_score:
            best_score = score
            best_title = title
            best_doc = str(item.get("file") or "").strip()

    if best_title:
        return best_title, best_doc, False

    # Look for explicit topic pattern ("weak in X", "quiz on X", "flashcards on X", "explain X")
    doc_stems = {
        w
        for fn in (docs_by_subject or [])
        for w in re.split(r"[_\-\s.]+", fn.lower())
        if len(w) >= 3
    }
    m_exp = re.search(
        r"\b(?:weak\s+in|improve\s+in|quiz\s+(?:me\s+)?on|mcqs?\s+on|questions?\s+on|flashcards?\s+(?:on|for)|explain|understand|about)\s+([a-z0-9][a-z0-9\s\-]{1,45})",
        q_low,
    )
    if m_exp:
        cand = re.split(r"\b(?:from|using|in\s+detail|simply|please)\b|[?!.]", m_exp.group(1), maxsplit=1)[0].strip()
        kept = [w for w in re.findall(r"[a-z0-9\-]+", cand) if w not in _STOP_TOPIC_WORDS]
        if kept and not all(w in doc_stems for w in kept):
            return " ".join(kept), "", False

    # Follow-up reference resolution ("it", "this", "another quiz", "harder quiz", "plan for this")
    is_anaphoric = bool(
        re.search(r"\b(?:it|this|that|another|same|more|harder|easier|simpler)\b", q_low)
    )
    if is_anaphoric:
        prior_ent = str((entity_context or {}).get("main_entity") or "").strip()
        if prior_ent and prior_ent.lower() not in ("current news", "weather"):
            return prior_ent, str((entity_context or {}).get("source_file") or ""), False
        for t in topic_memory or []:
            tc = str(t or "").strip()
            if tc and not tc.startswith("__"):
                return tc, "", False
        return "", "", True

    return "", "", False


def understand_request(
    message: str,
    *,
    student_id: str,
    active_subject_id: str,
    active_doc: str = "",
    owned_subjects: Optional[List[Dict[str, Any]]] = None,
    docs_by_subject: Optional[Dict[str, List[str]]] = None,
    outline_by_subject: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    conv_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Classify student request into intent, subject, document scope, topic, parameters,
    and whether it should invoke the multi-step Phase 5 orchestrator vs direct Phase 1-4.3.2 chat.
    """
    q = " ".join(str(message or "").split()).strip()
    q_low = q.lower()
    conv = conv_state or {}
    entity_ctx = conv.get("entity_context") or {}
    topic_mem = conv.get("topic_memory") or []

    owned = owned_subjects or []
    docs_map = docs_by_subject or {}
    outlines_map = outline_by_subject or {}

    req_hint = _extract_requested_scope_hint(q)
    match_res = _match_subject_and_doc(
        q,
        owned,
        active_subject_id,
        active_doc,
        docs_map,
        outline_by_subject=outlines_map,
        requested_hint=req_hint,
    )
    sub_id = match_res["subject_id"]
    sub_name = match_res["subject_name"]
    resolved_doc = match_res["source_file"]
    resolved_docs = list(match_res["source_files"])
    ambiguous_subs = list(match_res["ambiguous_subjects"])
    unmatched_hint = str(match_res["unmatched_hint"] or "")

    sub_outline = outlines_map.get(sub_id, [])
    target_topic, topic_doc, needs_topic_clar = _extract_target_topic(
        q,
        sub_outline,
        entity_ctx,
        topic_mem,
        docs_by_subject=docs_map.get(sub_id, []),
    )
    if topic_doc and not resolved_doc and not resolved_docs:
        resolved_doc = topic_doc
        resolved_docs = [topic_doc]

    # Parse quiz / planner parameters
    m_cnt = _MCQ_COUNT_RE.search(q)
    num_questions = max(3, min(10, int(m_cnt.group(1)))) if m_cnt else 5

    difficulty = "medium"
    if re.search(r"\b(?:hard|harder|tough|challenging|difficult|advanced)\b", q_low):
        difficulty = "hard"
    elif re.search(r"\b(?:easy|easier|basic|beginner)\b", q_low):
        difficulty = "easy"
    elif re.search(r"\bmixed\b", q_low):
        difficulty = "mixed"

    style = ""
    if re.search(r"\b(?:simple|simpler|simply|beginner|easier\s+to\s+understand)\b", q_low):
        style = "learn"
    elif re.search(r"\b(?:step[\s-]by[\s-]step|step\s+by\s+step)\b", q_low):
        style = "step_by_step"
    elif re.search(r"\bexam[\s-]oriented\b|\bexam\s+answer\b", q_low):
        style = "exam_mode"

    days = None
    m_days = _DAYS_RE.search(q_low)
    if m_days:
        if m_days.group(1):
            days = max(1, min(90, int(m_days.group(1))))
        else:
            days = 7

    hours_per_day = None
    m_hrs = _HOURS_RE.search(q_low)
    if m_hrs:
        try:
            hv = float(m_hrs.group(1))
            if 0.25 <= hv <= 16.0:
                hours_per_day = hv
        except ValueError:
            pass

    # Check Phase 4.3.1 weather & Phase 4.3 current news FIRST cleanly
    weather_info = source_router.detect_weather_query(q, entity_context=entity_ctx)
    news_info = source_router.detect_time_sensitive_query(q)
    if weather_info.get("is_weather"):
        return {
            "intent": "current_weather",
            "should_orchestrate_directly": False,
            "subject_id": sub_id,
            "subject_name": sub_name,
            "source_file": "",
            "topic": "",
            "location": weather_info.get("location") or "",
            "needs_clarification": False,
            "clarification_message": "",
            "raw_query": q,
        }
    if news_info.get("is_current_news"):
        return {
            "intent": "current_news",
            "should_orchestrate_directly": False,
            "subject_id": sub_id,
            "subject_name": sub_name,
            "source_file": "",
            "topic": "",
            "needs_clarification": False,
            "clarification_message": "",
            "raw_query": q,
        }

    # Check destructive history deletion requests (never bypassed!)
    is_destructive = bool(
        re.search(
            r"\b(?:clear|delete|remove|wipe|reset|erase)\s+(?:all\s+|my\s+|the\s+)?"
            r"(?:quiz\s+history|quiz\s+attempts?|attempts?|study\s+plan(?:ner)?\s+history|study\s+plan|planner\s+history)\b",
            q_low,
        )
    )
    if is_destructive:
        dest_target = "study_plan_history" if re.search(r"\bplan(?:ner)?\b", q_low) else "quiz_history"
        return {
            "intent": "destructive_request",
            "destructive_target": dest_target,
            "should_orchestrate_directly": True,
            "subject_id": sub_id,
            "subject_name": sub_name,
            "source_file": resolved_doc,
            "topic": target_topic,
            "needs_clarification": False,
            "clarification_message": "",
            "raw_query": q,
        }

    # Distinguish multi-step agentic learning requests vs ordinary Q&A / news / follow-ups
    asks_quiz = bool(
        re.search(
            r"\b(?:give|generate|create|make|start|run)\s+(?:me\s+)?(?:a|an|another|\d+)?\s*"
            r"(?:harder\s+|easier\s+|practice\s+|targeted\s+|diagnostic\s+)?(?:mcqs?|quiz|questions?)\b"
            r"|\bquiz\s+me\b|\btest\s+me\b",
            q_low,
        )
    )
    asks_flashcards = bool(
        re.search(r"\b(?:make|create|generate|give)\s+(?:me\s+)?(?:\d+\s+)?flashcards?\b", q_low)
    )
    asks_assessment = bool(
        re.search(
            r"\bhow\s+am\s+i\s+doing\b|\bmy\s+(?:progress|mastery|weak\s+topics?|learning\s+gaps?|readiness|performance)\b"
            r"|\bwhat\s+are\s+my\s+weak\b|\bwhat\s+should\s+i\s+(?:study|revise|focus\s+on)\s+next\b",
            q_low,
        )
    )
    asks_study_plan = bool(
        re.search(
            r"\b(?:create|make|build|generate|adapt|update|revise)\s+(?:a\s+|an\s+|my\s+)?(?:(?:\w+|\d+)(?:-days?)?\s+){0,3}(?:adaptive\s+)?study\s+plan\b"
            r"|\bplan\s+for\s+(?:this|my\s+exam)\b|\bprepare\s+me\s+for\s+(?:my\s+)?.{0,30}exam\b",
            q_low,
        )
    )
    asks_learning_coaching = bool(
        re.search(
            r"\b(?:i(?:'| a)?m\s+)?(?:weak|struggling|stuck)\s+in\b.{0,80}\b(?:help|improve|prepare)\b"
            r"|\bhelp\s+me\s+(?:improve|prepare|master)\b"
            r"|\bpreparing\s+for\s+(?:my\s+)?.{0,40}exam\b",
            q_low,
        )
    )

    if asks_learning_coaching and not asks_study_plan:
        intent = "learning_goal"
    elif asks_study_plan:
        intent = "exam_prep_plan"
    elif asks_quiz:
        intent = "quiz_request"
    elif asks_flashcards:
        intent = "flashcards_request"
    elif asks_assessment:
        intent = "assessment_status"
    elif re.search(r"\b(?:explain|teach|understand|what\s+is|define)\b", q_low):
        intent = "explain"
    else:
        intent = "general_tutor"

    should_direct = intent in (
        "learning_goal",
        "assessment_status",
        "exam_prep_plan",
        "quiz_request",
        "flashcards_request",
        "destructive_request",
    )

    # Check unresolved anaphoric quiz/plan target or ambiguous/missing explicit subject cleanly
    clar_msg = ""
    clar_options: List[str] = []
    if intent == "exam_prep_plan" and ambiguous_subs:
        clar_msg = (
            f"Multiple subjects match **'{req_hint}'** ({', '.join(ambiguous_subs)}). "
            f"Please select which subject you would like me to build a study plan for."
        )
        clar_options = ambiguous_subs
    elif intent == "exam_prep_plan" and unmatched_hint and owned:
        avail_names = [str(s.get("name") or s.get("id") or "") for s in owned if s.get("name") or s.get("id")]
        clar_msg = (
            f"I couldn't find any uploaded subject or notes matching **'{unmatched_hint}'**. "
            f"Available subjects: {', '.join(avail_names) or 'none'}. Please select a subject or upload {unmatched_hint} notes first."
        )
        clar_options = avail_names[:6]
    elif needs_topic_clar and intent in ("quiz_request", "flashcards_request"):
        clar_msg = "Which topic would you like me to generate a quiz or flashcards on?"

    return {
        "intent": intent,
        "should_orchestrate_directly": should_direct,
        "subject_id": sub_id,
        "subject_name": sub_name,
        "source_file": resolved_doc,
        "source_files": resolved_docs,
        "requested_scope_hint": req_hint,
        "topic": target_topic,
        "num_questions": num_questions,
        "difficulty": difficulty,
        "style": style or "step_by_step",
        "days": days,
        "hours_per_day": hours_per_day,
        "needs_clarification": bool(clar_msg),
        "clarification_message": clar_msg,
        "clarification_options": clar_options,
        "raw_query": q,
    }


def plan_tools(understood: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    """
    Plan the MINIMUM sequence of batches `[[parallel_batch], [sequential_batch], ...]`.
    Independent read-only lookups run concurrently in Phase 1 when beneficial;
    dependent generation/recommendation/planning steps run sequentially afterwards.
    """
    intent = understood.get("intent")
    sub_id = understood["subject_id"]
    doc = understood.get("source_file") or ""
    topic = understood.get("topic") or ""

    if intent == "current_news":
        return [[{"tool": "get_current_news", "args": {"query": understood.get("raw_query") or "Today's news"}}]]
    if intent == "current_weather":
        w_args: Dict[str, Any] = {"query": understood.get("raw_query") or ""}
        if understood.get("location"):
            w_args["location"] = understood["location"]
        return [[{"tool": "get_current_weather", "args": w_args}]]

    if intent == "explain":
        q_str = understood.get("raw_query") or topic
        return [
            [
                {"tool": "get_learning_profile", "args": {"subject_id": sub_id}},
                {"tool": "get_uploaded_documents", "args": {"subject_id": sub_id, "source_file": doc}},
            ],
            [
                {
                    "tool": "explain_topic",
                    "args": {
                        "subject_id": sub_id,
                        "query": q_str,
                        "topic": topic,
                        "source_file": doc,
                        "style": understood.get("style") or "step_by_step",
                    },
                }
            ],
        ]

    if intent == "assessment_status":
        return [
            [
                {"tool": "get_learning_profile", "args": {"subject_id": sub_id}},
                {"tool": "get_topic_mastery", "args": {"subject_id": sub_id, "topic": topic, "source_file": doc}},
                {"tool": "get_quiz_history", "args": {"subject_id": sub_id, "source_file": doc, "limit": 10}},
            ],
            [
                {"tool": "recommend_revision", "args": {"subject_id": sub_id, "topic": topic, "source_file": doc}},
            ],
        ]

    if intent == "quiz_request":
        t_name = topic or understood.get("subject_name") or "General Assessment"
        return [
            [{"tool": "get_uploaded_documents", "args": {"subject_id": sub_id, "source_file": doc}}],
            [
                {
                    "tool": "generate_quiz",
                    "args": {
                        "subject_id": sub_id,
                        "topic": t_name,
                        "source_file": doc,
                        "difficulty": understood.get("difficulty") or "medium",
                        "num_questions": int(understood.get("num_questions") or 5),
                        "is_diagnostic": not bool(topic),
                    },
                }
            ],
        ]

    if intent == "flashcards_request":
        t_name = topic or "Core Concepts"
        return [
            [{"tool": "get_uploaded_documents", "args": {"subject_id": sub_id, "source_file": doc}}],
            [
                {
                    "tool": "generate_flashcards",
                    "args": {"subject_id": sub_id, "topic": t_name, "source_file": doc, "count": 5},
                }
            ],
        ]

    if intent == "exam_prep_plan":
        doc_list = [d for d in (understood.get("source_files") or []) if d]
        plan_args: Dict[str, Any] = {
            "subject_id": sub_id,
            "scope": "subject",
            "source_file": doc,
            "focus_topic": topic,
        }
        if doc_list:
            plan_args["source_files"] = doc_list
        if understood.get("days"):
            plan_args["days"] = int(understood["days"])
        if understood.get("hours_per_day"):
            plan_args["hours_per_day"] = float(understood["hours_per_day"])
        return [
            [
                {"tool": "get_learning_profile", "args": {"subject_id": sub_id}},
                {"tool": "get_uploaded_documents", "args": {"subject_id": sub_id, "source_file": doc}},
                {"tool": "get_topic_mastery", "args": {"subject_id": sub_id, "topic": topic, "source_file": doc}},
                {"tool": "get_study_plan", "args": {"subject_id": sub_id}},
            ],
            [
                {"tool": "recommend_revision", "args": {"subject_id": sub_id, "topic": topic, "source_file": doc}},
                {"tool": "create_or_adapt_study_plan", "args": plan_args},
            ],
        ]

    if intent == "learning_goal":
        batches: List[List[Dict[str, Any]]] = [
            [
                {"tool": "get_learning_profile", "args": {"subject_id": sub_id}},
                {"tool": "get_uploaded_documents", "args": {"subject_id": sub_id, "source_file": doc}},
                {"tool": "get_topic_mastery", "args": {"subject_id": sub_id, "topic": topic, "source_file": doc}},
                {"tool": "get_quiz_history", "args": {"subject_id": sub_id, "source_file": doc, "limit": 8}},
            ],
        ]
        seq_batch: List[Dict[str, Any]] = [
            {
                "tool": "explain_topic",
                "args": {
                    "subject_id": sub_id,
                    "query": f"Explain {topic}" if topic else understood.get("raw_query"),
                    "topic": topic,
                    "source_file": doc,
                    "style": understood.get("style") or "step_by_step",
                },
            },
        ]
        if topic:
            seq_batch.append({
                "tool": "generate_quiz",
                "args": {
                    "subject_id": sub_id,
                    "topic": topic,
                    "source_file": doc,
                    "difficulty": understood.get("difficulty") or "medium",
                    "num_questions": 3,
                    "is_diagnostic": False,
                },
            })
        seq_batch.append({"tool": "recommend_revision", "args": {"subject_id": sub_id, "topic": topic, "source_file": doc}})
        batches.append(seq_batch)
        return batches

    return []


# -----------------------------------------------------------------------------
# Bounded Agent Executor & Approval Coordinator
# -----------------------------------------------------------------------------

_READABLE_TOOL_LABELS = {
    "get_learning_profile": "Checked your learning preferences",
    "get_uploaded_documents": "Located relevant uploaded notes",
    "get_topic_mastery": "Reviewed your topic mastery and evidence",
    "get_quiz_history": "Checked previous quiz attempts",
    "explain_topic": "Prepared a source-grounded explanation",
    "generate_quiz": "Prepared a targeted practice quiz",
    "generate_flashcards": "Generated revision flashcards",
    "get_study_plan": "Checked your current study plan",
    "recommend_revision": "Evaluated next revision priorities",
    "create_or_adapt_study_plan": "Proposed a study-plan draft awaiting your approval",
    "search_web": "Researched verified online sources",
    "general_knowledge_answer": "Prepared an educational explanation",
    "get_current_news": "Retrieved verified current news headlines",
    "get_current_weather": "Retrieved live weather data",
}


class AgentOrchestrator:
    """
    Bounded multi-step Agentic Learning Orchestrator with schema validation,
    authorization scoping, deduplication, failure honesty, and approval gating.
    """

    def __init__(
        self,
        *,
        student_id: str,
        tool_impls: Dict[str, Callable[..., Dict[str, Any]]],
        max_calls: int = MAX_TOOL_CALLS,
        max_iterations: int = MAX_ITERATIONS,
        max_seconds: float = MAX_EXECUTION_SECONDS,
    ):
        self.student_id = (student_id or db.DEFAULT_STUDENT_ID).strip() or db.DEFAULT_STUDENT_ID
        self.tool_impls = tool_impls or {}
        self.max_calls = max(1, min(16, int(max_calls)))
        self.max_iterations = max(1, min(6, int(max_iterations)))
        self.max_seconds = max(5.0, float(max_seconds))

    def _validate_authorization(self, tool_name: str, args: Dict[str, Any]) -> Optional[str]:
        sub_id = str(args.get("subject_id") or "").strip()
        if sub_id and not db.verify_subject_ownership(sub_id, self.student_id):
            return f"Unauthorized: subject '{sub_id}' is not owned by the current student."
        src_doc = str(args.get("source_file") or "").strip()
        if src_doc and sub_id and not db.verify_document_ownership(sub_id, src_doc, self.student_id):
            return f"Unauthorized or missing document '{src_doc}' in subject '{sub_id}'."
        for sf in (args.get("source_files") or []):
            s_fn = str(sf or "").strip()
            if s_fn and sub_id and not db.verify_document_ownership(sub_id, s_fn, self.student_id):
                return f"Unauthorized or missing document '{s_fn}' in subject '{sub_id}'."
        return None

    def _execute_single(
        self,
        tool_name: str,
        raw_args: Dict[str, Any],
        seen_calls: set,
        start_ts: float,
        actions_log: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if len(actions_log) >= self.max_calls:
            err = f"Stopped: maximum tool-call limit ({self.max_calls}) reached."
            actions_log.append({"tool": tool_name, "label": _READABLE_TOOL_LABELS.get(tool_name, tool_name), "status": "failed", "detail": err})
            return {"ok": False, "error": err, "limit_reached": True}

        if (time.monotonic() - start_ts) > self.max_seconds:
            err = f"Stopped: execution time budget ({self.max_seconds}s) exceeded."
            actions_log.append({"tool": tool_name, "label": _READABLE_TOOL_LABELS.get(tool_name, tool_name), "status": "failed", "detail": err})
            return {"ok": False, "error": err, "limit_reached": True}

        ok_schema, clean_args, schema_err = validate_tool_call(tool_name, raw_args)
        if not ok_schema:
            actions_log.append({"tool": tool_name, "label": tool_name, "status": "failed", "detail": schema_err})
            return {"ok": False, "error": schema_err, "validation_error": True}

        auth_err = self._validate_authorization(tool_name, clean_args)
        if auth_err:
            actions_log.append({"tool": tool_name, "label": _READABLE_TOOL_LABELS.get(tool_name, tool_name), "status": "failed", "detail": auth_err})
            return {"ok": False, "error": auth_err, "unauthorized": True}

        call_sig = params_digest(tool_name, clean_args)
        if call_sig in seen_calls:
            return {"ok": True, "duplicate_skipped": True, "summary": "Skipped duplicate tool invocation."}
        seen_calls.add(call_sig)

        impl = self.tool_impls.get(tool_name)
        if not callable(impl):
            err = f"Tool '{tool_name}' is not bound in runtime."
            actions_log.append({"tool": tool_name, "label": _READABLE_TOOL_LABELS.get(tool_name, tool_name), "status": "failed", "detail": err})
            return {"ok": False, "error": err}

        t0 = time.monotonic()
        try:
            res = impl(**clean_args)
            if not isinstance(res, dict):
                res = {"ok": False, "error": f"Tool '{tool_name}' returned invalid payload."}
        except Exception as exc:
            logger_msg = str(exc) or "Tool execution error."
            res = {"ok": False, "error": logger_msg}

        dur_ms = int((time.monotonic() - t0) * 1000)
        ok_res = bool(res.get("ok"))
        status_lbl = (
            "awaiting_approval"
            if (ok_res and TOOL_REGISTRY[tool_name]["permission"] == "requires_approval")
            else ("completed" if ok_res else "failed")
        )
        actions_log.append({
            "step": len(actions_log) + 1,
            "tool": tool_name,
            "label": _READABLE_TOOL_LABELS.get(tool_name, tool_name),
            "status": status_lbl,
            "duration_ms": dur_ms,
            "detail": str(res.get("summary") or res.get("error") or ""),
        })
        return res

    def run_plan(
        self,
        *,
        understood: Dict[str, Any],
        tool_batches: Optional[List[List[Dict[str, Any]]]] = None,
        conversation_id: str = "default",
    ) -> Dict[str, Any]:
        start_ts = time.monotonic()
        sub_id = understood["subject_id"]
        sub_name = understood.get("subject_name") or sub_id
        doc_scope = understood.get("source_file") or ""
        topic = understood.get("topic") or ""
        intent = understood.get("intent") or "general_tutor"

        # Clarification needed cleanly before calling tools
        if understood.get("needs_clarification"):
            return {
                "ok": True,
                "status": "needs_clarification",
                "needs_clarification": True,
                "clarification_options": list(understood.get("clarification_options") or []),
                "answer": understood.get("clarification_message") or "Could you clarify which topic you mean?",
                "sources": [],
                "web_sources": [],
                "source_mode": "notes_only",
                "actions": [],
                "artifacts": {},
                "pending_approval": None,
                "understood": understood,
            }

        # Destructive history requests ALWAYS require explicit confirmation (never executed directly)
        if intent == "destructive_request":
            target_kind = understood.get("destructive_target") or "quiz_history"
            if target_kind == "study_plan_history":
                hist = db.list_study_plans(student_id=self.student_id, subject_id=sub_id, include_all_scope=True)
                plans_cnt = int((hist.get("summary") or {}).get("total_plans") or 0)
                if plans_cnt == 0:
                    return {
                        "ok": True,
                        "status": "completed",
                        "answer": f"There is no saved study planner history to delete for **{sub_name}**.",
                        "sources": [],
                        "web_sources": [],
                        "source_mode": "notes_only",
                        "actions": [{"step": 1, "tool": "get_study_plan", "label": "Checked study planner history", "status": "completed", "detail": "0 saved plans found."}],
                        "artifacts": {"planner_history": hist},
                        "pending_approval": None,
                        "understood": understood,
                    }
                payload = {"subject_id": sub_id, "include_active": False}
                prop_sum = (
                    f"Clear archived/completed study planner history for {sub_name} "
                    f"(active plan, quiz attempts, topic mastery, notes, flashcards, and profile remain preserved)."
                )
                appr = db.create_pending_approval(
                    student_id=self.student_id,
                    subject_id=sub_id,
                    conversation_id=conversation_id,
                    tool_name="clear_study_plan_history",
                    action_type="clear_study_plan_history",
                    params_hash=params_digest("clear_study_plan_history", payload),
                    payload=payload,
                    proposal_summary=prop_sum,
                )
                ans = (
                    f"### Confirmation Required — Clear Study Planner History\n\n"
                    f"Before deleting any records, please confirm you want to clear your historical study plans for **{sub_name}**.\n\n"
                    f"- **Will remove:** Archived/completed study plans (active plans, quiz history, topic mastery, documents, flashcards, and Learning Profile stay safe).\n"
                    f"- Click **Confirm Delete** below (or manage plans directly in **Study Planner**)."
                )
                return {
                    "ok": True,
                    "status": "awaiting_approval",
                    "answer": ans,
                    "sources": [],
                    "web_sources": [],
                    "source_mode": "notes_only",
                    "actions": [{"step": 1, "tool": "clear_study_plan_history", "label": "Prepared confirmation request for study planner history", "status": "awaiting_approval", "detail": prop_sum}],
                    "artifacts": {"planner_history": hist},
                    "pending_approval": appr,
                    "understood": understood,
                }

            attempts = db.get_quiz_attempts(sub_id, limit=50, student_id=self.student_id, source_file=doc_scope)
            if not attempts:
                return {
                    "ok": True,
                    "status": "completed",
                    "answer": f"Quiz history for **{sub_name}**{f' ({doc_scope})' if doc_scope else ''} is already empty — nothing to delete.",
                    "sources": [],
                    "web_sources": [],
                    "source_mode": "notes_only",
                    "actions": [{"step": 1, "tool": "get_quiz_history", "label": "Checked quiz history", "status": "completed", "detail": "0 quiz attempts found."}],
                    "artifacts": {"quiz_history": []},
                    "pending_approval": None,
                    "understood": understood,
                }
            payload = {"subject_id": sub_id, "source_file": doc_scope}
            scope_lbl = f"{sub_name} ({doc_scope})" if doc_scope else sub_name
            prop_sum = (
                f"Clear {len(attempts)} quiz attempt(s) and recalculate topic mastery for {scope_lbl} "
                f"(uploaded notes, Learning Profile, flashcards, and study plans remain untouched)."
            )
            appr = db.create_pending_approval(
                student_id=self.student_id,
                subject_id=sub_id,
                conversation_id=conversation_id,
                tool_name="clear_quiz_history",
                action_type="clear_quiz_history",
                params_hash=params_digest("clear_quiz_history", payload),
                payload=payload,
                proposal_summary=prop_sum,
            )
            ans = (
                f"### Confirmation Required — Clear Quiz History\n\n"
                f"I found **{len(attempts)}** recorded quiz attempt(s) under **{scope_lbl}**.\n\n"
                f"- **Will delete:** All {len(attempts)} quiz attempt(s) and their answer records, resetting affected topics to *Not Assessed*.\n"
                f"- **Will preserve:** Uploaded documents, Learning Profile, flashcards, and study plans.\n\n"
                f"Confirm below to execute this deletion safely using the Phase 4.3.2 confirmation workflow."
            )
            return {
                "ok": True,
                "status": "awaiting_approval",
                "answer": ans,
                "sources": [],
                "web_sources": [],
                "source_mode": "notes_only",
                "actions": [{"step": 1, "tool": "clear_quiz_history", "label": "Prepared confirmation request for quiz history deletion", "status": "awaiting_approval", "detail": prop_sum}],
                "artifacts": {"quiz_history": attempts},
                "pending_approval": appr,
                "understood": understood,
            }

        batches = tool_batches if tool_batches is not None else plan_tools(understood)
        actions_log: List[Dict[str, Any]] = []
        artifacts: Dict[str, Any] = {}
        seen_calls = set()
        iterations = 0
        any_failed = False

        for batch in batches:
            if iterations >= self.max_iterations or len(actions_log) >= self.max_calls:
                break
            iterations += 1

            # Execute independent read-only batches concurrently cleanly
            all_ro = len(batch) > 1 and all(
                TOOL_REGISTRY.get(step.get("tool", ""), {}).get("permission") == "read_only"
                for step in batch
            )
            if all_ro:
                batch_results: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                # Pre-validate sequentially so limit/dedup/log ordering stays deterministic
                valid_specs: List[Tuple[str, Dict[str, Any], str]] = []
                for step in batch:
                    tname = str(step.get("tool") or "").strip()
                    targs = step.get("args") or {}
                    if len(actions_log) + len(valid_specs) >= self.max_calls:
                        err = f"Stopped: maximum tool-call limit ({self.max_calls}) reached."
                        actions_log.append({"step": len(actions_log) + 1, "tool": tname, "label": tname, "status": "failed", "detail": err})
                        any_failed = True
                        break
                    ok_s, clean_a, s_err = validate_tool_call(tname, targs)
                    if not ok_s:
                        actions_log.append({"step": len(actions_log) + 1, "tool": tname, "label": tname, "status": "failed", "detail": s_err})
                        any_failed = True
                        continue
                    auth_e = self._validate_authorization(tname, clean_a)
                    if auth_e:
                        actions_log.append({"step": len(actions_log) + 1, "tool": tname, "label": tname, "status": "failed", "detail": auth_e})
                        any_failed = True
                        continue
                    sig = params_digest(tname, clean_a)
                    if sig in seen_calls:
                        continue
                    seen_calls.add(sig)
                    valid_specs.append((tname, clean_a, sig))

                if valid_specs:
                    with ThreadPoolExecutor(max_workers=min(4, len(valid_specs))) as pool:
                        futs = []
                        for tname, clean_a, _ in valid_specs:
                            impl = self.tool_impls.get(tname)
                            if callable(impl):
                                futs.append((tname, pool.submit(impl, **clean_a)))
                            else:
                                futs.append((tname, None))
                        for tname, fut in futs:
                            t0_b = time.monotonic()
                            if fut is None:
                                r = {"ok": False, "error": f"Tool '{tname}' is not bound in runtime."}
                            else:
                                try:
                                    r = fut.result(timeout=max(5.0, self.max_seconds - (time.monotonic() - start_ts)))
                                    if not isinstance(r, dict):
                                        r = {"ok": False, "error": "Invalid tool response."}
                                except Exception as exc:
                                    r = {"ok": False, "error": str(exc) or "Tool execution error."}
                            dur_b = int((time.monotonic() - t0_b) * 1000)
                            ok_r = bool(r.get("ok"))
                            if not ok_r:
                                any_failed = True
                            actions_log.append({
                                "step": len(actions_log) + 1,
                                "tool": tname,
                                "label": _READABLE_TOOL_LABELS.get(tname, tname),
                                "status": "completed" if ok_r else "failed",
                                "duration_ms": dur_b,
                                "detail": str(r.get("summary") or r.get("error") or ""),
                            })
                            batch_results.append(({"tool": tname}, r))
                for spec_d, r in batch_results:
                    if r.get("ok"):
                        akey = r.get("artifact_key") or spec_d["tool"]
                        artifacts[akey] = r.get("data")
            else:
                for step in batch:
                    tname = str(step.get("tool") or "").strip()
                    targs = dict(step.get("args") or {})
                    # Enrich dependent calls cleanly from earlier verified read artifacts
                    if tname == "explain_topic" and not targs.get("source_file") and artifacts.get("documents"):
                        doc_match = _find_best_doc_for_topic(targs.get("topic") or topic, artifacts["documents"])
                        if doc_match:
                            targs["source_file"] = doc_match
                    if tname == "generate_quiz" and not targs.get("source_file") and artifacts.get("documents"):
                        doc_match = _find_best_doc_for_topic(targs.get("topic") or topic, artifacts["documents"])
                        if doc_match:
                            targs["source_file"] = doc_match

                    res = self._execute_single(tname, targs, seen_calls, start_ts, actions_log)
                    if res.get("ok") and not res.get("duplicate_skipped"):
                        akey = res.get("artifact_key") or tname
                        artifacts[akey] = res.get("data")
                    elif not res.get("ok"):
                        any_failed = True
                        if res.get("limit_reached") or res.get("unauthorized") or res.get("validation_error"):
                            break

        # Build final synthesized payload + pending approval if study plan drafted
        return self._synthesize_response(
            understood=understood,
            actions_log=actions_log,
            artifacts=artifacts,
            any_failed=any_failed,
            conversation_id=conversation_id,
        )

    def _synthesize_response(
        self,
        *,
        understood: Dict[str, Any],
        actions_log: List[Dict[str, Any]],
        artifacts: Dict[str, Any],
        any_failed: bool,
        conversation_id: str,
    ) -> Dict[str, Any]:
        sub_id = understood["subject_id"]
        sub_name = understood.get("subject_name") or sub_id
        doc_scope = understood.get("source_file") or ""
        topic = understood.get("topic") or ""
        intent = understood.get("intent") or "general_tutor"

        pending_approval = None
        sources: List[Dict[str, Any]] = []
        web_sources: List[Dict[str, Any]] = []
        source_mode = "notes_only"
        quiz_artifact = artifacts.get("quiz")
        flashcards_artifact = artifacts.get("flashcards")
        sections: List[str] = []

        # Create real parameter-bound approval if create_or_adapt_study_plan drafted a proposal
        plan_proposal = artifacts.get("plan_proposal")
        if isinstance(plan_proposal, dict) and plan_proposal.get("draft"):
            draft_data = plan_proposal["draft"]
            has_existing_active = bool(plan_proposal.get("existing_active_plan"))
            appr_docs = draft_data.get("scope_documents") or draft_data.get("source_documents") or ([] if not doc_scope else [doc_scope])
            eff_scope_doc = draft_data.get("scope_document") or (appr_docs[0] if len(appr_docs) == 1 else ", ".join(appr_docs))
            appr_payload = {
                "subject_id": draft_data.get("subject_id") or sub_id,
                "subject_name": draft_data.get("subject_name") or sub_name,
                "days": draft_data.get("days") or len(draft_data.get("plan") or []),
                "hours_per_day": draft_data.get("hours_per_day") or 2.0,
                "exam_date": draft_data.get("exam_date") or "",
                "scope_mode": draft_data.get("scope_mode") or "subject",
                "scope_document": eff_scope_doc,
                "scope_documents": appr_docs,
                "is_starter_plan": bool(draft_data.get("is_starter_plan", False)),
                "deferred_topics": draft_data.get("deferred_topics") or [],
                "assumptions": draft_data.get("assumptions") or {},
                "plan": draft_data.get("plan") or [],
            }
            doc_summary_tag = f" ({eff_scope_doc})" if eff_scope_doc else ""
            change_note = (
                "Approving will archive your current active plan and activate this new schedule without deleting quiz history or mastery."
                if has_existing_active
                else "Approving will save this schedule as your active study plan."
            )
            prop_sum = (
                f"Save {appr_payload['days']}-day study plan ({appr_payload['hours_per_day']}h/day, "
                f"{len(appr_payload['plan'])} session(s)) for {appr_payload['subject_name']}{doc_summary_tag}. {change_note}"
            )
            pending_approval = db.create_pending_approval(
                student_id=self.student_id,
                subject_id=sub_id,
                conversation_id=conversation_id,
                tool_name="create_or_adapt_study_plan",
                action_type="approve_study_plan",
                params_hash=params_digest("approve_study_plan", appr_payload),
                payload=appr_payload,
                proposal_summary=prop_sum,
            )

        # Pull sources & primary explanation when explain_topic / current_news / current_weather / search_web ran
        exp_data = artifacts.get("explanation") or artifacts.get("news") or artifacts.get("weather") or artifacts.get("web_research")
        if isinstance(exp_data, dict):
            sources = list(exp_data.get("sources") or [])
            web_sources = list(exp_data.get("web_sources") or [])
            source_mode = str(exp_data.get("source_mode") or "notes_only")

        prof_data = artifacts.get("learning_profile") or {}
        mastery_data = artifacts.get("mastery") or {}
        hist_data = artifacts.get("quiz_history")
        rec_data = artifacts.get("revision_recommendations") or {}

        # Format concise student-friendly summary for multi-step goals
        if intent in ("news", "current_news", "weather", "current_weather") and isinstance(exp_data, dict) and exp_data.get("answer"):
            final_answer = exp_data["answer"]
        elif intent == "explain" and isinstance(exp_data, dict) and exp_data.get("answer"):
            final_answer = exp_data["answer"]
        elif intent == "assessment_status":
            sections.append(f"### Learning Progress & Mastery — {sub_name}{f' ({doc_scope})' if doc_scope else ''}")
            sc = (mastery_data.get("summary_counts") or {}) if isinstance(mastery_data, dict) else {}
            gd = (mastery_data.get("gap_detector") or {}) if isinstance(mastery_data, dict) else {}
            q_att_cnt = len(hist_data) if isinstance(hist_data, list) else 0
            if q_att_cnt == 0 and int(sc.get("assessed") or 0) == 0:
                sections.append(
                    "No quiz attempts have been submitted for this selection yet, so topics currently show **Not Assessed** rather than assuming weakness or mastery."
                )
            else:
                sections.append(
                    f"- **Questions Attempted:** {gd.get('questions_attempted', 0)} · **Overall Accuracy:** "
                    f"{gd.get('overall_accuracy_pct') if gd.get('overall_accuracy_pct') is not None else 'Insufficient data'}%\n"
                    f"- **Mastered (Strong):** {sc.get('mastered', 0)} · **Improving:** {sc.get('gap_improving', 0)} · "
                    f"**Needs Revision:** {sc.get('needs_revision', 0)} · **Insufficient Evidence:** {sc.get('insufficient_evidence', 0)} · "
                    f"**Not Assessed:** {sc.get('gap_not_assessed', 0)}"
                )
            weak_list = gd.get("needs_revision_topics") or []
            insuff_list = gd.get("insufficient_evidence_topics") or []
            if weak_list:
                sections.append("**Priority Topics Needing Revision:** " + ", ".join(f"{t['topic']} ({t.get('accuracy_pct', 0)}%)" for t in weak_list[:4]))
            if insuff_list:
                sections.append("**Needs More Evidence (do not treat as mastered yet):** " + ", ".join(f"{t['topic']} ({t.get('attempt_count', 1)} attempt, {t.get('total', 0)} Qs)" for t in insuff_list[:4]))
            if rec_data.get("recommendations"):
                sections.append("#### Recommended Next Steps\n" + "\n".join(f"- {r}" for r in rec_data["recommendations"][:4]))
            final_answer = "\n\n".join(sections)
        elif intent == "exam_prep_plan":
            if isinstance(plan_proposal, dict) and plan_proposal.get("draft"):
                d = plan_proposal["draft"]
                plan_sub_name = str(d.get("subject_name") or sub_name or sub_id).strip()
                plan_docs = [str(x).strip() for x in (d.get("scope_documents") or d.get("source_documents") or []) if str(x).strip()]
                if not plan_docs and d.get("scope_document"):
                    plan_docs = [str(d["scope_document"]).strip()]
                docs_label = ", ".join(f"`{fn}`" for fn in plan_docs) if plan_docs else "Selected subject notes"
                rows = list(d.get("plan") or [])
                avail_min = int(d.get("daily_minutes_budget") or round(float(d.get("hours_per_day") or 2) * 60))
                sched_day_min = int(d.get("scheduled_minutes_per_day") or (round(sum(int(r.get("duration_minutes") or 0) for r in rows) / max(1, int(d.get("days") or 1))) if rows else 0))
                rem_day_min = max(0, avail_min - sched_day_min)
                tot_sched_min = int(d.get("total_scheduled_minutes") or sum(int(r.get("duration_minutes") or 0) for r in rows))

                avail_txt = planner_engine.format_duration_human(avail_min)
                sched_txt = planner_engine.format_duration_human(sched_day_min)
                rem_txt = planner_engine.format_duration_human(rem_day_min)
                tot_sched_txt = planner_engine.format_duration_human(tot_sched_min)

                rename_hint = (
                    "\n- *Tip: This subject is currently named **My Subject**. Use **Rename Subject** below or in Subjects to give it a custom name.*"
                    if plan_sub_name.lower() in ("my subject", "general", "notes")
                    else ""
                )

                sections.append(f"### Proposed Adaptive Study Plan — {plan_sub_name}")
                sections.append(
                    f"- **Subject:** {plan_sub_name}{rename_hint}\n"
                    f"- **Source Document(s):** {docs_label}\n"
                    f"- **Schedule:** **{d.get('days')} day(s)** · **{len(rows)} study session(s)**\n"
                    f"- **Available daily study time (max):** {avail_txt}\n"
                    f"- **Scheduled study time:** {sched_txt}/day ({tot_sched_txt} total)\n"
                    f"- **Remaining available time:** {rem_txt}/day *(daily hours are a ceiling; unallocated time stays free rather than padded with filler)*"
                )
                if plan_proposal.get("existing_active_plan"):
                    sections.append("*Note: Your existing active study plan has NOT been overwritten. Approve below only if you want to activate this proposed schedule.*")
                if rows:
                    lines_prev = [f"#### Complete Schedule Preview ({len(rows)} Session(s) Across {d.get('days')} Day(s))"]
                    for i, r in enumerate(rows):
                        u_lbl = f" [{r['unit_label']}]" if r.get("unit_label") else ""
                        role_lbl = " · Overview" if r.get("learning_role") == "overview" else ""
                        parent_lbl = f" · Under: {r['parent_topic']}" if r.get("parent_topic") else ""
                        src_lbl = f" · `{r['source_file']}`" if r.get("source_file") else ""
                        lines_prev.append(
                            f"- **Day {r.get('day', i + 1)}:** {r.get('topic', 'Topic')}{u_lbl} ({r.get('duration_minutes', 30)} min · {r.get('priority_tier', 'Priority')}{role_lbl}{parent_lbl}{src_lbl})"
                        )
                    sections.append("\n".join(lines_prev))
                else:
                    sections.append("No sessions could be scheduled within the requested budget/scope.")
            else:
                sections.append(f"### Proposed Adaptive Study Plan — {sub_name}")
                fail_err = next((a["detail"] for a in actions_log if a.get("status") == "failed"), "Could not build a study plan draft right now.")
                sections.append(f"Unable to generate the proposed study plan: {fail_err}")
            final_answer = "\n\n".join(sections)
        elif intent == "quiz_request":
            if isinstance(quiz_artifact, dict) and quiz_artifact.get("quiz"):
                qs = quiz_artifact["quiz"]
                q_doc = str(quiz_artifact.get("source_document") or "").strip()
                doc_part = f" from `{q_doc}`" if q_doc else ""
                sections.append(
                    f"### Practice Quiz Ready — {quiz_artifact.get('topic', topic)}\n\n"
                    f"Generated **{len(qs)} {quiz_artifact.get('difficulty', 'medium')} MCQ(s)**"
                    f"{doc_part}. "
                    f"This quiz has **not** been auto-submitted — click **Open & Solve Quiz** below to answer and submit it to update your mastery."
                )
            else:
                fail_err = next((a["detail"] for a in actions_log if a.get("status") == "failed"), "Quiz generation failed or is temporarily unavailable.")
                sections.append(f"### Quiz Unavailable\n\n{fail_err}")
            final_answer = "\n\n".join(sections)
        elif intent == "flashcards_request":
            cards = (flashcards_artifact.get("flashcards") or flashcards_artifact.get("cards") or []) if isinstance(flashcards_artifact, dict) else []
            if cards:
                fc_doc = str(flashcards_artifact.get("source_document") or "").strip()
                fc_doc_part = f" from `{fc_doc}`" if fc_doc else ""
                sections.append(
                    f"### Flashcards Created — {flashcards_artifact.get('topic', topic)}\n\n"
                    f"Generated **{len(cards)}** flashcard(s){fc_doc_part} saved to your Flashcards deck for spaced repetition."
                )
            else:
                fail_err = next((a["detail"] for a in actions_log if a.get("status") == "failed"), "Flashcard generation unavailable.")
                sections.append(f"### Flashcards Unavailable\n\n{fail_err}")
            final_answer = "\n\n".join(sections)
        else:
            # Combined personalized learning_goal workflow
            sections.append(f"### Personalized Study Session — {topic or sub_name}")
            if isinstance(prof_data, dict) and prof_data.get("has_profile"):
                sections.append(
                    f"*Adapted to your profile: {prof_data.get('preferred_explanation_style', 'Detailed')} style · {prof_data.get('daily_study_hours') or 2}h/day*"
                )
            if isinstance(mastery_data, dict) and topic:
                match_stat = _find_topic_stat(topic, mastery_data.get("topic_stats") or [])
                if match_stat:
                    st_lbl = match_stat.get("mastery_status") or "Not Assessed"
                    ev_txt = f"{match_stat.get('accuracy_pct')}% ({match_stat.get('attempt_count', 0)} attempt(s))" if match_stat.get("total", 0) > 0 else "No quiz attempts yet"
                    sections.append(f"**Current Mastery for {match_stat['topic']}:** `{st_lbl}` — {ev_txt}")
            if isinstance(exp_data, dict) and exp_data.get("answer"):
                sections.append(exp_data["answer"])
            if isinstance(quiz_artifact, dict) and quiz_artifact.get("quiz"):
                sections.append(
                    f"#### Targeted Practice Quiz Ready\n"
                    f"Prepared **{len(quiz_artifact['quiz'])}** `{quiz_artifact.get('difficulty', 'medium')}` MCQ(s) on **{quiz_artifact.get('topic', topic)}**. "
                    f"Complete and submit it below to record real mastery evidence."
                )
            elif any(a["tool"] == "generate_quiz" and a["status"] == "failed" for a in actions_log):
                q_err = next(a["detail"] for a in actions_log if a["tool"] == "generate_quiz" and a["status"] == "failed")
                sections.append(f"#### Practice Quiz Notice\nCould not generate the quiz right now ({q_err}). Your explanation and recommendations above remain ready.")
            if rec_data.get("recommendations"):
                sections.append("#### Next Recommended Revision\n" + "\n".join(f"- {r}" for r in rec_data["recommendations"][:3]))
            final_answer = "\n\n".join(sections)

        overall_status = "awaiting_approval" if pending_approval else ("completed_with_warnings" if (any_failed and any(a["status"] == "completed" for a in actions_log)) else ("failed" if any_failed else "completed"))
        completed_steps = sum(1 for a in actions_log if a["status"] == "completed")
        failed_steps = sum(1 for a in actions_log if a["status"] == "failed")
        action_summary = (
            f"Completed {completed_steps} step(s)"
            + (f", {failed_steps} failed" if failed_steps else "")
            + (", awaiting your approval" if pending_approval else "")
        )

        # Persist bounded agent run log cleanly
        try:
            db.save_agent_run(
                sub_id,
                understood.get("raw_query") or intent,
                "failed" if overall_status == "failed" else ("awaiting_approval" if pending_approval else "completed"),
                actions_log,
                action_summary,
                [],
            )
        except Exception:
            pass

        return {
            "ok": overall_status != "failed",
            "status": overall_status,
            "answer": final_answer,
            "sources": sources,
            "web_sources": web_sources,
            "source_mode": source_mode,
            "actions": actions_log,
            "action_summary": action_summary,
            "pending_approval": pending_approval,
            "quiz_artifact": quiz_artifact,
            "flashcards_artifact": flashcards_artifact,
            "artifacts": artifacts,
            "understood": understood,
        }


def _find_best_doc_for_topic(topic: str, docs_info: Dict[str, Any]) -> str:
    t_low = str(topic or "").strip().lower()
    if not t_low or not isinstance(docs_info, dict):
        return ""
    for item in docs_info.get("outline") or []:
        title = str(item.get("title") or item.get("topic") or "").lower()
        fn = str(item.get("file") or "").strip()
        if fn and title and (t_low in title or title in t_low):
            return fn
    files = docs_info.get("files") or []
    for fn in files:
        if any(tok in fn.lower() for tok in re.findall(r"[a-z]{3,}", t_low)):
            return fn
    return ""


def _find_topic_stat(topic: str, topic_stats: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    t_low = str(topic or "").strip().lower()
    if not t_low:
        return None
    for st in topic_stats:
        title = str(st.get("topic") or "").lower()
        if title == t_low or t_low in title or title in t_low:
            return st
    return None
