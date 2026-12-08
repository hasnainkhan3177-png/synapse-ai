"""
Deterministic Phase 3 Adaptive Study Planner engine for SYNAPSE AI.

Builds, validates, adapts, and reschedules realistic study plans strictly from:
- Phase 1 Personal Learning Profile (daily study hours, explanation style,
  subjects of interest, learning goal, optional explicit exam dates)
- Phase 2 Learning-Gap Detector classifications (`Needs Revision`,
  `Insufficient Evidence`, `Not Assessed`, `Improving`, `Strong`)
- Uploaded active (non-archived) documents and validated topics
- Completed, skipped, missed, and manually edited task state

Guarantees:
- Never invents exam dates when none are supplied
- Never exceeds daily available study minutes
- Never classifies `Not Assessed` topics as weak or schedules all of them at once
- Never overwrites `completed` or `manually_edited` tasks during adaptation
- Spreads missed/skipped recovery across upcoming days without overloading tomorrow
"""

from __future__ import annotations

import datetime
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


ALLOWED_ACTIVITIES = ("tutor", "quiz", "flashcards", "notes", "revision")

_EXPLICIT_UNIT_HEADER_RE = re.compile(
    r"^\s*(?:module|unit|chapter|part)\s*[-–:#]?\s*([0-9]+|[IVXLC]+)\s*(?:[-–:.)]\s*(.+))?$",
    re.I,
)
_INLINE_LIST_NUM_RE = re.compile(
    r"^\s*(?:\d{1,2}(?:\.\d{1,2}){0,2}|[ivx]{1,4})[.)]\s+(.+)$",
    re.I,
)
_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.I)


def clean_topic_title_and_unit(
    raw_title: str,
    entry: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """
    Separate verified structural unit/chapter labels from inline list prefixes (`1. `, `2. `)
    without inventing chapter numbers when no unit metadata exists.
    Returns `(clean_display_title, verified_unit_label)`.
    """
    title = " ".join(str(raw_title or "").split()).strip()
    if not title:
        return "", ""

    meta = entry if isinstance(entry, dict) else {}
    verified_unit = str(
        meta.get("unit_label")
        or meta.get("unit")
        or meta.get("module")
        or meta.get("chapter")
        or ""
    ).strip()

    m_unit = _EXPLICIT_UNIT_HEADER_RE.match(title)
    if m_unit:
        kw = title.split()[0].capitalize()
        num = m_unit.group(1).upper()
        rest = (m_unit.group(2) or "").strip()
        if not verified_unit:
            verified_unit = f"{kw} {num}"
        if rest:
            title = rest

    # Strip duplicated inline list-item numbering prefixes (`1. Encapsulation` -> `Encapsulation`)
    # iteratively in case a chunk carried `1. 1. ...`
    for _ in range(2):
        m_num = _INLINE_LIST_NUM_RE.match(title)
        if not m_num:
            break
        candidate = m_num.group(1).strip()
        if len(candidate) >= 3:
            title = candidate
        else:
            break

    return title, verified_unit


def normalize_topic_comparison_key(
    raw_title: str,
    entry: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Conservative comparison key for duplicate detection across chunks/pages:
    - strips inline numbering (`1. `, `2. `)
    - normalizes Unicode quotes/hyphens/punctuation and case
    - removes ONLY leading insignificant articles (`the`, `a`, `an`)
    Preserves distinguishing modifiers (`primitive` vs `composite`, `boolean` vs `boolean literals`, etc.).
    """
    clean_title, _ = clean_topic_title_and_unit(raw_title, entry)
    if not clean_title:
        return ""
    s = clean_title.replace("’", "'").replace("‘", "'").replace("–", " ").replace("—", " ").replace("-", " ")
    s = re.sub(r"[^\w\s']", " ", s.lower())
    s = " ".join(s.split()).strip()
    s = _LEADING_ARTICLE_RE.sub("", s).strip()
    return s


def _title_quality_score(title: str) -> Tuple[int, int, int]:
    """Prefer clean canonical headings without leading 'The' or shouty ALL CAPS."""
    has_leading_article = 1 if _LEADING_ARTICLE_RE.match(title) else 0
    letters = [ch for ch in title if ch.isalpha()]
    is_all_caps = 1 if (letters and all(ch.isupper() for ch in letters)) else 0
    is_all_lower = 1 if (letters and all(ch.islower() for ch in letters)) else 0
    # Lower tuple score is better (Wait: invert or return higher-is-better)
    return (1 - has_leading_article, 1 - is_all_caps, 1 - is_all_lower)


def _pick_preferred_display_title(current: str, candidate: str) -> str:
    """Choose the cleaner display title between verified duplicate topic headings."""
    if not current:
        return candidate
    if not candidate:
        return current
    if _title_quality_score(candidate) > _title_quality_score(current):
        return candidate
    return current


def format_duration_human(minutes: int) -> str:
    """Format duration cleanly (e.g. 120 -> '2 hours (120 min)', 60 -> '1 hour (60 min)', 45 -> '45 min')."""
    m = max(0, int(minutes or 0))
    if m == 0:
        return "0 min"
    if m % 60 == 0:
        hrs = m // 60
        unit = "hour" if hrs == 1 else "hours"
        return f"{hrs} {unit} ({m} min)"
    if m > 60:
        hrs = m // 60
        rem = m % 60
        return f"{hrs}h {rem}m ({m} min)"
    return f"{m} min"


_HIERARCHY_STOP_WORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "to", "for", "with", "is", "are",
    "was", "were", "it", "this", "that", "as", "by", "from", "into", "be", "can", "will",
    "following", "two", "three", "four", "types", "overview", "introduction", "module",
}


def analyze_topic_hierarchy_and_content(
    entries: Sequence[Dict[str, Any]],
    source_chunks: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Use actual source chunk content + outline structure to distinguish:
    - Header-only composite labels (e.g., 'Assembler, Compiler and Interpreter' with ~0 standalone words
      followed immediately by detailed child topics 'Assembler', 'Compiler', 'Interpreter') -> links
      children to parent_topic and avoids scheduling identical content redundantly.
    - Meaningful overview sections (e.g., 'Two Paradigms' with its own explanatory paragraph) -> preserved
      alongside detailed child topics (`learning_role = 'overview'`).
    - Near-identical non-revision duplicate sections sharing >= 85% non-stopword standalone content.
    """
    items = [dict(e) for e in entries]
    if not items or not source_chunks:
        return items

    # Build concatenated page-tracked text per filename
    file_pages: Dict[str, List[Tuple[int, str]]] = {}
    for ch in source_chunks:
        fn = str(ch.get("file") or "").strip()
        txt = str(ch.get("text") or "").strip()
        if not fn or not txt:
            continue
        try:
            pg = int(ch.get("page") or 1)
        except (TypeError, ValueError):
            pg = 1
        file_pages.setdefault(fn, []).append((pg, txt))

    if not file_pages:
        return items

    # Precompute ordered page blocks per file
    file_page_text: Dict[str, Dict[int, str]] = {}
    for fn, pairs in file_pages.items():
        by_pg: Dict[int, List[str]] = {}
        for pg, txt in pairs:
            by_pg.setdefault(pg, []).append(txt)
        file_page_text[fn] = {pg: "\n".join(txts) for pg, txts in sorted(by_pg.items())}

    # Locate candidate heading positions per file and compute standalone segment text
    by_file_indices: Dict[str, List[int]] = {}
    for idx, it in enumerate(items):
        fn = str(it.get("file") or "").strip()
        if fn in file_page_text:
            by_file_indices.setdefault(fn, []).append(idx)

    for fn, idxs in by_file_indices.items():
        pg_map = file_page_text[fn]
        # Build flat page offsets across the document
        flat_parts: List[str] = []
        pg_spans: List[Tuple[int, int, int]] = []
        cursor = 0
        for pg, p_txt in sorted(pg_map.items()):
            if flat_parts:
                flat_parts.append("\n")
                cursor += 1
            start_off = cursor
            flat_parts.append(p_txt)
            cursor += len(p_txt)
            pg_spans.append((pg, start_off, cursor))
        doc_text = "".join(flat_parts)
        if not doc_text:
            continue

        # Record ALL occurrences of each topic heading so intro TOC lines don't hide main sections
        heading_spans: List[Tuple[int, int, int]] = []  # (start, end, entry_idx)
        occ_by_idx: Dict[int, List[Tuple[int, int]]] = {}
        for i in idxs:
            title = str(items[i].get("topic") or "").strip()
            if len(title) < 2:
                continue
            # Also try normalized punctuation variant for apostrophes/hyphens
            pat = re.escape(title).replace(r"\ ", r"\s+")
            matches = list(re.finditer(pat, doc_text, flags=re.I))
            if not matches and "’" in title:
                pat2 = re.escape(title.replace("’", "'")).replace(r"\ ", r"\s+")
                matches = list(re.finditer(pat2, doc_text, flags=re.I))
            spans_i = [(m.start(), m.end()) for m in matches]
            occ_by_idx[i] = spans_i
            for ms, me in spans_i:
                heading_spans.append((ms, me, i))

        heading_spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))

        # Extract the richest standalone segment (words between this heading and the next distinct heading)
        standalone_by_idx: Dict[int, str] = {}
        for i in idxs:
            best_seg = ""
            for ms, me in occ_by_idx.get(i, []):
                # Advance past immediate ':' or '-' separator right after heading
                tail_pos = me
                while tail_pos < len(doc_text) and doc_text[tail_pos] in ":-–— \t":
                    tail_pos += 1
                next_pos = len(doc_text)
                for hs, he, hi in heading_spans:
                    if hi != i and hs > tail_pos:
                        next_pos = hs
                        break
                # Cap segment length cleanly to keep per-section comparison crisp
                seg = doc_text[tail_pos:min(next_pos, tail_pos + 1200)].strip()
                if len(seg.split()) > len(best_seg.split()):
                    best_seg = seg
            standalone_by_idx[i] = best_seg

        # Helper to tokenize meaningful non-stopword words from title or snippet
        def _content_words(txt: str) -> List[str]:
            return [w for w in re.findall(r"[a-z0-9]{2,}", txt.lower()) if w not in _HIERARCHY_STOP_WORDS]

        # 1) Detect pure header-only composite parents (`< 10` standalone words AND >= 2 covered child entries)
        drop_indices: Set[int] = set()
        for i in idxs:
            it_p = items[i]
            # Never suppress topics that already have quiz assessment history
            if int(it_p.get("total") or 0) > 0:
                continue
            p_title = str(it_p.get("topic") or "").strip()
            p_norm = normalize_topic_comparison_key(p_title, it_p)
            p_words = set(_content_words(p_title))
            seg_words = _content_words(standalone_by_idx.get(i, ""))

            # Candidate child topics in same file: title appears cleanly inside parent title OR
            # follows immediately within next ~400 chars of first heading occurrence
            child_indices: List[int] = []
            for j in idxs:
                if i == j:
                    continue
                c_title = str(items[j].get("topic") or "").strip()
                c_norm = normalize_topic_comparison_key(c_title, items[j])
                if not c_norm or c_norm == p_norm:
                    continue
                # Title inclusion (e.g. "Assembler" in "Assembler, Compiler and Interpreter")
                if re.search(rf"\b{re.escape(c_norm)}\b", p_norm) and len(c_norm) >= 4:
                    child_indices.append(j)
                    continue
                # Sequential container check (children immediately follow container header with 0 own text)
                if len(seg_words) < 6 and occ_by_idx.get(i) and occ_by_idx.get(j):
                    p_pg = int(it_p.get("page") or 1)
                    c_pg = int(items[j].get("page") or 1)
                    if p_pg <= c_pg <= p_pg + 1 and any(0 < (cj[0] - ci[1]) < 900 for ci in occ_by_idx[i] for cj in occ_by_idx[j]):
                        c_seg_w = _content_words(standalone_by_idx.get(j, ""))
                        if len(c_seg_w) >= 12 and p_words:
                            # Confirm parent is plural/group label or generic container (e.g. "Principles", "Paradigms")
                            if re.search(r"\b(?:principles|paradigms|types|groups|categories|components|concepts)\b", p_norm):
                                child_indices.append(j)

            unique_children = sorted(set(child_indices))
            if len(unique_children) >= 2:
                if len(seg_words) < 10:
                    # Header-only container with NO dedicated explanation -> do not schedule identically alongside children
                    drop_indices.add(i)
                    for ci in unique_children:
                        if not items[ci].get("parent_topic"):
                            items[ci]["parent_topic"] = p_title
                        items[ci]["learning_role"] = items[ci].get("learning_role") or "detailed"
                else:
                    # Substantive overview parent -> preserve BOTH overview and detailed subtopics
                    it_p["learning_role"] = "overview"
                    for ci in unique_children:
                        if not items[ci].get("parent_topic"):
                            items[ci]["parent_topic"] = p_title
                        items[ci]["learning_role"] = "detailed"

        # 2) Suppress redundant unassessed entries on the same file pointing to virtually identical standalone text
        kept_file_snippets: List[Tuple[int, Set[str]]] = []
        for i in idxs:
            if i in drop_indices:
                continue
            seg_set = set(_content_words(standalone_by_idx.get(i, "")))
            if len(seg_set) >= 10:
                is_dup_content = False
                for prev_i, prev_set in kept_file_snippets:
                    inter = len(seg_set & prev_set)
                    union = len(seg_set | prev_set)
                    if union > 0 and (inter / union) >= 0.85 and int(items[i].get("total") or 0) == 0:
                        is_dup_content = True
                        break
                if is_dup_content:
                    drop_indices.add(i)
                    continue
                kept_file_snippets.append((i, seg_set))

        for di in sorted(drop_indices):
            items[di]["_drop_redundant_container"] = True

    return [it for it in items if not it.get("_drop_redundant_container")]


PRIORITY_TIERS: Dict[str, Tuple[int, str]] = {
    "Needs Revision": (1, "Needs Revision"),
    "Needs attention": (1, "Needs Revision"),
    "Insufficient Evidence": (2, "Insufficient Evidence"),
    "Not Assessed": (3, "Not Assessed"),
    "Improving": (4, "Improving"),
    "Strong": (5, "Strong"),
}


def parse_iso_date(value: Optional[str]) -> Optional[datetime.date]:
    """Parse an ISO YYYY-MM-DD (or ISO timestamp) date string cleanly."""
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return datetime.date.fromisoformat(raw[:10])
    except ValueError:
        return None


def compute_daily_budget_minutes(daily_hours: Optional[float]) -> Tuple[int, int]:
    """
    Return `(hard_cap_minutes, target_minutes)` for a day.
    Leaves a modest ~10-15% flexibility buffer on schedules >= 90 min/day while
    never exceeding the hard daily cap.
    """
    try:
        hrs = float(daily_hours if daily_hours is not None else 2.0)
    except (TypeError, ValueError):
        hrs = 2.0
    hrs = max(0.5, min(16.0, hrs))
    hard_cap = int(round(hrs * 60))
    if hard_cap >= 90:
        # Leave ~10-15% breathing room, snapped cleanly to 5-minute increments
        soft = int((hard_cap * 0.88) // 5) * 5
        target = max(60, min(hard_cap, soft))
    else:
        target = hard_cap
    return hard_cap, target


def resolve_explicit_exam_date(
    explicit_exam_date: Optional[str],
    learning_profile: Optional[Dict[str, Any]],
    subject_names: Sequence[str],
    today: datetime.date,
) -> Optional[str]:
    """
    Resolve an explicit future exam date ONLY from request input or saved Learning Profile.
    Returns ISO date string or None; NEVER invents a fake exam date.
    """
    parsed_req = parse_iso_date(explicit_exam_date)
    if parsed_req is not None:
        return parsed_req.isoformat()

    exams = (learning_profile or {}).get("upcoming_exam_dates") or []
    if not exams:
        return None

    lower_subjects = [s.strip().lower() for s in subject_names if str(s or "").strip()]
    matched_future: List[datetime.date] = []
    any_future: List[datetime.date] = []

    for item in exams:
        if not isinstance(item, dict):
            continue
        ed = parse_iso_date(item.get("date"))
        if ed is None or ed < today:
            continue
        any_future.append(ed)
        label = str(item.get("label") or "").strip().lower()
        if label and any(s in label or label in s for s in lower_subjects):
            matched_future.append(ed)

    if matched_future:
        return min(matched_future).isoformat()
    if any_future:
        return min(any_future).isoformat()
    return None


def _pick_activity_and_duration(
    mastery_status: str,
    topic_entry: Dict[str, Any],
    remaining_minutes: int,
    learning_profile: Optional[Dict[str, Any]],
    day_offset: int,
    repetition_idx: int,
    was_recently_skipped: bool = False,
) -> Tuple[str, int, str, str]:
    """Choose SYNAPSE AI activity type, realistic duration, actionable task text, and recall cue."""
    style = str((learning_profile or {}).get("preferred_explanation_style") or "Detailed").strip()
    due_fc = int(topic_entry.get("due_flashcards_count") or 0)
    has_fc = int(topic_entry.get("flashcards_count") or 0) > 0
    topic_name = str(topic_entry.get("topic") or "General")

    if mastery_status in ("Needs Revision", "Needs attention"):
        if was_recently_skipped and due_fc > 0:
            activity = "flashcards"
            base_dur = 25
            action = f"Quickly review due flashcards on {topic_name}, then try 2 practice problems."
        elif repetition_idx == 0:
            activity = "tutor"
            base_dur = 45
            action = (
                f"Review core concepts of {topic_name} in AI Tutor ({style} style), "
                f"then summarize key formulas and common mistakes without looking."
            )
        elif repetition_idx % 2 == 1:
            activity = "quiz"
            base_dur = 35
            action = f"Take a focused Practice Quiz on {topic_name} to check accuracy and close weak spots."
        else:
            activity = "flashcards" if (has_fc or due_fc > 0) else "revision"
            base_dur = 30
            action = f"Active recall drill on {topic_name} ({'flashcards' if activity == 'flashcards' else 'worked examples'})."
    elif mastery_status == "Insufficient Evidence":
        activity = "quiz" if (repetition_idx % 2 == 0) else "notes"
        base_dur = 30
        if activity == "quiz":
            action = f"Complete a short Practice Quiz on {topic_name} to gather reliable mastery evidence."
        else:
            action = f"Review uploaded notes on {topic_name} and self-test with 3 key questions."
    elif mastery_status == "Not Assessed":
        role = str(topic_entry.get("learning_role") or "").lower()
        activity = "notes" if ((day_offset + repetition_idx) % 2 == 0) else "quiz"
        base_dur = 30
        if role == "overview":
            action = f"Overview session: read uploaded notes on {topic_name} to connect its main concepts and contrasts."
        elif activity == "notes":
            action = f"Read uploaded notes on {topic_name} and write a brief concept summary from memory."
        else:
            action = f"Take a baseline Practice Quiz on {topic_name} to establish initial understanding."
    elif mastery_status == "Improving":
        activity = "quiz" if (repetition_idx % 2 == 0) else ("flashcards" if has_fc else "revision")
        base_dur = 30
        action = f"Reinforce {topic_name} with targeted {activity} practice to push accuracy above mastery threshold."
    else:  # Strong
        activity = "flashcards" if (due_fc > 0 or has_fc) else "revision"
        base_dur = 20
        action = f"Light maintenance review on {topic_name} to keep retention sharp."

    if was_recently_skipped:
        base_dur = min(base_dur, 25)

    # Fit cleanly inside remaining budget in 5-min steps, minimum 15 min
    if remaining_minutes < base_dur:
        dur = max(15, (remaining_minutes // 5) * 5)
    else:
        dur = base_dur
    dur = min(dur, remaining_minutes)

    recall_q = f"What are the 2-3 core principles or equations in {topic_name}, and where do mistakes usually occur?"
    return activity, dur, action, recall_q


def _build_priority_reason(
    entry: Dict[str, Any],
    mastery_status: str,
    days_to_exam: Optional[int],
    was_recently_skipped: bool,
    was_recently_missed: bool,
    is_starter: bool,
) -> str:
    """Create a transparent, honest student-facing explanation referencing real Phase 2 & profile facts."""
    parts: List[str] = []
    acc = entry.get("accuracy_pct")
    att_count = int(entry.get("attempt_count") or 0)
    total_q = int(entry.get("total") or 0)
    sub_name = str(entry.get("subject_name") or "").strip()
    doc_name = str(entry.get("file") or "").strip()

    if mastery_status in ("Needs Revision", "Needs attention"):
        if acc is not None and total_q > 0:
            parts.append(f"Priority 1 — Weak area ({acc}% accuracy across {total_q} question(s), {att_count} quiz attempt(s)).")
        else:
            parts.append("Priority 1 — Flagged Needs Revision in your mastery history.")
    elif mastery_status == "Insufficient Evidence":
        parts.append(
            f"Priority 2 — Insufficient Evidence ({total_q} question(s), {att_count} quiz attempt(s) so far — needs more quiz checks)."
        )
    elif mastery_status == "Not Assessed":
        if is_starter:
            parts.append("Starter exploration — Not Assessed yet; scheduled gradually to build baseline evidence.")
        else:
            parts.append("Priority 3 — Not Assessed yet (not weak; introduced gradually without overloading today).")
    elif mastery_status == "Improving":
        if acc is not None:
            parts.append(f"Priority 4 — Improving ({acc}% accuracy); timed reinforcement to solidify mastery.")
        else:
            parts.append("Priority 4 — Improving trend; light reinforcement scheduled.")
    else:
        if acc is not None:
            parts.append(f"Priority 5 — Strong mastery ({acc}% across {att_count} attempt(s)); short maintenance check.")
        else:
            parts.append("Priority 5 — Strong mastery; spaced maintenance review.")

    if was_recently_missed:
        parts.append("Rescheduled gently after an earlier missed slot.")
    elif was_recently_skipped:
        parts.append("Re-queued as a shorter focused block after a recent skip.")

    if days_to_exam is not None and 0 <= days_to_exam <= 21:
        parts.append(f"Exam approaching in {days_to_exam} day(s).")

    if sub_name and doc_name:
        parts.append(f"Source: {sub_name} · {doc_name}.")
    elif doc_name:
        parts.append(f"Source: {doc_name}.")

    return " ".join(parts)


def build_adaptive_study_plan(
    *,
    topic_entries: Sequence[Dict[str, Any]],
    learning_profile: Optional[Dict[str, Any]] = None,
    days: Optional[int] = None,
    daily_hours: Optional[float] = None,
    exam_date: Optional[str] = None,
    start_date: Optional[datetime.date] = None,
    recent_task_signals: Optional[Sequence[Dict[str, Any]]] = None,
    locked_tasks: Optional[Sequence[Dict[str, Any]]] = None,
    source_chunks: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Deterministically build a realistic, adaptive multi-day (and weekly) study plan.

    Parameters
    ----------
    topic_entries : list of dicts from Phase 2 `compute_topic_stats` / validated outlines
    learning_profile : saved Phase 1 Learning Profile (optional)
    days : number of days to plan (defaults derived sensibly from exam_date or 7 days)
    daily_hours : override daily available study hours; defaults to learning_profile['daily_study_hours'] or 2.0
    exam_date : explicit ISO exam date (optional; never fabricated if absent)
    start_date : anchor date (defaults to today)
    recent_task_signals : historical completed/skipped/missed tasks to inform pacing & cooldowns
    locked_tasks : immovable tasks already on the calendar (e.g. completed or manually edited)
    """
    today = start_date or datetime.date.today()
    prof = learning_profile or {}

    eff_hours = daily_hours if daily_hours is not None else prof.get("daily_study_hours")
    try:
        eff_hours_f = float(eff_hours if eff_hours is not None else 2.0)
    except (TypeError, ValueError):
        eff_hours_f = 2.0
    eff_hours_f = max(0.5, min(16.0, eff_hours_f))

    hard_cap_min, target_min = compute_daily_budget_minutes(eff_hours_f)

    subject_names = sorted(
        {str(e.get("subject_name") or "").strip() for e in topic_entries if str(e.get("subject_name") or "").strip()}
    )
    resolved_exam = resolve_explicit_exam_date(exam_date, prof, subject_names, today)
    exam_dt = parse_iso_date(resolved_exam)
    days_to_exam = (exam_dt - today).days if exam_dt is not None else None

    if days is not None:
        try:
            plan_days = int(days)
        except (TypeError, ValueError):
            plan_days = 7
    elif days_to_exam is not None and days_to_exam >= 1:
        plan_days = min(21, max(3, days_to_exam))
    else:
        plan_days = 7
    plan_days = max(1, min(30, plan_days))

    # Build signal lookups from recent task history
    completed_recent_dates: Dict[Tuple[str, str], datetime.date] = {}
    skipped_recent: Set[Tuple[str, str]] = set()
    missed_recent: Set[Tuple[str, str]] = set()
    for sig in (recent_task_signals or []):
        sub_id = str(sig.get("subject_id") or "")
        t_low = str(sig.get("topic") or "").strip().lower()
        key = (sub_id, t_low)
        st = str(sig.get("status") or "").lower()
        dt = parse_iso_date(sig.get("scheduled_date") or sig.get("planned_date"))
        if not t_low:
            continue
        if st == "completed" and dt is not None:
            if key not in completed_recent_dates or dt > completed_recent_dates[key]:
                completed_recent_dates[key] = dt
        elif st == "skipped" and (dt is None or (today - dt).days <= 4):
            skipped_recent.add(key)
        elif st == "missed" and (dt is None or (today - dt).days <= 5):
            missed_recent.add(key)

    # Deduplicate entries by (subject_id, normalized comparison key) preserving evidence & provenance
    deduped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for idx_raw, raw in enumerate(topic_entries):
        raw_title = str(raw.get("topic") or raw.get("title") or "").strip()
        if not raw_title:
            continue
        clean_title, verified_unit = clean_topic_title_and_unit(raw_title, raw)
        if not clean_title:
            continue
        norm_key = normalize_topic_comparison_key(raw_title, raw)
        if not norm_key:
            norm_key = clean_title.lower()

        sub_id = str(raw.get("subject_id") or "").strip()
        f_name = str(raw.get("file") or "").strip()
        d_key = (sub_id, norm_key)
        existing = deduped.get(d_key)

        entry_copy = dict(raw)
        entry_copy["topic"] = clean_title
        entry_copy["_norm_key"] = norm_key
        if verified_unit:
            entry_copy["unit_label"] = verified_unit
        if "_order_idx" not in entry_copy:
            entry_copy["_order_idx"] = idx_raw

        if existing is None:
            entry_copy["source_files"] = [f_name] if f_name else []
            deduped[d_key] = entry_copy
        else:
            merged_title = _pick_preferred_display_title(existing.get("topic") or "", clean_title)
            merged_files = list(existing.get("source_files") or [])
            if f_name and f_name not in merged_files:
                merged_files.append(f_name)
            # Keep whichever entry has real assessment evidence; preserve earliest page/order & cleanest title
            raw_tot = int(entry_copy.get("total") or 0)
            ex_tot = int(existing.get("total") or 0)
            winner = dict(entry_copy if raw_tot > ex_tot else existing)
            winner["topic"] = merged_title
            winner["_norm_key"] = norm_key
            winner["source_files"] = merged_files
            if not winner.get("file") and merged_files:
                winner["file"] = merged_files[0]
            if not winner.get("unit_label") and (verified_unit or existing.get("unit_label")):
                winner["unit_label"] = verified_unit or existing.get("unit_label")
            ex_pg = existing.get("page")
            raw_pg = entry_copy.get("page")
            if ex_pg is not None and raw_pg is not None:
                try:
                    winner["page"] = min(int(ex_pg), int(raw_pg))
                except (TypeError, ValueError):
                    pass
            winner["_order_idx"] = min(
                int(existing.get("_order_idx", idx_raw)),
                int(entry_copy.get("_order_idx", idx_raw)),
            )
            deduped[d_key] = winner

    unique_topics = list(deduped.values())
    if source_chunks:
        unique_topics = analyze_topic_hierarchy_and_content(unique_topics, source_chunks=source_chunks)
    total_assessed_questions = sum(int(t.get("total") or 0) for t in unique_topics)
    is_starter_plan = total_assessed_questions == 0

    interest_lower = [str(s).strip().lower() for s in (prof.get("subjects_of_interest") or []) if str(s).strip()]

    # Track already-locked minutes & tasks per date (e.g., completed or manually edited tasks)
    locked_minutes_by_date: Dict[str, int] = {}
    existing_keys_by_date: Set[Tuple[str, str, str, str]] = set()
    for lt in (locked_tasks or []):
        d_iso = str(lt.get("scheduled_date") or lt.get("planned_date") or "")[:10]
        if not d_iso:
            continue
        mins = int(lt.get("duration_minutes") or round(float(lt.get("hours") or 0.5) * 60))
        locked_minutes_by_date[d_iso] = locked_minutes_by_date.get(d_iso, 0) + max(0, mins)
        existing_keys_by_date.add((
            d_iso,
            str(lt.get("subject_id") or ""),
            str(lt.get("topic") or "").strip().lower(),
            str(lt.get("activity_type") or "").strip().lower(),
        ))

    # Empty notes case: honest empty state with zero hallucinated topics
    if not unique_topics:
        return {
            "tasks": [],
            "days": plan_days,
            "hours_per_day": eff_hours_f,
            "daily_minutes_budget": hard_cap_min,
            "target_daily_minutes": target_min,
            "exam_date": resolved_exam or "",
            "is_starter_plan": True,
            "deferred_topics": [],
            "assumptions": {
                "scope": "No active uploaded topics found yet.",
                "starter_notice": "Upload notes first to generate a study plan from your actual syllabus and topics.",
                "exam_date_source": "explicit" if resolved_exam else "none_provided",
                "daily_minutes_budget": hard_cap_min,
            },
            "summary": "No active topics found in selected notes yet. Upload notes first to schedule study tasks.",
        }

    # Rank topics deterministically (weak evidence first; Not Assessed follows syllabus/page order cleanly)
    def _rank_key(entry: Dict[str, Any]) -> Tuple[Any, ...]:
        ms = str(entry.get("mastery_status") or "Not Assessed")
        tier, _ = PRIORITY_TIERS.get(ms, (3, "Not Assessed"))
        acc = entry.get("accuracy_pct")
        acc_sort = float(acc) if acc is not None else 999.0
        sub_name = str(entry.get("subject_name") or "").lower()
        sub_id = str(entry.get("subject_id") or "")
        t_low = str(entry.get("_norm_key") or entry.get("topic") or "").strip().lower()
        in_interest = 0 if (not interest_lower or any(i in sub_name or sub_name in i for i in interest_lower)) else 1
        was_missed = 0 if (sub_id, t_low) in missed_recent else 1
        last_comp = completed_recent_dates.get((sub_id, t_low))
        recently_done = 1 if (last_comp and (today - last_comp).days <= 1) else 0
        due_fc = int(entry.get("due_flashcards_count") or 0)
        try:
            pg_num = int(entry.get("page")) if entry.get("page") is not None else 999999
        except (TypeError, ValueError):
            pg_num = 999999
        ord_idx = int(entry.get("_order_idx") if entry.get("_order_idx") is not None else 999999)
        return (
            tier,
            was_missed,
            recently_done,
            acc_sort if tier in (1, 2, 4) else 0.0,
            in_interest,
            -due_fc,
            pg_num if tier == 3 else 0,
            ord_idx if tier == 3 else 0,
            sub_name,
            t_low,
        )

    ranked_topics = sorted(unique_topics, key=_rank_key)

    weak_bucket = [t for t in ranked_topics if PRIORITY_TIERS.get(str(t.get("mastery_status") or ""), (3,))[0] in (1, 2)]
    not_assessed_bucket = [t for t in ranked_topics if str(t.get("mastery_status") or "Not Assessed") == "Not Assessed"]
    improving_bucket = [t for t in ranked_topics if str(t.get("mastery_status") or "") == "Improving"]
    strong_bucket = [t for t in ranked_topics if str(t.get("mastery_status") or "") == "Strong"]

    scheduled_tasks: List[Dict[str, Any]] = []
    topic_schedule_count: Dict[Tuple[str, str], int] = {}
    last_scheduled_day: Dict[Tuple[str, str], int] = {}
    deferred_topics: List[Dict[str, Any]] = []

    # Round-robin / balanced daily scheduler respecting daily budget & spacing
    max_tasks_per_day = 4 if hard_cap_min >= 180 else (3 if hard_cap_min >= 90 else 2)
    not_assessed_idx = 0
    improving_idx = 0
    strong_idx = 0
    weak_idx = 0

    # Gradual discovery cap per day for Not Assessed topics (never all 57 at once!)
    unassessed_per_day_cap = 2 if (is_starter_plan and hard_cap_min >= 90) else 1
    if hard_cap_min < 45:
        unassessed_per_day_cap = 1

    # Urgent exam boosts frequency of Weak/Improving revision slightly without exceeding budget
    exam_urgent = days_to_exam is not None and 0 <= days_to_exam <= 10

    for day_offset in range(plan_days):
        day_num = day_offset + 1
        d_date = today + datetime.timedelta(days=day_offset)
        d_iso = d_date.isoformat()

        used_minutes = locked_minutes_by_date.get(d_iso, 0)
        remaining_target = max(0, target_min - used_minutes)
        remaining_hard = max(0, hard_cap_min - used_minutes)
        day_tasks: List[Dict[str, Any]] = []

        def _can_schedule_entry(entry: Dict[str, Any], allow_repeat_gap: int = 2) -> bool:
            key = (str(entry.get("subject_id") or ""), str(entry.get("topic") or "").strip().lower())
            if any(dt["subject_id"] == key[0] and dt["topic"].strip().lower() == key[1] for dt in day_tasks):
                return False
            prev_day = last_scheduled_day.get(key)
            if prev_day is not None and (day_offset - prev_day) < allow_repeat_gap:
                return False
            return True

        def _try_add(entry: Dict[str, Any], allow_repeat_gap: int = 2) -> bool:
            nonlocal remaining_target, remaining_hard, used_minutes
            if len(day_tasks) >= max_tasks_per_day:
                return False
            budget_left = min(remaining_target, remaining_hard)
            # Allow using up to hard cap only if soft target leaves too little for even 1 task on empty day
            if not day_tasks and budget_left < 20 and remaining_hard >= 20:
                budget_left = remaining_hard
            if budget_left < 15:
                return False
            if not _can_schedule_entry(entry, allow_repeat_gap=allow_repeat_gap):
                return False

            ms = str(entry.get("mastery_status") or "Not Assessed")
            tier, p_label = PRIORITY_TIERS.get(ms, (3, "Not Assessed"))
            key = (str(entry.get("subject_id") or ""), str(entry.get("topic") or "").strip().lower())
            rep_idx = topic_schedule_count.get(key, 0)

            was_skipped = key in skipped_recent
            was_missed = key in missed_recent
            activity, dur, action_text, recall_q = _pick_activity_and_duration(
                ms,
                entry,
                budget_left,
                prof,
                day_offset,
                rep_idx,
                was_recently_skipped=was_skipped,
            )
            if dur < 15 or (used_minutes + dur) > hard_cap_min:
                return False

            # Deduplicate exact (date, subject_id, topic, activity_type)
            dedup_sig = (d_iso, key[0], key[1], activity)
            if dedup_sig in existing_keys_by_date:
                return False

            reason = _build_priority_reason(
                entry,
                ms,
                days_to_exam=days_to_exam,
                was_recently_skipped=was_skipped,
                was_recently_missed=was_missed,
                is_starter=is_starter_plan,
            )

            sub_id = str(entry.get("subject_id") or "")
            sub_name = str(entry.get("subject_name") or sub_id)
            doc_name = str(entry.get("file") or "")
            hrs = round(dur / 60.0, 2)

            task_obj = {
                "day": day_num,
                "scheduled_date": d_iso,
                "planned_date": d_iso,
                "subject_id": sub_id,
                "subject_name": sub_name,
                "topic": str(entry.get("topic") or "General"),
                "subtopic": doc_name,
                "source_file": doc_name,
                "activity_type": activity,
                "duration_minutes": dur,
                "hours": hrs,
                "priority": tier,
                "priority_tier": p_label,
                "mastery_status": ms,
                "active_recall_task": action_text,
                "recall_question": recall_q,
                "priority_reason": reason,
                "status": "pending",
                "manually_edited": 0,
            }
            if entry.get("unit_label"):
                task_obj["unit_label"] = str(entry["unit_label"])
            if entry.get("learning_role"):
                task_obj["learning_role"] = str(entry["learning_role"])
            if entry.get("parent_topic"):
                task_obj["parent_topic"] = str(entry["parent_topic"])
            day_tasks.append(task_obj)
            scheduled_tasks.append(task_obj)
            existing_keys_by_date.add(dedup_sig)
            topic_schedule_count[key] = rep_idx + 1
            last_scheduled_day[key] = day_offset
            used_minutes += dur
            remaining_target = max(0, target_min - used_minutes)
            remaining_hard = max(0, hard_cap_min - used_minutes)
            return True

        # 1) Always prioritize Tier 1 (Needs Revision) & Tier 2 (Insufficient Evidence) first
        weak_added_today = 0
        max_weak_today = 2 if not exam_urgent else 3
        if weak_bucket:
            for _ in range(len(weak_bucket)):
                if weak_added_today >= max_weak_today or len(day_tasks) >= max_tasks_per_day:
                    break
                cand = weak_bucket[weak_idx % len(weak_bucket)]
                weak_idx += 1
                gap = 1 if (exam_urgent and len(weak_bucket) <= 2) else 2
                if _try_add(cand, allow_repeat_gap=gap):
                    weak_added_today += 1

        # 2) Gradually introduce Not Assessed topics (never all at once!)
        unassessed_today = 0
        while (
            not_assessed_idx < len(not_assessed_bucket)
            and unassessed_today < unassessed_per_day_cap
            and len(day_tasks) < max_tasks_per_day
            and min(remaining_target, remaining_hard) >= 20
        ):
            cand = not_assessed_bucket[not_assessed_idx]
            not_assessed_idx += 1
            if _try_add(cand, allow_repeat_gap=2):
                unassessed_today += 1

        # 3) Fill with Improving topics for reinforcement
        if improving_bucket and len(day_tasks) < max_tasks_per_day and min(remaining_target, remaining_hard) >= 20:
            for _ in range(len(improving_bucket)):
                if len(day_tasks) >= max_tasks_per_day or min(remaining_target, remaining_hard) < 20:
                    break
                cand = improving_bucket[improving_idx % len(improving_bucket)]
                improving_idx += 1
                if _try_add(cand, allow_repeat_gap=2):
                    break

        # 4) Occasional Strong maintenance review (every 2-3 days, short block only, never crowding out weak)
        if (
            strong_bucket
            and (day_offset % 2 == 1 or not weak_bucket)
            and len(day_tasks) < max_tasks_per_day
            and min(remaining_target, remaining_hard) >= 20
        ):
            for _ in range(len(strong_bucket)):
                cand = strong_bucket[strong_idx % len(strong_bucket)]
                strong_idx += 1
                if _try_add(cand, allow_repeat_gap=3):
                    break

        # 5) If room still remains and weak topics can benefit from another spaced practice pass
        if weak_bucket and len(day_tasks) < max_tasks_per_day and min(remaining_target, remaining_hard) >= 25:
            for cand in weak_bucket:
                if len(day_tasks) >= max_tasks_per_day or min(remaining_target, remaining_hard) < 25:
                    break
                _try_add(cand, allow_repeat_gap=2)

    # Also ensure every task norm key matches cleaned title for dedup check across passes
    # Validate schedule quality before returning draft
    used_minutes_check: Dict[str, int] = dict(locked_minutes_by_date)
    seen_non_weak_norm: Set[Tuple[str, str]] = set()
    validated_tasks: List[Dict[str, Any]] = []
    for t in scheduled_tasks:
        d_iso_chk = str(t.get("scheduled_date") or "")[:10]
        dur_chk = int(t.get("duration_minutes") or 0)
        if used_minutes_check.get(d_iso_chk, 0) + dur_chk > hard_cap_min:
            continue
        t_norm = normalize_topic_comparison_key(t.get("topic") or "")
        t_sig = (str(t.get("subject_id") or ""), t_norm)
        # Never duplicate non-weak topics as filler; intentional repetition reserved strictly for Priority 1-2
        if int(t.get("priority") or 3) >= 3 and t_norm and t_sig in seen_non_weak_norm:
            continue
        seen_non_weak_norm.add(t_sig)
        used_minutes_check[d_iso_chk] = used_minutes_check.get(d_iso_chk, 0) + dur_chk
        validated_tasks.append(t)
    scheduled_tasks = validated_tasks

    # Compute deferred / unscheduled topics honestly (never silently dropped)
    scheduled_keys = {(t["subject_id"], normalize_topic_comparison_key(t["topic"])) for t in scheduled_tasks}
    for entry in ranked_topics:
        norm_ek = str(entry.get("_norm_key") or normalize_topic_comparison_key(entry["topic"]))
        key = (str(entry.get("subject_id") or ""), norm_ek)
        if key not in scheduled_keys:
            deferred_topics.append({
                "subject_id": str(entry.get("subject_id") or ""),
                "subject_name": str(entry.get("subject_name") or key[0]),
                "topic": entry["topic"],
                "file": str(entry.get("file") or ""),
                "mastery_status": str(entry.get("mastery_status") or "Not Assessed"),
                "reason": "Deferred beyond current horizon to keep daily study load realistic within your time budget.",
            })

    source_docs = sorted({str(t.get("source_file") or "").strip() for t in scheduled_tasks if str(t.get("source_file") or "").strip()})

    # Build accurate per-day scheduled vs available vs remaining duration metrics
    daily_breakdown: List[Dict[str, Any]] = []
    for d_idx in range(plan_days):
        d_num = d_idx + 1
        d_tasks = [t for t in scheduled_tasks if int(t.get("day") or 0) == d_num]
        sched_m = sum(int(t.get("duration_minutes") or 0) for t in d_tasks)
        rem_m = max(0, hard_cap_min - sched_m)
        daily_breakdown.append({
            "day": d_num,
            "session_count": len(d_tasks),
            "scheduled_minutes": sched_m,
            "available_minutes": hard_cap_min,
            "remaining_minutes": rem_m,
        })

    total_scheduled_minutes = sum(int(d["scheduled_minutes"]) for d in daily_breakdown)
    total_available_minutes = plan_days * hard_cap_min
    total_remaining_minutes = max(0, total_available_minutes - total_scheduled_minutes)
    avg_scheduled_minutes = round(total_scheduled_minutes / max(1, plan_days))
    avg_remaining_minutes = max(0, hard_cap_min - avg_scheduled_minutes)

    budget_warning = ""
    if deferred_topics:
        budget_warning = (
            f"{len(deferred_topics)} topic(s) were deferred beyond this {plan_days}-day window so each day stays within "
            f"{hard_cap_min} min/day without cramming."
        )

    starter_notice = ""
    if is_starter_plan:
        starter_notice = (
            "No quiz attempts recorded yet — this is an honest starter plan that paces baseline note reviews and "
            "short quizzes from your uploaded material instead of guessing weak topics."
        )

    weak_scheduled = sum(1 for t in scheduled_tasks if t["priority"] in (1, 2))
    not_assessed_scheduled = sum(1 for t in scheduled_tasks if t["priority"] == 3)
    assumptions = {
        "daily_minutes_budget": hard_cap_min,
        "target_daily_minutes": target_min,
        "scheduled_minutes_per_day": avg_scheduled_minutes,
        "remaining_minutes_per_day": avg_remaining_minutes,
        "total_scheduled_minutes": total_scheduled_minutes,
        "total_available_minutes": total_available_minutes,
        "total_remaining_minutes": total_remaining_minutes,
        "daily_breakdown": daily_breakdown,
        "education_level": prof.get("education_level") or "",
        "preferred_explanation_style": prof.get("preferred_explanation_style") or "Detailed",
        "learning_goal": prof.get("learning_goal") or "",
        "exam_date": resolved_exam or "",
        "exam_date_source": "explicit" if resolved_exam else "none_provided",
        "is_starter_plan": is_starter_plan,
        "starter_notice": starter_notice,
        "weak_tasks_count": weak_scheduled,
        "not_assessed_tasks_count": not_assessed_scheduled,
        "deferred_count": len(deferred_topics),
        "budget_warning": budget_warning,
        "session_count": len(scheduled_tasks),
        "source_documents": source_docs,
    }

    summary_parts = [
        f"Planned {len(scheduled_tasks)} adaptive task(s) across {plan_days} day(s) "
        f"(available max {format_duration_human(hard_cap_min)}/day; scheduled {format_duration_human(avg_scheduled_minutes)}/day)."
    ]
    if starter_notice:
        summary_parts.append(starter_notice)
    elif weak_scheduled > 0:
        summary_parts.append(f"Prioritized {weak_scheduled} weak/low-evidence session(s) first.")
    if budget_warning:
        summary_parts.append(budget_warning)

    return {
        "tasks": scheduled_tasks,
        "session_count": len(scheduled_tasks),
        "days": plan_days,
        "hours_per_day": eff_hours_f,
        "daily_minutes_budget": hard_cap_min,
        "target_daily_minutes": target_min,
        "scheduled_minutes_per_day": avg_scheduled_minutes,
        "remaining_minutes_per_day": avg_remaining_minutes,
        "total_scheduled_minutes": total_scheduled_minutes,
        "total_available_minutes": total_available_minutes,
        "total_remaining_minutes": total_remaining_minutes,
        "daily_breakdown": daily_breakdown,
        "exam_date": resolved_exam or "",
        "is_starter_plan": is_starter_plan,
        "source_documents": source_docs,
        "subject_names": sorted({str(t.get("subject_name") or "").strip() for t in scheduled_tasks if str(t.get("subject_name") or "").strip()}),
        "deferred_topics": deferred_topics,
        "assumptions": assumptions,
        "summary": " ".join(summary_parts),
    }


def reschedule_missed_and_skipped_tasks(
    tasks: Sequence[Dict[str, Any]],
    daily_hours: float = 2.0,
    today: Optional[datetime.date] = None,
    include_skipped: bool = False,
) -> Dict[str, Any]:
    """
    Deterministically spread missed (and optionally skipped) tasks across upcoming dates
    without overloading the very next day or overwriting completed / manually_edited tasks.

    Returns:
      {
        "moves": [(task_id, new_scheduled_date, new_day_index, extra_reason), ...],
        "rescheduled_count": int,
        "days_extended": int,
      }
    """
    ref_today = today or datetime.date.today()
    hard_cap_min, _ = compute_daily_budget_minutes(daily_hours)

    def _task_minutes(t: Dict[str, Any]) -> int:
        if t.get("duration_minutes") is not None:
            return max(15, int(t["duration_minutes"]))
        return max(15, int(round(float(t.get("hours") or 0.5) * 60)))

    def _task_date(t: Dict[str, Any]) -> datetime.date:
        parsed = parse_iso_date(t.get("scheduled_date") or t.get("planned_date"))
        if parsed is not None:
            return parsed
        d_num = max(1, int(t.get("day") or 1))
        return ref_today + datetime.timedelta(days=d_num - 1)

    target_statuses = {"missed"} | ({"skipped"} if include_skipped else set())
    to_move = [
        dict(t)
        for t in tasks
        if str(t.get("status") or "").lower() in target_statuses
    ]

    # Anchored minutes include pending/completed/manually_edited/rescheduled tasks staying on their date
    load_by_date: Dict[datetime.date, int] = {}
    max_existing_date = ref_today
    min_plan_date = ref_today
    for t in tasks:
        dt = _task_date(t)
        if dt > max_existing_date:
            max_existing_date = dt
        if dt < min_plan_date:
            min_plan_date = dt
        st = str(t.get("status") or "").lower()
        if st in target_statuses:
            continue
        load_by_date[dt] = load_by_date.get(dt, 0) + _task_minutes(t)

    # Sort weak / high-priority missed items first
    to_move.sort(key=lambda t: (int(t.get("priority") or 3), _task_date(t), int(t.get("id") or 0)))

    moves: List[Tuple[int, str, int, str]] = []
    # Start searching from tomorrow so recovered items land on upcoming days without piling on one day
    cursor_start = ref_today + datetime.timedelta(days=1)

    for task in to_move:
        tid = int(task["id"])
        dur = _task_minutes(task)
        # Never stack every moved task onto tomorrow alone: aim for earliest day >= tomorrow where load + dur <= hard_cap_min
        # Also encourage at least 1 open slot or balance load so a single day never gets crammed past hard_cap_min
        chosen_dt: Optional[datetime.date] = None
        for offset in range(0, 35):
            cand = cursor_start + datetime.timedelta(days=offset)
            cur_load = load_by_date.get(cand, 0)
            if cur_load + dur <= hard_cap_min:
                chosen_dt = cand
                break
        if chosen_dt is None:
            chosen_dt = cursor_start + datetime.timedelta(days=35)

        load_by_date[chosen_dt] = load_by_date.get(chosen_dt, 0) + dur
        new_day = max(1, (chosen_dt - min_plan_date).days + 1)
        prev_st = str(task.get("status") or "missed")
        note = f"Rescheduled gently to {chosen_dt.isoformat()} after {prev_st} session without exceeding daily budget."
        moves.append((tid, chosen_dt.isoformat(), new_day, note))

    final_max_date = max([parse_iso_date(m[1]) or max_existing_date for m in moves] + [max_existing_date])
    days_extended = max(0, (final_max_date - max_existing_date).days)
    return {
        "moves": moves,
        "rescheduled_count": len(moves),
        "days_extended": days_extended,
    }


def merge_adapted_future_tasks(
    existing_tasks: Sequence[Dict[str, Any]],
    candidate_future_tasks: Sequence[Dict[str, Any]],
    daily_hours: float = 2.0,
    today: Optional[datetime.date] = None,
    preserve_today: bool = True,
) -> Dict[str, Any]:
    """
    Safely adapt a plan:
    - Preserves ALL `completed` tasks
    - Preserves ALL `manually_edited` tasks
    - Preserves past tasks and (when `preserve_today=True`) today's tasks
    - Replaces only untouched future pending/missed/rescheduled tasks
    - Prevents duplicate `(scheduled_date, subject_id, topic, activity_type)` entries
    - Guarantees each adapted future day stays within daily budget
    """
    ref_today = today or datetime.date.today()
    today_iso = ref_today.isoformat()
    hard_cap_min, _ = compute_daily_budget_minutes(daily_hours)

    keep_tasks: List[Dict[str, Any]] = []
    drop_task_ids: List[int] = []
    locked_minutes: Dict[str, int] = {}
    locked_keys: Set[Tuple[str, str, str, str]] = set()

    for t in existing_tasks:
        d_iso = str(t.get("scheduled_date") or t.get("planned_date") or "")[:10] or today_iso
        st = str(t.get("status") or "pending").lower()
        is_manual = bool(int(t.get("manually_edited") or 0))
        is_past = d_iso < today_iso
        is_today = d_iso == today_iso

        should_keep = (
            st == "completed"
            or is_manual
            or is_past
            or (preserve_today and is_today)
        )
        if should_keep:
            keep_tasks.append(dict(t))
            mins = int(t.get("duration_minutes") or round(float(t.get("hours") or 0.5) * 60))
            locked_minutes[d_iso] = locked_minutes.get(d_iso, 0) + max(0, mins)
            locked_keys.add((
                d_iso,
                str(t.get("subject_id") or ""),
                str(t.get("topic") or "").strip().lower(),
                str(t.get("activity_type") or "").strip().lower(),
            ))
        else:
            if t.get("id") is not None:
                drop_task_ids.append(int(t["id"]))

    inserted_tasks: List[Dict[str, Any]] = []
    for cand in candidate_future_tasks:
        d_iso = str(cand.get("scheduled_date") or cand.get("planned_date") or "")[:10]
        if not d_iso:
            continue
        if d_iso < today_iso or (preserve_today and d_iso == today_iso):
            continue
        c_key = (
            d_iso,
            str(cand.get("subject_id") or ""),
            str(cand.get("topic") or "").strip().lower(),
            str(cand.get("activity_type") or "").strip().lower(),
        )
        if c_key in locked_keys:
            continue
        dur = int(cand.get("duration_minutes") or round(float(cand.get("hours") or 0.5) * 60))
        if locked_minutes.get(d_iso, 0) + dur > hard_cap_min:
            continue
        locked_minutes[d_iso] = locked_minutes.get(d_iso, 0) + dur
        locked_keys.add(c_key)
        inserted_tasks.append(dict(cand))

    return {
        "keep_tasks": keep_tasks,
        "drop_task_ids": drop_task_ids,
        "inserted_tasks": inserted_tasks,
    }
