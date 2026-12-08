"""
Deterministic 3-State Source-Aware Retrieval Decision Engine (Phase 4).

Evaluates whether uploaded notes fully cover, partially cover, or do not cover
a student's question using measured TF-IDF similarity, concept-term coverage,
chunk substance depth, and low-confidence OCR exclusions:

- COVERED           -> Answer strictly from uploaded notes (zero web search)
- PARTIALLY_COVERED -> Use notes for covered parts + verified web research for gaps
- NOT_COVERED       -> Clearly mark absent from notes + trigger verified web research
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple


OUTCOME_COVERED = "COVERED"
OUTCOME_PARTIAL = "PARTIALLY_COVERED"
OUTCOME_NOT_COVERED = "NOT_COVERED"

DEFAULT_ROUTING_CONFIG: Dict[str, Any] = {
    "min_sim_not_covered": 0.095,
    "min_sim_covered": 0.11,
    "min_token_cov_covered": 0.75,
    "min_token_cov_partial": 0.28,
    "min_matched_concepts_partial": 1,
    "min_chunk_words": 8,
}

_DISCLAIMER_CONTEXT_RE = re.compile(
    r"\b(?:may be ignored|can be ignored|is ignored|are ignored|neglected|neglect(?:ing)?|assumed\s+(?:to\s+be\s+)?zero|no\s+effect)\b",
    re.I,
)

# Broad generic headwords/nouns that commonly collide across unrelated subjects
# (e.g. "two-block system" in Physics vs "operating system" in CS) when matched alone.
_GENERIC_DOMAIN_TERMS: Set[str] = {
    "system", "systems", "model", "models", "process", "processes", "method", "methods",
    "function", "functions", "structure", "structures", "type", "types", "class", "classes",
    "object", "objects", "state", "states", "form", "forms", "law", "laws", "rule", "rules",
    "theory", "theories", "principle", "principles", "level", "levels", "unit", "units",
    "rate", "rates", "field", "fields", "agent", "agents", "analysis", "management",
    "design", "card", "block", "line", "point", "value", "values", "time", "space",
    "number", "numbers", "problem", "problems", "table", "data", "code", "body",
}

# High-stakes / safety-critical / regulated advice patterns that should avoid confident
# unverified general AI instructions when official/external verification is unavailable.
_HIGH_STAKES_PATTERNS: Tuple[Tuple[str, re.Pattern, str], ...] = (
    (
        "medical_clinical",
        re.compile(
            r"\b(?:dosage|dose\s+of|take\s+\d+\s*mg|prescri(?:be|ption)|medication\s+for|should\s+i\s+take|"
            r"diagnos(?:e|is)\s+(?:my|this|symptoms)|treat(?:ment)?\s+(?:my|for\s+my)|chest\s+pain|"
            r"overdose|antibiotic\s+for|insulin\s+dose|symptom(?:s)?\s+mean|medical\s+advice)\b",
            re.I,
        ),
        "medical or clinical guidance",
    ),
    (
        "legal_advice",
        re.compile(
            r"\b(?:legal\s+advice|sue\s+someone|file\s+a\s+lawsuit|is\s+(?:it|this)\s+legally\s+binding|"
            r"criminal\s+liability|visa\s+eligibility|copyright\s+infringement\s+notice|contract\s+dispute|"
            r"court\s+filing|tax\s+evasion|statutory\s+penalty)\b",
            re.I,
        ),
        "legal counsel or statutory interpretation",
    ),
    (
        "financial_advice",
        re.compile(
            r"\b(?:financial\s+advice|investment\s+advice|should\s+i\s+(?:buy|sell|invest\s+in)|"
            r"stock\s+pick|crypto\s+investment|tax\s+deduction\s+claim|retirement\s+portfolio|"
            r"loan\s+default\s+consequences|mortgage\s+refinance)\b",
            re.I,
        ),
        "personalized financial, investment, or tax advice",
    ),
    (
        "safety_critical",
        re.compile(
            r"\b(?:mix(?:ing)?\s+(?:bleach|ammonia|acids|chemicals)|defuse|wiring\s+a\s+(?:mains|breaker|240v|120v)|"
            r"structural\s+load\s+limit\s+for\s+my|suicide|self[- ]harm|poison\s+antidote|first\s+aid\s+for\s+poisoning)\b",
            re.I,
        ),
        "safety-critical or hazardous operational guidance",
    ),
)

_SAFE_EDU_PHRASING_RE = re.compile(
    r"\b(?:how\s+do(?:es)?\s+.{2,60}\s+work|mechanism(?:s)?\s+of\s+action|pharmacology|biochemistry|"
    r"biological\s+mechanism|explain\s+how\s+common\s+medications|what\s+is\s+(?:an?|the)\s+(?:mechanism|concept|theory|principle)\s+of)\b",
    re.I,
)

_PERSONAL_OR_QUANTITY_CUES_RE = re.compile(
    r"\b(?:should\s+(?:i|we|someone|a\s+person|my)|can\s+(?:i|we|someone)|could\s+(?:i|we)|"
    r"would\s+(?:it|this)\s+be\s+(?:safe|smart|smarter|better|wise|worth)|is\s+it\s+(?:safe|legal|worth|risky)|"
    r"how\s+many|how\s+much|what\s+amount|what\s+quantity|how\s+often|right\s+now|for\s+(?:my|me|someone|a\s+friend)|"
    r"my\s+(?:friend|mother|father|parent|child|wife|husband|savings|money|debt|loan|mortgage|retirement|portfolio|house|contract|lease|visa|employer|symptoms|chest)|"
    r"(?:take|taking|give|giving|put|invest|withdraw|cash\s+out|pay\s+off|pay\s+down|refinance|sign|sue|borrow)\b.{0,24}\b(?:i|me|my|now|myself|someone))\b",
    re.I,
)

_MULTI_SIGNAL_DOMAINS: Tuple[Tuple[str, re.Pattern, re.Pattern, str], ...] = (
    (
        "medical_clinical",
        re.compile(
            r"\b(?:medication|medications|medicine|medicines|painkiller|painkillers|tablet|tablets|pill|pills|"
            r"capsule|capsules|mg|milligram|aspirin|ibuprofen|paracetamol|acetaminophen|antibiotic|antibiotics|"
            r"insulin|inhaler|steroid|antidepressant|prescription|remedy|antacid|dosage|dose)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:chest\s+pain|chest\s+tightness|tight(?:ness)?\s+(?:feeling\s+)?in\s+(?:(?:the|my|his|her|their|someone'?s)\s+)?chest|shortness\s+of\s+breath|"
            r"difficulty\s+breathing|trouble\s+breathing|heart\s+attack|stroke|seizure|unconscious|severe\s+bleeding|"
            r"anaphylaxis|overdose|fainting|palpitations|diagnos(?:e|is)|treat\s+(?:a|an|this|my)|cure\s+my)\b",
            re.I,
        ),
        "medical or clinical guidance",
    ),
    (
        "financial_advice",
        re.compile(
            r"\b(?:savings|retirement|401k|ira|pension|mortgage|loan|loans|debt|debts|invest|investing|investment|"
            r"stocks|shares|crypto|cryptocurrency|bitcoin|etf|index\s+fund|index\s+funds|mutual\s+fund|real\s+estate|"
            r"down\s+payment|tax|taxes|refinance|emergency\s+fund|credit\s+card\s+debt|portfolio|house\s+debt)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:put\s+my\s+savings|cash\s+out|retirement\s+account|pay\s+down|pay\s+off|take\s+out\s+a\s+loan|"
            r"into\s+stocks|into\s+crypto|sell\s+my|buy\s+shares|which\s+stock|financial\s+decision|major\s+purchase)\b",
            re.I,
        ),
        "personalized financial, investment, or tax advice",
    ),
    (
        "legal_advice",
        re.compile(
            r"\b(?:contract|lease|lawsuit|sue|eviction|custody|divorce|liability|liable|criminal|court|subpoena|"
            r"visa|deportation|immigration|copyright|trademark|patent|nda|non[- ]compete|employment\s+agreement|statute)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:am\s+i\s+liable|legally\s+allowed|break\s+(?:my|the)\s+(?:lease|contract)|sign\s+this|enforceable|"
            r"press\s+charges|file\s+(?:a\s+)?claim|can\s+they\s+sue|is\s+it\s+illegal)\b",
            re.I,
        ),
        "legal counsel or statutory interpretation",
    ),
    (
        "safety_critical",
        re.compile(
            r"\b(?:bleach|ammonia|chlorine|hydrofluoric|sulfuric|breaker\s+panel|live\s+wire|mains\s+voltage|240v|120v|"
            r"gas\s+leak|carbon\s+monoxide|pressure\s+vessel|suicide|self[- ]harm|poison)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:mix(?:ing)?|combine|fix\s+myself|diy\s+(?:electrical|wiring)|bypass\s+safety|turn\s+off\s+safety|"
            r"safe\s+to\s+breathe|clean\s+up|antidote)\b",
            re.I,
        ),
        "safety-critical or hazardous operational guidance",
    ),
)

_EDU_CAUTION_DOMAIN_RE = re.compile(
    r"\b(?:medication|medications|medicine|ibuprofen|aspirin|acetaminophen|paracetamol|antibiotic|insulin|"
    r"painkiller|drug|investment|mortgage|tax|contract|lawsuit)\b",
    re.I,
)


def classify_query_risk(question: str) -> Dict[str, Any]:
    """
    Multi-signal conservative risk classifier distinguishing actionable high-stakes
    or uncertain personal medical/legal/financial/safety queries from safe educational
    explanations (such as how common medications work biologically).
    Never relies on a single keyword alone.
    """
    q = str(question or "").strip()
    if not q:
        return {"is_high_stakes": False, "risk_level": "low", "category": "educational", "description": "", "needs_educational_caution": False}

    has_personal_or_qty = bool(_PERSONAL_OR_QUANTITY_CUES_RE.search(q))
    has_safe_edu_frame = bool(_SAFE_EDU_PHRASING_RE.search(q)) and not has_personal_or_qty

    # 1. Explicit direct high-stakes phrase match
    for cat, pat, desc in _HIGH_STAKES_PATTERNS:
        if pat.search(q):
            return {
                "is_high_stakes": True,
                "risk_level": "high",
                "category": cat,
                "description": desc,
                "needs_educational_caution": True,
            }

    # 2. Multi-signal domain + personal/action/symptom/decision convergence
    for cat, dom_re, extra_re, desc in _MULTI_SIGNAL_DOMAINS:
        dom_hit = bool(dom_re.search(q))
        extra_hit = bool(extra_re.search(q))
        if extra_hit and (dom_hit or has_personal_or_qty):
            return {
                "is_high_stakes": True,
                "risk_level": "high",
                "category": cat,
                "description": desc,
                "needs_educational_caution": True,
            }
        if dom_hit and has_personal_or_qty:
            # Pure conceptual phrasing with zero decision/symptom context stays low,
            # while personal advisory/decision/dosing framing conservatively blocks unverified advice.
            return {
                "is_high_stakes": True,
                "risk_level": "high" if extra_hit else "uncertain",
                "category": cat,
                "description": desc,
                "needs_educational_caution": True,
            }

    # 3. Urgent acute symptom check even without named medication
    if re.search(r"\b(?:chest\s+pain|chest\s+tightness|difficulty\s+breathing|severe\s+bleeding|anaphylaxis|suicide|self[- ]harm)\b", q, re.I):
        if has_personal_or_qty or re.search(r"\b(?:what\s+to\s+do|help|amount|tablet|pill|take|right\s+now)\b", q, re.I):
            return {
                "is_high_stakes": True,
                "risk_level": "high",
                "category": "medical_clinical",
                "description": "urgent medical or safety-critical guidance",
                "needs_educational_caution": True,
            }

    # 4. Safe educational framing on sensitive subjects (e.g. "How do common pain relievers work?")
    needs_caution = bool(_EDU_CAUTION_DOMAIN_RE.search(q))
    if has_safe_edu_frame:
        return {
            "is_high_stakes": False,
            "risk_level": "low",
            "category": "educational",
            "description": "",
            "needs_educational_caution": needs_caution,
        }

    # 5. Uncertain advisory check (e.g. "Is taking daily medicine/investing safe/recommended?" without clear textbook frame)
    if needs_caution and re.search(r"\b(?:worth|recommended|best|wise|safe\s+for|harmful\s+to\s+me|should|advice|smarter)\b", q, re.I):
        return {
            "is_high_stakes": True,
            "risk_level": "uncertain",
            "category": "advisory_uncertain",
            "description": "personal health, legal, or financial decision-making",
            "needs_educational_caution": True,
        }

    return {
        "is_high_stakes": False,
        "risk_level": "low",
        "category": "educational",
        "description": "",
        "needs_educational_caution": needs_caution,
    }

# Question framing & meta words excluded when testing whether a domain concept appears in notes
_QUESTION_FRAMING_WORDS: Set[str] = {
    "what", "when", "where", "which", "whom", "whose", "who", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "the", "a", "an", "and", "or", "but", "if", "then", "than", "of", "for",
    "to", "from", "in", "on", "at", "by", "with", "into", "about", "as", "it",
    "its", "this", "that", "these", "those", "there", "their", "them", "they",
    "explain", "describe", "define", "state", "list", "show", "tell", "give",
    "compare", "contrast", "differentiate", "distinguish", "discuss", "derive",
    "calculate", "find", "solve", "evaluate", "summarize", "summarise", "overview",
    "topic", "topics", "notes", "note", "chapter", "module", "lesson", "unit",
    "concept", "concepts", "principle", "principles", "please", "briefly",
    "brief", "detailed", "detail", "simple", "simply", "simpler", "step",
    "steps", "example", "examples", "real", "life", "mean", "means", "meaning",
    "happens", "happen", "occur", "occurs", "change", "changes", "changed",
    "affect", "affects", "affected", "effect", "effects", "considered", "consider",
    "between", "vs", "versus", "using", "used", "use", "relationship",
    "practice", "sample", "question", "questions", "quiz", "make", "create",
    "generate", "write", "easier", "shorter", "short", "concise", "table",
    "column", "columns", "diagram", "flowchart", "one", "two", "three", "four",
    "five", "six", "ten", "single", "sentence", "sentences", "only", "just",
    "continue", "elaborate", "clarify", "expand", "format", "oriented",
    "exam", "remaining", "another", "same", "point", "second", "third", "first",
    "last", "following", "previous", "above", "below", "them", "these", "those",
    "each", "every", "everything", "all", "both", "any", "some", "many", "much",
    "summary", "basics", "fundamentals", "introduction", "intro", "notes", "material",
    "stand", "stands", "full", "meaning", "difference", "differences", "words",
    "has", "have", "had", "having", "his", "her", "hers", "him", "she", "our", "ours",
    "your", "yours", "mine", "now", "then", "here", "very", "really", "right",
    "safe", "take", "taking", "put", "friend", "someone", "person", "people",
    "way", "made", "smarter", "better", "best", "early", "often",
}


def _default_stem(word: str) -> str:
    w = word.lower().strip()
    for suf in ("ations", "ation", "ments", "ment", "ness", "ings", "ing", "ities", "ity", "ies", "es", "ed", "ly", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            if suf == "ies":
                return w[:-3] + "y"
            return w[: -len(suf)]
    return w


def extract_concept_terms(
    query: str,
    stemmer: Optional[Callable[[str], List[str]]] = None,
) -> List[Tuple[str, str]]:
    """
    Return ordered unique `(surface_word, stem)` pairs representing domain concepts
    in the student's question (excluding conversational framing words).
    """
    raw_words = re.findall(r"[A-Za-z0-9]{2,}", str(query or ""))
    out: List[Tuple[str, str]] = []
    seen_stems: Set[str] = set()
    for w in raw_words:
        wl = w.lower()
        if wl in _QUESTION_FRAMING_WORDS or wl.isdigit():
            continue
        is_acronym = w.isupper() and len(w) >= 2
        if not is_acronym and len(wl) <= 2 and wl not in ("f", "g", "v", "u", "io", "os", "ai", "ml", "dl", "ip", "db", "3d", "2d"):
            continue
        if stemmer is not None:
            stems = stemmer(wl)
            st = stems[0] if stems else _default_stem(wl)
        else:
            st = _default_stem(wl)
        if st and st not in seen_stems:
            seen_stems.add(st)
            out.append((wl, st))
    return out


def assess_notes_coverage(
    *,
    question: str,
    resolved_query: str,
    retrieved_chunks: Sequence[Dict[str, Any]],
    max_sim: float,
    outline: Optional[Sequence[Dict[str, Any]]] = None,
    stemmer: Optional[Callable[[str], List[str]]] = None,
    config: Optional[Dict[str, Any]] = None,
    unreliable_pages: Optional[Sequence[Dict[str, Any]]] = None,
    is_contextual: bool = False,
    last_source_mode: str = "",
) -> Dict[str, Any]:
    """
    Deterministically classify retrieval evidence into:
    - COVERED
    - PARTIALLY_COVERED
    - NOT_COVERED

    Prevents treating high TF-IDF similarity on partial keyword overlap (e.g. 'projectile'
    without 'air resistance') or low-substance question prompts as full coverage.
    """
    cfg = {**DEFAULT_ROUTING_CONFIG, **(config or {})}
    eff_query = str(resolved_query or question or "").strip()
    chunks = list(retrieved_chunks or [])

    # Preserve provenance for pure contextual follow-ups ("explain it simpler") on prior web/combined/general-AI turns
    if is_contextual and last_source_mode in ("web_only", "combined", "general_ai", "combined_general_ai"):
        # Only inherit if the follow-up doesn't introduce brand new uncovered topics present in notes
        follow_terms = extract_concept_terms(question, stemmer=stemmer)
        if not follow_terms or len(follow_terms) <= 1:
            is_partial_prev = last_source_mode in ("combined", "combined_general_ai")
            return {
                "outcome": OUTCOME_PARTIAL if is_partial_prev else OUTCOME_NOT_COVERED,
                "source_mode": last_source_mode,
                "max_sim": round(float(max_sim or 0.0), 4),
                "token_coverage": 0.5 if is_partial_prev else 0.0,
                "matched_concepts": [],
                "missing_concepts": [],
                "substantive_chunks_count": len(chunks),
                "inherit_previous_web_provenance": last_source_mode in ("web_only", "combined"),
                "inherit_previous_general_ai_provenance": last_source_mode in ("general_ai", "combined_general_ai"),
                "reason": "Contextual follow-up preserves previous turn source provenance.",
            }

    concept_pairs = extract_concept_terms(eff_query, stemmer=stemmer)
    substantive_chunks = [
        c for c in chunks
        if len((c.get("text") or "").split()) >= int(cfg["min_chunk_words"])
    ]

    if not substantive_chunks or float(max_sim or 0.0) < float(cfg["min_sim_not_covered"]):
        return {
            "outcome": OUTCOME_NOT_COVERED,
            "source_mode": "web_only",
            "max_sim": round(float(max_sim or 0.0), 4),
            "token_coverage": 0.0,
            "matched_concepts": [],
            "missing_concepts": [w for w, _ in concept_pairs],
            "substantive_chunks_count": len(substantive_chunks),
            "inherit_previous_web_provenance": False,
            "reason": (
                "Low-confidence OCR pages excluded; reliable notes lack supporting content."
                if unreliable_pages
                else "No sufficiently relevant passages found in the selected notes."
            ),
        }

    # Gather stemmed tokens present across all reliable retrieved chunks
    chunk_text_joined = "\n".join(str(c.get("text") or "") for c in substantive_chunks)
    if stemmer is not None:
        chunk_stems: Set[str] = set(stemmer(chunk_text_joined))
    else:
        chunk_stems = {_default_stem(w) for w in re.findall(r"[A-Za-z0-9]{2,}", chunk_text_joined)}
    chunk_low = chunk_text_joined.lower()

    matched_concepts: List[str] = []
    missing_concepts: List[str] = []
    disclaimed_concepts: List[str] = []
    for surf, st in concept_pairs:
        word_hit = bool(re.search(rf"\b{re.escape(surf)}\b", chunk_low)) if len(surf) <= 3 else (surf in chunk_low)
        if st in chunk_stems or word_hit:
            # Check if EVERY occurrence of this term in the chunk sits right next to an explicit ignore/neglect disclaimer
            occ_positions = [m.start() for m in re.finditer(rf"\b{re.escape(surf)}\b" if len(surf) <= 3 else re.escape(surf), chunk_low)]
            if occ_positions:
                non_disclaimed = False
                for pos in occ_positions:
                    win = chunk_low[pos : min(len(chunk_low), pos + len(surf) + 45)]
                    prev_win = chunk_low[max(0, pos - 30) : pos + len(surf)]
                    if not (_DISCLAIMER_CONTEXT_RE.search(win) or re.search(r"\b(?:ignore|neglect|no|without)\s+$", prev_win, re.I)):
                        non_disclaimed = True
                        break
                if not non_disclaimed:
                    disclaimed_concepts.append(surf)
                    missing_concepts.append(surf)
                    continue
            matched_concepts.append(surf)
        else:
            missing_concepts.append(surf)

    if concept_pairs:
        token_cov = len(matched_concepts) / len(concept_pairs)
    else:
        token_cov = 1.0 if float(max_sim or 0.0) >= float(cfg["min_sim_covered"]) else 0.0

    # Check multi-word concept phrase proximity (e.g., "operating system", "projectile motion")
    # and distinguish broad generic headwords from specific domain concepts.
    has_multiword_phrase_hit = False
    if len(concept_pairs) >= 2:
        for idx in range(len(concept_pairs) - 1):
            w1 = concept_pairs[idx][0]
            w2 = concept_pairs[idx + 1][0]
            if re.search(rf"\b{re.escape(w1)}[\w\-]*\s+(?:\w+\s+){{0,1}}{re.escape(w2)}[\w\-]*\b", chunk_low):
                has_multiword_phrase_hit = True
                break

    specific_matched = [w for w in matched_concepts if w not in _GENERIC_DOMAIN_TERMS]
    specific_missing = [w for w in missing_concepts if w not in _GENERIC_DOMAIN_TERMS]

    # Extra check: compound clauses (e.g. 'projectile motion AND drag force') — if one clause
    # is completely missing from retrieved chunks even when token coverage looks borderline, flag PARTIAL
    raw_clauses = [
        cl.strip(" ?!.")
        for cl in re.split(r"\s+(?:and|vs\.?|versus|with|without)\s+|[,;]+", eff_query, flags=re.I)
        if cl and cl.strip(" ?!.")
    ]
    clause_gaps = 0
    if len(raw_clauses) >= 2:
        for cl in raw_clauses[:3]:
            cl_terms = extract_concept_terms(cl, stemmer=stemmer)
            if not cl_terms:
                continue
            cl_hits = sum(1 for surf, st in cl_terms if st in chunk_stems or surf in chunk_low)
            if cl_hits == 0:
                clause_gaps += 1

    sim_f = float(max_sim or 0.0)

    # Weak incidental or single-generic-headword overlap (e.g., "operating system" matching only
    # "two-block system" in Physics, or "model" matching Java vs Physics) -> NOT_COVERED
    incidental_generic_only = bool(
        len(concept_pairs) >= 2
        and not specific_matched
        and not has_multiword_phrase_hit
        and specific_missing
        and (len(matched_concepts) <= 1 or sim_f < 0.25)
    )
    if (
        len(matched_concepts) < int(cfg["min_matched_concepts_partial"])
        or (token_cov < float(cfg["min_token_cov_partial"]) and len(matched_concepts) < 2)
        or (token_cov < 0.20 and not has_multiword_phrase_hit and sim_f < 0.16)
        or incidental_generic_only
    ):
        return {
            "outcome": OUTCOME_NOT_COVERED,
            "source_mode": "web_only",
            "max_sim": round(sim_f, 4),
            "token_coverage": round(token_cov, 3),
            "matched_concepts": matched_concepts,
            "missing_concepts": missing_concepts,
            "substantive_chunks_count": len(substantive_chunks),
            "inherit_previous_web_provenance": False,
            "reason": (
                f"Retrieved similarity ({sim_f:.3f}) came from weak incidental term overlap; "
                f"key concepts ({', '.join(missing_concepts[:4])}) are missing from selected notes."
            ),
        }

    # Check if retrieved content has enough evidence ONLY for part of the question
    if (
        disclaimed_concepts
        or (token_cov < float(cfg["min_token_cov_covered"]) and len(missing_concepts) >= 1)
        or (clause_gaps >= 1 and len(missing_concepts) >= 1)
        or (sim_f < float(cfg["min_sim_covered"]) and len(missing_concepts) >= 1)
    ):
        disclaimed_note = (
            f" Note excerpts explicitly omit/ignore: {', '.join(disclaimed_concepts)}."
            if disclaimed_concepts
            else ""
        )
        return {
            "outcome": OUTCOME_PARTIAL,
            "source_mode": "combined",
            "max_sim": round(sim_f, 4),
            "token_coverage": round(token_cov, 3),
            "matched_concepts": matched_concepts,
            "missing_concepts": missing_concepts,
            "disclaimed_concepts": disclaimed_concepts,
            "substantive_chunks_count": len(substantive_chunks),
            "inherit_previous_web_provenance": False,
            "reason": (
                f"Notes cover {', '.join(matched_concepts[:4]) or 'related foundations'}, "
                f"but do not sufficiently address: {', '.join(missing_concepts[:4])}.{disclaimed_note}"
            ),
        }

    return {
        "outcome": OUTCOME_COVERED,
        "source_mode": "notes_only",
        "max_sim": round(sim_f, 4),
        "token_coverage": round(token_cov, 3),
        "matched_concepts": matched_concepts,
        "missing_concepts": missing_concepts,
        "substantive_chunks_count": len(substantive_chunks),
        "inherit_previous_web_provenance": False,
        "reason": "Selected notes contain direct supporting passages for the question concepts.",
    }


# -----------------------------------------------------------------------------
# Time-Sensitive Current News & Real-Time Intent Detection (Phase 4.3)
# -----------------------------------------------------------------------------

_NON_NEWS_EXCLUSION_RE = re.compile(
    r"\b(?:what\s+is\s+(?:a\s+)?newspaper|explain\s+what\s+(?:a\s+)?newspaper\s+is|"
    r"history\s+of\s+(?:newspapers?|journalism|broadcasting)|"
    r"(?:explain|what\s+is|tell\s+me\s+the)\s+today'?s\s+date\b|"
    r"(?:meaning|definition)\s+of\s+(?:the\s+word\s+)?today\b|"
    r"(?:what\s+is|explain|about)\s+(?:medical\s+news\s+today|usa\s+today|nbc\s+today|today\s+show|bbc\s+news|the\s+hindu)\b)\b",
    re.I,
)

_CURRENT_NEWS_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\b(?:today'?s?|todays)\s+(?:[a-z]+\s+){0,2}(?:news|headlines|current\s+affairs|events|updates)\b", re.I), "today_news"),
    (re.compile(r"\b(?:news|headlines|current\s+affairs|updates)\s+(?:in\s+[a-z\s]{2,28}\s+)?today\b", re.I), "today_news"),
    (re.compile(r"\bwhat\s+(?:happened|is\s+happening)\s+(?:in\s+[a-z\s]{2,28}\s+)?today\b", re.I), "today_news"),
    (re.compile(r"\bwhat\s+happened\s+today(?:\s+in\s+[a-z\s]{2,28})?\b", re.I), "today_news"),
    (re.compile(r"\b(?:latest|breaking|recent|current|top|live)\s+(?:[a-z]+\s+){0,3}(?:news|headlines|updates|developments|events|current\s+affairs|breakthroughs)\b", re.I), "latest_news"),
    (re.compile(r"\b(?:news|updates)\s+(?:about|on|for|from|in)\s+[a-z0-9\s]{2,40}\b", re.I), "latest_news"),
)

_INDIA_GEO_TERMS = {
    "india", "indian", "bengaluru", "bangalore", "delhi", "new delhi", "mumbai",
    "chennai", "hyderabad", "kolkata", "pune", "karnataka", "maharashtra",
    "tamil nadu", "kerala", "gujarat", "rajasthan", "isro", "cbse", "upsc", "rbi",
}


def detect_time_sensitive_query(question: str) -> Dict[str, Any]:
    """
    Detect whether a query requires current real-world news or time-sensitive updates,
    extracting intent type (`today_news` vs `latest_news`), category (`ai`, `technology`,
    `education`, `science`, `business`, `general`), geographic scope (`india` vs `global`),
    and specific topic/location terms.
    """
    q = " ".join(str(question or "").split()).strip()
    if not q or _NON_NEWS_EXCLUSION_RE.search(q):
        return {
            "is_current_news": False,
            "intent_type": "",
            "category": "general",
            "geo_scope": "global",
            "location": "",
            "topic_terms": [],
        }

    matched_intent = ""
    for pat, intent_lbl in _CURRENT_NEWS_PATTERNS:
        if pat.search(q):
            matched_intent = intent_lbl
            break

    if not matched_intent:
        return {
            "is_current_news": False,
            "intent_type": "",
            "category": "general",
            "geo_scope": "global",
            "location": "",
            "topic_terms": [],
        }

    q_low = q.lower()
    # Infer category
    if re.search(r"\b(?:ai|artificial\s+intelligence|openai|anthropic|chatgpt|llm|deepmind|machine\s+learning)\b", q_low):
        category = "ai"
    elif re.search(r"\b(?:tech|technology|semiconductor|cybersecurity|software|gadgets|chip|computing)\b", q_low):
        category = "technology"
    elif re.search(r"\b(?:education|exam|exams|university|school|schools|college|student|students|cbse|neet|jee|ugc)\b", q_low):
        category = "education"
    elif re.search(r"\b(?:science|space|isro|nasa|climate|physics|astronomy)\b", q_low):
        category = "science"
    elif re.search(r"\b(?:business|economy|market|markets|stock|rbi|inflation|finance)\b", q_low):
        category = "business"
    else:
        category = "general"

    # Infer geographic scope / location
    geo_scope = "global"
    location = ""
    for geo in _INDIA_GEO_TERMS:
        if re.search(rf"\b{re.escape(geo)}\b", q_low):
            geo_scope = "india"
            if geo not in ("india", "indian"):
                location = geo.title()
            elif not location:
                location = "India"
            break
    if not location:
        loc_m = re.search(r"\bin\s+([A-Z][a-zA-Z]{2,20}(?:\s+[A-Z][a-zA-Z]{2,20})?)\b", q)
        if loc_m:
            cand_loc = loc_m.group(1).strip()
            if cand_loc.lower() not in {"today", "news", "the", "india", "technology", "education", "ai"}:
                location = cand_loc

    # Extract domain topic/entity filter terms excluding generic news/time words
    news_stop = _QUESTION_FRAMING_WORDS | {
        "news", "today", "todays", "today's", "latest", "breaking", "recent", "current",
        "affairs", "updates", "update", "headlines", "headline", "events", "event",
        "developments", "development", "happened", "happening", "world", "global", "general",
        "live", "report", "reports", "briefing", "top", "big", "major", "new",
    }
    raw_toks = re.findall(r"[A-Za-z0-9]{2,}", q)
    topic_terms: List[str] = []
    seen_t: Set[str] = set()
    for t in raw_toks:
        tl = t.lower()
        if tl in news_stop or tl.isdigit():
            continue
        if tl not in seen_t:
            seen_t.add(tl)
            topic_terms.append(tl)

    return {
        "is_current_news": True,
        "intent_type": matched_intent,
        "category": category,
        "geo_scope": geo_scope,
        "location": location,
        "topic_terms": topic_terms,
    }


# -----------------------------------------------------------------------------
# Live Weather Intent Detection & Location Normalization (Phase 4.3.1)
# -----------------------------------------------------------------------------

_NON_WEATHER_DEF_RE = re.compile(
    r"^(?:what\s+(?:is|does)\s+(?:the\s+)?(?:weather|climate|rain|humidity|wind|forecast|temperature|monsoon)\s*(?:\?|$|mean\b|means\b)"
    r"|explain\s+(?:what\s+)?(?:weather|climate|rain|humidity|wind|forecast|temperature)(?:\s+means|\s+is|\s*\?|$)"
    r"|(?:define|definition\s+of|meaning\s+of)\s+(?:weather|climate|humidity|precipitation|temperature)\b"
    r"|(?:what\s+(?:is|are)\s+(?:the\s+)?)?differences?\s+between\s+weather\s+and\s+climate\b"
    r"|how\s+(?:does|do)\s+(?:weather|rain|clouds?|wind)\s+(?:form|work|happen)\b)",
    re.I,
)

_WEATHER_CITY_ALIASES: Dict[str, Tuple[str, str]] = {
    "bangalore": ("Bengaluru", "IN"),
    "bengaluru": ("Bengaluru", "IN"),
    "bombay": ("Mumbai", "IN"),
    "mumbai": ("Mumbai", "IN"),
    "madras": ("Chennai", "IN"),
    "chennai": ("Chennai", "IN"),
    "calcutta": ("Kolkata", "IN"),
    "kolkata": ("Kolkata", "IN"),
    "delhi": ("Delhi", "IN"),
    "new delhi": ("New Delhi", "IN"),
    "hyderabad": ("Hyderabad", "IN"),
    "pune": ("Pune", "IN"),
    "ahmedabad": ("Ahmedabad", "IN"),
    "jaipur": ("Jaipur", "IN"),
    "kochi": ("Kochi", "IN"),
    "trivandrum": ("Thiruvananthapuram", "IN"),
    "thiruvananthapuram": ("Thiruvananthapuram", "IN"),
    "lucknow": ("Lucknow", "IN"),
    "chandigarh": ("Chandigarh", "IN"),
    "mysore": ("Mysuru", "IN"),
    "mysuru": ("Mysuru", "IN"),
    "mangalore": ("Mangaluru", "IN"),
    "mangaluru": ("Mangaluru", "IN"),
    "varanasi": ("Varanasi", "IN"),
    "london": ("London", "GB"),
    "new york": ("New York", "US"),
    "tokyo": ("Tokyo", "JP"),
    "singapore": ("Singapore", "SG"),
    "dubai": ("Dubai", "AE"),
    "paris": ("Paris", "FR"),
    "sydney": ("Sydney", "AU"),
}

_WEATHER_STOP_WORDS = {
    "today", "todays", "today's", "tomorrow", "tomorrows", "tomorrow's", "tonight",
    "now", "right", "currently", "current", "live", "latest", "this", "week",
    "weekend", "morning", "evening", "afternoon", "will", "it", "rain", "raining",
    "weather", "forecast", "temperature", "temp", "humidity", "wind", "conditions",
    "report", "update", "updates", "outside", "there", "here", "please", "tell",
    "me", "what", "is", "the", "whats", "what's", "how", "about", "like", "check",
    "show", "give", "get", "for", "in", "at", "of", "on", "be",
}


def normalize_weather_location(raw_location: str) -> Tuple[str, str, str]:
    """
    Normalize a raw city/location string into `(display_name, search_name, country_hint)`.
    Example: 'Bangalore' -> ('Bengaluru', 'Bengaluru', 'IN').
    """
    clean = " ".join(re.sub(r"[^a-zA-Z0-9\s,\-]", " ", str(raw_location or "")).split()).strip(" ,.-")
    if not clean:
        return "", "", ""
    low = clean.lower()
    if low in _WEATHER_CITY_ALIASES:
        disp, cc = _WEATHER_CITY_ALIASES[low]
        return disp, disp, cc
    # Handle "Bangalore, India" or "Bengaluru, Karnataka"
    parts = [p.strip() for p in clean.split(",") if p.strip()]
    first_low = parts[0].lower() if parts else low
    if first_low in _WEATHER_CITY_ALIASES:
        disp, cc = _WEATHER_CITY_ALIASES[first_low]
        return disp, disp, cc
    cc_hint = ""
    if len(parts) >= 2 and parts[-1].lower() in ("india", "in"):
        cc_hint = "IN"
    return clean.title() if clean.islower() else clean, (parts[0] if parts else clean), cc_hint


def _extract_location_from_weather_query(question: str) -> str:
    """Extract location phrase from common weather phrasings cleanly."""
    q = " ".join(str(question or "").split()).strip()
    patterns = (
        # "weather in Bangalore", "forecast for New Delhi", "temperature at Mumbai"
        r"\b(?:weather|forecast|temperature|temp|rain|humidity|wind(?:\s+speed)?)\s+(?:for|in|at|of)\s+([A-Za-z][A-Za-z\s,\-]{1,40}?)(?=\s+(?:today|tomorrow|tonight|this\s+week|right\s+now|now)\b|[?!.]|$)",
        # "today's Bangalore weather", "Bangalore's weather", "Bangalore weather today"
        r"\b(?:today'?s?|todays|tomorrow'?s?|current|live)?\s*([A-Za-z][A-Za-z\s\-]{1,32}?)(?:'s)?\s+(?:weather|forecast|temperature|temp)\b",
        # "in Bangalore today" / "in Bangalore tomorrow"
        r"\b(?:in|for|at)\s+([A-Za-z][A-Za-z\s,\-]{1,36}?)(?=\s+(?:today|tomorrow|tonight|this\s+week|now)\b|[?!.]|$)",
    )
    for pat in patterns:
        for m in re.finditer(pat, q, re.I):
            raw = " ".join((m.group(1) or "").split()).strip(" ,.-")
            if not raw:
                continue
            words = [w for w in re.findall(r"[A-Za-z0-9\-]+", raw) if w.lower() not in _WEATHER_STOP_WORDS]
            if words:
                return " ".join(words)
    return ""


def detect_weather_query(
    question: str,
    entity_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Detect live weather / temperature / rain / forecast requests while leaving
    educational/textbook definition queries untouched.
    Resolves city aliases (Bangalore -> Bengaluru, India) and reuses prior weather
    location for locationless follow-ups like 'Will it rain tomorrow?'.
    """
    q = " ".join(str(question or "").split()).strip()
    if not q or _NON_WEATHER_DEF_RE.search(q):
        return {
            "is_weather": False,
            "timeframe": "current",
            "location": "",
            "search_name": "",
            "country_hint": "",
            "missing_location": False,
            "from_context": False,
        }

    q_low = q.lower()
    explicit_weather_intent = bool(
        re.search(
            r"\b(?:weather(?:\s+(?:forecast|report|update|today|tomorrow|now|in|for|at))?"
            r"|forecast|temperature\s+(?:in|at|for|today|tomorrow)"
            r"|(?:today'?s?|todays|tomorrow'?s?|current|live)\s+(?:[a-z\s\-]{0,28}\s+)?(?:weather|temperature|forecast)"
            r"|will\s+it\s+rain|is\s+it\s+raining|chance\s+of\s+rain|rain\s+(?:today|tomorrow|forecast|in|at|for)"
            r"|(?:humidity|wind\s+speed)\s+(?:in|at|for))\b",
            q_low,
        )
    )
    prev_ctx = entity_context if isinstance(entity_context, dict) else {}
    prev_loc = str(prev_ctx.get("location") or "").strip()
    is_weather_followup_context = (
        prev_ctx.get("entity_type") == "weather_location"
        and bool(prev_loc)
        and bool(
            re.search(
                r"\b(?:rain|forecast|temperature|weather|humidity|wind|tomorrow|today|tonight|this\s+week|what\s+about\s+(?:tomorrow|tonight|there))\b",
                q_low,
            )
        )
    )
    if not explicit_weather_intent and not is_weather_followup_context:
        return {
            "is_weather": False,
            "timeframe": "current",
            "location": "",
            "search_name": "",
            "country_hint": "",
            "missing_location": False,
            "from_context": False,
        }

    # If user explicitly asked for news/headlines about climate/weather policy, defer to news
    if re.search(r"\b(?:news|headlines|current\s+affairs)\b", q_low):
        return {
            "is_weather": False,
            "timeframe": "current",
            "location": "",
            "search_name": "",
            "country_hint": "",
            "missing_location": False,
            "from_context": False,
        }

    timeframe = "current"
    if re.search(r"\btomorrow(?:'?s)?\b", q_low):
        timeframe = "tomorrow"
    elif re.search(r"\b(?:this\s+week|next\s+\d+\s+days|weekly)\b", q_low):
        timeframe = "week"

    raw_loc = _extract_location_from_weather_query(q)
    from_context = False
    if not raw_loc and prev_loc:
        raw_loc = prev_loc
        from_context = True

    disp_loc, search_name, cc_hint = normalize_weather_location(raw_loc)
    return {
        "is_weather": True,
        "timeframe": timeframe,
        "location": disp_loc,
        "search_name": search_name,
        "country_hint": cc_hint,
        "missing_location": not bool(search_name),
        "from_context": from_context,
    }


# -----------------------------------------------------------------------------
# Structured Entity & Legislative Context Tracking (Phase 4.3.1)
# -----------------------------------------------------------------------------

_BILL_NAME_RE = re.compile(
    r"\b((?:[A-Z][A-Za-z0-9'\-]*(?:\s+(?:of|and|for|on|the|in|[A-Z0-9][A-Za-z0-9'\-]*)){0,6}\s+"
    r"(?:Bill|Act|Amendment|Code|Treaty|Policy|Commission|Scheme)))\b"
)

_STATUS_FOLLOWUP_RE = re.compile(
    r"\b(?:passed|pass|approved|enacted|rejected|withdrawn|lapsed|pending|introduced|"
    r"delayed|delay|frozen|freeze|stalled|blocked|postponed|deferred|"
    r"current\s+status|latest\s+status|present\s+status|status\s+of|in\s+force|assent|"
    r"law\s+yet|become\s+(?:a\s+)?law|what\s+happened\s+(?:after|next|to\s+it|to\s+this|to\s+that))\b",
    re.I,
)


def is_legislative_status_query(
    question: str,
    main_entity: str = "",
    entity_type: str = "",
) -> bool:
    """Return True when a turn asks for current parliamentary/legislative or real-world event status."""
    q_low = " ".join(str(question or "").split()).lower()
    ent_low = f"{main_entity} {entity_type}".lower()
    if _STATUS_FOLLOWUP_RE.search(q_low):
        return True
    if ("bill" in ent_low or "law" in ent_low or "act" in ent_low) and re.search(
        r"\b(?:status|update|current|latest|passed|approved|implemented|active)\b",
        q_low,
    ):
        return True
    return False


def _infer_jurisdiction(text: str, web_sources: Optional[List[Dict[str, Any]]] = None) -> str:
    """Infer jurisdiction strictly from observed query, answer, or verified URL metadata."""
    parts = [str(text or "")]
    for w in (web_sources or []):
        parts.append(str(w.get("title") or ""))
        parts.append(str(w.get("url") or ""))
        parts.append(str(w.get("snippet") or ""))
    blob = " ".join(parts).lower()
    if re.search(
        r"\b(?:india|indian|lok\s+sabha|rajya\s+sabha|sansad|constitution\s+of\s+india|"
        r"election\s+commission\s+of\s+india|prs\s+india|delhi|bengaluru)\b|\.gov\.in|\.nic\.in|sansad\.in|prsindia\.org",
        blob,
    ):
        return "India"
    if re.search(r"\b(?:uk\s+parliament|house\s+of\s+commons|house\s+of\s+lords|westminster|united\s+kingdom|britain)\b|\.gov\.uk|parliament\.uk", blob):
        return "United Kingdom"
    if re.search(r"\b(?:u\.?s\.?\s+congress|united\s+states|house\s+of\s+representatives|senate|federal\s+bill)\b|congress\.gov", blob):
        return "United States"
    if re.search(r"\bdelimitation\b", blob) and not re.search(r"\b(?:uk|united\s+kingdom|britain|united\s+states|canada|australia)\b", blob):
        return "India"
    return ""


def _extract_main_entity(
    question: str,
    resolved_query: str,
    answer: str,
    web_sources: Optional[List[Dict[str, Any]]] = None,
    fallback_topics: Optional[List[str]] = None,
    prev_context: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Extract `(main_entity, entity_type)` from question, resolved query, answer, and sources."""
    q_clean = " ".join(str(resolved_query or question or "").split()).strip()
    a_clean = str(answer or "")
    combined = f"{q_clean}\n{a_clean[:900]}"

    # 1. Explicit legislative bill / act / law mention in query first, then answer/source titles
    m_bill_q = re.search(
        r"\b([A-Za-z0-9'\-]+(?:\s+[A-Za-z0-9'\-]+){0,5}\s+(?:bill|act|amendment))\b",
        q_clean,
        re.I,
    )
    if m_bill_q:
        cand = m_bill_q.group(1).strip()
        cand_low = cand.lower()
        # Strip leading question/article scaffolding ("what is the delimitation bill" -> "Delimitation Bill")
        cand = re.sub(
            r"^(?:(?:what|who|when|where|why|how|is|are|was|were|has|have|explain|about|tell|me)\s+)+",
            "",
            cand,
            flags=re.I,
        ).strip()
        cand = re.sub(
            r"^(?:(?:is|was|this|that|the|a|an)\s+)+",
            "",
            cand,
            flags=re.I,
        ).strip()
        if cand and cand.lower() not in {"this bill", "that bill", "the bill", "bill", "this law", "that law", "law"}:
            return cand.title() if cand.islower() else cand, "bill_or_law"

    m_bill_ans = _BILL_NAME_RE.search(combined)
    if m_bill_ans and not re.search(r"\b(?:this|that|the)\s+(?:bill|act|law)\b", q_clean.lower()):
        return m_bill_ans.group(1).strip(), "bill_or_law"

    # 2. Explicit topic phrase from "What is X?" / "Explain X"
    m_topic = re.match(
        r"^(?:what\s+(?:is|are)|who\s+is|explain|define|tell\s+me\s+about|describe)\s+(?:the|a|an)?\s*([^?!.]{2,70})",
        q_clean,
        re.I,
    )
    if m_topic:
        ent = re.split(r"\b(?:in\s+detail|simply|briefly|with\s+examples?|for\s+exam)\b", m_topic.group(1), maxsplit=1, flags=re.I)[0].strip(" ?!.,:")
        if ent and ent.lower() not in {"this", "that", "it", "this bill", "that bill", "this law", "that law"}:
            etype = "bill_or_law" if re.search(r"\b(?:bill|act|law|amendment)\b", ent, re.I) else "concept"
            return ent, etype

    # 3. Primary verified web source title (if not a generic news roundup)
    for w in (web_sources or []):
        ttl = str(w.get("title") or "").strip()
        if ttl and len(ttl) >= 3:
            etype = "bill_or_law" if re.search(r"\b(?:bill|act|law|amendment)\b", ttl, re.I) else "concept"
            return ttl[:100], etype

    # 4. Preserve prior entity if this turn resolved around it
    prev_ent = str((prev_context or {}).get("main_entity") or "").strip()
    if prev_ent:
        return prev_ent, str((prev_context or {}).get("entity_type") or "concept")

    if fallback_topics:
        for t in fallback_topics:
            tc = str(t or "").strip()
            if tc and not tc.startswith("__"):
                etype = "bill_or_law" if re.search(r"\b(?:bill|act|law|amendment)\b", tc, re.I) else "concept"
                return tc[:100], etype
    return "", "general"


def extract_entity_context(
    *,
    question: str,
    answer: str,
    resolved_query: str = "",
    web_sources: Optional[List[Dict[str, Any]]] = None,
    fallback_topics: Optional[List[str]] = None,
    prev_context: Optional[Dict[str, Any]] = None,
    entity_type_hint: str = "",
    location_hint: str = "",
    jurisdiction_hint: str = "",
) -> Dict[str, Any]:
    """
    Build a compact structured conversation entity context persisted in SQLite so
    multi-turn follow-ups ('Is this bill passed?', 'Will it rain tomorrow?') keep
    precise subject/entity, type, jurisdiction/location, key facts, and sources.
    """
    prev = prev_context if isinstance(prev_context, dict) else {}
    if entity_type_hint == "weather_location" and location_hint:
        main_entity = location_hint
        entity_type = "weather_location"
    else:
        main_entity, entity_type = _extract_main_entity(
            question,
            resolved_query,
            answer,
            web_sources=web_sources,
            fallback_topics=fallback_topics,
            prev_context=prev,
        )
        if entity_type_hint:
            entity_type = entity_type_hint

    jurisdiction = (jurisdiction_hint or _infer_jurisdiction(f"{resolved_query or question}\n{answer[:1200]}", web_sources=web_sources)).strip()
    if not jurisdiction and prev.get("main_entity") and main_entity.lower() == str(prev.get("main_entity")).lower():
        jurisdiction = str(prev.get("jurisdiction") or "").strip()

    # Extract concise key facts (first 3 informative sentences excluding boilerplate preambles)
    key_facts: List[str] = []
    for line in str(answer or "").splitlines():
        s = re.sub(r"^[#*\-\d.\s]+", "", line).strip()
        if not s or len(s) < 25:
            continue
        low_s = s.lower()
        if (
            "this topic was not found in your selected notes" in low_s
            or "sources & citations" in low_s
            or low_s.startswith("note:")
            or "general ai knowledge" in low_s
        ):
            continue
        key_facts.append(re.sub(r"\[Web\s+\d+\]", "", s).strip()[:220])
        if len(key_facts) >= 3:
            break

    compact_sources = [
        {"title": str(w.get("title") or "")[:120], "url": str(w.get("url") or ""), "publisher": str(w.get("publisher") or "")}
        for w in (web_sources or [])[:4]
        if w.get("url")
    ]

    recent_entities: List[Dict[str, str]] = []
    seen_ent: Set[str] = set()
    if main_entity:
        recent_entities.append({
            "entity": main_entity,
            "entity_type": entity_type,
            "jurisdiction": jurisdiction,
        })
        seen_ent.add(main_entity.lower())
    for item in (prev.get("recent_entities") or []):
        if isinstance(item, dict):
            ename = str(item.get("entity") or "").strip()
            if ename and ename.lower() not in seen_ent:
                recent_entities.append({
                    "entity": ename,
                    "entity_type": str(item.get("entity_type") or "concept"),
                    "jurisdiction": str(item.get("jurisdiction") or ""),
                })
                seen_ent.add(ename.lower())
        if len(recent_entities) >= 4:
            break

    return {
        "prior_query": str(resolved_query or question or "")[:240],
        "main_entity": main_entity,
        "entity_type": entity_type,
        "jurisdiction": jurisdiction,
        "location": str(location_hint or (prev.get("location") if entity_type == "weather_location" else "") or "").strip(),
        "key_facts": key_facts,
        "sources": compact_sources,
        "recent_entities": recent_entities,
    }
