"""
Context-Aware Abbreviation & Short-Query Expansion for SYNAPSE AI (Phase 4.1).

Handles natural student queries containing acronyms/abbreviations (e.g. 'What is AI?',
'Define ML.', 'What does AI stand for?', 'Difference between AI and ML?') while:
- Preserving the student's original question verbatim
- Expanding canonical STEM/CS abbreviations into searchable query variants
- Disambiguating multi-meaning abbreviations (e.g. ATM, CAD, SAT, PCA, EM, IR, ACID, MAC)
  using subject name, Learning Profile, document outline, and conversation context
- Asking a crisp clarification ONLY when genuine ambiguity materially changes the answer
- Supporting dynamic non-hardcoded suggestion discovery when an unknown acronym fails search
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import httpx2


# Common domain abbreviations with clear canonical academic meaning (case-checked for units like 'mL')
CANONICAL_ABBREVIATIONS: Dict[str, str] = {
    "ai": "Artificial Intelligence",
    "agi": "Artificial General Intelligence",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "nlp": "Natural Language Processing",
    "llm": "Large Language Model",
    "rag": "Retrieval-Augmented Generation",
    "gan": "Generative Adversarial Network",
    "rnn": "Recurrent Neural Network",
    "knn": "k-nearest neighbors algorithm",
    "svm": "Support Vector Machine",
    "dbms": "Database Management System",
    "rdbms": "Relational Database Management System",
    "sql": "Structured Query Language",
    "nosql": "NoSQL database",
    "os": "Operating System",
    "cpu": "Central Processing Unit",
    "gpu": "Graphics Processing Unit",
    "ram": "Random-access memory",
    "rom": "Read-only memory",
    "api": "Application Programming Interface",
    "oop": "Object-Oriented Programming",
    "dsa": "Data Structures and Algorithms",
    "iot": "Internet of Things",
    "tcp": "Transmission Control Protocol",
    "udp": "User Datagram Protocol",
    "http": "Hypertext Transfer Protocol",
    "https": "HTTPS",
    "dns": "Domain Name System",
    "ip": "Internet Protocol",
    "osi": "OSI model",
    "ide": "Integrated Development Environment",
    "jvm": "Java Virtual Machine",
    "jdk": "Java Development Kit",
    "jre": "Java Runtime Environment",
    "html": "HTML",
    "css": "Cascading Style Sheets",
    "json": "JSON",
    "xml": "XML",
    "jwt": "JSON Web Token",
    "crud": "Create, read, update and delete",
    "bfs": "Breadth-first search",
    "dfs": "Depth-first search",
    "bst": "Binary search tree",
    "avl": "AVL tree",
    "mvc": "Model-View-Controller",
    "ajax": "Ajax programming",
    "cors": "Cross-Origin Resource Sharing",
    "solid": "SOLID object-oriented design",
    "fpga": "Field-programmable gate array",
    "asic": "Application-specific integrated circuit",
    "dna": "DNA",
    "rna": "RNA",
    "atp": "Adenosine triphosphate",
    "shm": "Simple harmonic motion",
    "emf": "Electromotive force",
    "gdp": "Gross domestic product",
    "crispr": "CRISPR gene editing",
}

# Multi-meaning abbreviations where ambiguity materially changes the answer unless context disambiguates
AMBIGUOUS_ABBREVIATION_SENSES: Dict[str, List[Dict[str, Any]]] = {
    "atm": [
        {
            "expansion": "Automated teller machine",
            "label": "Automated Teller Machine (Banking / Systems)",
            "cues": {"bank", "banking", "cash", "card", "money", "finance", "transaction", "machine"},
        },
        {
            "expansion": "Standard atmosphere (unit)",
            "label": "Standard Atmosphere (Physics / Chemistry pressure unit)",
            "cues": {"pressure", "gas", "physics", "chemistry", "pascal", "bar", "thermodynamics", "boyle"},
        },
        {
            "expansion": "Asynchronous Transfer Mode",
            "label": "Asynchronous Transfer Mode (Computer Networking)",
            "cues": {"network", "networking", "packet", "cell", "telecom", "protocol", "osi"},
        },
    ],
    "cad": [
        {
            "expansion": "Computer-aided design",
            "label": "Computer-Aided Design (Engineering)",
            "cues": {"design", "engineering", "3d", "drawing", "mechanical", "civil", "architecture", "solidworks", "autocad"},
        },
        {
            "expansion": "Coronary artery disease",
            "label": "Coronary Artery Disease (Medicine / Biology)",
            "cues": {"heart", "artery", "medicine", "medical", "biology", "disease", "anatomy", "health", "cardiac"},
        },
    ],
    "sat": [
        {
            "expansion": "Boolean satisfiability problem",
            "label": "Boolean Satisfiability Problem (Computer Science / Algorithms)",
            "cues": {"boolean", "np", "algorithm", "complexity", "logic", "clause", "cook", "cs", "computer", "dsa"},
        },
        {
            "expansion": "SAT",
            "label": "SAT Standardized College Exam",
            "cues": {"exam", "college", "admissions", "score", "test", "verbal"},
        },
    ],
    "pca": [
        {
            "expansion": "Principal component analysis",
            "label": "Principal Component Analysis (Machine Learning / Statistics)",
            "cues": {"machine", "learning", "statistics", "data", "variance", "eigenvalue", "dimension", "ml", "ai"},
        },
        {
            "expansion": "Patient-controlled analgesia",
            "label": "Patient-Controlled Analgesia (Medicine)",
            "cues": {"pain", "medicine", "hospital", "medical", "patient", "nursing", "dose"},
        },
    ],
    "em": [
        {
            "expansion": "Electromagnetism",
            "label": "Electromagnetism (Physics)",
            "cues": {"physics", "wave", "waves", "field", "magnetic", "electric", "maxwell", "light", "optics"},
        },
        {
            "expansion": "Expectation-maximization algorithm",
            "label": "Expectation-Maximization Algorithm (Machine Learning / Statistics)",
            "cues": {"algorithm", "machine", "learning", "clustering", "gaussian", "likelihood", "statistics", "data"},
        },
    ],
    "ir": [
        {
            "expansion": "Infrared",
            "label": "Infrared Radiation / Spectroscopy (Physics / Chemistry)",
            "cues": {"physics", "chemistry", "light", "spectrum", "wavelength", "spectroscopy", "heat", "radiation"},
        },
        {
            "expansion": "Information retrieval",
            "label": "Information Retrieval (Computer Science / Search)",
            "cues": {"search", "ranking", "tfidf", "document", "index", "retrieval", "nlp", "computer"},
        },
        {
            "expansion": "Instruction register",
            "label": "Instruction Register (Computer Architecture)",
            "cues": {"cpu", "register", "architecture", "opcode", "assembly", "microprocessor", "fetch"},
        },
    ],
    "mac": [
        {
            "expansion": "Media access control",
            "label": "Media Access Control / MAC Address (Computer Networking)",
            "cues": {"network", "networking", "address", "ethernet", "osi", "layer", "frame", "router"},
        },
        {
            "expansion": "Message authentication code",
            "label": "Message Authentication Code (Cryptography / Security)",
            "cues": {"security", "crypto", "cryptography", "hash", "hmac", "integrity", "key"},
        },
    ],
    "acid": [
        {
            "expansion": "ACID",
            "label": "ACID Database Transaction Properties (DBMS)",
            "cues": {"database", "dbms", "sql", "transaction", "atomicity", "consistency", "isolation", "durability", "computer"},
        },
        {
            "expansion": "Acid",
            "label": "Acid / Acid-Base Chemistry",
            "cues": {"chemistry", "ph", "proton", "base", "hydrogen", "titration", "mol", "solution"},
        },
    ],
    "crc": [
        {
            "expansion": "Cyclic redundancy check",
            "label": "Cyclic Redundancy Check (Computer Networking)",
            "cues": {"network", "networking", "error", "frame", "polynomial", "checksum", "bit", "protocol"},
        },
        {
            "expansion": "Class-responsibility-collaboration card",
            "label": "Class-Responsibility-Collaboration Card (Software Design / OOP)",
            "cues": {"oop", "software", "class", "object", "uml", "design", "java"},
        },
    ],
}


def _gather_context_tokens(
    *,
    question: str = "",
    subject_name: str = "",
    learning_profile: Optional[Dict[str, Any]] = None,
    outline: Optional[Sequence[Dict[str, Any]]] = None,
    conv_state: Optional[Dict[str, Any]] = None,
) -> Set[str]:
    """Collect lowercase context keywords from question, subject, profile, outline, and chat history."""
    parts: List[str] = [str(question or ""), str(subject_name or "")]
    if learning_profile:
        parts.append(str(learning_profile.get("course_or_class") or ""))
        parts.append(str(learning_profile.get("learning_goal") or ""))
        parts.extend(str(s) for s in (learning_profile.get("subjects_of_interest") or []))
    if outline:
        for item in list(outline)[:25]:
            parts.append(str(item.get("title") or item.get("topic") or ""))
            parts.append(str(item.get("file") or ""))
    if conv_state:
        parts.append(str(conv_state.get("last_resolved_query") or ""))
        parts.extend(str(t) for t in (conv_state.get("topic_memory") or []))
        for m in (conv_state.get("messages") or [])[-4:]:
            content_m = str(m.get("content") or "")[:400]
            # Never pollute disambiguation context with prior clarification option menus
            if m.get("role") == "assistant" and ("which meaning did you have in mind?" in content_m.lower() or "can refer to different concepts" in content_m.lower()):
                continue
            parts.append(content_m)
    joined = " ".join(parts).lower()
    return set(re.findall(r"[a-z0-9]+", joined))


def _resolve_ml_unit_vs_ai(raw_question: str, context_tokens: Set[str]) -> Optional[str]:
    """
    Distinguish Chemistry/Physics milliliter (`mL` / numeric volume) from CS Machine Learning (`ML`).
    """
    chem_cues = {"milliliter", "milliliters", "litre", "liter", "liters", "volume", "solution", "chemistry", "titration", "molarity", "ph"}
    has_chem_cue = bool(context_tokens & chem_cues)
    has_unit_casing = bool(re.search(r"\bmL\b", raw_question))
    has_cs_or_upper = bool(re.search(r"\bML\b", raw_question))
    if has_unit_casing or (has_chem_cue and not has_cs_or_upper):
        return "Millilitre"
    return "Machine Learning"


def analyze_query_abbreviations(
    question: str,
    *,
    subject_name: str = "",
    learning_profile: Optional[Dict[str, Any]] = None,
    outline: Optional[Sequence[Dict[str, Any]]] = None,
    conv_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Analyze a student's question for abbreviations/short forms:
    - Never silently alters the original question shown to the user
    - Disambiguates multi-sense acronyms using available context when clear
    - Signals `needs_clarification=True` ONLY when genuine ambiguity cannot be resolved safely
    - Produces deduplicated `[original_cleaned, expanded_query, ...]` search variants
    """
    raw_q = str(question or "").strip()
    ctx_tokens = _gather_context_tokens(
        question=raw_q,
        subject_name=subject_name,
        learning_profile=learning_profile,
        outline=outline,
        conv_state=conv_state,
    )

    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9]{1,7}\b", raw_q)
    expansions: Dict[str, str] = {}
    disambiguated_notes: List[str] = []

    for tok in tokens:
        t_low = tok.lower()
        # Only treat as abbreviation if uppercase/mixed-case (like 'AI', 'ML', 'mL', 'NoSQL')
        # OR explicitly a well-known CS/STEM acronym typed casually lowercase ('what is dbms', 'what is nlp')
        is_likely_abbrev = (
            tok.isupper()
            or t_low in CANONICAL_ABBREVIATIONS
            or t_low in AMBIGUOUS_ABBREVIATION_SENSES
        )
        if not is_likely_abbrev:
            continue
        # Skip normal common English 2-3 letter lowercase words unless strictly uppercase
        if tok.islower() and t_low in {"is", "in", "on", "to", "of", "at", "by", "as", "or", "it", "an", "and", "for", "are", "was", "the", "you", "can", "use", "how", "why", "who", "did", "sat", "em", "ir", "mac", "cad", "atm", "ram", "rom", "ip", "os"}:
            # Allow common CS lowercase asks like "what is os?" ONLY after copula/ask verb
            if not re.search(rf"\b(?:what\s+is|define|explain|meaning\s+of|about|between|and)\s+{re.escape(tok)}\b", raw_q, re.I):
                continue
            if t_low in {"is", "in", "on", "to", "of", "at", "by", "as", "or", "it", "an", "and", "for", "are", "was", "the", "you", "can", "use", "how", "why", "who"}:
                continue

        # 1) Check multi-meaning ambiguous abbreviations first
        if t_low in AMBIGUOUS_ABBREVIATION_SENSES:
            senses = AMBIGUOUS_ABBREVIATION_SENSES[t_low]
            scored: List[Tuple[int, Dict[str, Any]]] = []
            for s in senses:
                overlap = len(ctx_tokens & s["cues"])
                scored.append((overlap, s))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            best_score, best_sense = scored[0]
            second_score = scored[1][0] if len(scored) > 1 else 0

            # If context gives no clear winner (0 vs 0, or exact tie), ask crisp clarification cleanly!
            if best_score == 0 or best_score == second_score:
                opts_md = "\n".join(f"- **{s['label']}**" for s in senses[:3])
                return {
                    "original_question": raw_q,
                    "expanded_query": raw_q,
                    "query_variants": [raw_q],
                    "expansions": {},
                    "needs_clarification": True,
                    "ambiguous_term": tok.upper(),
                    "clarification_options": [s["label"] for s in senses[:3]],
                    "clarification_answer": (
                        f"**\"{tok}\"** can refer to different concepts depending on your subject:\n\n"
                        f"{opts_md}\n\n"
                        f"Which meaning did you have in mind?"
                    ),
                }
            expansions[tok] = best_sense["expansion"]
            disambiguated_notes.append(f"{tok} resolved via context as {best_sense['expansion']}")
            continue

        # 2) Special case for 'ML' vs 'mL'
        if t_low == "ml":
            resolved_ml = _resolve_ml_unit_vs_ai(raw_q, ctx_tokens)
            if resolved_ml:
                expansions[tok] = resolved_ml
            continue

        # 3) Canonical unambiguous academic expansions
        if t_low in CANONICAL_ABBREVIATIONS:
            exp_val = CANONICAL_ABBREVIATIONS[t_low]
            # Avoid duplicating if the full expansion is already written in the question
            if exp_val.lower() not in raw_q.lower():
                expansions[tok] = exp_val

    # Build expanded version keeping original phrasing intact
    expanded_q = raw_q
    for abbr, full_form in expansions.items():
        expanded_q = re.sub(rf"\b{re.escape(abbr)}\b", full_form, expanded_q)

    # Normalize "stand for" queries cleanly into definition-friendly form too
    query_variants: List[str] = []
    seen_q: Set[str] = set()

    def _add_variant(v: str) -> None:
        vc = " ".join(str(v or "").split()).strip()
        if not vc or vc.lower() in seen_q:
            return
        seen_q.add(vc.lower())
        query_variants.append(vc)

    # Expanded conceptual query first when acronym ambiguity was resolved cleanly, alongside original question
    if expanded_q.lower() != raw_q.lower():
        _add_variant(expanded_q)
    _add_variant(raw_q)

    # Extra clean variant for compound differences like "Difference between Artificial Intelligence and Machine Learning"
    if len(expansions) >= 2:
        for _, full_form in list(expansions.items())[:2]:
            _add_variant(full_form)

    return {
        "original_question": raw_q,
        "expanded_query": expanded_q,
        "query_variants": query_variants,
        "expansions": expansions,
        "disambiguated_notes": disambiguated_notes,
        "needs_clarification": False,
        "ambiguous_term": "",
        "clarification_options": [],
        "clarification_answer": "",
    }


def discover_dynamic_acronym_expansions(
    term: str,
    client_get: Optional[Any] = None,
    timeout: float = 4.0,
) -> List[str]:
    """
    Lightweight dynamic fallback using Wikimedia OpenSearch when an unknown acronym
    is not present in `CANONICAL_ABBREVIATIONS`. Returns suggested expanded article titles.
    """
    clean_t = re.sub(r"[^A-Za-z0-9]", "", str(term or "")).strip()
    if len(clean_t) < 2 or len(clean_t) > 10:
        return []
    try:
        params = {"action": "opensearch", "search": clean_t, "limit": 4, "namespace": 0, "format": "json"}
        headers = {"User-Agent": "SYNAPSE-AI-StudyAssistant/1.0 (Local Educational Research Tool)"}
        if client_get is not None:
            resp = client_get("https://en.wikipedia.org/w/api.php", params=params, headers=headers, timeout=timeout)
        else:
            resp = httpx2.get("https://en.wikipedia.org/w/api.php", params=params, headers=headers, timeout=timeout)
        if int(getattr(resp, "status_code", 0)) != 200:
            return []
        payload = resp.json()
        if isinstance(payload, list) and len(payload) >= 2 and isinstance(payload[1], list):
            return [str(t).strip() for t in payload[1] if str(t).strip() and "(disambiguation)" not in str(t).lower()][:3]
    except Exception:
        return []
    return []
