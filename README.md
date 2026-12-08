# SYNAPSE AI — Agentic AI-Based Personalized Study Assistant

**SYNAPSE AI** is a full-stack, multi-user Exam-Preparation Intelligence web application built with **Python Flask**, **SQLite (WAL mode)**, **Vanilla HTML/CSS/JavaScript (PWA)**, and **Groq LLM (`openai/gpt-oss-120b`)**. It grounds tutoring, quizzes, flashcards, and study plans in a student's own uploaded PDFs/notes, detects learning gaps transparently, and maintains healthy study habits through timed focus sessions, streaks, and weekly analytics.

---

## Problem Statement

Students preparing for university and competitive exams struggle with fragmented workflows across static PDFs, generic AI chatbots that hallucinate outside syllabus scope, disconnected flashcard/quiz apps, and unrealistic study schedules:

1. **Lack of Syllabus Grounding:** Generic LLMs mix external knowledge with course notes or fabricate citations when a topic is missing from the student's PDFs.
2. **Cross-Subject & Multi-PDF Contamination:** Keeping notes, quizzes, flashcards, and progress analytics cleanly isolated per uploaded document is hard in ad-hoc tools.
3. **False Confidence from Naive Metrics:** Reporting "Strong" mastery after a single lucky answer hides weak topics that still need revision.
4. **Disconnected Habit & Time Management:** Static schedules ignore daily study-hour limits, procrastination, and focus/streak consistency.

**SYNAPSE AI** unifies PDF-grounded tutoring (with transparent online fallback), isolated flashcards and quizzes, honest learning-gap detection, adaptive study planning, Pomodoro focus sessions, meaningful study streaks, and weekly learning insights in one coherent application.

---

## 1. Installation & Local Execution

### Prerequisites
- **Python 3.10+** (verified on Python 3.12 / 3.14)
- **Groq API Key** (free tier available at `https://console.groq.com/keys`)
- **Optional (for scanned PDFs):** Tesseract OCR (`tesseract-ocr` on Linux, or `TESSERACT_CMD` in `.env` on Windows)

### Setup (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY and a random SECRET_KEY (do not commit .env)
.\venv\Scripts\python.exe app.py
# Or double-click / run Start_Assistant.bat on Windows
```

### Setup (macOS / Linux)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GROQ_API_KEY and SECRET_KEY
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser. Create an account on the Sign In / Register screen (or use your existing account).

> **Local Single-User Dev Bypass (Optional):** Automated `unittest` suites run against isolated temporary directories and databases. For local single-user demos strictly on `127.0.0.1`, `.env` supports `SYNAPSE_ALLOW_HEADER_AUTH=true` / `SYNAPSE_REQUIRE_AUTH=false` (automatically ignored when `FLASK_ENV=production`).

---

## 2. System Architecture

SYNAPSE AI follows a modular monolithic Flask architecture with strict **student**, **subject**, and **source-document** isolation across storage, retrieval, and UI state:

```
┌──────────────────────────────────────────────────────────────────────┐
│ Frontend SPA + PWA (templates/index.html, static/js/*.js, sw.js)     │
│ Dashboard · Tutor · Quizzes · Flashcards · Planner · Focus · Reports │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ REST JSON + Session Cookie + X-CSRF-Token
┌───────────────────────────────▼──────────────────────────────────────┐
│ Flask Application & Security Layer (app.py)                          │
│ Auth/CSRF Gate · Upload & OCR Pipeline · Three-Level Tutor Pipeline  │
│ Agent Orchestrator · Quiz / Flashcard / Planner / Pomodoro Routes    │
├──────────────────┬───────────────────────┬───────────────────────────┤
│ Domain Engines   │ Intelligence Modules  │ External Services         │
│ syllabus_engine  │ source_router         │ Groq Chat Completions API │
│ papers_engine    │ query_expander        │ Wikimedia / DDG Search    │
│ evaluator        │ web_search (SSRF-safe)│ Open-Meteo Weather API    │
│ planner_engine   │ agent_orchestrator    │                           │
├──────────────────┴───────────────────────┴───────────────────────────┤
│ Persistence Layer (db.py + data/)                                    │
│ SQLite WAL (data/synapse.db): users, sessions, subjects, documents,  │
│ quizzes, flashcard_decks, flashcard_reviews, study_plans, pomodoro,  │
│ topic_study_events, weekly insights                                  │
│ Subject Stores (data/subjects/*.json): extracted chunks & outlines   │
└──────────────────────────────────────────────────────────────────────┘
```

### Isolation Guarantees
- **Authentication & Authorization:** `scrypt`-hashed passwords, hashed `auth_sessions` tokens in `HttpOnly`/`SameSite=Lax` cookies (`Secure` under HTTPS), CSRF tokens (`X-CSRF-Token`) on state-changing requests, account lockout after failed logins, and SQLite ownership checks (`verify_subject_ownership`, `verify_flashcard_ownership`, `verify_plan_ownership`, `verify_task_ownership`).
- **Document & Topic Scoping:** Quizzes, Flashcards, Tutor conversations, and Analytics filter strictly by `(student_id, subject_id, source_file)` so multi-PDF subjects (e.g., Java + Physics PDFs in one workspace) never cross-contaminate.

---

## 3. Implemented Features

1. **PDF Upload, Extraction & OCR Reliability Gating** (`app.py`, `db.py`): Multi-file PDF/TXT ingestion, SHA-256 duplicate-upload prevention, PyPDF/PyMuPDF text extraction, Tesseract OCR fallback, per-page confidence classification (`good` vs `low_confidence` / unreliable), and real-time upload progress tracking.
2. **Official Syllabus Engine & Previous Question Papers** (`syllabus_engine.py`, `papers_engine.py`): Extracts structured Modules -> Topics -> Subtopics, maps note coverage onto syllabus topics, indexes past-paper question frequency, and generates targeted exam practice.
3. **5-Mode Personalized AI Tutor & Answer Evaluator** (`app.py`, `source_router.py`, `web_search.py`, `evaluator.py`): Supports `Learn`, `Understand`, `Practise`, `Exam Mode`, and rubric-based handwritten/typed Answer Evaluation, adapted to the student's Learning Profile (`education_level`, `preferred_explanation_style`, daily time budget, timezone). Includes a three-level grounding pipeline with explicit provenance banners (`FROM YOUR NOTES`, `NOT COVERED IN YOUR NOTES · ANSWER FROM ONLINE RESEARCH`, `COMBINED ANSWER`) and clickable verified external links.
4. **Flashcards & Spaced Repetition** (`app.py`, `db.py`, `static/js/app.js`): Document- and topic-scoped flashcard generation (`_build_flashcard_deck_id`), saved deck switching, `"Review again"` (~15 min) vs `"Know it"` spaced scheduling, and async race-condition/stale-deck protection.
5. **Practice Quizzes & Diagnostic Assessments** (`app.py`, `db.py`): Document-isolated MCQ generation with strict JSON schema validation + automatic retry, server-side answer grading, duplicate-submission prevention, and detailed question review (`Incorrect` vs `All`).
6. **Learning-Gap Detector & Topic Mastery Tracking** (`db.py`): Computes honest, evidence-based mastery states (`Strong`, `Improving`, `Needs Revision`, `Insufficient Evidence`, `Not Assessed`) with a dedicated recorded-activity Topic-Wise History view.
7. **Adaptive Study Planner & Agentic Orchestrator** (`planner_engine.py`, `agent_orchestrator.py`): Generates draft study schedules bounded by Learning Profile daily study hours and exam dates, requires explicit user approval before replacing an active plan, and supports task completion, skipping, missing, `+1 Day` rescheduling, editing, and future regeneration.
8. **Server-Timestamped Pomodoro Focus Timer** (`db.py`, `app.py`, `static/js/app.js`): Configurable focus/short-break/long-break durations (default 25m / 5m / 15m), persisted start/pause/resume/skip/complete states across reloads, optional linking to approved planner tasks, and browser chime toggle.
9. **Daily Study Streaks** (`db.py`): Timezone-aware (IANA `ZoneInfo`) tracking of consecutive days with meaningful learning activity (`>= 15` qualifying focus minutes, quiz attempt, or flashcard study event — never triggered by simple page visits).
10. **Break Mini-Game (Memory Match)** (`static/js/memory_game.js`): Optional 1–3 minute card-matching game unlocked strictly during an active, running Pomodoro break; pauses/closes automatically when the break ends and never modifies Pomodoro timers or streaks.
11. **Weekly Learning Report & Insights** (`db.py`, `app.py`, `static/js/app.js`): Monday–Sunday weekly analytics with week navigation, verified focus time, quiz accuracy + week-over-week comparison, topic improvement/revision lists, planner adherence, and grounded summary insights.

---

## 4. Important Algorithms & Design Rationale

| Area | Algorithm / Mechanism | Why It Was Chosen |
| :--- | :--- | :--- |
| **Document Retrieval** | TF-IDF (`1–2` n-grams, sublinear TF) + Cosine Similarity + lightweight morphological suffix stemming (`_stem_tokenize`) + zero-score rejection threshold | Fast, deterministic, offline retrieval per `(subject, document)` with zero vector-DB infrastructure overhead and strict hallucination gating when similarity is `<= 0.0`. |
| **OCR Quality Gate** | Per-page Tesseract mean confidence + text-density check marking weak pages `is_unreliable=True` | Prevents unreadable scanned/handwritten pages from poisoning Tutor answers, Quizzes, or Flashcards while surfacing transparent warnings to the student. |
| **Tutor Three-Level Provenance Routing** | Level 1 (Uploaded Notes TF-IDF) -> Level 2 (SSRF-hardened Wikimedia/DuckDuckGo/RSS web search with untrusted-data XML delimiters) -> Level 3 (General AI disclosure fallback) | Ensures PDF notes stay authoritative, external web facts are transparently separated with links and verified domains, and prompt injection in fetched webpages cannot hijack the LLM. |
| **Topic Mastery Classification** | Multi-attempt weighted evidence gate (`compute_topic_mastery`) requiring minimum question count & attempts before awarding `Strong` | Prevents over-confident `"Strong"` labels after a single 1-question guess and honestly differentiates `Not Assessed`, `Insufficient Evidence`, and `Needs Revision`. |
| **Adaptive Study Scheduling** | Priority-scored deadline & weak-topic allocator (`planner_engine.py`) capped by `daily_study_hours` with explicit task/plan approval hashes | Produces realistic, non-overloaded study days grounded in actual mastery gaps and student availability, without silent schedule overwrites. |
| **Spaced Repetition** | Interval ladder (`0.01` days / ~15 min on `review_again`; `1 -> 3 -> 7 -> 14 -> 30` days on `know_it`) keyed by deterministic SHA-1 deck IDs `(student, subject, file, normalized_topic)` | Simple, predictable retention scheduling that isolates every PDF and topic deck cleanly. |
| **Pomodoro & Streaks** | UTC server timestamps (`expected_end_timestamp`) + client clock-offset reconciliation; IANA `ZoneInfo` local-day bucketing over qualifying study events | Prevents timer drift on refresh/background tabs and ensures streaks reflect genuine study effort in the student's actual local timezone. |

---

## 5. Technology Stack

- **Backend:** Python, Flask, Gunicorn (`Procfile` / `Dockerfile` / `render.yaml`)
- **Database & Storage:** SQLite (`WAL` mode + foreign keys) + JSON subject chunk/outline stores
- **AI / NLP & Document Processing:** Groq API (`openai` SDK), `scikit-learn` (TF-IDF + cosine similarity), `numpy`, `pypdf`, `pymupdf`, `pytesseract`, `Pillow`, `httpx2`
- **Frontend:** Semantic HTML5, responsive CSS3 (desktop sidebar + mobile bottom navigation, light/dark themes), Vanilla JavaScript, KaTeX math rendering, jsPDF export, Service Worker (`static/sw.js`)

---

## 6. College Project Review Demonstration Sequence

1. **Authentication & Learning Profile (1 min):**
   - Open `http://127.0.0.1:5000`, sign in, and open **Learning Profile** to show personalized education level, explanation style, daily hours, and detected browser timezone.
2. **Subject Notes & OCR Transparency (1 min):**
   - Open **Subject Notes & Files**; show multiple uploaded PDFs (`JAVA_Module_1.pdf`, `testnotes.pdf`), extracted page/chunk counts, and extracted topic outline.
3. **AI Tutor — Grounded PDF Answer vs Web Fallback (2 min):**
   - In **AI Tutor**, select `testnotes.pdf` and ask `"Explain Projectile motion"` → point out the `FROM YOUR NOTES` badge and exact page citation.
   - Then ask a topic absent from the PDF (e.g., `"What is CRISPR gene editing?"`) → show the `NOT COVERED IN YOUR NOTES` notice, `ANSWER FROM ONLINE RESEARCH` badge, and external source links panel.
4. **Flashcards — Strict Document & Topic Isolation (1.5 min):**
   - Open **Flashcards**, show an existing `JAVA_Module_1.pdf` deck, switch Source Document to `testnotes.pdf`, enter `"1. Projectile Motion"`, and generate/open 5 cards → show only Projectile Motion cards render, with `"Know it"` / `"Review again"` scheduling.
5. **Practice Quiz, Mastery Gaps & Topic-Wise History (1.5 min):**
   - Run a short quiz on `testnotes.pdf`, submit it for instant server grading and explanation review, then open **My Progress** to show updated Topic Mastery (`Needs Revision` / `Improving` / `Strong`) and **Topic-Wise History** (only attempted topics shown).
6. **Adaptive Study Planner & Focus Timer + Break Mini-Game + Streaks + Weekly Report (2.5 min):**
   - Open **Study Planner** to show daily-hour budget, priority reasons, `+1 Day` reschedule, and task completion.
   - Launch **⏱ Focus** into **Focus Timer** (25m focus / 5m break), switch to **Short Break** to open the **Memory Match** mini-game, pause/end break to show break-only gating, and highlight **Daily Study Streaks**.
   - Finish on **My Progress → My Weekly Learning Report** to show integrated weekly focus minutes, quiz accuracy, planner completion, and next-week action recommendations.

---

## 7. Current Limitations & Realistic Future Enhancements

### Current Limitations
- **Single-Node SQLite Persistence:** Uses SQLite (`WAL`) + local disk (`data/subjects/*.json`), suitable for local/single-VM deployment; horizontal multi-instance scaling is not yet active (`postgres_ready: false`; migration DDL/preflight live in `docs/postgres_schema.sql` and `scripts/migrate_sqlite_to_postgres.py`).
- **Local Binary Dependency for OCR:** Scanned-image PDF OCR requires `tesseract-ocr` installed on the host OS; native digital PDFs work without it.
- **External API Rate Limits:** Depends on Groq free-tier quotas (mitigated with HTTP `429` retry/error handling) and public web endpoints for online research fallback.

### Realistic Future Enhancements
- Wire the live PostgreSQL + S3/object-storage adapter using `docs/postgres_schema.sql`.
- Add background async task queues for large textbook ingestion and OCR batches.
- Support rich diagram/figure extraction from scanned engineering PDFs and exportable Anki (`.apkg`) flashcard decks.

---

## Testing

```powershell
# Offline regression suites + accuracy benchmark
.\venv\Scripts\python.exe test_accuracy_eval.py
.\venv\Scripts\python.exe -m unittest test_phase10_audit_fixes test_phase11_final_audit_security test_phase4_3_2_history test_roadmap test_client test_master_roadmap
.\venv\Scripts\python.exe -m unittest test_phase5_orchestrator test_phase6a_pomodoro test_phase6b_streaks test_phase6c_break_game test_phase7_weekly_report test_stage_b_adaptive_planner
```
