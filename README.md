# SYNAPSE AI — Personal Exam-Preparation Intelligence System

**SYNAPSE AI** is an Agentic AI-Based Personalized Study Assistant built with Python Flask, SQLite, HTML/CSS/JavaScript (PWA), and Groq (`openai/gpt-oss-120b`).

---

## Core Modules

- **Workspace & Subject Isolation**: Multi-subject workspaces (`data/subjects/` + `data/synapse.db`), SHA-256 duplicate-upload guard, PDF text + Tesseract OCR extraction with page-level reliability gating.
- **Official Syllabus Engine (`syllabus_engine.py`)**: Extracts Modules -> Topics -> Subtopics, maps uploaded note chunks via TF-IDF + keyword overlap, and allows manual editing.
- **5-Mode AI Tutor & Answer Evaluator (`app.py`, `evaluator.py`, `source_router.py`, `web_search.py`)**: Learn, Understand, Practise, Exam Mode, and Rubric Answer Evaluation; notes-grounded answers, SSRF-hardened web fallback, current news, and live weather routing.
- **Adaptive Study Planner & Agentic Orchestrator (`planner_engine.py`, `orchestrator.py`, `agent_orchestrator.py`)**: Draft-and-approve schedules respecting Learning Profile time budgets, Phase 2 topic mastery, and explicit approval hashes.
- **Practice Quizzes, Flashcards, Topic Mastery & History (`db.py`)**: Server-graded quizzes, spaced repetition, transparent Phase 2 Topic Mastery (preserving `Not Assessed`), and dedicated recorded-activity Topic-Wise History.
- **Focus Timer, Daily Streaks, Break Mini-Game & Weekly Learning Report**: Server-timestamped Pomodoro focus timer, timezone-aware Daily Study Streaks, break-only Memory Match mini-game, and Monday–Sunday Weekly Learning Reports.
- **Authentication & Session Security**: Database-backed registration/login (`scrypt`), hashed `auth_sessions` cookies (`HttpOnly`, `SameSite=Lax`, `Secure` under HTTPS), `X-CSRF-Token` validation, account lockout, and route protection.

---

## Quick Local Setup

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY and SECRET_KEY
.\venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` and create an account or sign in.

> **Local Single-User Dev Bypass (Optional):** Automated `unittest` suites run with isolated temp DBs and test-mode header isolation. To run locally without login strictly on `127.0.0.1`, set `SYNAPSE_REQUIRE_AUTH=false` and `SYNAPSE_ALLOW_HEADER_AUTH=true` in `.env` (automatically ignored when `FLASK_ENV=production`).

---

## Production Deployment & PostgreSQL Readiness

- **Hosting Configs**: `Procfile`, `render.yaml`, `.env.example`, and [docs/DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md).
- **Database Status**: Runs cleanly on SQLite (`WAL` mode + `SYNAPSE_DATA_DIR` persistent disk support). PostgreSQL live execution is **not yet active** (`postgres_ready: false`), with target DDL provided in [docs/postgres_schema.sql](docs/postgres_schema.sql) and pre-flight migration tooling in [scripts/migrate_sqlite_to_postgres.py](scripts/migrate_sqlite_to_postgres.py).

---

## Testing

```powershell
.\venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -v
.\venv\Scripts\python.exe scripts/migrate_sqlite_to_postgres.py --dry-run
```
