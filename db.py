"""
SQLite Persistence Layer for SYNAPSE AI (Subject Notes Assistant)
=================================================================
Stores structured learning evidence and state locally in data/synapse.db:
- subjects, documents, topics, chunks
- quizzes, quiz_attempts, question_attempts
- study_plans, study_tasks
- flashcard_reviews
- agent_runs
"""

import datetime
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from werkzeug.security import check_password_hash, generate_password_hash

import planner_engine


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.environ.get("SYNAPSE_DATA_DIR") or os.path.join(BASE_DIR, "data"))
DB_PATH = os.path.join(DATA_DIR, "synapse.db")
DEFAULT_STUDENT_ID = "local-student"

PROFILE_EDUCATION_LEVELS = (
    "School",
    "Undergraduate",
    "Postgraduate",
    "Competitive Exam Preparation",
    "Other",
)

PROFILE_EXPLANATION_STYLES = (
    "Simple",
    "Detailed",
    "Step-by-step",
    "Examples-first",
)


def get_db_backend_info() -> Dict[str, Any]:
    """
    Report active database backend accurately.
    PostgreSQL execution is NOT implemented yet (SQLite-only parameterized SQL).
    """
    db_url = os.environ.get("DATABASE_URL", "").strip()
    return {
        "backend": "sqlite",
        "sqlite_path": DB_PATH,
        "foreign_keys_enabled": True,
        "configured_database_url": bool(db_url),
        "postgres_ready": False,
        "postgres_supported": False,
        "notes": "SQLite is the active database engine. PostgreSQL driver and dialect migration are not yet implemented.",
    }


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def normalize_topic_id(subject_id: str, title: str, file_name: str = "", page: int = 1) -> str:
    """Build a deterministic, normalized topic ID from subject and title."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (title or "topic").strip().lower()).strip("-")
    slug = slug[:48] or "topic"
    file_slug = re.sub(r"[^a-zA-Z0-9]+", "-", (file_name or "notes").strip().lower()).strip("-")[:16]
    return f"{subject_id}__{slug}__{file_slug}__p{page}"


@contextmanager
def get_conn(db_path: Optional[str] = None):
    """Yield a SQLite connection with Row factory, WAL concurrency, busy timeout, and foreign keys enabled."""
    target = db_path or DB_PATH
    os.makedirs(os.path.dirname(target), exist_ok=True)
    conn = sqlite3.connect(target, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 10000;")
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
    except sqlite3.OperationalError:
        pass
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, col_def: str) -> None:
    """Safely add a column to an existing SQLite table if absent."""
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def _ensure_student_in_conn(conn: sqlite3.Connection, student_id: str = DEFAULT_STUDENT_ID, name: str = "Student") -> str:
    """Ensure student_id exists in students inside an active connection/transaction."""
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    conn.execute(
        "INSERT OR IGNORE INTO students (id, name, email, created_at) VALUES (?, ?, '', ?)",
        (sid, name or sid, utc_now_iso()),
    )
    return sid


_FK_CHILD_TABLES_ORDERED = [
    (
        "subjects",
        """
        CREATE TABLE subjects (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            name TEXT NOT NULL,
            created_at TEXT,
            last_studied TEXT,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "documents",
        """
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT DEFAULT '',
            pages_total INTEGER DEFAULT 0,
            pages_read_as_text INTEGER DEFAULT 0,
            pages_used_ocr INTEGER DEFAULT 0,
            pages_empty INTEGER DEFAULT 0,
            chunks_count INTEGER DEFAULT 0,
            extraction_status TEXT DEFAULT 'completed',
            error_message TEXT DEFAULT '',
            page_quality_json TEXT DEFAULT '[]',
            extraction_version INTEGER DEFAULT 1,
            uploaded_at TEXT,
            UNIQUE(subject_id, filename),
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "topics",
        """
        CREATE TABLE topics (
            id TEXT PRIMARY KEY,
            subject_id TEXT NOT NULL,
            title TEXT NOT NULL,
            file TEXT,
            page INTEGER DEFAULT 1,
            sort_order INTEGER DEFAULT 0,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "chunks",
        """
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            file TEXT NOT NULL,
            page INTEGER DEFAULT 1,
            text TEXT NOT NULL,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "syllabus_modules",
        """
        CREATE TABLE syllabus_modules (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            module_number TEXT DEFAULT '',
            title TEXT NOT NULL,
            sort_order INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "syllabus_topics",
        """
        CREATE TABLE syllabus_topics (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            module_id TEXT NOT NULL,
            title TEXT NOT NULL,
            subtopics_json TEXT DEFAULT '[]',
            mapped_chunks_count INTEGER DEFAULT 0,
            has_notes INTEGER DEFAULT 0,
            is_verified INTEGER DEFAULT 1,
            sort_order INTEGER DEFAULT 0,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
            FOREIGN KEY (module_id) REFERENCES syllabus_modules(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "note_topic_mappings",
        """
        CREATE TABLE note_topic_mappings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            file TEXT DEFAULT '',
            page INTEGER DEFAULT 1,
            topic_id TEXT NOT NULL,
            similarity_score REAL DEFAULT 0.0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
            FOREIGN KEY (topic_id) REFERENCES syllabus_topics(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "question_papers",
        """
        CREATE TABLE question_papers (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT DEFAULT '',
            exam_year TEXT DEFAULT '',
            session_label TEXT DEFAULT '',
            pages_total INTEGER DEFAULT 1,
            uploaded_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "extracted_questions",
        """
        CREATE TABLE extracted_questions (
            id TEXT PRIMARY KEY,
            paper_id TEXT NOT NULL,
            subject_id TEXT NOT NULL,
            question_text TEXT NOT NULL,
            module_name TEXT DEFAULT '',
            topic_id TEXT DEFAULT '',
            topic_label TEXT DEFAULT 'Unclassified',
            confidence REAL DEFAULT 0.0,
            needs_manual_review INTEGER DEFAULT 0,
            marks TEXT DEFAULT '',
            page_number INTEGER DEFAULT 1,
            created_at TEXT NOT NULL,
            FOREIGN KEY (paper_id) REFERENCES question_papers(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "quizzes",
        """
        CREATE TABLE quizzes (
            id TEXT PRIMARY KEY,
            subject_id TEXT NOT NULL,
            source_file TEXT DEFAULT '',
            topic TEXT NOT NULL,
            difficulty TEXT DEFAULT 'medium',
            is_diagnostic INTEGER DEFAULT 0,
            questions_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "quiz_attempts",
        """
        CREATE TABLE quiz_attempts (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            quiz_id TEXT,
            source_file TEXT DEFAULT '',
            topic TEXT NOT NULL,
            difficulty TEXT DEFAULT 'medium',
            is_diagnostic INTEGER DEFAULT 0,
            score INTEGER NOT NULL,
            total INTEGER NOT NULL,
            duration_seconds INTEGER DEFAULT 0,
            submission_token TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
            FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE SET NULL
        )
        """,
    ),
    (
        "question_attempts",
        """
        CREATE TABLE question_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            attempt_id TEXT NOT NULL,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            quiz_id TEXT DEFAULT '',
            question_id TEXT DEFAULT '',
            question_index INTEGER NOT NULL,
            question_text TEXT NOT NULL,
            topic_tag TEXT NOT NULL,
            selected_index INTEGER,
            correct_index INTEGER NOT NULL,
            is_correct INTEGER NOT NULL,
            difficulty TEXT DEFAULT 'medium',
            explanation TEXT DEFAULT '',
            source_file TEXT DEFAULT '',
            source_page INTEGER DEFAULT 1,
            created_at TEXT DEFAULT '',
            FOREIGN KEY (attempt_id) REFERENCES quiz_attempts(id) ON DELETE CASCADE,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "answer_evaluations",
        """
        CREATE TABLE answer_evaluations (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            topic_label TEXT DEFAULT '',
            question_text TEXT NOT NULL,
            student_answer TEXT NOT NULL,
            reference_answer TEXT DEFAULT '',
            rubric_json TEXT DEFAULT '{}',
            result_json TEXT DEFAULT '{}',
            indicative_score REAL DEFAULT 0.0,
            max_score REAL DEFAULT 10.0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "study_plans",
        """
        CREATE TABLE study_plans (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            exam_date TEXT,
            days INTEGER NOT NULL,
            hours_per_day REAL NOT NULL,
            status TEXT DEFAULT 'active',
            assumptions_json TEXT DEFAULT '{}',
            created_at TEXT NOT NULL,
            approved_at TEXT,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "study_tasks",
        """
        CREATE TABLE study_tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id TEXT NOT NULL,
            subject_id TEXT NOT NULL,
            day INTEGER NOT NULL,
            scheduled_date TEXT,
            topic TEXT NOT NULL,
            subtopic TEXT DEFAULT '',
            hours REAL NOT NULL,
            active_recall_task TEXT DEFAULT '',
            recall_question TEXT DEFAULT '',
            status TEXT DEFAULT 'pending',
            priority_reason TEXT DEFAULT '',
            completed_at TEXT,
            FOREIGN KEY (plan_id) REFERENCES study_plans(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "flashcard_decks",
        """
        CREATE TABLE flashcard_decks (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            source_file TEXT NOT NULL DEFAULT '',
            topic TEXT NOT NULL DEFAULT 'General',
            requested_count INTEGER DEFAULT 5,
            card_count INTEGER DEFAULT 0,
            generation_context TEXT DEFAULT '',
            limitation_note TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "flashcard_reviews",
        """
        CREATE TABLE flashcard_reviews (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            deck_id TEXT DEFAULT '',
            topic TEXT DEFAULT 'General',
            front TEXT NOT NULL,
            back TEXT NOT NULL,
            source_file TEXT DEFAULT '',
            source_page INTEGER DEFAULT 1,
            outcome TEXT DEFAULT 'new',
            interval_days REAL DEFAULT 0,
            repetitions INTEGER DEFAULT 0,
            due_at TEXT NOT NULL,
            last_reviewed_at TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "agent_runs",
        """
        CREATE TABLE agent_runs (
            id TEXT PRIMARY KEY,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            goal TEXT NOT NULL,
            status TEXT NOT NULL,
            missing_inputs_json TEXT DEFAULT '[]',
            steps_json TEXT DEFAULT '[]',
            summary TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "topic_study_events",
        """
        CREATE TABLE topic_study_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            activity_type TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "conversations",
        """
        CREATE TABLE conversations (
            id TEXT PRIMARY KEY,
            client_conv_id TEXT NOT NULL,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            source_file TEXT DEFAULT '',
            title TEXT DEFAULT '',
            topic_memory_json TEXT DEFAULT '[]',
            last_sources_json TEXT DEFAULT '[]',
            last_resolved_query TEXT DEFAULT '',
            last_topic_index INTEGER,
            last_was_outline INTEGER DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(student_id, subject_id, client_conv_id),
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "chat_messages",
        """
        CREATE TABLE chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL,
            student_id TEXT NOT NULL DEFAULT 'local-student',
            subject_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            resolved_query TEXT DEFAULT '',
            sources_json TEXT DEFAULT '[]',
            turn_token TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
            FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
        )
        """,
    ),
    (
        "student_learning_profiles",
        """
        CREATE TABLE student_learning_profiles (
            student_id TEXT PRIMARY KEY,
            education_level TEXT NOT NULL DEFAULT 'Other' CHECK(
                education_level IN (
                    'School',
                    'Undergraduate',
                    'Postgraduate',
                    'Competitive Exam Preparation',
                    'Other'
                )
            ),
            course_or_class TEXT NOT NULL DEFAULT '',
            subjects_of_interest_json TEXT NOT NULL DEFAULT '[]',
            learning_goal TEXT NOT NULL DEFAULT '',
            upcoming_exam_dates_json TEXT NOT NULL DEFAULT '[]',
            preferred_explanation_style TEXT NOT NULL DEFAULT 'Detailed' CHECK(
                preferred_explanation_style IN (
                    'Simple',
                    'Detailed',
                    'Step-by-step',
                    'Examples-first'
                )
            ),
            daily_study_hours REAL DEFAULT NULL CHECK(
                daily_study_hours IS NULL OR (daily_study_hours > 0 AND daily_study_hours <= 16.0)
            ),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
        )
        """,
    ),
]


_FK_INDEX_STATEMENTS = (
    "CREATE INDEX IF NOT EXISTS idx_subjects_student ON subjects(student_id)",
    "CREATE INDEX IF NOT EXISTS idx_documents_subject ON documents(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_topics_subject ON topics(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_subject ON chunks(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_syllabus_modules_subject ON syllabus_modules(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_syllabus_topics_module ON syllabus_topics(module_id)",
    "CREATE INDEX IF NOT EXISTS idx_syllabus_topics_subject ON syllabus_topics(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_note_topic_mappings_subject ON note_topic_mappings(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_note_topic_mappings_topic ON note_topic_mappings(topic_id)",
    "CREATE INDEX IF NOT EXISTS idx_question_papers_subject ON question_papers(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_extracted_questions_paper ON extracted_questions(paper_id)",
    "CREATE INDEX IF NOT EXISTS idx_extracted_questions_subject ON extracted_questions(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_quizzes_subject ON quizzes(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_quiz_attempts_subject ON quiz_attempts(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_quiz_attempts_student_subject ON quiz_attempts(student_id, subject_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_quiz_attempts_quiz ON quiz_attempts(quiz_id)",
    "CREATE INDEX IF NOT EXISTS idx_question_attempts_attempt ON question_attempts(attempt_id)",
    "CREATE INDEX IF NOT EXISTS idx_question_attempts_subject ON question_attempts(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_question_attempts_student_subject ON question_attempts(student_id, subject_id, source_file)",
    "CREATE INDEX IF NOT EXISTS idx_study_plans_subject ON study_plans(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_study_tasks_plan ON study_tasks(plan_id)",
    "CREATE INDEX IF NOT EXISTS idx_flashcard_decks_student_subject ON flashcard_decks(student_id, subject_id, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_flashcard_reviews_subject ON flashcard_reviews(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_flashcard_reviews_deck ON flashcard_reviews(deck_id)",
    "CREATE INDEX IF NOT EXISTS idx_agent_runs_subject ON agent_runs(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_topic_study_events_subject ON topic_study_events(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_conversations_student_subject ON conversations(student_id, subject_id, updated_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_conv_order ON chat_messages(conversation_id, id ASC)",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_subject ON chat_messages(subject_id)",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_student ON chat_messages(student_id)",
)


def _create_fk_indexes(conn: sqlite3.Connection) -> None:
    """Create supporting indexes on foreign-key and subject-lookup columns without implicit commit."""
    for stmt in _FK_INDEX_STATEMENTS:
        conn.execute(stmt)


def _normalize_flashcard_topic_key(topic: str) -> str:
    """Normalize topic key so minor numbering differences map consistently per (student, subject, file)."""
    t = re.sub(r"^\d+[\.\)]\s*", "", str(topic or "").strip()).strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t or "general"


def _build_flashcard_deck_id(student_id: str, subject_id: str, source_file: str, topic: str) -> str:
    """Deterministic deck identifier scoped to (student, subject, source_file, topic)."""
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    sub = (subject_id or "").strip()
    src = (source_file or "").strip().lower()
    top = _normalize_flashcard_topic_key(topic)
    raw = f"{sid}|{sub}|{src}|{top}".encode("utf-8", errors="ignore")
    return f"deck_{hashlib.sha1(raw).hexdigest()[:14]}"


def _ensure_legacy_flashcard_decks_in_conn(conn: sqlite3.Connection) -> None:
    """Group pre-existing un-decked flashcard rows into separate decks by (student, subject, source_file, topic)."""
    rows = conn.execute(
        "SELECT id, student_id, subject_id, topic, source_file, created_at FROM flashcard_reviews WHERE COALESCE(deck_id, '') = ''"
    ).fetchall()
    if not rows:
        return
    now = utc_now_iso()
    grouped: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        sid = (r["student_id"] or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
        sub = r["subject_id"]
        src = (r["source_file"] or "").strip()
        top = (r["topic"] or "General").strip() or "General"
        did = _build_flashcard_deck_id(sid, sub, src, top)
        if did not in grouped:
            grouped[did] = {
                "id": did,
                "student_id": sid,
                "subject_id": sub,
                "source_file": src,
                "topic": top,
                "created_at": r["created_at"] or now,
                "card_ids": [],
            }
        grouped[did]["card_ids"].append(r["id"])

    for did, meta in grouped.items():
        _ensure_student_in_conn(conn, meta["student_id"])
        sub_exists = conn.execute("SELECT 1 FROM subjects WHERE id = ?", (meta["subject_id"],)).fetchone()
        if not sub_exists:
            continue
        conn.execute(
            """
            INSERT OR IGNORE INTO flashcard_decks (
                id, student_id, subject_id, source_file, topic,
                requested_count, card_count, generation_context, limitation_note,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, '', '', ?, ?)
            """,
            (
                did,
                meta["student_id"],
                meta["subject_id"],
                meta["source_file"],
                meta["topic"],
                len(meta["card_ids"]),
                len(meta["card_ids"]),
                meta["created_at"],
                meta["created_at"],
            ),
        )
        for cid in meta["card_ids"]:
            conn.execute("UPDATE flashcard_reviews SET deck_id = ? WHERE id = ?", (did, cid))


def _migrate_schema_foreign_keys_if_needed(target_db_path: str) -> None:
    """
    Safely rebuild legacy SQLite tables lacking declared FOREIGN KEY constraints while
    preserving all existing student/subject/quiz rows. Runs inside an exclusive transaction
    and verifies PRAGMA foreign_key_check before committing.
    """
    mconn = sqlite3.connect(target_db_path, timeout=15)
    mconn.row_factory = sqlite3.Row
    try:
        missing_fk_tables = []
        for tbl_name, _ in _FK_CHILD_TABLES_ORDERED:
            fks = mconn.execute(f"PRAGMA foreign_key_list({tbl_name})").fetchall()
            if not fks:
                missing_fk_tables.append(tbl_name)
        if not missing_fk_tables:
            _create_fk_indexes(mconn)
            mconn.commit()
            return

        # Rebuilding tables requires FK checks off temporarily across renames
        mconn.commit()
        mconn.isolation_level = None
        mconn.execute("PRAGMA foreign_keys = OFF;")
        mconn.execute("BEGIN IMMEDIATE;")

        now = utc_now_iso()
        # 1. Ensure all referenced students exist before adding student_id FKs
        for tbl in (
            "subjects", "documents", "syllabus_modules", "syllabus_topics",
            "question_papers", "quiz_attempts", "answer_evaluations",
            "study_plans", "flashcard_reviews", "agent_runs", "topic_study_events",
        ):
            mconn.execute(
                f"""
                INSERT OR IGNORE INTO students (id, name, email, created_at)
                SELECT DISTINCT COALESCE(NULLIF(student_id, ''), 'local-student'), 'Student', '', ?
                FROM {tbl}
                WHERE COALESCE(NULLIF(student_id, ''), 'local-student') NOT IN (SELECT id FROM students)
                """,
                (now,),
            )

        # 2. Preserve any child records whose subject_id wasn't registered yet, or clean true orphaned hierarchy children
        for tbl in (
            "documents", "topics", "chunks", "syllabus_modules", "question_papers",
            "quizzes", "quiz_attempts", "answer_evaluations", "study_plans",
            "flashcard_reviews", "agent_runs", "topic_study_events",
        ):
            mconn.execute(
                f"""
                INSERT OR IGNORE INTO subjects (id, student_id, name, created_at, last_studied)
                SELECT DISTINCT subject_id, 'local-student', subject_id, ?, ?
                FROM {tbl}
                WHERE subject_id IS NOT NULL AND subject_id != ''
                  AND subject_id NOT IN (SELECT id FROM subjects)
                """,
                (now, now),
            )

        # Normalize optional quiz_id references & remove dangling hierarchy orphans if any existed
        mconn.execute(
            """
            UPDATE quiz_attempts
            SET quiz_id = NULL
            WHERE quiz_id IS NOT NULL
              AND (quiz_id = '' OR quiz_id NOT IN (SELECT id FROM quizzes))
            """
        )
        mconn.execute("DELETE FROM syllabus_topics WHERE module_id NOT IN (SELECT id FROM syllabus_modules)")
        mconn.execute("DELETE FROM note_topic_mappings WHERE topic_id NOT IN (SELECT id FROM syllabus_topics)")
        mconn.execute("DELETE FROM extracted_questions WHERE paper_id NOT IN (SELECT id FROM question_papers)")
        mconn.execute("DELETE FROM question_attempts WHERE attempt_id NOT IN (SELECT id FROM quiz_attempts)")
        mconn.execute("DELETE FROM study_tasks WHERE plan_id NOT IN (SELECT id FROM study_plans)")

        # 3. Rebuild only tables missing foreign keys (safe column copy preserving IDs/rows)
        missing_set = set(missing_fk_tables)
        for tbl_name, create_sql in _FK_CHILD_TABLES_ORDERED:
            if tbl_name not in missing_set:
                continue
            existing_cols = [r["name"] for r in mconn.execute(f"PRAGMA table_info({tbl_name})").fetchall()]
            new_tbl = f"{tbl_name}__fk_new"
            mconn.execute(f"DROP TABLE IF EXISTS {new_tbl}")
            mconn.execute(create_sql.replace(f"CREATE TABLE {tbl_name}", f"CREATE TABLE {new_tbl}", 1))
            new_cols = [r["name"] for r in mconn.execute(f"PRAGMA table_info({new_tbl})").fetchall()]
            common_cols = [c for c in new_cols if c in existing_cols]
            cols_csv = ", ".join(common_cols)
            if tbl_name == "quiz_attempts" and "quiz_id" in common_cols:
                select_cols = ", ".join("NULLIF(quiz_id, '')" if c == "quiz_id" else c for c in common_cols)
            else:
                select_cols = cols_csv
            mconn.execute(f"INSERT INTO {new_tbl} ({cols_csv}) SELECT {select_cols} FROM {tbl_name}")
            mconn.execute(f"DROP TABLE {tbl_name}")
            mconn.execute(f"ALTER TABLE {new_tbl} RENAME TO {tbl_name}")

        _create_fk_indexes(mconn)
        fk_violations = mconn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk_violations:
            raise RuntimeError(f"Foreign key verification failed after migration: {[dict(v) for v in fk_violations]}")

        mconn.execute("COMMIT;")
        mconn.execute("PRAGMA foreign_keys = ON;")
    except Exception:
        try:
            mconn.execute("ROLLBACK;")
        except Exception:
            pass
        raise
    finally:
        mconn.close()


def init_db(db_path: Optional[str] = None) -> None:
    """Initialize all SQLite tables with declared foreign keys and apply safe migrations."""
    target = db_path or DB_PATH
    with get_conn(target) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS subjects (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                name TEXT NOT NULL,
                created_at TEXT,
                last_studied TEXT,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT DEFAULT '',
                pages_total INTEGER DEFAULT 0,
                pages_read_as_text INTEGER DEFAULT 0,
                pages_used_ocr INTEGER DEFAULT 0,
                pages_empty INTEGER DEFAULT 0,
                chunks_count INTEGER DEFAULT 0,
                extraction_status TEXT DEFAULT 'completed',
                error_message TEXT DEFAULT '',
                page_quality_json TEXT DEFAULT '[]',
                extraction_version INTEGER DEFAULT 1,
                is_archived INTEGER NOT NULL DEFAULT 0,
                uploaded_at TEXT,
                UNIQUE(subject_id, filename),
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS topics (
                id TEXT PRIMARY KEY,
                subject_id TEXT NOT NULL,
                title TEXT NOT NULL,
                file TEXT,
                page INTEGER DEFAULT 1,
                sort_order INTEGER DEFAULT 0,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS syllabus_modules (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                module_number TEXT DEFAULT '',
                title TEXT NOT NULL,
                sort_order INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS syllabus_topics (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                module_id TEXT NOT NULL,
                title TEXT NOT NULL,
                subtopics_json TEXT DEFAULT '[]',
                mapped_chunks_count INTEGER DEFAULT 0,
                has_notes INTEGER DEFAULT 0,
                is_verified INTEGER DEFAULT 1,
                sort_order INTEGER DEFAULT 0,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
                FOREIGN KEY (module_id) REFERENCES syllabus_modules(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS note_topic_mappings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                file TEXT DEFAULT '',
                page INTEGER DEFAULT 1,
                topic_id TEXT NOT NULL,
                similarity_score REAL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
                FOREIGN KEY (topic_id) REFERENCES syllabus_topics(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                file TEXT NOT NULL,
                page INTEGER DEFAULT 1,
                text TEXT NOT NULL,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS question_papers (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT DEFAULT '',
                exam_year TEXT DEFAULT '',
                session_label TEXT DEFAULT '',
                pages_total INTEGER DEFAULT 1,
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS extracted_questions (
                id TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                question_text TEXT NOT NULL,
                module_name TEXT DEFAULT '',
                topic_id TEXT DEFAULT '',
                topic_label TEXT DEFAULT 'Unclassified',
                confidence REAL DEFAULT 0.0,
                needs_manual_review INTEGER DEFAULT 0,
                marks TEXT DEFAULT '',
                page_number INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES question_papers(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS quizzes (
                id TEXT PRIMARY KEY,
                subject_id TEXT NOT NULL,
                source_file TEXT DEFAULT '',
                topic TEXT NOT NULL,
                difficulty TEXT DEFAULT 'medium',
                is_diagnostic INTEGER DEFAULT 0,
                question_style TEXT DEFAULT 'mixed',
                requested_count INTEGER DEFAULT 5,
                questions_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS quiz_attempts (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                quiz_id TEXT,
                source_file TEXT DEFAULT '',
                topic TEXT NOT NULL,
                difficulty TEXT DEFAULT 'medium',
                is_diagnostic INTEGER DEFAULT 0,
                score INTEGER NOT NULL,
                total INTEGER NOT NULL,
                duration_seconds INTEGER DEFAULT 0,
                submission_token TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE,
                FOREIGN KEY (quiz_id) REFERENCES quizzes(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS question_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                attempt_id TEXT NOT NULL,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                quiz_id TEXT DEFAULT '',
                question_id TEXT DEFAULT '',
                question_index INTEGER NOT NULL,
                question_text TEXT NOT NULL,
                topic_tag TEXT NOT NULL,
                selected_index INTEGER,
                correct_index INTEGER NOT NULL,
                is_correct INTEGER NOT NULL,
                difficulty TEXT DEFAULT 'medium',
                explanation TEXT DEFAULT '',
                source_file TEXT DEFAULT '',
                source_page INTEGER DEFAULT 1,
                options_json TEXT DEFAULT '[]',
                created_at TEXT DEFAULT '',
                FOREIGN KEY (attempt_id) REFERENCES quiz_attempts(id) ON DELETE CASCADE,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS answer_evaluations (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                topic_label TEXT DEFAULT '',
                question_text TEXT NOT NULL,
                student_answer TEXT NOT NULL,
                reference_answer TEXT DEFAULT '',
                rubric_json TEXT DEFAULT '{}',
                result_json TEXT DEFAULT '{}',
                indicative_score REAL DEFAULT 0.0,
                max_score REAL DEFAULT 10.0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS study_plans (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                exam_date TEXT,
                days INTEGER NOT NULL,
                hours_per_day REAL NOT NULL,
                status TEXT DEFAULT 'active',
                assumptions_json TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,
                approved_at TEXT,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS study_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id TEXT NOT NULL,
                subject_id TEXT NOT NULL,
                day INTEGER NOT NULL,
                scheduled_date TEXT,
                topic TEXT NOT NULL,
                subtopic TEXT DEFAULT '',
                hours REAL NOT NULL,
                active_recall_task TEXT DEFAULT '',
                recall_question TEXT DEFAULT '',
                status TEXT DEFAULT 'pending',
                priority_reason TEXT DEFAULT '',
                completed_at TEXT,
                FOREIGN KEY (plan_id) REFERENCES study_plans(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS flashcard_decks (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                source_file TEXT NOT NULL DEFAULT '',
                topic TEXT NOT NULL DEFAULT 'General',
                requested_count INTEGER DEFAULT 5,
                card_count INTEGER DEFAULT 0,
                generation_context TEXT DEFAULT '',
                limitation_note TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS flashcard_reviews (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                deck_id TEXT DEFAULT '',
                topic TEXT DEFAULT 'General',
                front TEXT NOT NULL,
                back TEXT NOT NULL,
                source_file TEXT DEFAULT '',
                source_page INTEGER DEFAULT 1,
                outcome TEXT DEFAULT 'new',
                interval_days REAL DEFAULT 0,
                repetitions INTEGER DEFAULT 0,
                due_at TEXT NOT NULL,
                last_reviewed_at TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS agent_runs (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                goal TEXT NOT NULL,
                status TEXT NOT NULL,
                missing_inputs_json TEXT DEFAULT '[]',
                steps_json TEXT DEFAULT '[]',
                summary TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS agent_pending_approvals (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                conversation_id TEXT DEFAULT '',
                tool_name TEXT NOT NULL,
                action_type TEXT NOT NULL,
                params_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                proposal_summary TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                resolved_at TEXT DEFAULT '',
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS pomodoro_preferences (
                student_id TEXT PRIMARY KEY,
                focus_minutes INTEGER NOT NULL DEFAULT 25,
                short_break_minutes INTEGER NOT NULL DEFAULT 5,
                long_break_minutes INTEGER NOT NULL DEFAULT 15,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS pomodoro_sessions (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                session_type TEXT NOT NULL CHECK(session_type IN ('focus', 'short_break', 'long_break')),
                status TEXT NOT NULL CHECK(status IN ('running', 'paused', 'completed', 'cancelled', 'skipped')),
                planned_duration_seconds INTEGER NOT NULL,
                actual_active_seconds INTEGER NOT NULL DEFAULT 0,
                remaining_seconds INTEGER NOT NULL DEFAULT 0,
                start_timestamp TEXT NOT NULL,
                expected_end_timestamp TEXT DEFAULT '',
                paused_at TEXT DEFAULT '',
                completion_timestamp TEXT DEFAULT '',
                linked_task_id INTEGER,
                linked_task_label TEXT DEFAULT '',
                linked_subject_id TEXT DEFAULT '',
                cycle_completed_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (linked_task_id) REFERENCES study_tasks(id) ON DELETE SET NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_pomodoro_one_active_per_student
            ON pomodoro_sessions(student_id)
            WHERE status IN ('running', 'paused');

            CREATE TABLE IF NOT EXISTS topic_study_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                activity_type TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                client_conv_id TEXT NOT NULL,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                source_file TEXT DEFAULT '',
                title TEXT DEFAULT '',
                topic_memory_json TEXT DEFAULT '[]',
                last_sources_json TEXT DEFAULT '[]',
                last_resolved_query TEXT DEFAULT '',
                last_topic_index INTEGER,
                last_was_outline INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(student_id, subject_id, client_conv_id),
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                subject_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                resolved_query TEXT DEFAULT '',
                sources_json TEXT DEFAULT '[]',
                turn_token TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (subject_id) REFERENCES subjects(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS student_learning_profiles (
                student_id TEXT PRIMARY KEY,
                education_level TEXT NOT NULL DEFAULT 'Other' CHECK(
                    education_level IN (
                        'School',
                        'Undergraduate',
                        'Postgraduate',
                        'Competitive Exam Preparation',
                        'Other'
                    )
                ),
                course_or_class TEXT NOT NULL DEFAULT '',
                subjects_of_interest_json TEXT NOT NULL DEFAULT '[]',
                learning_goal TEXT NOT NULL DEFAULT '',
                upcoming_exam_dates_json TEXT NOT NULL DEFAULT '[]',
                preferred_explanation_style TEXT NOT NULL DEFAULT 'Detailed' CHECK(
                    preferred_explanation_style IN (
                        'Simple',
                        'Detailed',
                        'Step-by-step',
                        'Examples-first'
                    )
                ),
                daily_study_hours REAL DEFAULT NULL CHECK(
                    daily_study_hours IS NULL OR (daily_study_hours > 0 AND daily_study_hours <= 16.0)
                ),
                timezone TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS study_activity_events (
                id TEXT PRIMARY KEY,
                student_id TEXT NOT NULL DEFAULT 'local-student',
                activity_type TEXT NOT NULL CHECK(activity_type IN ('pomodoro_focus', 'quiz_attempt')),
                source_table TEXT NOT NULL CHECK(source_table IN ('pomodoro_sessions', 'quiz_attempts')),
                source_id TEXT NOT NULL,
                subject_id TEXT DEFAULT '',
                duration_seconds INTEGER NOT NULL DEFAULT 0,
                answered_count INTEGER NOT NULL DEFAULT 0,
                occurred_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(student_id, source_table, source_id),
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_study_activity_student_time
            ON study_activity_events(student_id, occurred_at);
            """
        )

        # Safe column upgrades for pre-existing local databases
        _ensure_column(conn, "subjects", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "documents", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "documents", "file_hash", "TEXT DEFAULT ''")
        _ensure_column(conn, "documents", "is_archived", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "quiz_attempts", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "quiz_attempts", "source_file", "TEXT DEFAULT ''")
        _ensure_column(conn, "quiz_attempts", "submission_token", "TEXT DEFAULT ''")
        _ensure_column(conn, "quizzes", "question_style", "TEXT DEFAULT 'mixed'")
        _ensure_column(conn, "quizzes", "requested_count", "INTEGER DEFAULT 5")
        _ensure_column(conn, "question_attempts", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "question_attempts", "quiz_id", "TEXT DEFAULT ''")
        _ensure_column(conn, "question_attempts", "question_id", "TEXT DEFAULT ''")
        _ensure_column(conn, "question_attempts", "difficulty", "TEXT DEFAULT 'medium'")
        _ensure_column(conn, "question_attempts", "options_json", "TEXT DEFAULT '[]'")
        _ensure_column(conn, "question_attempts", "created_at", "TEXT DEFAULT ''")
        # Backfill student_id/quiz_id/difficulty onto legacy question_attempts rows from parent quiz_attempts
        conn.execute(
            """
            UPDATE question_attempts
            SET
                student_id = COALESCE((SELECT qz.student_id FROM quiz_attempts qz WHERE qz.id = question_attempts.attempt_id), student_id),
                quiz_id = COALESCE((SELECT qz.quiz_id FROM quiz_attempts qz WHERE qz.id = question_attempts.attempt_id), quiz_id),
                difficulty = COALESCE((SELECT qz.difficulty FROM quiz_attempts qz WHERE qz.id = question_attempts.attempt_id), difficulty)
            WHERE EXISTS (SELECT 1 FROM quiz_attempts qz WHERE qz.id = question_attempts.attempt_id)
              AND (COALESCE(quiz_id, '') = '' OR student_id = 'local-student')
            """
        )
        _ensure_column(conn, "study_plans", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "study_plans", "scope_mode", "TEXT DEFAULT 'subject'")
        _ensure_column(conn, "study_plans", "scope_document", "TEXT DEFAULT ''")
        _ensure_column(conn, "study_plans", "is_starter_plan", "INTEGER DEFAULT 0")
        _ensure_column(conn, "study_plans", "adaptation_needed", "INTEGER DEFAULT 0")
        _ensure_column(conn, "study_plans", "adaptation_reason", "TEXT DEFAULT ''")
        _ensure_column(conn, "study_plans", "deferred_json", "TEXT DEFAULT '[]'")
        _ensure_column(conn, "study_plans", "updated_at", "TEXT")
        _ensure_column(conn, "study_tasks", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "study_tasks", "subject_name", "TEXT DEFAULT ''")
        _ensure_column(conn, "study_tasks", "source_file", "TEXT DEFAULT ''")
        _ensure_column(conn, "study_tasks", "activity_type", "TEXT DEFAULT 'revision'")
        _ensure_column(conn, "study_tasks", "duration_minutes", "INTEGER DEFAULT 60")
        _ensure_column(conn, "study_tasks", "priority", "INTEGER DEFAULT 3")
        _ensure_column(conn, "study_tasks", "priority_tier", "TEXT DEFAULT 'Not Assessed'")
        _ensure_column(conn, "study_tasks", "manually_edited", "INTEGER DEFAULT 0")
        _ensure_column(conn, "study_tasks", "skipped_at", "TEXT")
        _ensure_column(conn, "study_tasks", "created_at", "TEXT")
        _ensure_column(conn, "study_tasks", "updated_at", "TEXT")
        conn.execute(
            """
            UPDATE study_tasks
            SET student_id = COALESCE(
                (SELECT sp.student_id FROM study_plans sp WHERE sp.id = study_tasks.plan_id),
                'local-student'
            )
            WHERE COALESCE(student_id, '') = ''
            """
        )
        conn.execute(
            """
            UPDATE study_tasks
            SET duration_minutes = CAST(ROUND(COALESCE(hours, 1.0) * 60) AS INTEGER)
            WHERE duration_minutes IS NULL OR duration_minutes <= 0
            """
        )
        conn.execute(
            """
            UPDATE study_tasks
            SET subject_name = COALESCE(
                (SELECT s.name FROM subjects s WHERE s.id = study_tasks.subject_id),
                subject_id
            )
            WHERE COALESCE(subject_name, '') = ''
            """
        )
        _ensure_column(conn, "flashcard_reviews", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "flashcard_reviews", "deck_id", "TEXT DEFAULT ''")
        _ensure_column(conn, "agent_runs", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "answer_evaluations", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")
        _ensure_column(conn, "question_papers", "student_id", "TEXT NOT NULL DEFAULT 'local-student'")

        _ensure_column(conn, "documents", "page_quality_json", "TEXT DEFAULT '[]'")
        _ensure_column(conn, "documents", "extraction_version", "INTEGER DEFAULT 1")
        _ensure_column(conn, "conversations", "source_file", "TEXT DEFAULT ''")
        _ensure_column(conn, "conversations", "last_source_mode", "TEXT DEFAULT 'notes_only'")
        _ensure_column(conn, "conversations", "last_web_sources_json", "TEXT DEFAULT '[]'")
        _ensure_column(conn, "conversations", "entity_context_json", "TEXT DEFAULT '{}'")
        _ensure_column(conn, "chat_messages", "source_mode", "TEXT DEFAULT 'notes_only'")
        _ensure_column(conn, "chat_messages", "web_sources_json", "TEXT DEFAULT '[]'")
        _ensure_column(conn, "chat_messages", "agent_meta_json", "TEXT DEFAULT '{}'")
        _ensure_column(conn, "quizzes", "source_file", "TEXT DEFAULT ''")
        _ensure_column(conn, "student_learning_profiles", "timezone", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "students", "report_epoch", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "students", "username", "TEXT DEFAULT ''")
        _ensure_column(conn, "students", "password_hash", "TEXT DEFAULT ''")
        _ensure_column(conn, "students", "role", "TEXT NOT NULL DEFAULT 'student'")
        _ensure_column(conn, "students", "is_active", "INTEGER NOT NULL DEFAULT 1")
        _ensure_column(conn, "students", "failed_login_attempts", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "students", "locked_until", "TEXT DEFAULT ''")
        _ensure_column(conn, "students", "last_login_at", "TEXT DEFAULT ''")
        _ensure_column(conn, "study_tasks", "original_scheduled_date", "TEXT DEFAULT ''")
        conn.execute(
            """
            UPDATE study_tasks
            SET original_scheduled_date = scheduled_date
            WHERE COALESCE(original_scheduled_date, '') = '' AND COALESCE(scheduled_date, '') != ''
            """
        )
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS auth_sessions (
                id TEXT PRIMARY KEY,
                token_hash TEXT NOT NULL UNIQUE,
                student_id TEXT NOT NULL,
                csrf_token TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT DEFAULT '',
                last_seen_at TEXT DEFAULT '',
                ip_address TEXT DEFAULT '',
                user_agent TEXT DEFAULT '',
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_auth_sessions_student
            ON auth_sessions(student_id);
            CREATE INDEX IF NOT EXISTS idx_auth_sessions_expires
            ON auth_sessions(expires_at);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_students_email_unique
            ON students(lower(email)) WHERE COALESCE(email, '') != '';
            CREATE UNIQUE INDEX IF NOT EXISTS idx_students_username_unique
            ON students(lower(username)) WHERE COALESCE(username, '') != '';
            CREATE INDEX IF NOT EXISTS idx_pomodoro_student_comp
            ON pomodoro_sessions(student_id, status, completion_timestamp);
            CREATE INDEX IF NOT EXISTS idx_quiz_attempts_student_time
            ON quiz_attempts(student_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_study_tasks_student_orig_date
            ON study_tasks(student_id, original_scheduled_date, scheduled_date);
            """
        )
        _ensure_legacy_flashcard_decks_in_conn(conn)
        conn.execute(
            "INSERT OR IGNORE INTO students (id, name, email, created_at) VALUES (?, ?, ?, ?)",
            (DEFAULT_STUDENT_ID, "Student", "", utc_now_iso()),
        )

    _migrate_schema_foreign_keys_if_needed(target)


# -----------------------------------------------------------------------------
# Subject, Document, Topic & Chunk Sync Helpers
# -----------------------------------------------------------------------------

def ensure_student(student_id: str, name: str = "Student") -> str:
    """Ensure a student profile record exists and return its normalized ID."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO students (id, name, email, created_at) VALUES (?, ?, '', ?)",
            (sid, name or sid, utc_now_iso()),
        )
    return sid


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
_DUMMY_PW_HASH = generate_password_hash("SynapseDummyConstantTimeGuard!9", method="scrypt")
MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 15


def _hash_session_token(raw_token: str) -> str:
    return hashlib.sha256((raw_token or "").encode("utf-8")).hexdigest()


def _public_student_row(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"] or "Student",
        "username": row["username"] or "",
        "email": row["email"] or "",
        "role": row["role"] or "student",
        "is_active": bool(row["is_active"] if row["is_active"] is not None else 1),
        "created_at": row["created_at"] or "",
        "last_login_at": row["last_login_at"] or "",
    }


def get_student_by_id(student_id: str) -> Optional[Dict[str, Any]]:
    """Return safe public student account metadata (never includes password_hash)."""
    init_db()
    clean_sid = (student_id or "").strip()
    if not clean_sid:
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, username, email, role, is_active, created_at, last_login_at FROM students WHERE id = ?",
            (clean_sid,),
        ).fetchone()
        return _public_student_row(row) if row else None


def register_student(
    name: str,
    email: str,
    password: str,
    username: str = "",
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Create a new authenticated student account using scrypt password hashing.
    Returns (student_dict, None) on success or (None, error_message) on validation/conflict error.
    """
    init_db()
    clean_name = re.sub(r"\s+", " ", (name or "").strip())[:80]
    clean_email = (email or "").strip().lower()
    clean_username = (username or "").strip()
    pw = str(password or "")

    if not clean_name or len(clean_name) < 2:
        return None, "Full name must be at least 2 characters."
    if not clean_email or not _EMAIL_RE.match(clean_email) or len(clean_email) > 120:
        return None, "Please enter a valid email address."
    if clean_username and not _USERNAME_RE.match(clean_username):
        return None, "Username must be 3-32 characters (letters, numbers, _, ., -)."
    if len(pw) < 8:
        return None, "Password must be at least 8 characters long."
    if len(pw) > 128:
        return None, "Password must not exceed 128 characters."
    if pw.lower() in (clean_email, clean_name.lower(), clean_username.lower(), "password", "12345678", "qwerty123"):
        return None, "Please choose a stronger password."

    pw_hash = generate_password_hash(pw, method="scrypt")
    sid = f"stu_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()

    with get_conn() as conn:
        dup_email = conn.execute(
            "SELECT id FROM students WHERE lower(email) = lower(?) AND COALESCE(email, '') != ''",
            (clean_email,),
        ).fetchone()
        if dup_email:
            return None, "An account with this email already exists."
        if clean_username:
            dup_user = conn.execute(
                "SELECT id FROM students WHERE lower(username) = lower(?) AND COALESCE(username, '') != ''",
                (clean_username,),
            ).fetchone()
            if dup_user:
                return None, "That username is already taken."

        conn.execute(
            """
            INSERT INTO students (
                id, name, username, email, password_hash, role, is_active,
                failed_login_attempts, locked_until, last_login_at, created_at
            ) VALUES (?, ?, ?, ?, ?, 'student', 1, 0, '', '', ?)
            """,
            (sid, clean_name, clean_username, clean_email, pw_hash, now),
        )
        row = conn.execute(
            "SELECT id, name, username, email, role, is_active, created_at, last_login_at FROM students WHERE id = ?",
            (sid,),
        ).fetchone()
        return _public_student_row(row), None


def authenticate_student(
    identifier: str,
    password: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], int]:
    """
    Verify credentials by email or username with constant-time hashing and brute-force lockout.
    Returns (student_dict, error_message, http_status).
    """
    init_db()
    ident = (identifier or "").strip().lower()
    pw = str(password or "")
    if not ident or not pw:
        return None, "Email/username and password are required.", 400

    now_dt = datetime.datetime.now(datetime.timezone.utc)
    now_iso = now_dt.isoformat()

    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT id, name, username, email, password_hash, role, is_active,
                   failed_login_attempts, locked_until, created_at, last_login_at
            FROM students
            WHERE (COALESCE(email, '') != '' AND lower(email) = ?)
               OR (COALESCE(username, '') != '' AND lower(username) = ?)
            LIMIT 1
            """,
            (ident, ident),
        ).fetchone()

        if not row or not (row["password_hash"] or "").strip():
            # Constant-time dummy check to mitigate account enumeration via response timing
            check_password_hash(_DUMMY_PW_HASH, pw)
            return None, "Invalid email/username or password.", 401

        if not bool(row["is_active"] if row["is_active"] is not None else 1):
            return None, "This account is deactivated.", 403

        locked_until_str = (row["locked_until"] or "").strip()
        if locked_until_str:
            try:
                lock_dt = datetime.datetime.fromisoformat(locked_until_str)
                if lock_dt.tzinfo is None:
                    lock_dt = lock_dt.replace(tzinfo=datetime.timezone.utc)
                if lock_dt > now_dt:
                    return None, "Too many failed login attempts. Please wait a few minutes before trying again.", 429
            except ValueError:
                pass

        if not check_password_hash(row["password_hash"], pw):
            attempts = int(row["failed_login_attempts"] or 0) + 1
            new_lock = ""
            if attempts >= MAX_FAILED_LOGINS:
                new_lock = (now_dt + datetime.timedelta(minutes=LOCKOUT_MINUTES)).isoformat()
            conn.execute(
                "UPDATE students SET failed_login_attempts = ?, locked_until = ? WHERE id = ?",
                (attempts, new_lock, row["id"]),
            )
            if new_lock:
                return None, "Too many failed login attempts. Account temporarily locked for 15 minutes.", 429
            return None, "Invalid email/username or password.", 401

        conn.execute(
            "UPDATE students SET failed_login_attempts = 0, locked_until = '', last_login_at = ? WHERE id = ?",
            (now_iso, row["id"]),
        )
        updated = conn.execute(
            "SELECT id, name, username, email, role, is_active, created_at, last_login_at FROM students WHERE id = ?",
            (row["id"],),
        ).fetchone()
        return _public_student_row(updated), None, 200


def create_auth_session(
    student_id: str,
    ttl_hours: int = 24 * 7,
    ip_address: str = "",
    user_agent: str = "",
) -> Dict[str, Any]:
    """Create a new server-side session token (stored hashed in SQLite) and bound CSRF token."""
    init_db()
    clean_sid = (student_id or "").strip()
    if not clean_sid:
        raise ValueError("Invalid student_id for session creation.")
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_session_token(raw_token)
    csrf_token = secrets.token_urlsafe(24)
    sess_id = f"sess_{uuid.uuid4().hex[:14]}"
    now_dt = datetime.datetime.now(datetime.timezone.utc)
    eff_ttl = max(1, min(24 * 30, int(ttl_hours or 168)))
    exp_dt = now_dt + datetime.timedelta(hours=eff_ttl)
    now_iso = now_dt.isoformat()
    exp_iso = exp_dt.isoformat()

    with get_conn() as conn:
        # Opportunistically prune stale expired/revoked sessions for hygiene
        conn.execute(
            "DELETE FROM auth_sessions WHERE expires_at < ? OR (COALESCE(revoked_at, '') != '' AND revoked_at < ?)",
            (now_iso, (now_dt - datetime.timedelta(days=1)).isoformat()),
        )
        conn.execute(
            """
            INSERT INTO auth_sessions (
                id, token_hash, student_id, csrf_token, created_at, expires_at,
                revoked_at, last_seen_at, ip_address, user_agent
            ) VALUES (?, ?, ?, ?, ?, ?, '', ?, ?, ?)
            """,
            (
                sess_id,
                token_hash,
                clean_sid,
                csrf_token,
                now_iso,
                exp_iso,
                now_iso,
                (ip_address or "")[:64],
                (user_agent or "")[:200],
            ),
        )

    return {
        "session_id": sess_id,
        "raw_token": raw_token,
        "csrf_token": csrf_token,
        "student_id": clean_sid,
        "expires_at": exp_iso,
        "max_age_seconds": eff_ttl * 3600,
    }


def validate_auth_session(raw_token: str) -> Optional[Dict[str, Any]]:
    """Validate a raw session cookie token against active non-expired DB sessions."""
    clean_tok = (raw_token or "").strip()
    if not clean_tok:
        return None
    init_db()
    tok_hash = _hash_session_token(clean_tok)
    now_dt = datetime.datetime.now(datetime.timezone.utc)
    now_iso = now_dt.isoformat()

    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT a.id AS session_id, a.student_id, a.csrf_token, a.expires_at, a.revoked_at,
                   s.name, s.username, s.email, s.role, s.is_active
            FROM auth_sessions a
            JOIN students s ON s.id = a.student_id
            WHERE a.token_hash = ?
            LIMIT 1
            """,
            (tok_hash,),
        ).fetchone()
        if not row:
            return None
        if (row["revoked_at"] or "").strip():
            return None
        if not bool(row["is_active"] if row["is_active"] is not None else 1):
            return None
        try:
            exp_dt = datetime.datetime.fromisoformat(row["expires_at"])
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=datetime.timezone.utc)
            if exp_dt <= now_dt:
                return None
        except Exception:
            return None

        conn.execute("UPDATE auth_sessions SET last_seen_at = ? WHERE id = ?", (now_iso, row["session_id"]))
        return {
            "session_id": row["session_id"],
            "student_id": row["student_id"],
            "csrf_token": row["csrf_token"],
            "expires_at": row["expires_at"],
            "name": row["name"] or "Student",
            "username": row["username"] or "",
            "email": row["email"] or "",
            "role": row["role"] or "student",
        }


def revoke_auth_session(raw_token: str) -> bool:
    """Revoke a session token immediately on logout."""
    clean_tok = (raw_token or "").strip()
    if not clean_tok:
        return False
    init_db()
    tok_hash = _hash_session_token(clean_tok)
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE auth_sessions SET revoked_at = ? WHERE token_hash = ? AND COALESCE(revoked_at, '') = ''",
            (utc_now_iso(), tok_hash),
        )
        return cur.rowcount > 0


def change_student_password(
    student_id: str,
    current_password: str,
    new_password: str,
    keep_session_id: str = "",
) -> Tuple[bool, Optional[str]]:
    """Verify current password, update hash, and revoke other active sessions."""
    init_db()
    clean_sid = (student_id or "").strip()
    pw_cur = str(current_password or "")
    pw_new = str(new_password or "")
    if len(pw_new) < 8 or len(pw_new) > 128:
        return False, "New password must be between 8 and 128 characters."
    with get_conn() as conn:
        row = conn.execute("SELECT password_hash FROM students WHERE id = ?", (clean_sid,)).fetchone()
        if not row or not (row["password_hash"] or "").strip():
            return False, "Account does not have password authentication configured."
        if not check_password_hash(row["password_hash"], pw_cur):
            return False, "Current password is incorrect."
        new_hash = generate_password_hash(pw_new, method="scrypt")
        conn.execute(
            "UPDATE students SET password_hash = ?, failed_login_attempts = 0, locked_until = '' WHERE id = ?",
            (new_hash, clean_sid),
        )
        if keep_session_id:
            conn.execute(
                "UPDATE auth_sessions SET revoked_at = ? WHERE student_id = ? AND id != ? AND COALESCE(revoked_at, '') = ''",
                (utc_now_iso(), clean_sid, keep_session_id),
            )
    return True, None


def verify_subject_ownership(subject_id: str, student_id: str = DEFAULT_STUDENT_ID) -> bool:
    """Return True if subject belongs to the requesting student (or if subject record does not exist yet)."""
    init_db()
    with get_conn() as conn:
        row = conn.execute("SELECT student_id FROM subjects WHERE id = ?", (subject_id,)).fetchone()
        if not row:
            return True
        return (row["student_id"] or DEFAULT_STUDENT_ID) == (student_id or DEFAULT_STUDENT_ID)


def subject_belongs_to_student(subject_id: str, student_id: str = DEFAULT_STUDENT_ID) -> bool:
    """Strict ownership check: returns True ONLY if subject exists in DB and is owned by student_id."""
    init_db()
    with get_conn() as conn:
        row = conn.execute("SELECT student_id FROM subjects WHERE id = ?", (subject_id,)).fetchone()
        if not row:
            return False
        return (row["student_id"] or DEFAULT_STUDENT_ID) == (student_id or DEFAULT_STUDENT_ID)


def verify_task_ownership(task_id: int, student_id: str = DEFAULT_STUDENT_ID) -> bool:
    """Return True only if study task belongs to a plan/subject owned by student_id."""
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT COALESCE(s.student_id, sp.student_id, st.student_id, 'local-student') AS owner_id
            FROM study_tasks st
            JOIN study_plans sp ON st.plan_id = sp.id
            LEFT JOIN subjects s ON st.subject_id = s.id
            WHERE st.id = ?
            """,
            (task_id,),
        ).fetchone()
        if not row:
            return False
        return (row["owner_id"] or DEFAULT_STUDENT_ID) == (student_id or DEFAULT_STUDENT_ID)


def verify_plan_ownership(plan_id: str, student_id: str = DEFAULT_STUDENT_ID) -> bool:
    """Return True only if study plan belongs strictly to student_id."""
    init_db()
    pid = (plan_id or "").strip()
    if not pid:
        return False
    with get_conn() as conn:
        row = conn.execute(
            "SELECT COALESCE(student_id, 'local-student') AS owner_id FROM study_plans WHERE id = ?",
            (pid,),
        ).fetchone()
        if not row:
            return False
        return (row["owner_id"] or DEFAULT_STUDENT_ID) == (student_id or DEFAULT_STUDENT_ID)


def verify_flashcard_ownership(card_id: str, student_id: str = DEFAULT_STUDENT_ID) -> bool:
    """Return True only if flashcard belongs to a subject owned by student_id."""
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT COALESCE(s.student_id, fr.student_id, 'local-student') AS owner_id
            FROM flashcard_reviews fr
            LEFT JOIN subjects s ON fr.subject_id = s.id
            WHERE fr.id = ?
            """,
            (card_id,),
        ).fetchone()
        if not row:
            return False
        return (row["owner_id"] or DEFAULT_STUDENT_ID) == (student_id or DEFAULT_STUDENT_ID)


def record_topic_study(
    subject_id: str,
    topic: str,
    activity_type: str = "tutor",
    student_id: str = DEFAULT_STUDENT_ID,
) -> None:
    """Record explicit study engagement (tutor, study_task, flashcard) distinct from assessment."""
    clean_topic = (topic or "").strip()
    if not clean_topic:
        return
    init_db()
    with get_conn() as conn:
        sid = _ensure_student_in_conn(conn, student_id or DEFAULT_STUDENT_ID)
        conn.execute(
            """
            INSERT INTO topic_study_events (student_id, subject_id, topic, activity_type, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (sid, subject_id, clean_topic, activity_type, utc_now_iso()),
        )


def get_studied_topics_set(subject_id: str, student_id: Optional[str] = None) -> set:
    """Return lowercase studied topic names from tutor events, completed study tasks, and reviewed flashcards."""
    init_db()
    sid = ensure_student(student_id) if student_id else None
    studied = set()
    with get_conn() as conn:
        if sid:
            event_rows = conn.execute(
                "SELECT DISTINCT lower(topic) AS t FROM topic_study_events WHERE subject_id = ? AND student_id = ?",
                (subject_id, sid),
            ).fetchall()
            fc_rows = conn.execute(
                "SELECT DISTINCT lower(topic) AS t FROM flashcard_reviews WHERE subject_id = ? AND student_id = ? AND repetitions > 0",
                (subject_id, sid),
            ).fetchall()
        else:
            event_rows = conn.execute(
                "SELECT DISTINCT lower(topic) AS t FROM topic_study_events WHERE subject_id = ?",
                (subject_id,),
            ).fetchall()
            fc_rows = conn.execute(
                "SELECT DISTINCT lower(topic) AS t FROM flashcard_reviews WHERE subject_id = ? AND repetitions > 0",
                (subject_id,),
            ).fetchall()
        for row in event_rows:
            if row["t"]:
                studied.add(row["t"].strip())
        for row in conn.execute(
            "SELECT DISTINCT lower(topic) AS t FROM study_tasks WHERE subject_id = ? AND status = 'completed'",
            (subject_id,),
        ).fetchall():
            if row["t"]:
                studied.add(row["t"].strip())
        for row in fc_rows:
            if row["t"]:
                studied.add(row["t"].strip())
    return studied


def upsert_subject(
    subject_id: str,
    name: str,
    created_at: Optional[str] = None,
    last_studied: Optional[str] = None,
    student_id: str = DEFAULT_STUDENT_ID,
) -> None:
    init_db()
    sid = ensure_student(student_id)
    now = utc_now_iso()
    with get_conn() as conn:
        existing = conn.execute("SELECT id, student_id FROM subjects WHERE id = ?", (subject_id,)).fetchone()
        if existing:
            conn.execute(
                "UPDATE subjects SET name = ?, last_studied = COALESCE(?, last_studied) WHERE id = ?",
                (name, last_studied, subject_id),
            )
        else:
            conn.execute(
                "INSERT INTO subjects (id, student_id, name, created_at, last_studied) VALUES (?, ?, ?, ?, ?)",
                (subject_id, sid, name, created_at or now, last_studied or now),
            )


def delete_subject_records(subject_id: str, student_id: Optional[str] = None) -> None:
    """Delete a subject and cascade-delete all dependent records inside a single SQLite transaction."""
    init_db()
    with get_conn() as conn:
        if student_id:
            conn.execute("DELETE FROM subjects WHERE id = ? AND student_id = ?", (subject_id, student_id))
        else:
            conn.execute("DELETE FROM subjects WHERE id = ?", (subject_id,))


def clear_subject_note_records(subject_id: str, student_id: Optional[str] = None) -> None:
    """Clear documents, topics, mappings, and chunks for a subject (used on /reset)."""
    init_db()
    with get_conn() as conn:
        if student_id:
            own = conn.execute("SELECT 1 FROM subjects WHERE id = ? AND student_id = ?", (subject_id, student_id)).fetchone()
            if not own:
                return
        conn.execute("DELETE FROM documents WHERE subject_id = ?", (subject_id,))
        conn.execute("DELETE FROM topics WHERE subject_id = ?", (subject_id,))
        conn.execute("DELETE FROM note_topic_mappings WHERE subject_id = ?", (subject_id,))
        conn.execute("DELETE FROM chunks WHERE subject_id = ?", (subject_id,))
        conn.execute("UPDATE syllabus_topics SET mapped_chunks_count = 0, has_notes = 0 WHERE subject_id = ?", (subject_id,))
        conn.execute("UPDATE conversations SET last_sources_json = '[]' WHERE subject_id = ?", (subject_id,))


def get_document_by_hash(subject_id: str, file_hash: str, student_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return existing document metadata by content hash for duplicate / stale-version handling."""
    init_db()
    if not file_hash:
        return None
    with get_conn() as conn:
        if student_id:
            row = conn.execute(
                "SELECT filename, extraction_version, page_quality_json FROM documents WHERE subject_id = ? AND student_id = ? AND file_hash = ? AND file_hash != '' LIMIT 1",
                (subject_id, student_id, file_hash),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT filename, extraction_version, page_quality_json FROM documents WHERE subject_id = ? AND file_hash = ? AND file_hash != '' LIMIT 1",
                (subject_id, file_hash),
            ).fetchone()
        return dict(row) if row else None


def is_duplicate_document(subject_id: str, filename: str, file_hash: str) -> Optional[str]:
    """Check if identical file content or duplicate filename+hash already exists in this subject."""
    init_db()
    if not file_hash:
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT filename FROM documents WHERE subject_id = ? AND file_hash = ? AND file_hash != '' LIMIT 1",
            (subject_id, file_hash),
        ).fetchone()
        if row:
            return row["filename"]
    return None


def upsert_document(
    subject_id: str,
    filename: str,
    pages_total: int = 1,
    pages_read_as_text: int = 0,
    pages_used_ocr: int = 0,
    pages_empty: int = 0,
    chunks_count: int = 0,
    extraction_status: str = "completed",
    error_message: str = "",
    file_hash: str = "",
    student_id: str = DEFAULT_STUDENT_ID,
    page_quality: Optional[List[Dict[str, Any]]] = None,
    extraction_version: int = 2,
) -> None:
    init_db()
    now = utc_now_iso()
    pq_json = json.dumps(page_quality or [], ensure_ascii=False)
    with get_conn() as conn:
        sid = _ensure_student_in_conn(conn, student_id or DEFAULT_STUDENT_ID)
        conn.execute(
            """
            INSERT INTO documents (
                student_id, subject_id, filename, file_hash, pages_total, pages_read_as_text,
                pages_used_ocr, pages_empty, chunks_count, extraction_status,
                error_message, page_quality_json, extraction_version, uploaded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(subject_id, filename) DO UPDATE SET
                file_hash = CASE WHEN excluded.file_hash != '' THEN excluded.file_hash ELSE documents.file_hash END,
                pages_total = excluded.pages_total,
                pages_read_as_text = excluded.pages_read_as_text,
                pages_used_ocr = excluded.pages_used_ocr,
                pages_empty = excluded.pages_empty,
                chunks_count = excluded.chunks_count,
                extraction_status = excluded.extraction_status,
                error_message = excluded.error_message,
                page_quality_json = excluded.page_quality_json,
                extraction_version = excluded.extraction_version,
                is_archived = 0,
                uploaded_at = excluded.uploaded_at
            """,
            (
                sid,
                subject_id,
                filename,
                file_hash,
                pages_total,
                pages_read_as_text,
                pages_used_ocr,
                pages_empty,
                chunks_count,
                extraction_status,
                error_message,
                pq_json,
                int(extraction_version),
                now,
            ),
        )


def delete_document_record(subject_id: str, filename: str) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE subject_id = ? AND filename = ?", (subject_id, filename))


def delete_document_and_sync(
    subject_id: str,
    filename: str,
    remaining_chunks: List[Dict[str, Any]],
    remaining_outline: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    Atomically delete a document record and resync chunks, topics, and note mappings
    inside one SQLite transaction (rolls back completely if any step fails).
    """
    init_db()
    with get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE subject_id = ? AND filename = ?", (subject_id, filename))
        conn.execute("DELETE FROM chunks WHERE subject_id = ?", (subject_id,))
        for idx, c in enumerate(remaining_chunks, start=1):
            conn.execute(
                "INSERT INTO chunks (subject_id, chunk_index, file, page, text) VALUES (?, ?, ?, ?, ?)",
                (subject_id, idx, c.get("file", "notes"), int(c.get("page", 1)), c.get("text", "")),
            )
        conn.execute("DELETE FROM note_topic_mappings WHERE subject_id = ?", (subject_id,))
        if not remaining_chunks:
            conn.execute("UPDATE syllabus_topics SET mapped_chunks_count = 0, has_notes = 0 WHERE subject_id = ?", (subject_id,))
        if remaining_outline is not None:
            conn.execute("DELETE FROM topics WHERE subject_id = ?", (subject_id,))
            seen_ids = set()
            for idx, item in enumerate(remaining_outline, start=1):
                title = (item.get("title") or item.get("topic") or f"Topic {idx}").strip()
                file_name = item.get("file", "notes")
                page = int(item.get("page", 1) or 1)
                tid = item.get("id") or normalize_topic_id(subject_id, title, file_name, page)
                if tid in seen_ids:
                    tid = f"{tid}-{idx}"
                seen_ids.add(tid)
                conn.execute(
                    "INSERT INTO topics (id, subject_id, title, file, page, sort_order) VALUES (?, ?, ?, ?, ?, ?)",
                    (tid, subject_id, title, file_name, page, idx),
                )
        # Prune deleted document from persisted conversation source citations safely
        _prune_doc_sources_in_conn(conn, subject_id, filename)
        _cleanup_tasks_for_doc_in_conn(conn, subject_id, filename)


def _cleanup_tasks_for_doc_in_conn(
    conn: sqlite3.Connection,
    subject_id: str,
    filename: str,
    student_id: Optional[str] = None,
) -> int:
    """
    Remove untouched pending/missed future study tasks linked to a deleted/archived document,
    while preserving completed and manually edited tasks (unlinking source_file on completed ones).
    """
    fname = (filename or "").strip()
    if not fname or not subject_id:
        return 0
    clauses = [
        "subject_id = ?",
        "LOWER(TRIM(COALESCE(source_file, ''))) = LOWER(TRIM(?))",
        "status IN ('pending', 'missed', 'rescheduled')",
        "COALESCE(manually_edited, 0) = 0",
    ]
    params: List[Any] = [subject_id, fname]
    if student_id:
        clauses.append("student_id = ?")
        params.append(student_id)
    cur = conn.execute(f"DELETE FROM study_tasks WHERE {' AND '.join(clauses)}", tuple(params))
    removed = int(cur.rowcount or 0)
    if removed > 0:
        plan_clauses = ["status = 'active'", "subject_id = ?"]
        plan_params: List[Any] = [subject_id]
        if student_id:
            plan_clauses.append("student_id = ?")
            plan_params.append(student_id)
        conn.execute(
            f"""
            UPDATE study_plans
            SET adaptation_needed = 1,
                adaptation_reason = ?
            WHERE {' AND '.join(plan_clauses)}
            """,
            (f"Document '{fname}' was removed or archived; {removed} unstarted task(s) cleaned.", *plan_params),
        )
    return removed


def _prune_doc_sources_in_conn(conn: sqlite3.Connection, subject_id: str, filename: str) -> None:
    """Remove deleted filename entries from stored conversation and chat_message source JSON."""
    if not filename:
        return
    conv_rows = conn.execute(
        "SELECT id, last_sources_json FROM conversations WHERE subject_id = ?",
        (subject_id,),
    ).fetchall()
    for row in conv_rows:
        try:
            srcs = json.loads(row["last_sources_json"] or "[]")
        except Exception:
            srcs = []
        filtered = [s for s in srcs if s.get("file") != filename]
        if len(filtered) != len(srcs):
            conn.execute(
                "UPDATE conversations SET last_sources_json = ? WHERE id = ?",
                (json.dumps(filtered), row["id"]),
            )
    msg_rows = conn.execute(
        "SELECT id, sources_json FROM chat_messages WHERE subject_id = ? AND sources_json LIKE ?",
        (subject_id, f"%{filename}%"),
    ).fetchall()
    for mrow in msg_rows:
        try:
            ms = json.loads(mrow["sources_json"] or "[]")
        except Exception:
            ms = []
        filtered_m = [s for s in ms if s.get("file") != filename]
        if len(filtered_m) != len(ms):
            conn.execute(
                "UPDATE chat_messages SET sources_json = ? WHERE id = ?",
                (json.dumps(filtered_m), mrow["id"]),
            )


# -----------------------------------------------------------------------------
# Persistent AI Tutor Conversations & Messages (Student + Subject Scoped)
# -----------------------------------------------------------------------------

def _extract_conv_referenced_files(
    source_file: str,
    last_sources_json: str,
    contents: Optional[List[str]] = None,
) -> List[str]:
    """Extract document filenames referenced by a conversation (explicit scope, sources JSON, or outline lines)."""
    refs: List[str] = []
    sf = (source_file or "").strip()
    if sf:
        refs.append(sf)
    try:
        srcs = json.loads(last_sources_json or "[]")
        if isinstance(srcs, list):
            for s in srcs:
                fn = (s.get("file") or "").strip() if isinstance(s, dict) else ""
                if fn and fn not in refs:
                    refs.append(fn)
    except Exception:
        pass
    for txt in (contents or []):
        for m in re.findall(r"\b(?:Page\s+\d+\s+in|in)\s+([A-Za-z0-9_.-]+\.(?:pdf|txt))\b", txt or ""):
            if m and m not in refs:
                refs.append(m)
    return refs


def get_conversation_state(
    student_id: str,
    subject_id: str,
    client_conv_id: str = "default",
    max_messages: int = 8,
) -> Dict[str, Any]:
    """Load recent persisted messages, topic_memory, and source pointers scoped to (student, subject, conv)."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    cid = (client_conv_id or "default").strip()[:64] or "default"
    with get_conn() as conn:
        conv = conn.execute(
            """
            SELECT id, source_file, topic_memory_json, last_sources_json, last_source_mode, last_web_sources_json,
                   entity_context_json, last_resolved_query, last_topic_index, last_was_outline
            FROM conversations
            WHERE student_id = ? AND subject_id = ? AND client_conv_id = ?
            """,
            (sid, subject_id, cid),
        ).fetchone()
        if not conv:
            return {
                "messages": [],
                "topic_memory": [],
                "last_sources": [],
                "last_source_mode": "notes_only",
                "last_web_sources": [],
                "entity_context": {},
                "last_resolved_query": "",
                "last_topic_index": None,
                "last_was_outline": False,
                "source_file": "",
                "referenced_files": [],
            }
        rows = conn.execute(
            """
            SELECT role, content, source_mode, web_sources_json
            FROM chat_messages
            WHERE conversation_id = ? AND student_id = ? AND subject_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (conv["id"], sid, subject_id, max(2, int(max_messages))),
        ).fetchall()
    msgs = [{"role": r["role"], "content": r["content"], "source_mode": r["source_mode"] or "notes_only"} for r in reversed(rows)]
    try:
        tmem = json.loads(conv["topic_memory_json"] or "[]")
    except Exception:
        tmem = []
    try:
        lsrc = json.loads(conv["last_sources_json"] or "[]")
    except Exception:
        lsrc = []
    try:
        lweb = json.loads(conv["last_web_sources_json"] or "[]")
    except Exception:
        lweb = []
    try:
        ectx = json.loads(conv["entity_context_json"] or "{}") if "entity_context_json" in conv.keys() else {}
    except Exception:
        ectx = {}
    ref_files = _extract_conv_referenced_files(
        conv["source_file"] or "",
        conv["last_sources_json"] or "[]",
        [m["content"] for m in msgs if m["role"] == "assistant" and m.get("source_mode") != "web_only"],
    )
    return {
        "messages": msgs,
        "topic_memory": tmem if isinstance(tmem, list) else [],
        "last_sources": lsrc if isinstance(lsrc, list) else [],
        "last_source_mode": conv["last_source_mode"] or "notes_only",
        "last_web_sources": lweb if isinstance(lweb, list) else [],
        "entity_context": ectx if isinstance(ectx, dict) else {},
        "last_resolved_query": conv["last_resolved_query"] or "",
        "last_topic_index": conv["last_topic_index"],
        "last_was_outline": bool(conv["last_was_outline"]),
        "source_file": conv["source_file"] or "",
        "referenced_files": ref_files,
    }


def append_conversation_turn(
    student_id: str,
    subject_id: str,
    client_conv_id: str,
    user_content: str,
    assistant_content: str,
    topics: Optional[List[str]] = None,
    sources: Optional[List[Dict[str, Any]]] = None,
    resolved_query: str = "",
    last_topic_index: Optional[int] = None,
    last_was_outline: bool = False,
    turn_token: str = "",
    max_topic_memory: int = 12,
    source_file: str = "",
    source_mode: str = "notes_only",
    web_sources: Optional[List[Dict[str, Any]]] = None,
    entity_context: Optional[Dict[str, Any]] = None,
    inherit_web_sources: bool = False,
    agent_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Persist one (user, assistant) turn atomically inside SQLite with FK integrity,
    ownership scoping, and duplicate prevention.
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    cid = (client_conv_id or "default").strip()[:64] or "default"
    now = utc_now_iso()
    u_txt = (user_content or "").strip()
    a_txt = (assistant_content or "").strip()
    clean_sf = (source_file or "").strip()
    if not u_txt or not a_txt:
        return {"saved": False, "duplicate": False}

    clean_sources = [
        {"file": s.get("file"), "page": s.get("page"), "passage": (s.get("passage") or "")[:400]}
        for s in (sources or [])[:6]
        if s.get("file")
    ]
    clean_web_sources = []
    for w in (web_sources or [])[:6]:
        if not w.get("url"):
            continue
        cw = {
            "type": "web",
            "title": str(w.get("title") or ""),
            "publisher": str(w.get("publisher") or ""),
            "url": str(w.get("url") or ""),
            "snippet": str(w.get("snippet") or "")[:320],
            "published_date": str(w.get("published_date") or ""),
            "retrieved_date": str(w.get("retrieved_date") or ""),
            "trust_tier": str(w.get("trust_tier") or ""),
            "verified": bool(w.get("verified", True)),
        }
        if w.get("published_datetime"):
            cw["published_datetime"] = str(w.get("published_datetime"))
        if w.get("freshness"):
            cw["freshness"] = str(w.get("freshness"))
        if w.get("extraction_status"):
            cw["extraction_status"] = str(w.get("extraction_status"))
        clean_web_sources.append(cw)
    valid_modes = ("notes_only", "web_only", "combined", "general_ai", "combined_general_ai", "web_unavailable")
    clean_mode = source_mode if source_mode in valid_modes else "notes_only"
    t_token = (turn_token or "").strip()[:80]

    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        sub_row = conn.execute("SELECT student_id FROM subjects WHERE id = ?", (subject_id,)).fetchone()
        if not sub_row or (sub_row["student_id"] or DEFAULT_STUDENT_ID) != sid:
            return {"saved": False, "duplicate": False}

        conv = conn.execute(
            """
            SELECT id, source_file, title, topic_memory_json, last_sources_json, last_web_sources_json, entity_context_json
            FROM conversations
            WHERE student_id = ? AND subject_id = ? AND client_conv_id = ?
            """,
            (sid, subject_id, cid),
        ).fetchone()

        if conv:
            conv_pk = conv["id"]
            existing_title = (conv["title"] or "").strip()
            try:
                existing_mem = json.loads(conv["topic_memory_json"] or "[]")
            except Exception:
                existing_mem = []
        else:
            conv_pk = f"conv_{uuid.uuid4().hex[:12]}"
            existing_title = u_txt[:70]
            existing_mem = []
            conn.execute(
                """
                INSERT INTO conversations (
                    id, client_conv_id, student_id, subject_id, source_file, title,
                    topic_memory_json, last_sources_json, last_resolved_query,
                    last_topic_index, last_was_outline, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, '[]', '[]', '', ?, ?, ?, ?)
                """,
                (conv_pk, cid, sid, subject_id, clean_sf, existing_title, last_topic_index, 1 if last_was_outline else 0, now, now),
            )

        # Duplicate guard 1: explicit client turn token match
        if t_token:
            dup_tok = conn.execute(
                "SELECT 1 FROM chat_messages WHERE conversation_id = ? AND turn_token = ? LIMIT 1",
                (conv_pk, t_token),
            ).fetchone()
            if dup_tok:
                return {"saved": False, "duplicate": True, "conversation_id": cid}

        # Duplicate guard 2: prevent exact repeated consecutive (user, assistant) pair
        last_two = conn.execute(
            "SELECT role, content FROM chat_messages WHERE conversation_id = ? ORDER BY id DESC LIMIT 2",
            (conv_pk,),
        ).fetchall()
        if (
            len(last_two) == 2
            and last_two[0]["role"] == "assistant"
            and last_two[1]["role"] == "user"
            and last_two[0]["content"] == a_txt
            and last_two[1]["content"] == u_txt
        ):
            return {"saved": False, "duplicate": True, "conversation_id": cid}

        conn.execute(
            """
            INSERT INTO chat_messages (
                conversation_id, student_id, subject_id, role, content,
                resolved_query, sources_json, source_mode, web_sources_json, agent_meta_json, turn_token, created_at
            ) VALUES (?, ?, ?, 'user', ?, ?, '[]', 'notes_only', '[]', '{}', ?, ?)
            """,
            (conv_pk, sid, subject_id, u_txt, resolved_query or u_txt, t_token, now),
        )
        clean_agent_meta_json = json.dumps(agent_meta) if isinstance(agent_meta, dict) else "{}"
        conn.execute(
            """
            INSERT INTO chat_messages (
                conversation_id, student_id, subject_id, role, content,
                resolved_query, sources_json, source_mode, web_sources_json, agent_meta_json, turn_token, created_at
            ) VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conv_pk,
                sid,
                subject_id,
                a_txt,
                resolved_query or u_txt,
                json.dumps(clean_sources),
                clean_mode,
                json.dumps(clean_web_sources),
                clean_agent_meta_json,
                t_token,
                now,
            ),
        )

        # Update topic memory & conversation metadata
        merged_mem: List[str] = []
        seen_low = set()
        for t in (topics or []) + (existing_mem if isinstance(existing_mem, list) else []):
            tc = str(t).strip()
            tl = tc.lower()
            if tc and tl not in seen_low:
                seen_low.add(tl)
                merged_mem.append(tc)
            if len(merged_mem) >= max_topic_memory:
                break

        new_title = existing_title or u_txt[:70]
        if clean_mode in ("web_only", "general_ai", "web_unavailable"):
            next_sources_json = "[]"
        elif clean_sources:
            next_sources_json = json.dumps(clean_sources)
        else:
            next_sources_json = conv["last_sources_json"] if conv else "[]"
        if clean_web_sources:
            next_web_json = json.dumps(clean_web_sources)
        elif inherit_web_sources and conv and "last_web_sources_json" in conv.keys() and clean_mode in ("web_only", "combined"):
            next_web_json = conv["last_web_sources_json"] or "[]"
        else:
            next_web_json = "[]"
        if isinstance(entity_context, dict):
            next_entity_json = json.dumps(entity_context)
        else:
            next_entity_json = (conv["entity_context_json"] if (conv and "entity_context_json" in conv.keys()) else "{}") or "{}"
        conn.execute(
            """
            UPDATE conversations
            SET title = ?, source_file = ?, topic_memory_json = ?, last_sources_json = ?,
                last_source_mode = ?, last_web_sources_json = ?, entity_context_json = ?,
                last_resolved_query = ?, last_topic_index = ?, last_was_outline = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                new_title,
                clean_sf,
                json.dumps(merged_mem),
                next_sources_json,
                clean_mode,
                next_web_json,
                next_entity_json,
                resolved_query or u_txt,
                last_topic_index,
                1 if last_was_outline else 0,
                now,
                conv_pk,
            ),
        )
    return {"saved": True, "duplicate": False, "conversation_id": cid}


def list_conversations(student_id: str, subject_id: str, limit: int = 25) -> List[Dict[str, Any]]:
    """List saved conversations strictly for (student_id, subject_id) with active/stale document metadata."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    with get_conn() as conn:
        active_doc_rows = conn.execute(
            "SELECT filename AS fn FROM documents WHERE subject_id = ? UNION SELECT DISTINCT file AS fn FROM chunks WHERE subject_id = ?",
            (subject_id, subject_id),
        ).fetchall()
        active_files = {r["fn"] for r in active_doc_rows if r["fn"]}
        rows = conn.execute(
            """
            SELECT c.id AS conv_pk, c.client_conv_id, c.title, c.source_file, c.last_sources_json,
                   c.updated_at, c.created_at, c.last_topic_index,
                   COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN chat_messages m ON m.conversation_id = c.id
            WHERE c.student_id = ? AND c.subject_id = ?
            GROUP BY c.id
            HAVING message_count > 0
            ORDER BY c.updated_at DESC, c.rowid DESC
            LIMIT ?
            """,
            (sid, subject_id, max(1, int(limit))),
        ).fetchall()
        results: List[Dict[str, Any]] = []
        for r in rows:
            msg_texts = [
                mr["content"]
                for mr in conn.execute(
                    "SELECT content FROM chat_messages WHERE conversation_id = ? AND role = 'assistant' ORDER BY id DESC LIMIT 6",
                    (r["conv_pk"],),
                ).fetchall()
            ]
            ref_files = _extract_conv_referenced_files(
                r["source_file"] or "",
                r["last_sources_json"] or "[]",
                msg_texts,
            )
            stale_doc = bool(ref_files) and any(fn not in active_files for fn in ref_files)
            results.append(
                {
                    "id": r["client_conv_id"],
                    "title": r["title"] or "Conversation",
                    "source_file": r["source_file"] or "",
                    "referenced_files": ref_files,
                    "stale_document": stale_doc,
                    "updated_at": r["updated_at"],
                    "created_at": r["created_at"],
                    "last_topic_index": r["last_topic_index"],
                    "message_count": int(r["message_count"] or 0),
                }
            )
    return results


def get_conversation_detail(student_id: str, subject_id: str, client_conv_id: str) -> Optional[Dict[str, Any]]:
    """Fetch complete chronological messages & metadata for an owned conversation (or None)."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    cid = (client_conv_id or "").strip()[:64]
    if not cid:
        return None
    with get_conn() as conn:
        active_doc_rows = conn.execute(
            "SELECT filename AS fn FROM documents WHERE subject_id = ? UNION SELECT DISTINCT file AS fn FROM chunks WHERE subject_id = ?",
            (subject_id, subject_id),
        ).fetchall()
        active_files = {r["fn"] for r in active_doc_rows if r["fn"]}
        conv = conn.execute(
            """
            SELECT id, client_conv_id, title, source_file, last_sources_json, last_source_mode, last_web_sources_json,
                   entity_context_json, last_resolved_query, last_topic_index, created_at, updated_at
            FROM conversations
            WHERE student_id = ? AND subject_id = ? AND client_conv_id = ?
            """,
            (sid, subject_id, cid),
        ).fetchone()
        if not conv:
            return None
        msg_rows = conn.execute(
            """
            SELECT id, role, content, resolved_query, sources_json, source_mode, web_sources_json, agent_meta_json, created_at
            FROM chat_messages
            WHERE conversation_id = ? AND student_id = ? AND subject_id = ?
            ORDER BY id ASC
            """,
            (conv["id"], sid, subject_id),
        ).fetchall()

        now_iso_chk = utc_now_iso()
        approval_status_map: Dict[str, str] = {}
        app_rows = conn.execute(
            "SELECT id, status, expires_at FROM agent_pending_approvals WHERE student_id = ? AND subject_id = ?",
            (sid, subject_id),
        ).fetchall()
        for ar in app_rows:
            st = ar["status"]
            if st == "pending" and ar["expires_at"] and ar["expires_at"] < now_iso_chk:
                st = "expired"
                conn.execute("UPDATE agent_pending_approvals SET status = 'expired' WHERE id = ? AND status = 'pending'", (ar["id"],))
            approval_status_map[ar["id"]] = st

    messages_out = []
    for m in msg_rows:
        try:
            srcs = json.loads(m["sources_json"] or "[]")
        except Exception:
            srcs = []
        try:
            wsrcs = json.loads(m["web_sources_json"] or "[]")
        except Exception:
            wsrcs = []
        try:
            ameta = json.loads(m["agent_meta_json"] or "{}") if "agent_meta_json" in m.keys() else {}
        except Exception:
            ameta = {}
        if isinstance(ameta, dict) and isinstance(ameta.get("pending_approval"), dict):
            pid = ameta["pending_approval"].get("approval_id")
            if pid and pid in approval_status_map:
                ameta["pending_approval"]["status"] = approval_status_map[pid]
        messages_out.append({
            "id": m["id"],
            "role": m["role"],
            "content": m["content"],
            "resolved_query": m["resolved_query"] or "",
            "sources": srcs if isinstance(srcs, list) else [],
            "source_mode": m["source_mode"] or "notes_only",
            "web_sources": wsrcs if isinstance(wsrcs, list) else [],
            "agent_meta": ameta if isinstance(ameta, dict) else {},
            "created_at": m["created_at"],
        })
    try:
        last_srcs = json.loads(conv["last_sources_json"] or "[]")
    except Exception:
        last_srcs = []
    try:
        last_wsrcs = json.loads(conv["last_web_sources_json"] or "[]")
    except Exception:
        last_wsrcs = []
    try:
        entity_ctx = json.loads(conv["entity_context_json"] or "{}") if "entity_context_json" in conv.keys() else {}
    except Exception:
        entity_ctx = {}
    ref_files = _extract_conv_referenced_files(
        conv["source_file"] or "",
        conv["last_sources_json"] or "[]",
        [m["content"] for m in messages_out if m["role"] == "assistant" and m.get("source_mode") not in ("web_only", "general_ai")],
    )
    stale_doc = bool(ref_files) and any(fn not in active_files for fn in ref_files)

    return {
        "id": conv["client_conv_id"],
        "subject_id": subject_id,
        "title": conv["title"] or "Conversation",
        "source_file": conv["source_file"] or "",
        "referenced_files": ref_files,
        "stale_document": stale_doc,
        "last_topic_index": conv["last_topic_index"],
        "last_sources": last_srcs if isinstance(last_srcs, list) else [],
        "last_source_mode": conv["last_source_mode"] or "notes_only",
        "last_web_sources": last_wsrcs if isinstance(last_wsrcs, list) else [],
        "entity_context": entity_ctx if isinstance(entity_ctx, dict) else {},
        "messages": messages_out,
        "created_at": conv["created_at"],
        "updated_at": conv["updated_at"],
    }


def clear_conversations(
    student_id: Optional[str] = None,
    subject_id: Optional[str] = None,
    client_conv_id: Optional[str] = None,
) -> int:
    """Delete matching conversations (cascading to chat_messages)."""
    init_db()
    clauses = []
    params: List[Any] = []
    if student_id:
        clauses.append("student_id = ?")
        params.append(student_id)
    if subject_id:
        clauses.append("subject_id = ?")
        params.append(subject_id)
    if client_conv_id:
        clauses.append("client_conv_id = ?")
        params.append(client_conv_id)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    with get_conn() as conn:
        cur = conn.execute(f"DELETE FROM conversations {where_sql}", tuple(params))
        return cur.rowcount


def get_documents(
    subject_id: str,
    student_id: Optional[str] = None,
    include_archived: bool = False,
) -> List[Dict[str, Any]]:
    init_db()
    clauses = ["subject_id = ?"]
    params: List[Any] = [subject_id]
    if student_id:
        clauses.append("student_id = ?")
        params.append(student_id)
    if not include_archived:
        clauses.append("COALESCE(is_archived, 0) = 0")
    sql = f"SELECT * FROM documents WHERE {' AND '.join(clauses)} ORDER BY uploaded_at DESC, filename ASC"
    with get_conn() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["is_archived"] = bool(d.get("is_archived", 0))
            try:
                pq = json.loads(d.get("page_quality_json") or "[]")
            except Exception:
                pq = []
            d["page_quality"] = pq if isinstance(pq, list) else []
            d["low_confidence_pages"] = [
                p.get("page")
                for p in d["page_quality"]
                if isinstance(p, dict) and p.get("quality_status") in ("low_confidence", "ocr_failed", "ocr_unavailable", "ocr_no_text")
            ]
            out.append(d)
        return out


def get_archived_document_names(subject_id: str, student_id: Optional[str] = None) -> set:
    """Return the set of archived document filenames for a subject (optionally filtered by student)."""
    init_db()
    clauses = ["subject_id = ?", "COALESCE(is_archived, 0) = 1"]
    params: List[Any] = [subject_id]
    if student_id:
        clauses.append("student_id = ?")
        params.append(student_id)
    with get_conn() as conn:
        rows = conn.execute(f"SELECT filename FROM documents WHERE {' AND '.join(clauses)}", tuple(params)).fetchall()
    return {r["filename"] for r in rows if r["filename"]}


def archive_document(
    subject_id: str,
    filename: str,
    archived: bool = True,
    student_id: Optional[str] = None,
) -> bool:
    """Archive or unarchive a document record for a subject/student."""
    init_db()
    clean_name = (filename or "").strip()
    if not clean_name:
        return False
    val = 1 if archived else 0
    clauses = ["subject_id = ?", "filename = ?"]
    params: List[Any] = [val, subject_id, clean_name]
    if student_id:
        clauses.append("student_id = ?")
        params.append(student_id)
    with get_conn() as conn:
        cur = conn.execute(f"UPDATE documents SET is_archived = ? WHERE {' AND '.join(clauses)}", tuple(params))
        if archived and cur.rowcount > 0:
            _cleanup_tasks_for_doc_in_conn(conn, subject_id, clean_name, student_id=student_id)
        return cur.rowcount > 0


def verify_document_ownership(subject_id: str, filename: str, student_id: str = DEFAULT_STUDENT_ID) -> bool:
    """Return True ONLY if subject is owned by student_id AND filename belongs to that subject."""
    init_db()
    fname = (filename or "").strip()
    if not subject_id or not fname:
        return False
    if not subject_belongs_to_student(subject_id, student_id):
        return False
    with get_conn() as conn:
        doc_row = conn.execute(
            "SELECT 1 FROM documents WHERE subject_id = ? AND student_id = ? AND filename = ?",
            (subject_id, student_id or DEFAULT_STUDENT_ID, fname),
        ).fetchone()
        if doc_row:
            return True
        chunk_row = conn.execute(
            "SELECT 1 FROM chunks WHERE subject_id = ? AND file = ? LIMIT 1",
            (subject_id, fname),
        ).fetchone()
        return bool(chunk_row)


def sync_chunks_to_db(subject_id: str, chunks: List[Dict[str, Any]]) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute("DELETE FROM chunks WHERE subject_id = ?", (subject_id,))
        for idx, c in enumerate(chunks, start=1):
            conn.execute(
                "INSERT INTO chunks (subject_id, chunk_index, file, page, text) VALUES (?, ?, ?, ?, ?)",
                (subject_id, idx, c.get("file", "notes"), int(c.get("page", 1)), c.get("text", "")),
            )


def sync_outline_to_db(subject_id: str, outline: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Persist normalized topic IDs and return normalized outline entries."""
    init_db()
    normalized = []
    seen_ids = set()
    with get_conn() as conn:
        conn.execute("DELETE FROM topics WHERE subject_id = ?", (subject_id,))
        for idx, item in enumerate(outline, start=1):
            title = (item.get("title") or item.get("topic") or f"Topic {idx}").strip()
            file_name = item.get("file", "notes")
            page = int(item.get("page", 1) or 1)
            tid = item.get("id") or normalize_topic_id(subject_id, title, file_name, page)
            if tid in seen_ids:
                tid = f"{tid}-{idx}"
            seen_ids.add(tid)
            conn.execute(
                "INSERT INTO topics (id, subject_id, title, file, page, sort_order) VALUES (?, ?, ?, ?, ?, ?)",
                (tid, subject_id, title, file_name, page, idx),
            )
            normalized.append({
                "id": tid,
                "title": title,
                "topic": title,
                "file": file_name,
                "page": page,
                "sort_order": idx,
            })
    return normalized


# -----------------------------------------------------------------------------
# Quizzes, Attempts & Deterministic Learning Gap Detector
# -----------------------------------------------------------------------------

def get_quiz_by_id(quiz_id: str, subject_id: str) -> Optional[Dict[str, Any]]:
    """Fetch a stored quiz definition with its server-verified questions & answer keys."""
    if not quiz_id:
        return None
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM quizzes WHERE id = ? AND subject_id = ?",
            (quiz_id, subject_id),
        ).fetchone()
    if not row:
        return None
    d = dict(row)
    try:
        d["questions"] = json.loads(d.get("questions_json") or "[]")
    except Exception:
        d["questions"] = []
    return d


def save_quiz(
    subject_id: str,
    topic: str,
    difficulty: str,
    questions: List[Dict[str, Any]],
    is_diagnostic: bool = False,
    source_file: str = "",
    question_style: str = "mixed",
    requested_count: Optional[int] = None,
) -> str:
    init_db()
    quiz_id = f"quiz_{uuid.uuid4().hex[:12]}"
    req_cnt = int(requested_count if requested_count is not None else len(questions))
    clean_style = (question_style or "mixed").strip().lower() or "mixed"
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO quizzes (
                id, subject_id, source_file, topic, difficulty, is_diagnostic,
                question_style, requested_count, questions_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                quiz_id,
                subject_id,
                (source_file or "").strip(),
                topic,
                difficulty,
                1 if is_diagnostic else 0,
                clean_style,
                req_cnt,
                json.dumps(questions),
                utc_now_iso(),
            ),
        )
    return quiz_id


def get_recent_quiz_questions(
    subject_id: str,
    topic: str = "",
    source_file: str = "",
    limit: int = 18,
) -> List[str]:
    """Return distinct recent question stems generated for a subject/topic/document to minimize repeats."""
    init_db()
    clean_doc = (source_file or "").strip()
    clean_topic = (topic or "").strip().lower()
    clauses = ["subject_id = ?"]
    params: List[Any] = [subject_id]
    if clean_doc:
        clauses.append("source_file = ?")
        params.append(clean_doc)
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT topic, questions_json FROM quizzes WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT 12",
            tuple(params),
        ).fetchall()
    seen = set()
    stems: List[str] = []
    for r in rows:
        r_top = (r["topic"] or "").strip().lower()
        if clean_topic and clean_topic not in r_top and r_top not in clean_topic:
            continue
        try:
            qs = json.loads(r["questions_json"] or "[]")
        except Exception:
            qs = []
        for q in qs:
            qt = str(q.get("question") or "").strip()
            if qt and qt.lower() not in seen:
                seen.add(qt.lower())
                stems.append(qt)
                if len(stems) >= limit:
                    return stems
    return stems


class DuplicateQuizAttemptError(ValueError):
    """Raised when the same quiz attempt or submission token is submitted more than once."""

    def __init__(self, message: str, existing_attempt_id: str = "") -> None:
        super().__init__(message)
        self.existing_attempt_id = existing_attempt_id


DEFAULT_MASTERY_CONFIG: Dict[str, Any] = {
    "min_questions_for_evidence": 3,
    "min_questions_for_strong": 5,
    "min_attempts_for_strong": 2,
    "strong_score_threshold": 80.0,
    "strong_recent_threshold": 75.0,
    "improving_score_threshold": 55.0,
    "recent_window": 5,
    "trend_delta_threshold": 10.0,
    "weight_overall": 0.40,
    "weight_recent": 0.40,
    "weight_consistency": 0.20,
    "consistency_attempt_pass_threshold": 60.0,
}


def classify_topic_mastery(
    correct: int,
    total: int,
    history: Optional[List[int]] = None,
    attempt_scores: Optional[List[tuple]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Transparent, configurable evidence-based topic mastery classifier.
    Never marks a topic as Strong / mastered from 1 question or 1 small quiz attempt.
    Returns mastery_status in:
      'Not Assessed' | 'Insufficient Evidence' | 'Needs Revision' | 'Improving' | 'Strong'
    """
    cfg = {**DEFAULT_MASTERY_CONFIG, **(config or {})}
    hist = list(history or [])
    att_list = list(attempt_scores or [])
    if not att_list and total > 0:
        att_list = [(correct, total)]

    if total <= 0:
        return {
            "mastery_status": "Not Assessed",
            "mastery_score": None,
            "is_mastered": False,
            "attempt_count": 0,
            "consistency_pct": None,
            "trend": "no_history",
            "trend_delta": None,
            "evidence_note": "No quiz attempts recorded yet.",
        }

    overall_pct = (correct / total) * 100.0
    win = max(1, int(cfg["recent_window"]))
    recent_slice = hist[-win:] if hist else []
    recent_pct = (sum(recent_slice) / len(recent_slice)) * 100.0 if recent_slice else overall_pct

    attempt_count = len(att_list)
    pass_thresh = float(cfg["consistency_attempt_pass_threshold"])
    passed_attempts = sum(1 for c, t in att_list if t > 0 and ((c / t) * 100.0) >= pass_thresh)
    raw_pass_rate = (passed_attempts / attempt_count) * 100.0 if attempt_count > 0 else 0.0
    min_att_strong = max(1, int(cfg["min_attempts_for_strong"]))
    consistency_pct = round(raw_pass_rate * min(1.0, attempt_count / float(min_att_strong)), 1)

    mastery_score = round(
        float(cfg["weight_overall"]) * overall_pct
        + float(cfg["weight_recent"]) * recent_pct
        + float(cfg["weight_consistency"]) * consistency_pct,
        1,
    )

    if attempt_count >= 2:
        latest_c, latest_t = att_list[-1]
        latest_acc = (latest_c / latest_t) * 100.0 if latest_t > 0 else 0.0
        prev_c = sum(c for c, _ in att_list[:-1])
        prev_t = sum(t for _, t in att_list[:-1])
        prev_acc = (prev_c / prev_t) * 100.0 if prev_t > 0 else latest_acc
        trend_delta = round(latest_acc - prev_acc, 1)
        t_thresh = float(cfg["trend_delta_threshold"])
        if trend_delta >= t_thresh:
            trend = "improving"
        elif trend_delta <= -t_thresh:
            trend = "declining"
        else:
            trend = "stable"
    else:
        trend_delta = None
        trend = "insufficient_data"

    min_q_ev = int(cfg["min_questions_for_evidence"])
    min_q_strong = int(cfg["min_questions_for_strong"])
    strong_score_th = float(cfg["strong_score_threshold"])
    strong_recent_th = float(cfg["strong_recent_threshold"])
    improving_score_th = float(cfg["improving_score_threshold"])

    if total < min_q_ev:
        mastery_status = "Insufficient Evidence"
        is_mastered = False
        evidence_note = (
            f"Only {total} question(s) attempted ({attempt_count} attempt); "
            f"at least {min_q_ev} questions needed to diagnose gaps reliably."
        )
    elif (total < min_q_strong or attempt_count < min_att_strong) and overall_pct >= strong_recent_th:
        mastery_status = "Insufficient Evidence"
        is_mastered = False
        evidence_note = (
            f"{correct}/{total} ({round(overall_pct)}%) over {attempt_count} attempt — "
            f"complete ≥{min_q_strong} questions across ≥{min_att_strong} quiz attempts before marking mastered."
        )
    elif (
        total >= min_q_strong
        and attempt_count >= min_att_strong
        and mastery_score >= strong_score_th
        and recent_pct >= strong_recent_th
    ):
        mastery_status = "Strong"
        is_mastered = True
        evidence_note = (
            f"Confirmed mastery: {correct}/{total} ({round(overall_pct)}%) across {attempt_count} attempts, "
            f"recent {round(recent_pct)}%, weighted score {mastery_score}%."
        )
    elif mastery_score < improving_score_th or recent_pct < 50.0 or (trend == "declining" and recent_pct < 65.0):
        mastery_status = "Needs Revision"
        is_mastered = False
        evidence_note = (
            f"Needs revision: {correct}/{total} ({round(overall_pct)}%) across {attempt_count} attempt(s), "
            f"recent {round(recent_pct)}%."
        )
    else:
        mastery_status = "Improving"
        is_mastered = False
        evidence_note = (
            f"Improving: {correct}/{total} ({round(overall_pct)}%) across {attempt_count} attempt(s), "
            f"recent {round(recent_pct)}% (weighted score {mastery_score}%)."
        )

    return {
        "mastery_status": mastery_status,
        "mastery_score": mastery_score,
        "is_mastered": is_mastered,
        "attempt_count": attempt_count,
        "consistency_pct": consistency_pct,
        "trend": trend,
        "trend_delta": trend_delta,
        "evidence_note": evidence_note,
    }


def _build_topic_recommendation(
    topic_name: str,
    mastery_status: str,
    accuracy_pct: Optional[int],
    trend: str,
    subject_id: str,
    source_file: str = "",
    has_flashcards: bool = False,
    due_flashcards: int = 0,
) -> Dict[str, Any]:
    """Recommend one grounded next learning action based on topic mastery, trend, and available study assets."""
    doc = (source_file or "").strip()
    if mastery_status == "Needs Revision":
        reason = (
            f"Recent performance dropped ({accuracy_pct or 0}% accuracy)."
            if trend == "declining"
            else f"Accuracy on '{topic_name}' is {accuracy_pct or 0}%; revisit core explanations before retesting."
        )
        return {
            "type": "tutor",
            "label": "Understand in AI Tutor",
            "reason": reason,
            "target_screen": "tutor",
            "subject_id": subject_id,
            "document": doc,
            "topic": topic_name,
        }
    if mastery_status == "Improving":
        if due_flashcards > 0 or (has_flashcards and trend != "improving"):
            return {
                "type": "flashcards",
                "label": "Revise Flashcards",
                "reason": f"{due_flashcards or 'Saved'} flashcard(s) available to reinforce '{topic_name}' ({accuracy_pct or 0}% overall).",
                "target_screen": "flashcards",
                "subject_id": subject_id,
                "document": doc,
                "topic": topic_name,
            }
        return {
            "type": "quiz",
            "label": "Take Practice Quiz",
            "reason": f"Build consistency on '{topic_name}' with another practice quiz to reach Strong mastery.",
            "target_screen": "quiz",
            "subject_id": subject_id,
            "document": doc,
            "topic": topic_name,
        }
    if mastery_status == "Insufficient Evidence":
        return {
            "type": "quiz",
            "label": "Take Practice Quiz",
            "reason": f"Too few questions attempted on '{topic_name}'; take a full practice quiz for reliable diagnosis.",
            "target_screen": "quiz",
            "subject_id": subject_id,
            "document": doc,
            "topic": topic_name,
        }
    if mastery_status == "Not Assessed":
        return {
            "type": "quiz",
            "label": "Start Practice Quiz",
            "reason": f"'{topic_name}' has no quiz history yet; complete a baseline quiz first.",
            "target_screen": "quiz",
            "subject_id": subject_id,
            "document": doc,
            "topic": topic_name,
        }
    # Strong / Mastered
    if due_flashcards > 0:
        return {
            "type": "flashcards",
            "label": "Revise Due Flashcards",
            "reason": f"Strong mastery confirmed; {due_flashcards} spaced-repetition card(s) are due to maintain retention.",
            "target_screen": "flashcards",
            "subject_id": subject_id,
            "document": doc,
            "topic": topic_name,
        }
    return {
        "type": "quiz",
        "label": "Practice Refresh",
        "reason": f"Strong mastery confirmed on '{topic_name}' ({accuracy_pct or 0}%).",
        "target_screen": "quiz",
        "subject_id": subject_id,
        "document": doc,
        "topic": topic_name,
    }


def save_quiz_attempt(
    subject_id: str,
    quiz_id: Optional[str],
    topic: str,
    difficulty: str,
    is_diagnostic: bool,
    answers: List[Dict[str, Any]],
    duration_seconds: int = 0,
    student_id: str = DEFAULT_STUDENT_ID,
    source_file: str = "",
    submission_token: str = "",
) -> Dict[str, Any]:
    """
    Save a completed quiz attempt and each individual question attempt atomically.
    Enforces student/subject/document metadata and rejects duplicate submissions of the same attempt.
    """
    init_db()
    attempt_id = f"att_{uuid.uuid4().hex[:12]}"
    created_at = utc_now_iso()
    sid_norm = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_sub_tok = (submission_token or "").strip()[:80]
    clean_diff = (difficulty or "medium").strip().lower() or "medium"
    clean_source_arg = (source_file or "").strip()

    with get_conn() as conn:
        sid = _ensure_student_in_conn(conn, sid_norm)
        clean_quiz_id = (quiz_id or "").strip() or None
        quiz_source_file = ""
        if clean_quiz_id:
            q_row = conn.execute(
                "SELECT source_file FROM quizzes WHERE id = ? AND subject_id = ?",
                (clean_quiz_id, subject_id),
            ).fetchone()
            if not q_row:
                clean_quiz_id = None
            else:
                quiz_source_file = (q_row["source_file"] or "").strip()

        # Duplicate submission guard 1: explicit client submission_token match
        if clean_sub_tok:
            dup_tok = conn.execute(
                "SELECT id FROM quiz_attempts WHERE student_id = ? AND subject_id = ? AND submission_token = ? LIMIT 1",
                (sid, subject_id, clean_sub_tok),
            ).fetchone()
            if dup_tok:
                raise DuplicateQuizAttemptError(
                    "Duplicate submission: this quiz attempt has already been recorded.",
                    existing_attempt_id=dup_tok["id"],
                )

        # Duplicate submission guard 2: same generated quiz_id submitted twice by the same student
        if clean_quiz_id:
            dup_quiz = conn.execute(
                "SELECT id FROM quiz_attempts WHERE student_id = ? AND subject_id = ? AND quiz_id = ? LIMIT 1",
                (sid, subject_id, clean_quiz_id),
            ).fetchone()
            if dup_quiz:
                raise DuplicateQuizAttemptError(
                    "Duplicate submission: this quiz has already been submitted.",
                    existing_attempt_id=dup_quiz["id"],
                )

        total = len(answers)
        score = 0
        incorrect_count = 0
        unanswered_count = 0
        mistakes = []
        unanswered_items = []
        question_review = []
        prepared_q_rows = []
        ans_files = []

        stored_questions: List[Dict[str, Any]] = []
        if clean_quiz_id:
            q_full = conn.execute(
                "SELECT questions_json FROM quizzes WHERE id = ? AND subject_id = ?",
                (clean_quiz_id, subject_id),
            ).fetchone()
            if q_full:
                try:
                    stored_questions = json.loads(q_full["questions_json"] or "[]")
                except Exception:
                    stored_questions = []

        seen_q_indices = set()
        for idx, ans in enumerate(answers):
            if idx in seen_q_indices:
                continue
            seen_q_indices.add(idx)
            sel = ans.get("selected_index")
            try:
                sel_int = int(sel) if sel is not None else -1
            except (TypeError, ValueError):
                sel_int = -1
            if sel_int not in (-1, 0, 1, 2, 3):
                sel_int = -1
            try:
                corr_int = int(ans.get("correct_index", 0))
            except (TypeError, ValueError):
                corr_int = -1
            if corr_int not in (0, 1, 2, 3):
                raise ValueError(f"Invalid correct_index {corr_int!r} at question {idx + 1}; expected 0..3.")
            is_unanswered = sel_int == -1
            is_corr = 1 if (not is_unanswered and sel_int == corr_int) else 0
            if is_corr:
                score += 1
                q_status = "correct"
            elif is_unanswered:
                unanswered_count += 1
                q_status = "unanswered"
            else:
                incorrect_count += 1
                q_status = "incorrect"

            matched_sq = stored_questions[idx] if idx < len(stored_questions) and isinstance(stored_questions[idx], dict) else {}
            raw_opts = ans.get("options") if isinstance(ans.get("options"), list) else matched_sq.get("options")
            clean_opts = [str(o).strip() for o in raw_opts] if isinstance(raw_opts, list) else []
            opts_json = json.dumps(clean_opts, ensure_ascii=False)

            topic_tag = str(ans.get("topic_tag") or topic or "General").strip()
            q_text = str(ans.get("question") or matched_sq.get("question") or "").strip()
            expl = str(ans.get("explanation") or matched_sq.get("explanation") or "").strip()
            src_file = str(ans.get("file") or matched_sq.get("file") or clean_source_arg or quiz_source_file or "").strip()
            if src_file:
                ans_files.append(src_file)
            q_id = str(ans.get("question_id") or f"{clean_quiz_id or attempt_id}_q{idx}").strip()[:80]
            try:
                src_page = int(ans.get("page") or matched_sq.get("page") or 1)
            except (TypeError, ValueError):
                src_page = 1

            prepared_q_rows.append((
                attempt_id,
                sid,
                subject_id,
                clean_quiz_id or "",
                q_id,
                idx,
                q_text,
                topic_tag,
                sel_int,
                corr_int,
                is_corr,
                clean_diff,
                expl,
                src_file,
                src_page,
                opts_json,
                created_at,
            ))
            review_entry = {
                "question_id": q_id,
                "question_index": idx,
                "question": q_text,
                "options": clean_opts,
                "topic_tag": topic_tag,
                "selected_index": sel_int,
                "correct_index": corr_int,
                "is_correct": bool(is_corr),
                "status": q_status,
                "explanation": expl,
                "file": src_file,
                "page": src_page,
            }
            question_review.append(review_entry)
            if q_status == "incorrect":
                mistakes.append(review_entry)
            elif q_status == "unanswered":
                unanswered_items.append(review_entry)

        total = len(prepared_q_rows)
        unique_files = set(ans_files)
        eff_source_file = clean_source_arg or quiz_source_file or (next(iter(unique_files)) if len(unique_files) == 1 else "")

        # Insert parent quiz_attempts BEFORE child question_attempts to satisfy FK
        conn.execute(
            """
            INSERT INTO quiz_attempts (
                id, student_id, subject_id, quiz_id, source_file, topic, difficulty, is_diagnostic,
                score, total, duration_seconds, submission_token, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attempt_id,
                sid,
                subject_id,
                clean_quiz_id,
                eff_source_file,
                topic,
                clean_diff,
                1 if is_diagnostic else 0,
                score,
                total,
                int(duration_seconds or 0),
                clean_sub_tok,
                created_at,
            ),
        )
        conn.executemany(
            """
            INSERT INTO question_attempts (
                attempt_id, student_id, subject_id, quiz_id, question_id,
                question_index, question_text, topic_tag, selected_index, correct_index,
                is_correct, difficulty, explanation, source_file, source_page, options_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            prepared_q_rows,
        )

        answered_count = sum(1 for item in question_review if item.get("status") != "unanswered")
        _record_quiz_activity_in_conn(
            conn,
            sid=sid,
            attempt_id=attempt_id,
            subject_id=subject_id,
            answered_count=answered_count,
            occurred_at=created_at,
        )
        _bump_report_epoch_in_conn(conn, sid)

    return {
        "attempt_id": attempt_id,
        "quiz_id": clean_quiz_id or "",
        "subject_id": subject_id,
        "source_file": eff_source_file,
        "topic": topic,
        "difficulty": clean_diff,
        "is_diagnostic": bool(is_diagnostic),
        "score": score,
        "total": total,
        "correct_count": score,
        "incorrect_count": incorrect_count,
        "unanswered_count": unanswered_count,
        "accuracy_pct": round((score / total) * 100) if total > 0 else 0,
        "mistakes": mistakes,
        "unanswered_items": unanswered_items,
        "question_review": question_review,
        "created_at": created_at,
    }


def get_quiz_attempt_detail(
    attempt_id: str,
    student_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Fetch a completed quiz attempt and full deduplicated per-question review for persistent reload."""
    init_db()
    clean_id = (attempt_id or "").strip()
    if not clean_id:
        return None
    with get_conn() as conn:
        if student_id:
            sid = student_id.strip() or DEFAULT_STUDENT_ID
            att = conn.execute(
                "SELECT * FROM quiz_attempts WHERE id = ? AND student_id = ?",
                (clean_id, sid),
            ).fetchone()
        else:
            att = conn.execute("SELECT * FROM quiz_attempts WHERE id = ?", (clean_id,)).fetchone()
        if not att:
            return None
        att_dict = dict(att)
        q_rows = conn.execute(
            """
            SELECT * FROM question_attempts
            WHERE attempt_id = ?
            ORDER BY question_index ASC, id ASC
            """,
            (clean_id,),
        ).fetchall()
        stored_questions: List[Dict[str, Any]] = []
        if att_dict.get("quiz_id"):
            qz_row = conn.execute("SELECT questions_json FROM quizzes WHERE id = ?", (att_dict["quiz_id"],)).fetchone()
            if qz_row:
                try:
                    stored_questions = json.loads(qz_row["questions_json"] or "[]")
                except Exception:
                    stored_questions = []

    seen_indices = set()
    question_review = []
    mistakes = []
    unanswered_items = []
    correct_count = 0
    incorrect_count = 0
    unanswered_count = 0

    for row in q_rows:
        r = dict(row)
        q_idx = int(r.get("question_index") or 0)
        if q_idx in seen_indices:
            continue
        seen_indices.add(q_idx)
        sel_int = int(r["selected_index"]) if r.get("selected_index") is not None else -1
        corr_int = int(r.get("correct_index") or 0)
        is_unans = sel_int == -1
        is_corr = (not is_unans) and (sel_int == corr_int or int(r.get("is_correct") or 0) == 1)
        if is_corr:
            correct_count += 1
            q_status = "correct"
        elif is_unans:
            unanswered_count += 1
            q_status = "unanswered"
        else:
            incorrect_count += 1
            q_status = "incorrect"

        opts: List[str] = []
        try:
            parsed_opts = json.loads(r.get("options_json") or "[]")
            if isinstance(parsed_opts, list):
                opts = [str(o) for o in parsed_opts]
        except Exception:
            opts = []
        if not opts and q_idx < len(stored_questions) and isinstance(stored_questions[q_idx], dict):
            opts = [str(o) for o in (stored_questions[q_idx].get("options") or [])]

        entry = {
            "question_id": r.get("question_id") or f"{clean_id}_q{q_idx}",
            "question_index": q_idx,
            "question": r.get("question_text") or "",
            "options": opts,
            "topic_tag": r.get("topic_tag") or att_dict.get("topic") or "General",
            "selected_index": sel_int,
            "correct_index": corr_int,
            "is_correct": bool(is_corr),
            "status": q_status,
            "explanation": r.get("explanation") or "",
            "file": r.get("source_file") or att_dict.get("source_file") or "",
            "page": int(r.get("source_page") or 1),
        }
        question_review.append(entry)
        if q_status == "incorrect":
            mistakes.append(entry)
        elif q_status == "unanswered":
            unanswered_items.append(entry)

    total = len(question_review) if question_review else int(att_dict.get("total") or 0)
    score = int(att_dict.get("score") if att_dict.get("score") is not None else correct_count)
    return {
        "attempt_id": att_dict["id"],
        "quiz_id": att_dict.get("quiz_id") or "",
        "subject_id": att_dict["subject_id"],
        "student_id": att_dict["student_id"],
        "source_file": att_dict.get("source_file") or "",
        "topic": att_dict.get("topic") or "General",
        "difficulty": att_dict.get("difficulty") or "medium",
        "is_diagnostic": bool(att_dict.get("is_diagnostic")),
        "score": score,
        "total": total,
        "correct_count": score,
        "incorrect_count": incorrect_count,
        "unanswered_count": unanswered_count,
        "accuracy_pct": round((score / total) * 100) if total > 0 else 0,
        "mistakes": mistakes,
        "unanswered_items": unanswered_items,
        "question_review": question_review,
        "duration_seconds": int(att_dict.get("duration_seconds") or 0),
        "created_at": att_dict.get("created_at") or "",
    }


def get_quiz_attempts(
    subject_id: str,
    limit: int = 50,
    student_id: Optional[str] = None,
    source_file: str = "",
) -> List[Dict[str, Any]]:
    init_db()
    clean_file = (source_file or "").strip()
    archived_files = get_archived_document_names(subject_id, student_id=student_id)
    if clean_file and clean_file in archived_files:
        return []
    clauses = ["qa_att.subject_id = ?"]
    params: List[Any] = [subject_id]
    if student_id:
        clauses.append("qa_att.student_id = ?")
        params.append(student_id.strip() or DEFAULT_STUDENT_ID)
    if clean_file:
        clauses.append("qa_att.source_file = ?")
        params.append(clean_file)
    elif archived_files:
        placeholders = ",".join("?" for _ in archived_files)
        clauses.append(f"COALESCE(qa_att.source_file, '') NOT IN ({placeholders})")
        params.extend(sorted(archived_files))
    params.append(max(1, int(limit or 50)))
    sql = f"""
        SELECT qa_att.*,
               COALESCE(s.name, qa_att.subject_id) AS subject_name,
               COALESCE((SELECT COUNT(*) FROM question_attempts q WHERE q.attempt_id = qa_att.id AND q.is_correct = 1), qa_att.score) AS correct_count,
               COALESCE((SELECT COUNT(*) FROM question_attempts q WHERE q.attempt_id = qa_att.id AND q.is_correct = 0 AND q.selected_index IS NOT NULL AND q.selected_index >= 0), 0) AS incorrect_count,
               COALESCE((SELECT COUNT(*) FROM question_attempts q WHERE q.attempt_id = qa_att.id AND (q.selected_index IS NULL OR q.selected_index < 0)), 0) AS unanswered_count
        FROM quiz_attempts qa_att
        LEFT JOIN subjects s ON qa_att.subject_id = s.id
        WHERE {' AND '.join(clauses)}
        ORDER BY qa_att.created_at DESC, qa_att.rowid DESC
        LIMIT ?
    """
    with get_conn() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            total = int(d.get("total") or 0)
            score = int(d.get("score") or 0)
            corr = int(d.get("correct_count") if d.get("correct_count") is not None else score)
            inc = int(d.get("incorrect_count") or 0)
            unans = int(d.get("unanswered_count") or 0)
            if corr + inc + unans == 0 and total > 0:
                corr = score
                inc = max(0, total - score)
            d["correct_count"] = corr
            d["incorrect_count"] = inc
            d["unanswered_count"] = unans
            d["accuracy_pct"] = round((score / total) * 100) if total > 0 else 0
            d["is_diagnostic"] = bool(int(d.get("is_diagnostic") or 0))
            out.append(d)
        return out


def delete_quiz_attempt(
    attempt_id: str,
    student_id: str,
) -> Dict[str, Any]:
    """
    Atomically delete one owned quiz attempt and its child question_attempts inside a SQLite
    transaction without touching documents, profiles, flashcards, or study plans.
    Handles missing/already-deleted and unauthorized IDs cleanly.
    """
    init_db()
    clean_id = (attempt_id or "").strip()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    if not clean_id:
        return {"ok": False, "status": "not_found", "deleted": False, "already_deleted": True}

    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, student_id, subject_id, source_file, topic FROM quiz_attempts WHERE id = ?",
            (clean_id,),
        ).fetchone()
        if not row:
            return {"ok": False, "status": "not_found", "deleted": False, "already_deleted": True}
        owner = (row["student_id"] or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
        if owner != sid:
            return {"ok": False, "status": "forbidden", "deleted": False, "already_deleted": False}

        q_del = conn.execute(
            "DELETE FROM question_attempts WHERE attempt_id = ?",
            (clean_id,),
        ).rowcount
        att_del = conn.execute(
            "DELETE FROM quiz_attempts WHERE id = ? AND student_id = ?",
            (clean_id, sid),
        ).rowcount
        if att_del > 0:
            conn.execute(
                "DELETE FROM study_activity_events WHERE student_id = ? AND source_table = 'quiz_attempts' AND source_id = ?",
                (sid, clean_id),
            )
            _bump_report_epoch_in_conn(conn, sid)
        return {
            "ok": att_del > 0,
            "status": "deleted" if att_del > 0 else "not_found",
            "deleted": att_del > 0,
            "already_deleted": att_del == 0,
            "attempt_id": clean_id,
            "subject_id": row["subject_id"],
            "source_file": (row["source_file"] or "").strip(),
            "topic": row["topic"] or "",
            "deleted_questions_count": int(q_del or 0),
        }


def clear_quiz_history(
    student_id: str,
    subject_id: Optional[str] = None,
    source_file: str = "",
) -> Dict[str, Any]:
    """
    Atomically delete quiz attempts and child question_attempts owned by `student_id`
    (optionally scoped to `subject_id` and `source_file`) while leaving documents, profiles,
    flashcards, and study plans intact.
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_sub = (subject_id or "").strip()
    clean_doc = (source_file or "").strip()

    clauses = ["student_id = ?"]
    params: List[Any] = [sid]
    if clean_sub:
        clauses.append("subject_id = ?")
        params.append(clean_sub)
    if clean_doc:
        clauses.append("source_file = ?")
        params.append(clean_doc)
    where_sql = " AND ".join(clauses)

    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT id FROM quiz_attempts WHERE {where_sql}",
            tuple(params),
        ).fetchall()
        att_ids = [r["id"] for r in rows]
        if not att_ids:
            return {
                "ok": True,
                "deleted_attempts": 0,
                "deleted_questions": 0,
                "already_empty": True,
            }
        placeholders = ",".join("?" for _ in att_ids)
        q_del = conn.execute(
            f"DELETE FROM question_attempts WHERE attempt_id IN ({placeholders})",
            tuple(att_ids),
        ).rowcount
        a_del = conn.execute(
            f"DELETE FROM quiz_attempts WHERE id IN ({placeholders}) AND student_id = ?",
            tuple(att_ids) + (sid,),
        ).rowcount
        conn.execute(
            f"DELETE FROM study_activity_events WHERE student_id = ? AND source_table = 'quiz_attempts' AND source_id IN ({placeholders})",
            (sid,) + tuple(att_ids),
        )
        _bump_report_epoch_in_conn(conn, sid)
        return {
            "ok": True,
            "deleted_attempts": int(a_del or 0),
            "deleted_questions": int(q_del or 0),
            "already_empty": False,
        }


def _normalize_outline_topic_key(title: str) -> str:
    """Normalize apostrophes, punctuation, hyphens, and whitespace for outline duplicate detection."""
    cleaned = re.sub(r"[\u2018\u2019'`]", "", (title or "").lower())
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def classify_topic_status(correct: int, total: int) -> str:
    """
    Visible, deterministic topic classification rule:
    - Not assessed: 0 attempts
    - Strong: accuracy >= 75%
    - Improving: 50% <= accuracy < 75%
    - Needs attention: accuracy < 50%
    """
    if total <= 0:
        return "Not assessed"
    acc = (correct / total) * 100.0
    if acc >= 75.0:
        return "Strong"
    if acc >= 50.0:
        return "Improving"
    return "Needs attention"


def compute_topic_stats(
    subject_id: str,
    outline: List[Dict[str, Any]],
    source_file: str = "",
    student_id: Optional[str] = None,
    mastery_config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Aggregate per-topic quiz performance against outline/syllabus topics with strict student & document
    isolation, repeated-attempt tracking, configurable mastery classification, trend, and recommendations.
    """
    init_db()
    clean_file = (source_file or "").strip()
    now_iso = utc_now_iso()

    with get_conn() as conn:
        subj_row = conn.execute("SELECT name, student_id FROM subjects WHERE id = ?", (subject_id,)).fetchone()
        subject_name = (subj_row["name"] if subj_row else "") or subject_id
        if not student_id:
            sid = (subj_row["student_id"] if subj_row else DEFAULT_STUDENT_ID) or DEFAULT_STUDENT_ID
        else:
            sid = student_id.strip() or DEFAULT_STUDENT_ID

        arch_rows = conn.execute(
            "SELECT filename FROM documents WHERE subject_id = ? AND COALESCE(is_archived, 0) = 1",
            (subject_id,),
        ).fetchall()
        archived_files = {r["filename"] for r in arch_rows if r["filename"]}
        if clean_file and clean_file in archived_files:
            return []

        active_rows = conn.execute(
            "SELECT filename AS fn FROM documents WHERE subject_id = ? AND COALESCE(is_archived, 0) = 0 UNION SELECT DISTINCT file AS fn FROM chunks WHERE subject_id = ?",
            (subject_id, subject_id),
        ).fetchall()
        active_files = {r["fn"] for r in active_rows if r["fn"]} - archived_files
        q_rows = conn.execute(
            """
            SELECT qa.attempt_id, qa.topic_tag, qa.is_correct, qa.source_file,
                   COALESCE(NULLIF(qa.created_at, ''), qz.created_at, '') AS eff_date
            FROM question_attempts qa
            LEFT JOIN quiz_attempts qz ON qa.attempt_id = qz.id
            WHERE qa.subject_id = ?
              AND COALESCE(NULLIF(qa.student_id, ''), qz.student_id, 'local-student') = ?
            ORDER BY eff_date ASC, qa.id ASC
            """,
            (subject_id, sid),
        ).fetchall()

        fc_rows = conn.execute(
            """
            SELECT topic, source_file, due_at
            FROM flashcard_reviews
            WHERE subject_id = ? AND student_id = ?
            """,
            (subject_id, sid),
        ).fetchall()

    studied_set = get_studied_topics_set(subject_id, student_id=sid)

    fc_by_key: Dict[tuple, Dict[str, int]] = {}
    for fc in fc_rows:
        fc_src = (fc["source_file"] or "").strip()
        if fc_src in archived_files:
            continue
        if clean_file and fc_src != clean_file:
            continue
        elif not clean_file and active_files and fc_src and fc_src not in active_files:
            continue
        fc_top = _normalize_flashcard_topic_key(fc["topic"] or "")
        for key_tuple in ((fc_top, fc_src), (fc_top, "")):
            slot = fc_by_key.setdefault(key_tuple, {"total": 0, "due": 0})
            slot["total"] += 1
            if not fc["due_at"] or fc["due_at"] <= now_iso:
                slot["due"] += 1

    counts: Dict[tuple, Dict[str, Any]] = {}
    for row in q_rows:
        row_file = (row["source_file"] or "").strip()
        if row_file in archived_files:
            continue
        if clean_file:
            if row_file != clean_file:
                continue
        elif active_files and row_file and row_file not in active_files:
            # Exclude orphaned attempts from deleted/archived documents (e.g. removed JAVA_Module_1.pdf)
            continue
        tag = (row["topic_tag"] or "General").strip()
        key = (_normalize_outline_topic_key(tag) or tag.lower(), row_file.lower())
        if key not in counts:
            counts[key] = {
                "topic": tag,
                "file": row_file,
                "correct": 0,
                "total": 0,
                "history": [],
                "attempt_buckets": {},
                "attempt_order": [],
                "last_revision_date": "",
            }
        bucket = counts[key]
        bucket["total"] += 1
        is_c = int(row["is_correct"] or 0)
        bucket["correct"] += is_c
        bucket["history"].append(is_c)
        att_id = row["attempt_id"] or f"row_{bucket['total']}"
        if att_id not in bucket["attempt_buckets"]:
            bucket["attempt_buckets"][att_id] = [0, 0]
            bucket["attempt_order"].append(att_id)
        bucket["attempt_buckets"][att_id][0] += is_c
        bucket["attempt_buckets"][att_id][1] += 1
        if row["eff_date"] and row["eff_date"] > bucket["last_revision_date"]:
            bucket["last_revision_date"] = row["eff_date"]

    # Map each unique normalized (outline title, file) cleanly so duplicates within one PDF merge
    # while identical topic titles across two different PDFs stay isolated
    outline_entries = []
    seen_outline_keys = set()
    outline_titles_count: Dict[str, int] = {}
    for item in outline:
        f_key = (item.get("file") or "").strip()
        if f_key in archived_files:
            continue
        if clean_file and f_key and f_key != clean_file:
            continue
        title = (item.get("title") or item.get("topic") or "").strip()
        if not title:
            continue
        norm_title = _normalize_outline_topic_key(title) or title.lower()
        o_key = (norm_title, f_key.lower())
        if o_key in seen_outline_keys:
            continue
        seen_outline_keys.add(o_key)
        outline_entries.append((norm_title, f_key, title, item))
        outline_titles_count[norm_title] = outline_titles_count.get(norm_title, 0) + 1

    assigned_buckets: Dict[tuple, List[Dict[str, Any]]] = {(t_key, f_key.lower()): [] for t_key, f_key, _, _ in outline_entries}
    matched_keys = set()

    for (k_title, k_file_lower), data in counts.items():
        # Exact (normalized_title, file) match first
        if (k_title, k_file_lower) in assigned_buckets:
            assigned_buckets[(k_title, k_file_lower)].append(data)
            matched_keys.add((k_title, k_file_lower))
            continue

        # Score candidate outline entries matching the same file (or any entry if k_file_lower is empty)
        best_o_key = None
        best_score = 0.0
        k_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", k_title)}
        for t_key, f_key, _, _ in outline_entries:
            f_lower = f_key.lower()
            if k_file_lower and f_lower and k_file_lower != f_lower:
                continue
            score = 0.0
            if k_title == t_key:
                score = 1.0
            else:
                if len(k_title) >= 4 and len(t_key) >= 4:
                    if k_title in t_key:
                        score = max(score, 0.75 * (len(k_title) / len(t_key)))
                    elif t_key in k_title:
                        score = max(score, 0.75 * (len(t_key) / len(k_title)))
                t_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", t_key)}
                if k_tokens and t_tokens:
                    jac = len(k_tokens & t_tokens) / len(k_tokens | t_tokens)
                    score = max(score, jac)
            if score > best_score:
                best_score = score
                best_o_key = (t_key, f_lower)

        if best_o_key and best_score >= 0.45:
            assigned_buckets[best_o_key].append(data)
            matched_keys.add((k_title, k_file_lower))

    def _is_topic_studied(t_key: str) -> bool:
        if t_key in studied_set:
            return True
        t_toks = {w for w in re.findall(r"[a-z0-9]{3,}", t_key)}
        for s in studied_set:
            if s == t_key or (len(s) >= 5 and len(t_key) >= 5 and (s in t_key or t_key in s)):
                return True
            s_toks = {w for w in re.findall(r"[a-z0-9]{3,}", s)}
            if t_toks and s_toks and (len(t_toks & s_toks) / len(t_toks | s_toks)) >= 0.6:
                return True
        return False

    def _build_stat_entry(title: str, item_meta: Dict[str, Any], buckets: List[Dict[str, Any]]) -> Dict[str, Any]:
        correct = 0
        total = 0
        recent_hist: List[int] = []
        attempt_agg: Dict[str, List[int]] = {}
        attempt_ord: List[str] = []
        last_rev = ""
        item_file = (item_meta.get("file") or "").strip()

        for data in buckets:
            correct += data["correct"]
            total += data["total"]
            recent_hist.extend(data["history"])
            if not item_file and data.get("file"):
                item_file = data["file"]
            for aid in data["attempt_order"]:
                c_a, t_a = data["attempt_buckets"][aid]
                if aid not in attempt_agg:
                    attempt_agg[aid] = [0, 0]
                    attempt_ord.append(aid)
                attempt_agg[aid][0] += c_a
                attempt_agg[aid][1] += t_a
            if data["last_revision_date"] > last_rev:
                last_rev = data["last_revision_date"]

        att_scores = [(attempt_agg[aid][0], attempt_agg[aid][1]) for aid in attempt_ord]
        acc = round((correct / total) * 100) if total > 0 else None
        recent_slice = recent_hist[-5:]
        recent_acc = round((sum(recent_slice) / len(recent_slice)) * 100) if recent_slice else None
        legacy_status = classify_topic_status(correct, total)
        mastery_info = classify_topic_mastery(
            correct,
            total,
            history=recent_hist,
            attempt_scores=att_scores,
            config=mastery_config,
        )

        fc_norm = _normalize_flashcard_topic_key(title)
        fc_meta = fc_by_key.get((fc_norm, item_file)) or fc_by_key.get((fc_norm, "")) or {"total": 0, "due": 0}
        rec_action = _build_topic_recommendation(
            topic_name=title,
            mastery_status=mastery_info["mastery_status"],
            accuracy_pct=acc,
            trend=mastery_info["trend"],
            subject_id=subject_id,
            source_file=item_file or clean_file,
            has_flashcards=fc_meta["total"] > 0,
            due_flashcards=fc_meta["due"],
        )

        is_studied = _is_topic_studied(title.lower()) or (total > 0)
        return {
            "id": item_meta.get("id") or normalize_topic_id(subject_id, title, item_file, item_meta.get("page", 1)),
            "subject_id": subject_id,
            "subject_name": subject_name,
            "topic": title,
            "module_title": item_meta.get("module_title", ""),
            "file": item_file,
            "page": item_meta.get("page", 1),
            "correct": correct,
            "total": total,
            "accuracy_pct": acc,
            "recent_accuracy_pct": recent_acc,
            "last_revision_date": last_rev,
            "studied": is_studied,
            "status": legacy_status,
            "mastery_status": mastery_info["mastery_status"],
            "mastery_score": mastery_info["mastery_score"],
            "is_mastered": mastery_info["is_mastered"],
            "attempt_count": mastery_info["attempt_count"],
            "consistency_pct": mastery_info["consistency_pct"],
            "trend": mastery_info["trend"],
            "trend_delta": mastery_info["trend_delta"],
            "evidence_note": mastery_info["evidence_note"],
            "flashcards_count": fc_meta["total"],
            "due_flashcards_count": fc_meta["due"],
            "recommended_action": rec_action,
        }

    stats = []
    for t_key, f_key, title, item in outline_entries:
        stats.append(_build_stat_entry(title, item, assigned_buckets.get((t_key, f_key.lower()), [])))

    # Include any assessed topic tags not directly matching an outline title
    for (k_title, k_file_lower), data in counts.items():
        if (k_title, k_file_lower) not in matched_keys:
            stats.append(_build_stat_entry(data["topic"], {"file": data.get("file", ""), "page": 1}, [data]))

    return stats


# -----------------------------------------------------------------------------
# Dynamic Study Plans & Task Persistence
# -----------------------------------------------------------------------------

def _normalize_study_task_row(row: Any) -> Dict[str, Any]:
    """Normalize a study_tasks SQLite row with consistent Phase 3 fields."""
    d = dict(row)
    hrs = float(d.get("hours") or 0.5)
    dur_min = d.get("duration_minutes")
    if dur_min is None or int(dur_min or 0) <= 0:
        dur_min = max(15, int(round(hrs * 60)))
    d["duration_minutes"] = int(dur_min)
    d["hours"] = round(hrs, 2) if hrs > 0 else round(int(dur_min) / 60.0, 2)
    d["planned_date"] = d.get("scheduled_date") or ""
    d["source_file"] = d.get("source_file") or d.get("subtopic") or ""
    d["activity_type"] = d.get("activity_type") or "revision"
    d["priority"] = int(d.get("priority") or 3)
    d["priority_tier"] = d.get("priority_tier") or "Not Assessed"
    d["manually_edited"] = int(d.get("manually_edited") or 0)
    d["subject_name"] = d.get("subject_name") or d.get("subject_id") or ""
    return d


def _hydrate_study_plan(conn: sqlite3.Connection, plan_row: Any) -> Dict[str, Any]:
    """Hydrate a study_plans row with normalized tasks, counts, and parsed JSON metadata."""
    p_dict = dict(plan_row)
    try:
        p_dict["assumptions"] = json.loads(p_dict.get("assumptions_json") or "{}")
    except Exception:
        p_dict["assumptions"] = {}
    try:
        p_dict["deferred_topics"] = json.loads(p_dict.get("deferred_json") or "[]")
    except Exception:
        p_dict["deferred_topics"] = []

    p_dict["is_starter_plan"] = bool(int(p_dict.get("is_starter_plan") or 0))
    p_dict["adaptation_needed"] = bool(int(p_dict.get("adaptation_needed") or 0))
    p_dict["adaptation_reason"] = p_dict.get("adaptation_reason") or ""
    p_dict["scope_mode"] = p_dict.get("scope_mode") or "subject"
    p_dict["scope_document"] = p_dict.get("scope_document") or ""

    rows = conn.execute(
        """
        SELECT * FROM study_tasks
        WHERE plan_id = ?
        ORDER BY COALESCE(scheduled_date, '') ASC, day ASC, priority ASC, id ASC
        """,
        (plan_row["id"],),
    ).fetchall()
    tasks = [_normalize_study_task_row(r) for r in rows]
    p_dict["tasks"] = tasks

    today_iso = datetime.date.today().isoformat()
    today_tasks = [t for t in tasks if (t.get("scheduled_date") or "")[:10] == today_iso]
    budget_min = int((p_dict["assumptions"] or {}).get("daily_minutes_budget") or round(float(p_dict.get("hours_per_day") or 2.0) * 60))
    p_dict["daily_minutes_budget"] = budget_min
    p_dict["today_summary"] = {
        "date": today_iso,
        "available_minutes": budget_min,
        "planned_minutes": sum(t["duration_minutes"] for t in today_tasks if t["status"] != "skipped"),
        "completed_minutes": sum(t["duration_minutes"] for t in today_tasks if t["status"] == "completed"),
        "total_tasks": len(today_tasks),
        "completed_count": sum(1 for t in today_tasks if t["status"] == "completed"),
        "pending_count": sum(1 for t in today_tasks if t["status"] in ("pending", "rescheduled")),
        "skipped_count": sum(1 for t in today_tasks if t["status"] == "skipped"),
    }
    p_dict["summary_counts"] = {
        "total": len(tasks),
        "completed": sum(1 for t in tasks if t["status"] == "completed"),
        "pending": sum(1 for t in tasks if t["status"] in ("pending", "rescheduled")),
        "skipped": sum(1 for t in tasks if t["status"] == "skipped"),
        "missed": sum(1 for t in tasks if t["status"] == "missed"),
    }
    return p_dict


def save_approved_study_plan(
    subject_id: str,
    exam_date: Optional[str],
    days: int,
    hours_per_day: float,
    tasks: List[Dict[str, Any]],
    assumptions: Optional[Dict[str, Any]] = None,
    student_id: Optional[str] = None,
    scope_mode: str = "subject",
    scope_document: str = "",
    is_starter_plan: bool = False,
    deferred_topics: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Archive matching prior active plans and atomically persist the approved plan + deduplicated tasks."""
    init_db()
    plan_id = f"plan_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    today = datetime.date.today()
    clean_scope = "all" if str(scope_mode or "").strip().lower() == "all" else "subject"

    with get_conn() as conn:
        if student_id:
            sid = student_id.strip() or DEFAULT_STUDENT_ID
        else:
            srow = conn.execute("SELECT student_id FROM subjects WHERE id = ?", (subject_id,)).fetchone()
            sid = (srow["student_id"] if srow else DEFAULT_STUDENT_ID) or DEFAULT_STUDENT_ID
        _ensure_student_in_conn(conn, sid)

        if clean_scope == "all":
            conn.execute(
                "UPDATE study_plans SET status = 'archived', updated_at = ? WHERE student_id = ? AND status = 'active'",
                (now, sid),
            )
        else:
            conn.execute(
                """
                UPDATE study_plans
                SET status = 'archived', updated_at = ?
                WHERE student_id = ? AND status = 'active' AND (subject_id = ? OR COALESCE(scope_mode, 'subject') = 'all')
                """,
                (now, sid, subject_id),
            )

        conn.execute(
            """
            INSERT INTO study_plans (
                id, student_id, subject_id, exam_date, days, hours_per_day, status,
                scope_mode, scope_document, is_starter_plan, adaptation_needed, adaptation_reason,
                deferred_json, assumptions_json, created_at, approved_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, 0, '', ?, ?, ?, ?, ?)
            """,
            (
                plan_id,
                sid,
                subject_id,
                exam_date or "",
                int(days),
                float(hours_per_day),
                clean_scope,
                (scope_document or "").strip(),
                1 if is_starter_plan else 0,
                json.dumps(deferred_topics or []),
                json.dumps(assumptions or {}),
                now,
                now,
                now,
            ),
        )

        # Map subject names cleanly for tasks
        sub_name_rows = conn.execute(
            "SELECT id, name FROM subjects WHERE student_id = ?",
            (sid,),
        ).fetchall()
        sub_names = {r["id"]: (r["name"] or r["id"]) for r in sub_name_rows}

        seen_keys = set()
        for idx, t in enumerate(tasks):
            day_num = int(t.get("day", idx + 1) or (idx + 1))
            sched_date = str(
                t.get("scheduled_date")
                or t.get("planned_date")
                or (today + datetime.timedelta(days=day_num - 1)).isoformat()
            )[:10]
            task_sub_id = str(t.get("subject_id") or subject_id).strip() or subject_id
            if task_sub_id not in sub_names:
                task_sub_id = subject_id
            task_sub_name = str(t.get("subject_name") or sub_names.get(task_sub_id) or task_sub_id)
            topic_str = str(t.get("topic", "Subject Study")).strip() or "Subject Study"
            src_file = str(t.get("source_file") or t.get("subtopic") or "").strip()
            act_type = str(t.get("activity_type") or "revision").strip().lower()
            if act_type not in planner_engine.ALLOWED_ACTIVITIES:
                act_type = "revision"

            dedup_key = (sched_date, task_sub_id, topic_str.lower(), act_type)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            raw_dur = t.get("duration_minutes")
            if raw_dur is not None:
                dur_min = max(15, int(raw_dur))
                hrs = round(dur_min / 60.0, 2)
            else:
                hrs = float(t.get("hours", hours_per_day))
                dur_min = max(15, int(round(hrs * 60)))

            conn.execute(
                """
                INSERT INTO study_tasks (
                    plan_id, student_id, subject_id, subject_name, day, scheduled_date,
                    original_scheduled_date, topic, subtopic, source_file, activity_type,
                    duration_minutes, hours, priority, priority_tier, active_recall_task,
                    recall_question, status, priority_reason, manually_edited, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan_id,
                    sid,
                    task_sub_id,
                    task_sub_name,
                    day_num,
                    sched_date,
                    str(t.get("original_scheduled_date") or sched_date)[:10],
                    topic_str,
                    str(t.get("subtopic", src_file)),
                    src_file,
                    act_type,
                    dur_min,
                    hrs,
                    int(t.get("priority") or 3),
                    str(t.get("priority_tier") or "Not Assessed"),
                    str(t.get("active_recall_task", "")),
                    str(t.get("recall_question", "")),
                    str(t.get("status", "pending")),
                    str(t.get("priority_reason", "")),
                    int(t.get("manually_edited") or 0),
                    now,
                    now,
                ),
            )
        _bump_report_epoch_in_conn(conn, sid)

    return get_active_study_plan(subject_id, student_id=sid, include_all_scope=True)


def get_active_study_plan(
    subject_id: str,
    student_id: Optional[str] = None,
    include_all_scope: bool = True,
) -> Optional[Dict[str, Any]]:
    init_db()
    with get_conn() as conn:
        if student_id:
            sid = student_id.strip() or DEFAULT_STUDENT_ID
            if include_all_scope and subject_id:
                plan = conn.execute(
                    """
                    SELECT * FROM study_plans
                    WHERE student_id = ? AND status = 'active'
                      AND (subject_id = ? OR COALESCE(scope_mode, 'subject') = 'all')
                    ORDER BY approved_at DESC LIMIT 1
                    """,
                    (sid, subject_id),
                ).fetchone()
            elif include_all_scope:
                plan = conn.execute(
                    "SELECT * FROM study_plans WHERE student_id = ? AND status = 'active' ORDER BY approved_at DESC LIMIT 1",
                    (sid,),
                ).fetchone()
            else:
                plan = conn.execute(
                    "SELECT * FROM study_plans WHERE student_id = ? AND subject_id = ? AND status = 'active' ORDER BY approved_at DESC LIMIT 1",
                    (sid, subject_id),
                ).fetchone()
        else:
            plan = conn.execute(
                "SELECT * FROM study_plans WHERE subject_id = ? AND status = 'active' ORDER BY approved_at DESC LIMIT 1",
                (subject_id,),
            ).fetchone()
        if not plan:
            return None
        return _hydrate_study_plan(conn, plan)


def get_recent_student_task_signals(student_id: str, days_back: int = 7) -> List[Dict[str, Any]]:
    """Fetch recent study_tasks status history for a student so replanning respects recent completions/skips."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    cutoff = (datetime.date.today() - datetime.timedelta(days=days_back)).isoformat()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT st.id, st.subject_id, st.topic, st.status, st.scheduled_date, st.skipped_at, st.completed_at
            FROM study_tasks st
            JOIN study_plans sp ON st.plan_id = sp.id
            WHERE sp.student_id = ?
              AND COALESCE(st.scheduled_date, '') >= ?
              AND st.status IN ('completed', 'skipped', 'missed')
            ORDER BY st.updated_at DESC, st.id DESC
            """,
            (sid, cutoff),
        ).fetchall()
        return [dict(r) for r in rows]


def mark_study_plan_adaptation_needed(
    student_id: str,
    reason: str,
    subject_id: Optional[str] = None,
) -> int:
    """Flag active plan(s) for student_id so UI prompts optional future-plan adaptation without silent overwrite."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    now = utc_now_iso()
    with get_conn() as conn:
        if subject_id:
            cur = conn.execute(
                """
                UPDATE study_plans
                SET adaptation_needed = 1, adaptation_reason = ?, updated_at = ?
                WHERE student_id = ? AND status = 'active'
                  AND (subject_id = ? OR COALESCE(scope_mode, 'subject') = 'all')
                """,
                (reason, now, sid, subject_id),
            )
        else:
            cur = conn.execute(
                """
                UPDATE study_plans
                SET adaptation_needed = 1, adaptation_reason = ?, updated_at = ?
                WHERE student_id = ? AND status = 'active'
                """,
                (reason, now, sid),
            )
        return int(cur.rowcount or 0)


def update_study_task(
    task_id: int,
    status: Optional[str] = None,
    topic: Optional[str] = None,
    subtopic: Optional[str] = None,
    hours: Optional[float] = None,
    duration_minutes: Optional[int] = None,
    scheduled_date: Optional[str] = None,
    activity_type: Optional[str] = None,
    mark_manual: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    init_db()
    now = utc_now_iso()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM study_tasks WHERE id = ?", (task_id,)).fetchone()
        if not row:
            return None
        row_d = dict(row)
        allowed_statuses = ("pending", "completed", "skipped", "missed", "rescheduled")
        new_status = status if status in allowed_statuses else row_d["status"]
        completed_at = now if new_status == "completed" else (None if new_status in ("pending", "missed", "skipped") else row_d.get("completed_at"))
        skipped_at = now if new_status == "skipped" else (None if new_status in ("pending", "completed") else row_d.get("skipped_at"))

        if duration_minutes is not None:
            new_dur = max(15, min(960, int(duration_minutes)))
            new_hours = round(new_dur / 60.0, 2)
        elif hours is not None:
            new_hours = max(0.25, min(16.0, float(hours)))
            new_dur = max(15, int(round(new_hours * 60)))
        else:
            new_hours = float(row_d.get("hours") or 1.0)
            new_dur = int(row_d.get("duration_minutes") or max(15, int(round(new_hours * 60))))

        new_sched = str(row_d.get("scheduled_date") or "")
        new_day = int(row_d.get("day") or 1)
        if scheduled_date is not None and str(scheduled_date).strip():
            parsed_d = planner_engine.parse_iso_date(scheduled_date)
            if parsed_d is not None:
                new_sched = parsed_d.isoformat()
                # Recompute day relative to plan min task date or today
                plan_row = conn.execute("SELECT created_at FROM study_plans WHERE id = ?", (row_d["plan_id"],)).fetchone()
                anchor_d = planner_engine.parse_iso_date((plan_row["created_at"] if plan_row else "")[:10]) or datetime.date.today()
                new_day = max(1, (parsed_d - anchor_d).days + 1)

        new_act = str(row_d.get("activity_type") or "revision")
        if activity_type is not None and str(activity_type).strip().lower() in planner_engine.ALLOWED_ACTIVITIES:
            new_act = str(activity_type).strip().lower()

        fields_edited = any(
            v is not None for v in (topic, subtopic, hours, duration_minutes, scheduled_date, activity_type)
        )
        new_manual = int(row_d.get("manually_edited") or 0)
        if mark_manual is True or (mark_manual is None and fields_edited):
            new_manual = 1

        new_topic = topic.strip() if isinstance(topic, str) and topic.strip() else row_d["topic"]
        new_subtopic = subtopic if subtopic is not None else row_d["subtopic"]

        orig_sched = str(row_d.get("original_scheduled_date") or row_d.get("scheduled_date") or "")[:10]
        conn.execute(
            """
            UPDATE study_tasks
            SET status = ?, topic = ?, subtopic = ?, hours = ?, duration_minutes = ?,
                scheduled_date = ?, original_scheduled_date = ?, day = ?, activity_type = ?, manually_edited = ?,
                completed_at = ?, skipped_at = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                new_status,
                new_topic,
                new_subtopic,
                new_hours,
                new_dur,
                new_sched,
                orig_sched,
                new_day,
                new_act,
                new_manual,
                completed_at,
                skipped_at,
                now,
                task_id,
            ),
        )
        _bump_report_epoch_in_conn(conn, str(row_d.get("student_id") or DEFAULT_STUDENT_ID))
        updated = conn.execute("SELECT * FROM study_tasks WHERE id = ?", (task_id,)).fetchone()
        return _normalize_study_task_row(updated) if updated else None


def revise_active_study_plan(
    subject_id: str,
    weak_topics: Optional[List[str]] = None,
    student_id: Optional[str] = None,
    include_skipped: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Revise remaining missed (and optionally skipped) tasks WITHOUT touching completed
    or manually edited tasks, spreading recovered work cleanly across upcoming days
    without exceeding daily budget.
    """
    plan = get_active_study_plan(subject_id, student_id=student_id, include_all_scope=True)
    if not plan:
        return None

    tasks = plan.get("tasks", [])
    completed = [t for t in tasks if t.get("status") == "completed"]
    missed = [t for t in tasks if t.get("status") == "missed"]
    skipped = [t for t in tasks if t.get("status") == "skipped"] if include_skipped else []
    pending = [t for t in tasks if t.get("status") in ("pending", "rescheduled")]

    if not missed and not skipped and not pending:
        return {"plan": plan, "revised_count": 0, "missed_recovered": 0, "completed_preserved": len(completed), "summary": "All tasks are already completed."}

    today = datetime.date.today()
    now = utc_now_iso()
    resched_plan = planner_engine.reschedule_missed_and_skipped_tasks(
        tasks,
        daily_hours=float(plan.get("hours_per_day") or 2.0),
        today=today,
        include_skipped=include_skipped,
    )
    moves = resched_plan["moves"]
    weak_set = {w.lower() for w in (weak_topics or [])}

    with get_conn() as conn:
        for tid, new_sched, new_day, note in moves:
            conn.execute(
                """
                UPDATE study_tasks
                SET day = ?,
                    original_scheduled_date = COALESCE(NULLIF(original_scheduled_date, ''), scheduled_date),
                    scheduled_date = ?, status = 'pending',
                    priority_reason = ?, skipped_at = NULL, updated_at = ?
                WHERE id = ? AND status IN ('missed', 'skipped')
                """,
                (new_day, new_sched, note, now, tid),
            )
        _bump_report_epoch_in_conn(conn, student_id or str(plan.get("student_id") or DEFAULT_STUDENT_ID))

        # Annotate weak-topic pending tasks gently without altering manually edited dates/durations
        for t in pending:
            if int(t.get("manually_edited") or 0):
                continue
            if any(w in (t.get("topic") or "").lower() for w in weak_set):
                cur_reason = t.get("priority_reason") or ""
                if "weak topic" not in cur_reason.lower() and "priority 1" not in cur_reason.lower():
                    conn.execute(
                        "UPDATE study_tasks SET priority_reason = ?, updated_at = ? WHERE id = ?",
                        (f"Prioritized weak topic · {cur_reason}".strip(" ·"), now, t["id"]),
                    )

        new_total_days = int(plan.get("days", 1)) + int(resched_plan["days_extended"] or 0)
        conn.execute(
            "UPDATE study_plans SET days = ?, adaptation_needed = 0, adaptation_reason = '', updated_at = ? WHERE id = ?",
            (new_total_days, now, plan["id"]),
        )

    updated_plan = get_active_study_plan(subject_id, student_id=student_id, include_all_scope=True)
    recovered = len(missed) + len(skipped)
    return {
        "plan": updated_plan,
        "revised_count": len(moves),
        "missed_recovered": len(missed),
        "skipped_recovered": len(skipped),
        "completed_preserved": len(completed),
        "summary": (
            f"Rescheduled {recovered} missed/skipped session(s) cleanly across upcoming days without overloading tomorrow, "
            f"while preserving {len(completed)} completed task(s)."
        ),
    }


def regenerate_future_study_plan(
    plan_id: str,
    student_id: str,
    new_plan_result: Dict[str, Any],
    preserve_today: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Atomically adapt untouched future tasks in `plan_id` from a fresh deterministic plan
    while strictly preserving ALL completed and manually edited tasks (and today's tasks by default).
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    now = utc_now_iso()
    today = datetime.date.today()

    with get_conn() as conn:
        plan = conn.execute(
            "SELECT * FROM study_plans WHERE id = ? AND student_id = ?",
            (plan_id, sid),
        ).fetchone()
        if not plan:
            return None

        existing_rows = conn.execute(
            "SELECT * FROM study_tasks WHERE plan_id = ? ORDER BY scheduled_date ASC, day ASC, id ASC",
            (plan_id,),
        ).fetchall()
        existing_tasks = [_normalize_study_task_row(r) for r in existing_rows]

        merge_res = planner_engine.merge_adapted_future_tasks(
            existing_tasks=existing_tasks,
            candidate_future_tasks=new_plan_result.get("tasks") or [],
            daily_hours=float(new_plan_result.get("hours_per_day") or plan["hours_per_day"] or 2.0),
            today=today,
            preserve_today=preserve_today,
        )

        for drop_id in merge_res["drop_task_ids"]:
            conn.execute(
                "DELETE FROM study_tasks WHERE id = ? AND plan_id = ? AND status != 'completed' AND COALESCE(manually_edited, 0) = 0",
                (drop_id, plan_id),
            )

        sub_name_rows = conn.execute("SELECT id, name FROM subjects WHERE student_id = ?", (sid,)).fetchall()
        sub_names = {r["id"]: (r["name"] or r["id"]) for r in sub_name_rows}

        for ins in merge_res["inserted_tasks"]:
            t_sub_id = str(ins.get("subject_id") or plan["subject_id"])
            if t_sub_id not in sub_names:
                t_sub_id = plan["subject_id"]
            t_sub_name = str(ins.get("subject_name") or sub_names.get(t_sub_id) or t_sub_id)
            dur_min = max(15, int(ins.get("duration_minutes") or round(float(ins.get("hours") or 1.0) * 60)))
            hrs = round(dur_min / 60.0, 2)
            conn.execute(
                """
                INSERT INTO study_tasks (
                    plan_id, student_id, subject_id, subject_name, day, scheduled_date,
                    original_scheduled_date, topic, subtopic, source_file, activity_type,
                    duration_minutes, hours, priority, priority_tier, active_recall_task,
                    recall_question, status, priority_reason, manually_edited, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, 0, ?, ?)
                """,
                (
                    plan_id,
                    sid,
                    t_sub_id,
                    t_sub_name,
                    int(ins.get("day") or 1),
                    str(ins.get("scheduled_date") or today.isoformat())[:10],
                    str(ins.get("original_scheduled_date") or ins.get("scheduled_date") or today.isoformat())[:10],
                    str(ins.get("topic") or "Study Session"),
                    str(ins.get("subtopic") or ins.get("source_file") or ""),
                    str(ins.get("source_file") or ""),
                    str(ins.get("activity_type") or "revision"),
                    dur_min,
                    hrs,
                    int(ins.get("priority") or 3),
                    str(ins.get("priority_tier") or "Not Assessed"),
                    str(ins.get("active_recall_task") or ""),
                    str(ins.get("recall_question") or ""),
                    str(ins.get("priority_reason") or ""),
                    now,
                    now,
                ),
            )
        _bump_report_epoch_in_conn(conn, sid)

        conn.execute(
            """
            UPDATE study_plans
            SET hours_per_day = ?,
                exam_date = ?,
                days = ?,
                is_starter_plan = ?,
                deferred_json = ?,
                assumptions_json = ?,
                adaptation_needed = 0,
                adaptation_reason = '',
                updated_at = ?
            WHERE id = ?
            """,
            (
                float(new_plan_result.get("hours_per_day") or plan["hours_per_day"]),
                new_plan_result.get("exam_date") or plan["exam_date"] or "",
                int(new_plan_result.get("days") or plan["days"]),
                1 if new_plan_result.get("is_starter_plan") else 0,
                json.dumps(new_plan_result.get("deferred_topics") or []),
                json.dumps(new_plan_result.get("assumptions") or {}),
                now,
                plan_id,
            ),
        )

    updated = get_active_study_plan(plan["subject_id"], student_id=sid, include_all_scope=True)
    return {
        "plan": updated,
        "preserved_count": len(merge_res["keep_tasks"]),
        "dropped_count": len(merge_res["drop_task_ids"]),
        "added_count": len(merge_res["inserted_tasks"]),
        "summary": (
            f"Adapted future schedule: updated {len(merge_res['inserted_tasks'])} upcoming task(s) "
            f"while preserving {len(merge_res['keep_tasks'])} completed/edited/today task(s)."
        ),
    }


def _derive_plan_display_status(plan_dict: Dict[str, Any]) -> str:
    """Classify plan into clear UI state: active | completed | archived | draft."""
    raw = str(plan_dict.get("status") or "active").strip().lower()
    if raw == "archived":
        return "archived"
    if raw == "draft":
        return "draft"
    if raw == "completed":
        return "completed"
    tasks = plan_dict.get("tasks") or []
    if tasks and all(t.get("status") == "completed" for t in tasks):
        return "completed"
    return "active"


def list_study_plans(
    student_id: str,
    subject_id: Optional[str] = None,
    include_all_scope: bool = True,
    limit: int = 30,
) -> Dict[str, Any]:
    """
    List active, completed, archived, and draft study plans strictly owned by `student_id`.
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_sub = (subject_id or "").strip()

    with get_conn() as conn:
        sub_rows = conn.execute(
            "SELECT id, name FROM subjects WHERE student_id = ?",
            (sid,),
        ).fetchall()
        sub_names = {r["id"]: (r["name"] or r["id"]) for r in sub_rows}

        if clean_sub and include_all_scope:
            rows = conn.execute(
                """
                SELECT * FROM study_plans
                WHERE student_id = ?
                  AND (subject_id = ? OR COALESCE(scope_mode, 'subject') = 'all')
                ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'draft' THEN 1 WHEN 'completed' THEN 2 ELSE 3 END,
                         COALESCE(updated_at, approved_at, created_at) DESC,
                         created_at DESC
                LIMIT ?
                """,
                (sid, clean_sub, max(1, int(limit))),
            ).fetchall()
        elif clean_sub:
            rows = conn.execute(
                """
                SELECT * FROM study_plans
                WHERE student_id = ? AND subject_id = ?
                ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'draft' THEN 1 WHEN 'completed' THEN 2 ELSE 3 END,
                         COALESCE(updated_at, approved_at, created_at) DESC,
                         created_at DESC
                LIMIT ?
                """,
                (sid, clean_sub, max(1, int(limit))),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM study_plans
                WHERE student_id = ?
                ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'draft' THEN 1 WHEN 'completed' THEN 2 ELSE 3 END,
                         COALESCE(updated_at, approved_at, created_at) DESC,
                         created_at DESC
                LIMIT ?
                """,
                (sid, max(1, int(limit))),
            ).fetchall()

        plans: List[Dict[str, Any]] = []
        for r in rows:
            hydrated = _hydrate_study_plan(conn, r)
            hydrated["subject_name"] = (
                "All Subjects"
                if hydrated.get("scope_mode") == "all"
                else sub_names.get(hydrated.get("subject_id"), hydrated.get("subject_id") or "")
            )
            hydrated["display_status"] = _derive_plan_display_status(hydrated)
            plans.append(hydrated)

    summary = {
        "total_plans": len(plans),
        "active_count": sum(1 for p in plans if p["display_status"] == "active"),
        "completed_count": sum(1 for p in plans if p["display_status"] == "completed"),
        "archived_count": sum(1 for p in plans if p["display_status"] == "archived"),
        "draft_count": sum(1 for p in plans if p["display_status"] == "draft"),
        "total_tasks": sum(int((p.get("summary_counts") or {}).get("total") or 0) for p in plans),
        "completed_tasks": sum(int((p.get("summary_counts") or {}).get("completed") or 0) for p in plans),
    }
    return {"plans": plans, "summary": summary}


def delete_study_plan(
    plan_id: str,
    student_id: str,
    confirm_active: bool = False,
) -> Dict[str, Any]:
    """
    Atomically delete one owned study plan and its study_tasks inside a transaction.
    Requires `confirm_active=True` before removing an active plan.
    Never modifies quiz_attempts, question_attempts, profiles, documents, or flashcards.
    """
    init_db()
    clean_id = (plan_id or "").strip()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    if not clean_id:
        return {"ok": False, "status": "not_found", "deleted": False, "already_deleted": True}

    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, student_id, subject_id, status FROM study_plans WHERE id = ?",
            (clean_id,),
        ).fetchone()
        if not row:
            return {"ok": False, "status": "not_found", "deleted": False, "already_deleted": True}
        owner = (row["student_id"] or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
        if owner != sid:
            return {"ok": False, "status": "forbidden", "deleted": False, "already_deleted": False}

        plan_status = str(row["status"] or "").strip().lower()
        if plan_status == "active" and not confirm_active:
            return {
                "ok": False,
                "status": "confirmation_required",
                "requires_active_confirmation": True,
                "deleted": False,
                "error": "Deleting the active study plan requires explicit confirmation.",
            }

        tasks_del = conn.execute(
            "DELETE FROM study_tasks WHERE plan_id = ?",
            (clean_id,),
        ).rowcount
        plan_del = conn.execute(
            "DELETE FROM study_plans WHERE id = ? AND student_id = ?",
            (clean_id, sid),
        ).rowcount
        if plan_del > 0:
            _bump_report_epoch_in_conn(conn, sid)
        return {
            "ok": plan_del > 0,
            "status": "deleted" if plan_del > 0 else "not_found",
            "deleted": plan_del > 0,
            "already_deleted": plan_del == 0,
            "plan_id": clean_id,
            "subject_id": row["subject_id"],
            "was_active": plan_status == "active",
            "deleted_tasks_count": int(tasks_del or 0),
        }


def clear_study_plan_history(
    student_id: str,
    subject_id: Optional[str] = None,
    include_active: bool = False,
) -> Dict[str, Any]:
    """
    Atomically delete historical (or all, when `include_active=True`) study plans and
    their study_tasks owned by `student_id`. Preserves quiz attempts, mastery evidence,
    documents, flashcards, profiles, and tutor conversations.
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_sub = (subject_id or "").strip()

    clauses = ["student_id = ?"]
    params: List[Any] = [sid]
    if clean_sub:
        clauses.append("(subject_id = ? OR COALESCE(scope_mode, 'subject') = 'all')")
        params.append(clean_sub)
    if not include_active:
        clauses.append("status != 'active'")
    where_sql = " AND ".join(clauses)

    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT id, status FROM study_plans WHERE {where_sql}",
            tuple(params),
        ).fetchall()
        plan_ids = [r["id"] for r in rows]
        if not plan_ids:
            return {
                "ok": True,
                "deleted_plans": 0,
                "deleted_tasks": 0,
                "already_empty": True,
            }
        placeholders = ",".join("?" for _ in plan_ids)
        t_del = conn.execute(
            f"DELETE FROM study_tasks WHERE plan_id IN ({placeholders})",
            tuple(plan_ids),
        ).rowcount
        p_del = conn.execute(
            f"DELETE FROM study_plans WHERE id IN ({placeholders}) AND student_id = ?",
            tuple(plan_ids) + (sid,),
        ).rowcount
        if p_del > 0:
            _bump_report_epoch_in_conn(conn, sid)
        return {
            "ok": True,
            "deleted_plans": int(p_del or 0),
            "deleted_tasks": int(t_del or 0),
            "already_empty": False,
            "included_active": bool(include_active),
        }


# -----------------------------------------------------------------------------
# Spaced Repetition Flashcards
# -----------------------------------------------------------------------------

def _compute_deck_summary_counts(cards: List[Dict[str, Any]], now_iso: Optional[str] = None) -> Dict[str, int]:
    now_cmp = now_iso or utc_now_iso()
    due_cards = [c for c in cards if (c.get("due_at") or "") <= now_cmp]
    mastered = [c for c in cards if c.get("outcome") == "know_it" and int(c.get("repetitions") or 0) >= 1]
    return {
        "total": len(cards),
        "due_count": len(due_cards),
        "mastered_count": len(mastered),
    }


def list_flashcard_decks(
    subject_id: str,
    student_id: str = DEFAULT_STUDENT_ID,
    source_file: str = "",
) -> List[Dict[str, Any]]:
    """Return preserved flashcard decks strictly scoped to (student_id, subject_id) and optional source_file."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    now_iso = utc_now_iso()
    with get_conn() as conn:
        _ensure_legacy_flashcard_decks_in_conn(conn)
        if source_file:
            deck_rows = conn.execute(
                """
                SELECT * FROM flashcard_decks
                WHERE subject_id = ? AND student_id = ? AND source_file = ?
                ORDER BY updated_at DESC, created_at DESC
                """,
                (subject_id, sid, source_file),
            ).fetchall()
        else:
            deck_rows = conn.execute(
                """
                SELECT * FROM flashcard_decks
                WHERE subject_id = ? AND student_id = ?
                ORDER BY updated_at DESC, created_at DESC
                """,
                (subject_id, sid),
            ).fetchall()

        decks: List[Dict[str, Any]] = []
        for dr in deck_rows:
            d = dict(dr)
            c_rows = conn.execute(
                "SELECT outcome, repetitions, due_at FROM flashcard_reviews WHERE deck_id = ? AND student_id = ? AND subject_id = ?",
                (d["id"], sid, subject_id),
            ).fetchall()
            card_dicts = [dict(r) for r in c_rows]
            counts = _compute_deck_summary_counts(card_dicts, now_iso)
            d.update(counts)
            if counts["total"] > 0:
                decks.append(d)
        return decks


def save_generated_flashcard_deck(
    subject_id: str,
    topic: str,
    cards: List[Dict[str, Any]],
    student_id: str = DEFAULT_STUDENT_ID,
    source_file: str = "",
    requested_count: int = 5,
    generation_context: str = "",
    limitation_note: str = "",
    replace_existing_deck: bool = True,
) -> Dict[str, Any]:
    """
    Save a flashcard deck scoped cleanly to (student, subject, source_file, topic).
    Replaces stale cards only within the same matching deck_id, leaving all other
    documents and topic decks intact.
    """
    init_db()
    now = utc_now_iso()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_topic = (topic or "General").strip() or "General"
    clean_file = (source_file or "").strip()
    deck_id = _build_flashcard_deck_id(sid, subject_id, clean_file, clean_topic)

    saved: List[Dict[str, Any]] = []
    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        _ensure_legacy_flashcard_decks_in_conn(conn)

        existing_deck = conn.execute(
            "SELECT * FROM flashcard_decks WHERE id = ? AND student_id = ? AND subject_id = ?",
            (deck_id, sid, subject_id),
        ).fetchone()
        created_at = existing_deck["created_at"] if existing_deck else now

        if replace_existing_deck:
            conn.execute(
                "DELETE FROM flashcard_reviews WHERE deck_id = ? AND student_id = ? AND subject_id = ?",
                (deck_id, sid, subject_id),
            )

        seen_fronts = set()
        for c in cards:
            front = str(c.get("front", "")).strip()
            back = str(c.get("back", "")).strip()
            if not front or not back:
                continue
            fkey = front.lower()
            if fkey in seen_fronts:
                continue
            seen_fronts.add(fkey)

            c_file = clean_file or str(c.get("file", "")).strip()
            c_page = int(c.get("page", 1) or 1)
            cid = f"fc_{uuid.uuid4().hex[:12]}"
            conn.execute(
                """
                INSERT INTO flashcard_reviews (
                    id, student_id, subject_id, deck_id, topic, front, back, source_file, source_page,
                    outcome, interval_days, repetitions, due_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', 0, 0, ?, ?)
                """,
                (
                    cid,
                    sid,
                    subject_id,
                    deck_id,
                    clean_topic,
                    front,
                    back,
                    c_file,
                    c_page,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM flashcard_reviews WHERE id = ?", (cid,)).fetchone()
            if row:
                saved.append(dict(row))

        conn.execute(
            """
            INSERT INTO flashcard_decks (
                id, student_id, subject_id, source_file, topic,
                requested_count, card_count, generation_context, limitation_note,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                topic = excluded.topic,
                requested_count = excluded.requested_count,
                card_count = excluded.card_count,
                generation_context = excluded.generation_context,
                limitation_note = excluded.limitation_note,
                updated_at = excluded.updated_at
            """,
            (
                deck_id,
                sid,
                subject_id,
                clean_file,
                clean_topic,
                int(requested_count or len(saved)),
                len(saved),
                generation_context or "",
                limitation_note or "",
                created_at,
                now,
            ),
        )
        deck_row = conn.execute("SELECT * FROM flashcard_decks WHERE id = ?", (deck_id,)).fetchone()
        deck_dict = dict(deck_row) if deck_row else {"id": deck_id, "subject_id": subject_id, "source_file": clean_file, "topic": clean_topic}

    summary = get_flashcards_for_subject(subject_id, student_id=sid, deck_id=deck_id, source_file=clean_file)
    return {
        "deck": deck_dict,
        "flashcards": saved,
        "summary": summary,
    }


def upsert_flashcards(
    subject_id: str,
    topic: str,
    cards: List[Dict[str, Any]],
    student_id: str = DEFAULT_STUDENT_ID,
    source_file: str = "",
) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper storing flashcards inside a scoped deck."""
    first_file = source_file or (str(cards[0].get("file", "")).strip() if cards else "")
    res = save_generated_flashcard_deck(
        subject_id=subject_id,
        topic=topic or "General",
        cards=cards,
        student_id=student_id or DEFAULT_STUDENT_ID,
        source_file=first_file,
        requested_count=len(cards),
        replace_existing_deck=True,
    )
    return res["flashcards"]


def record_flashcard_review(card_id: str, outcome: str) -> Optional[Dict[str, Any]]:
    """
    Simple spaced-repetition scheduling rule:
    - 'review_again': resets repetitions=0, interval=0.01 days (~15 min), due soon.
    - 'know_it': increments repetitions and advances interval: 1 -> 3 -> 7 -> 14 -> 30 days.
    """
    init_db()
    now_dt = datetime.datetime.now(datetime.timezone.utc)
    now_iso = now_dt.isoformat()
    intervals = [1.0, 3.0, 7.0, 14.0, 30.0]

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM flashcard_reviews WHERE id = ?", (card_id,)).fetchone()
        if not row:
            return None

        if outcome == "review_again":
            reps = 0
            interval_days = 0.01
            due_dt = now_dt + datetime.timedelta(minutes=15)
        else:
            reps = int(row["repetitions"] or 0) + 1
            idx = min(reps - 1, len(intervals) - 1)
            interval_days = intervals[idx]
            due_dt = now_dt + datetime.timedelta(days=interval_days)

        conn.execute(
            """
            UPDATE flashcard_reviews
            SET outcome = ?, interval_days = ?, repetitions = ?, due_at = ?, last_reviewed_at = ?
            WHERE id = ?
            """,
            (outcome, interval_days, reps, due_dt.isoformat(), now_iso, card_id),
        )
        updated = conn.execute("SELECT * FROM flashcard_reviews WHERE id = ?", (card_id,)).fetchone()
        return dict(updated) if updated else None


def get_flashcards_for_subject(
    subject_id: str,
    student_id: Optional[str] = None,
    deck_id: str = "",
    source_file: str = "",
    topic: str = "",
) -> Dict[str, Any]:
    init_db()
    now_iso = utc_now_iso()
    clean_deck = (deck_id or "").strip()
    clean_file = (source_file or "").strip()
    clean_topic = (topic or "").strip()

    with get_conn() as conn:
        _ensure_legacy_flashcard_decks_in_conn(conn)
        if not student_id:
            owner_row = conn.execute("SELECT student_id FROM subjects WHERE id = ?", (subject_id,)).fetchone()
            sid = (owner_row["student_id"] if owner_row else DEFAULT_STUDENT_ID) or DEFAULT_STUDENT_ID
        else:
            sid = student_id.strip() or DEFAULT_STUDENT_ID

        all_sub_rows = conn.execute(
            "SELECT * FROM flashcard_reviews WHERE subject_id = ? AND student_id = ? ORDER BY due_at ASC, created_at DESC",
            (subject_id, sid),
        ).fetchall()
        all_sub_cards = [dict(r) for r in all_sub_rows]
        sub_counts = _compute_deck_summary_counts(all_sub_cards, now_iso)

        all_decks = list_flashcard_decks(subject_id, student_id=sid)
        decks = [d for d in all_decks if (d.get("source_file") or "") == clean_file] if clean_file else all_decks
        active_deck: Optional[Dict[str, Any]] = None
        selected_cards: List[Dict[str, Any]] = []

        if clean_deck:
            active_deck = next((d for d in decks if d["id"] == clean_deck), None)
            if active_deck and clean_topic:
                t_key = _normalize_flashcard_topic_key(clean_topic)
                if _normalize_flashcard_topic_key(active_deck.get("topic") or "") != t_key:
                    active_deck = None
            if active_deck:
                rows = conn.execute(
                    """
                    SELECT * FROM flashcard_reviews
                    WHERE subject_id = ? AND student_id = ? AND deck_id = ?
                    ORDER BY created_at ASC, id ASC
                    """,
                    (subject_id, sid, clean_deck),
                ).fetchall()
                selected_cards = [dict(r) for r in rows]
        elif clean_file:
            if clean_topic:
                t_key = _normalize_flashcard_topic_key(clean_topic)
                matching = [d for d in decks if _normalize_flashcard_topic_key(d.get("topic") or "") == t_key]
                # Never fall back to a different topic's deck when an explicit topic was requested
                active_deck = matching[0] if matching else None
            else:
                active_deck = decks[0] if decks else None

            if active_deck:
                rows = conn.execute(
                    """
                    SELECT * FROM flashcard_reviews
                    WHERE subject_id = ? AND student_id = ? AND deck_id = ?
                    ORDER BY created_at ASC, id ASC
                    """,
                    (subject_id, sid, active_deck["id"]),
                ).fetchall()
                selected_cards = [dict(r) for r in rows]
        elif clean_topic:
            t_key = _normalize_flashcard_topic_key(clean_topic)
            matching = [d for d in all_decks if _normalize_flashcard_topic_key(d.get("topic") or "") == t_key]
            active_deck = matching[0] if matching else None
            if active_deck:
                rows = conn.execute(
                    """
                    SELECT * FROM flashcard_reviews
                    WHERE subject_id = ? AND student_id = ? AND deck_id = ?
                    ORDER BY created_at ASC, id ASC
                    """,
                    (subject_id, sid, active_deck["id"]),
                ).fetchall()
                selected_cards = [dict(r) for r in rows]
        else:
            if all_decks:
                active_deck = all_decks[0]
                rows = conn.execute(
                    """
                    SELECT * FROM flashcard_reviews
                    WHERE subject_id = ? AND student_id = ? AND deck_id = ?
                    ORDER BY created_at ASC, id ASC
                    """,
                    (subject_id, sid, active_deck["id"]),
                ).fetchall()
                selected_cards = [dict(r) for r in rows]
            else:
                selected_cards = all_sub_cards

    deck_counts = _compute_deck_summary_counts(selected_cards, now_iso)
    return {
        "cards": selected_cards,
        "total": deck_counts["total"],
        "due_count": deck_counts["due_count"],
        "mastered_count": deck_counts["mastered_count"],
        "subject_total": sub_counts["total"],
        "subject_due_count": sub_counts["due_count"],
        "subject_mastered_count": sub_counts["mastered_count"],
        "active_deck": active_deck,
        "decks": decks,
    }


# -----------------------------------------------------------------------------
# Agent Run Log & Transparent Readiness Metrics
# -----------------------------------------------------------------------------

def save_agent_run(
    subject_id: str,
    goal: str,
    status: str,
    steps: List[Dict[str, Any]],
    summary: str,
    missing_inputs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    init_db()
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO agent_runs (id, subject_id, goal, status, missing_inputs_json, steps_json, summary, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                subject_id,
                goal,
                status,
                json.dumps(missing_inputs or []),
                json.dumps(steps),
                summary,
                now,
            ),
        )
    return {
        "id": run_id,
        "subject_id": subject_id,
        "goal": goal,
        "status": status,
        "missing_inputs": missing_inputs or [],
        "steps": steps,
        "summary": summary,
        "created_at": now,
    }


def get_agent_runs(subject_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_runs WHERE subject_id = ? ORDER BY created_at DESC LIMIT ?",
            (subject_id, limit),
        ).fetchall()
    results = []
    for r in rows:
        d = dict(r)
        try:
            d["steps"] = json.loads(d.pop("steps_json", "[]"))
        except Exception:
            d["steps"] = []
        try:
            d["missing_inputs"] = json.loads(d.pop("missing_inputs_json", "[]"))
        except Exception:
            d["missing_inputs"] = []
        results.append(d)
    return results


def create_pending_approval(
    *,
    student_id: str,
    subject_id: str,
    conversation_id: str,
    tool_name: str,
    action_type: str,
    params_hash: str,
    payload: Dict[str, Any],
    proposal_summary: str,
    ttl_minutes: int = 30,
) -> Dict[str, Any]:
    """Persist a parameter-bound, expiring approval token for state-modifying or destructive proposals."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    approval_id = f"appr_{uuid.uuid4().hex[:14]}"
    now_dt = datetime.datetime.now(datetime.timezone.utc)
    now_iso = now_dt.isoformat()
    exp_iso = (now_dt + datetime.timedelta(minutes=max(1, int(ttl_minutes)))).isoformat()

    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        conn.execute(
            """
            INSERT INTO agent_pending_approvals (
                id, student_id, subject_id, conversation_id, tool_name, action_type,
                params_hash, payload_json, proposal_summary, status, expires_at, created_at, resolved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, '')
            """,
            (
                approval_id,
                sid,
                subject_id,
                (conversation_id or "")[:64],
                tool_name,
                action_type,
                params_hash,
                json.dumps(payload),
                proposal_summary,
                exp_iso,
                now_iso,
            ),
        )
    return {
        "id": approval_id,
        "approval_id": approval_id,
        "student_id": sid,
        "subject_id": subject_id,
        "conversation_id": conversation_id,
        "tool_name": tool_name,
        "action_type": action_type,
        "params_hash": params_hash,
        "proposal_summary": proposal_summary,
        "status": "pending",
        "expires_at": exp_iso,
        "created_at": now_iso,
    }


def get_pending_approval(approval_id: str, student_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch a pending approval record, automatically expiring stale entries past `expires_at`."""
    init_db()
    clean_id = (approval_id or "").strip()
    if not clean_id:
        return None
    now_iso = utc_now_iso()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM agent_pending_approvals WHERE id = ?",
            (clean_id,),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        if student_id and (d.get("student_id") or DEFAULT_STUDENT_ID) != (student_id.strip() or DEFAULT_STUDENT_ID):
            return {"_forbidden": True, "id": clean_id}
        if d.get("status") == "pending" and d.get("expires_at") and d["expires_at"] < now_iso:
            conn.execute("UPDATE agent_pending_approvals SET status = 'expired' WHERE id = ? AND status = 'pending'", (clean_id,))
            d["status"] = "expired"
        try:
            d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
        except Exception:
            d["payload"] = {}
        return d


def resolve_pending_approval(
    approval_id: str,
    student_id: str,
    *,
    new_status: str,
    expected_params_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Transition an owned pending approval (`approved` or `cancelled`), rejecting expired,
    already-resolved, unowned, or parameter-mismatched approvals cleanly inside a transaction.
    """
    init_db()
    clean_id = (approval_id or "").strip()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    now_iso = utc_now_iso()

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM agent_pending_approvals WHERE id = ?", (clean_id,)).fetchone()
        if not row:
            return {"ok": False, "status": "not_found", "error": "Pending approval not found."}
        if (row["student_id"] or DEFAULT_STUDENT_ID) != sid:
            return {"ok": False, "status": "forbidden", "error": "Unauthorized: approval belongs to another student."}
        cur_status = row["status"]
        if cur_status == "pending" and row["expires_at"] and row["expires_at"] < now_iso:
            conn.execute("UPDATE agent_pending_approvals SET status = 'expired' WHERE id = ? AND status = 'pending'", (clean_id,))
            return {"ok": False, "status": "expired", "error": "This approval request has expired. Please request a fresh proposal."}
        if cur_status != "pending":
            return {"ok": False, "status": cur_status, "error": f"Approval already {cur_status} and cannot be reused."}
        if expected_params_hash is not None and row["params_hash"] != expected_params_hash:
            return {"ok": False, "status": "params_mismatch", "error": "Parameters changed since proposal; request fresh approval before executing."}

        conn.execute(
            "UPDATE agent_pending_approvals SET status = ?, resolved_at = ? WHERE id = ? AND student_id = ? AND status = 'pending'",
            (new_status, now_iso, clean_id, sid),
        )
        d = dict(row)
        d["status"] = new_status
        d["resolved_at"] = now_iso
        try:
            d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
        except Exception:
            d["payload"] = {}
        return {"ok": True, "status": new_status, "approval": d}


def compute_learning_progress(
    subject_id: str,
    outline: List[Dict[str, Any]],
    chunks_count: int,
    source_file: str = "",
    student_id: Optional[str] = None,
    mastery_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute transparent, evidence-based learning metrics, Learning-Gap classifications,
    per-topic recommendations, readiness estimate, and deterministic Next Best Action.
    Zero inflated numbers: all scores come strictly from recorded student+subject+document attempts.
    """
    init_db()
    clean_file = (source_file or "").strip()
    cfg = {**DEFAULT_MASTERY_CONFIG, **(mastery_config or {})}
    with get_conn() as conn:
        subj_row = conn.execute("SELECT name, student_id FROM subjects WHERE id = ?", (subject_id,)).fetchone()
        subject_name = (subj_row["name"] if subj_row else "") or subject_id
        if not student_id:
            sid = (subj_row["student_id"] if subj_row else DEFAULT_STUDENT_ID) or DEFAULT_STUDENT_ID
        else:
            sid = student_id.strip() or DEFAULT_STUDENT_ID

        off_topics = [
            dict(r)
            for r in conn.execute(
                """
                SELECT st.id, st.title, st.has_notes, st.mapped_chunks_count, sm.title AS module_title
                FROM syllabus_topics st
                LEFT JOIN syllabus_modules sm ON st.module_id = sm.id
                WHERE st.subject_id = ?
                ORDER BY sm.sort_order ASC, st.sort_order ASC
                """,
                (subject_id,),
            ).fetchall()
        ]
        pq_rows = conn.execute(
            "SELECT DISTINCT topic_label FROM extracted_questions WHERE subject_id = ? AND needs_manual_review = 0",
            (subject_id,),
        ).fetchall()
        arch_rows = conn.execute(
            "SELECT filename FROM documents WHERE subject_id = ? AND COALESCE(is_archived, 0) = 1",
            (subject_id,),
        ).fetchall()
        archived_files = {r["filename"] for r in arch_rows if r["filename"]}
        active_rows = conn.execute(
            "SELECT filename AS fn FROM documents WHERE subject_id = ? AND COALESCE(is_archived, 0) = 0 UNION SELECT DISTINCT file AS fn FROM chunks WHERE subject_id = ?",
            (subject_id, subject_id),
        ).fetchall()
        active_files = {r["fn"] for r in active_rows if r["fn"]} - archived_files

    if clean_file and clean_file in archived_files:
        outline = []
        chunks_count = 0

    has_official_syllabus = len(off_topics) > 0 and not clean_file
    topic_source_list = (
        [
            {"id": t["id"], "title": t["title"], "topic": t["title"], "module_title": t.get("module_title") or ""}
            for t in off_topics
        ]
        if has_official_syllabus
        else outline
    )
    notes_map_by_id = {t["id"]: {"has_notes": bool(t["has_notes"]), "mapped_chunks_count": int(t["mapped_chunks_count"] or 0)} for t in off_topics}

    topic_stats = compute_topic_stats(
        subject_id,
        topic_source_list,
        source_file=clean_file,
        student_id=sid,
        mastery_config=cfg,
    )
    for st in topic_stats:
        if has_official_syllabus and st["id"] in notes_map_by_id:
            st["has_notes"] = notes_map_by_id[st["id"]]["has_notes"]
            st["mapped_chunks_count"] = notes_map_by_id[st["id"]]["mapped_chunks_count"]
        else:
            st["has_notes"] = chunks_count > 0
            st["mapped_chunks_count"] = 1 if chunks_count > 0 else 0

    attempts = get_quiz_attempts(subject_id, limit=15, student_id=sid, source_file=clean_file)
    plan = get_active_study_plan(subject_id)
    flashcards = get_flashcards_for_subject(subject_id, student_id=sid, source_file=clean_file)

    assessed_topics = [t for t in topic_stats if t["total"] > 0]
    studied_topics = [t for t in topic_stats if t.get("studied")]
    weak_topics = [t for t in topic_stats if t["status"] == "Needs attention"]
    improving_topics = [t for t in topic_stats if t["status"] == "Improving"]
    strong_topics = [t for t in topic_stats if t["status"] == "Strong"]

    # Honest Phase 2 Learning-Gap classifications (never marks mastered from 1 question or 1 quiz)
    gap_strong = [t for t in topic_stats if t.get("mastery_status") == "Strong"]
    gap_improving = [t for t in topic_stats if t.get("mastery_status") == "Improving"]
    gap_needs_revision = [t for t in topic_stats if t.get("mastery_status") == "Needs Revision"]
    gap_insufficient = [t for t in topic_stats if t.get("mastery_status") == "Insufficient Evidence"]
    gap_not_assessed = [t for t in topic_stats if t.get("mastery_status") == "Not Assessed"]

    total_basis = len(topic_stats)
    topic_coverage_pct = round((len(assessed_topics) / total_basis) * 100) if total_basis > 0 else 0
    topic_coverage_pct = min(100, topic_coverage_pct)

    topics_studied_pct = round((len(studied_topics) / total_basis) * 100) if total_basis > 0 else 0
    topics_studied_pct = min(100, topics_studied_pct)

    # Mastery % uses verified Strong topics when Phase 2 evidence exists, and keeps legacy strong_topics if queried historically
    mastered_pct = round((len(gap_strong) / total_basis) * 100) if total_basis > 0 else 0
    mastered_pct = min(100, mastered_pct)
    syllabus_completion_pct = round((len(strong_topics) / total_basis) * 100) if total_basis > 0 else 0
    syllabus_completion_pct = min(100, syllabus_completion_pct)

    topics_with_notes_count = sum(1 for t in topic_stats if t.get("has_notes"))
    notes_coverage_pct = round((topics_with_notes_count / total_basis) * 100) if total_basis > 0 else (100 if chunks_count > 0 else 0)

    # Compute raw overall quiz accuracy strictly for current student, subject, active/selected document
    with get_conn() as conn:
        raw_rows = conn.execute(
            """
            SELECT qa.is_correct, qa.source_file
            FROM question_attempts qa
            LEFT JOIN quiz_attempts qz ON qa.attempt_id = qz.id
            WHERE qa.subject_id = ?
              AND COALESCE(NULLIF(qa.student_id, ''), qz.student_id, 'local-student') = ?
            """,
            (subject_id, sid),
        ).fetchall()
    filtered_raw = [
        int(r["is_correct"] or 0)
        for r in raw_rows
        if (r["source_file"] or "").strip() not in archived_files
        and (
            (clean_file and (r["source_file"] or "").strip() == clean_file)
            or (
                not clean_file
                and (
                    not active_files
                    or not (r["source_file"] or "").strip()
                    or (r["source_file"] or "").strip() in active_files
                )
            )
        )
    ]
    raw_q_total = len(filtered_raw)
    raw_q_corr = sum(filtered_raw)
    quiz_accuracy_pct = round((raw_q_corr / raw_q_total) * 100) if raw_q_total > 0 else 0

    plan_tasks = plan.get("tasks", []) if plan else []
    completed_tasks = [t for t in plan_tasks if t.get("status") == "completed"]
    missed_tasks = [t for t in plan_tasks if t.get("status") == "missed"]
    plan_completion_pct = round((len(completed_tasks) / len(plan_tasks)) * 100) if plan_tasks else 0

    days_to_exam = None
    exam_date_str = plan.get("exam_date") if plan else ""
    if exam_date_str:
        try:
            days_to_exam = (datetime.date.fromisoformat(exam_date_str) - datetime.date.today()).days
        except ValueError:
            days_to_exam = None

    # Only compute an indicative readiness score once at least 1 assessment exists; never inflate from plan tasks alone
    has_sufficient_data = raw_q_total > 0
    readiness_score = (
        round(0.30 * topic_coverage_pct + 0.45 * quiz_accuracy_pct + 0.25 * plan_completion_pct)
        if has_sufficient_data
        else 0
    )

    practised_lower = {t["topic"].lower() for t in assessed_topics}
    unpractised_paper_topics = [
        r["topic_label"]
        for r in pq_rows
        if r["topic_label"] and not any(r["topic_label"].lower() in p or p in r["topic_label"].lower() for p in practised_lower)
    ]

    # Deterministic Next Best Action with concrete multi-step workflow
    if chunks_count == 0 and not has_official_syllabus:
        recommended_action = {
            "type": "upload",
            "title": "Upload your syllabus and course notes",
            "reason": "No syllabus or study material is uploaded for this subject yet.",
            "steps": ["Upload official syllabus (optional)", "Upload lecture notes PDF/TXT", "Run Diagnostic Quiz"],
            "target_screen": "subject-detail",
        }
    elif chunks_count == 0:
        recommended_action = {
            "type": "upload",
            "title": "Upload notes for unmapped syllabus topics",
            "reason": f"Official syllabus has {len(off_topics)} topics, but no supporting notes are uploaded yet.",
            "steps": ["Upload lecture notes PDF/TXT", "Auto-map notes to syllabus", "Take Diagnostic Quiz"],
            "target_screen": "subject-detail",
        }
    elif not attempts:
        recommended_action = {
            "type": "diagnostic",
            "title": "Take a Diagnostic Quiz",
            "reason": "Not enough assessment data yet to identify your strong and weak syllabus topics.",
            "steps": ["Attempt topic-balanced Diagnostic Quiz", "Inspect mistakes", "Approve tailored study plan"],
            "target_screen": "quiz",
        }
    elif missed_tasks:
        recommended_action = {
            "type": "revise_plan",
            "title": f"Reschedule {len(missed_tasks)} missed study task(s)",
            "reason": "Keep your preparation schedule realistic without losing completed progress.",
            "steps": ["Open Study Planner", "Click Reschedule Missed Tasks", "Complete today's updated session"],
            "target_screen": "planner",
        }
    elif gap_needs_revision or weak_topics:
        top_weak = (gap_needs_revision or weak_topics)[0]
        rec_obj = top_weak.get("recommended_action") or {}
        recommended_action = {
            "type": rec_obj.get("type", "review_topic") if rec_obj.get("type") != "tutor" else "review_topic",
            "title": f"Revise {top_weak['topic']}",
            "reason": f"Your recorded accuracy on {top_weak['topic']} is {top_weak['accuracy_pct']}% ({top_weak['correct']}/{top_weak['total']}).",
            "steps": [
                f"Understand {top_weak['topic']} in AI Tutor",
                "Revise relevant flashcards",
                "Take another practice quiz to verify improvement",
            ],
            "target_screen": "tutor",
            "topic": top_weak["topic"],
            "document": top_weak.get("file") or clean_file,
        }
    elif unpractised_paper_topics:
        up_topic = unpractised_paper_topics[0]
        recommended_action = {
            "type": "paper_practice",
            "title": f"Practise past-paper topic: {up_topic}",
            "reason": f"'{up_topic}' appears in your uploaded university question papers and has not been practised yet.",
            "steps": ["Open Question Papers or Quiz", f"Solve practice questions on {up_topic}", "Review citations"],
            "target_screen": "quiz",
            "topic": up_topic,
        }
    elif flashcards["subject_due_count"] > 0:
        recommended_action = {
            "type": "flashcards",
            "title": f"Review {flashcards['subject_due_count']} due flashcard(s)",
            "reason": "Spaced repetition cards are scheduled for recall right now.",
            "steps": ["Flip due flashcards", "Rate recall honestly (Review again / Know it)"],
            "target_screen": "flashcards",
        }
    elif not plan:
        recommended_action = {
            "type": "plan",
            "title": "Create an adaptive study plan",
            "reason": "Set your exam date and daily study hours to schedule remaining syllabus topics.",
            "steps": ["Enter exam date & daily hours", "Review weak-topic priority", "Approve plan"],
            "target_screen": "planner",
        }
    else:
        recommended_action = {
            "type": "quiz",
            "title": "Reassess improving or unassessed topics",
            "reason": "Verify retention and move remaining syllabus topics to Strong (≥75%).",
            "steps": ["Select an unassessed/improving topic", "Complete a 5-question quiz"],
            "target_screen": "quiz",
        }

    document_groups = _build_document_groups(
        topic_stats,
        default_subject_id=subject_id,
        default_subject_name=subject_name,
        default_document=clean_file,
    )
    history_groups = build_recorded_topic_history_groups(
        sid,
        subject_id=subject_id,
        subject_name=subject_name,
        source_file=clean_file,
        archived_files=archived_files,
        active_files=active_files,
        topic_stats_lookup=topic_stats,
        mastery_config=cfg,
    )
    metric_explanations = {
        "strong": (
            f"Topics with >= {cfg['min_questions_for_strong']} attempted questions across >= {cfg['min_attempts_for_strong']} quiz attempts "
            f"and a weighted mastery score >= {int(cfg['strong_score_threshold'])}%."
        ),
        "improving": (
            f"Topics with >= {cfg['min_questions_for_evidence']} attempted questions showing moderate accuracy "
            f"({int(cfg['improving_score_threshold'])}%–{int(cfg['strong_score_threshold']) - 1}%) or positive recovery."
        ),
        "needs_revision": "Topics where accuracy or recent performance dropped below target threshold and need review before moving on.",
        "insufficient_evidence": (
            f"Topics with at least 1 quiz attempt that have too few questions (< {cfg['min_questions_for_evidence']}) "
            f"or attempts (< {cfg['min_attempts_for_strong']} for high scores) to confirm mastery."
        ),
        "not_assessed": "Active topics in this selected scope with 0 quiz questions attempted so far.",
        "overall_progress": "Percentage of active topics in this scope classified as Strong (verified mastery).",
        "assessed_coverage": "Percentage of active topics in this scope with at least 1 quiz question attempted.",
    }

    return {
        "subject_id": subject_id,
        "subject_name": subject_name,
        "student_id": sid,
        "source_document": clean_file,
        "has_official_syllabus": has_official_syllabus,
        "has_sufficient_data": has_sufficient_data,
        "insufficient_data_message": "" if has_sufficient_data else "Not enough data yet.",
        "topic_stats": topic_stats,
        "document_groups": document_groups,
        "history_groups": history_groups,
        "summary_counts": {
            "total_topics": len(topic_stats),
            "studied": len(studied_topics),
            "assessed": len(assessed_topics),
            "strong": len(strong_topics),
            "improving": len(improving_topics),
            "needs_attention": len(weak_topics),
            "not_assessed": len([t for t in topic_stats if t["status"] == "Not assessed"]),
            "topics_with_notes": topics_with_notes_count,
            "mastered": len(gap_strong),
            "gap_improving": len(gap_improving),
            "needs_revision": len(gap_needs_revision),
            "insufficient_evidence": len(gap_insufficient),
            "gap_not_assessed": len(gap_not_assessed),
        },
        "gap_detector": {
            "overall_progress_pct": mastered_pct,
            "assessed_coverage_pct": topic_coverage_pct,
            "overall_accuracy_pct": quiz_accuracy_pct if has_sufficient_data else None,
            "questions_attempted": raw_q_total,
            "questions_correct": raw_q_corr,
            "strong_topics": gap_strong,
            "improving_topics": gap_improving,
            "needs_revision_topics": gap_needs_revision,
            "insufficient_evidence_topics": gap_insufficient,
            "not_assessed_topics": gap_not_assessed,
            "metric_explanations": metric_explanations,
            "mastery_rules": {
                "formula": (
                    f"{round(cfg['weight_overall']*100)}% Overall Accuracy + "
                    f"{round(cfg['weight_recent']*100)}% Recent Accuracy (last {cfg['recent_window']} Qs) + "
                    f"{round(cfg['weight_consistency']*100)}% Attempt Consistency"
                ),
                "min_questions_for_evidence": cfg["min_questions_for_evidence"],
                "min_questions_for_strong": cfg["min_questions_for_strong"],
                "min_attempts_for_strong": cfg["min_attempts_for_strong"],
                "strong_score_threshold": cfg["strong_score_threshold"],
                "strong_recent_threshold": cfg["strong_recent_threshold"],
                "improving_score_threshold": cfg["improving_score_threshold"],
            },
        },
        "weak_topics": weak_topics,
        "strong_topics": strong_topics,
        "recent_attempts": attempts,
        "plan_summary": {
            "has_active_plan": bool(plan),
            "exam_date": exam_date_str,
            "days_to_exam": days_to_exam,
            "total_tasks": len(plan_tasks),
            "completed_tasks": len(completed_tasks),
            "missed_tasks": len(missed_tasks),
            "completion_pct": plan_completion_pct,
        },
        "flashcards_summary": {
            "total": flashcards["subject_total"],
            "due_count": flashcards["subject_due_count"],
            "mastered_count": flashcards["subject_mastered_count"],
        },
        "readiness": {
            "score": readiness_score,
            "display_score": f"{readiness_score}%" if has_sufficient_data else "Not enough data yet.",
            "insufficient_data": not has_sufficient_data,
            "label": "Estimated Readiness (Indicative)",
            "syllabus_completion_pct": syllabus_completion_pct,
            "notes_coverage_pct": notes_coverage_pct,
            "topics_studied_pct": topics_studied_pct,
            "formula": "0.30 × Topic Coverage % + 0.45 × Quiz Accuracy % + 0.25 × Plan Completion %",
            "inputs": {
                "topic_coverage_pct": topic_coverage_pct,
                "topics_studied_pct": topics_studied_pct,
                "quiz_accuracy_pct": quiz_accuracy_pct,
                "plan_completion_pct": plan_completion_pct,
            },
            "rules": {
                "Covered by Notes": "Notes uploaded & mapped",
                "Studied": "Reviewed in Tutor, Flashcards, or Plan",
                "Strong": "Accuracy ≥ 75%",
                "Improving": "Accuracy 50% – 74%",
                "Needs attention": "Accuracy < 50%",
                "Not assessed": "0 attempts recorded",
            },
            "disclaimer": "Indicative estimate from your recorded activity only — does not guarantee exam outcomes.",
        },
        "recommended_next_action": recommended_action,
    }


def _build_document_groups(
    topic_stats: List[Dict[str, Any]],
    default_subject_id: str = "",
    default_subject_name: str = "",
    default_document: str = "",
) -> List[Dict[str, Any]]:
    """Group topic_stats cleanly by (subject_id, document) with per-group status counts."""
    grouped: Dict[tuple, Dict[str, Any]] = {}
    order: List[tuple] = []
    for t in topic_stats:
        sid = (t.get("subject_id") or default_subject_id or "").strip()
        sname = (t.get("subject_name") or default_subject_name or sid).strip()
        doc = (t.get("file") or default_document or "Unscoped Notes").strip()
        key = (sid, doc)
        if key not in grouped:
            grouped[key] = {
                "subject_id": sid,
                "subject_name": sname,
                "document": doc,
                "total_topics": 0,
                "strong_count": 0,
                "improving_count": 0,
                "needs_revision_count": 0,
                "insufficient_evidence_count": 0,
                "not_assessed_count": 0,
                "questions_attempted": 0,
                "questions_correct": 0,
                "topics": [],
            }
            order.append(key)
        g = grouped[key]
        g["topics"].append(t)
        g["total_topics"] += 1
        g["questions_attempted"] += int(t.get("total") or 0)
        g["questions_correct"] += int(t.get("correct") or 0)
        ms = t.get("mastery_status") or "Not Assessed"
        if ms == "Strong":
            g["strong_count"] += 1
        elif ms == "Improving":
            g["improving_count"] += 1
        elif ms == "Needs Revision":
            g["needs_revision_count"] += 1
        elif ms == "Insufficient Evidence":
            g["insufficient_evidence_count"] += 1
        else:
            g["not_assessed_count"] += 1
    return [grouped[k] for k in order]


def build_recorded_topic_history_groups(
    student_id: str,
    *,
    subject_id: str,
    subject_name: str = "",
    source_file: str = "",
    archived_files: Optional[set] = None,
    active_files: Optional[set] = None,
    topic_stats_lookup: Optional[List[Dict[str, Any]]] = None,
    mastery_config: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Build History topic-wise performance groups strictly from persisted quiz_attempts and
    question_attempts (NEVER from the full syllabus list). Topics with 0 attempts are excluded,
    and identical topic names across distinct subjects or source documents remain isolated.
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_file = (source_file or "").strip()
    arch_set = archived_files or set()
    act_set = active_files or set()
    cfg = {**DEFAULT_MASTERY_CONFIG, **(mastery_config or {})}

    with get_conn() as conn:
        subj_row = conn.execute("SELECT name FROM subjects WHERE id = ?", (subject_id,)).fetchone()
        sub_display = subject_name or (subj_row["name"] if subj_row and subj_row["name"] else subject_id)

        att_rows = conn.execute(
            """
            SELECT id, subject_id, source_file, topic, score, total, created_at
            FROM quiz_attempts
            WHERE subject_id = ?
              AND COALESCE(NULLIF(student_id, ''), 'local-student') = ?
            ORDER BY created_at ASC, id ASC
            """,
            (subject_id, sid),
        ).fetchall()

        if not att_rows:
            return []

        att_ids = [str(r["id"]) for r in att_rows]
        placeholders = ",".join("?" for _ in att_ids)
        q_rows = conn.execute(
            f"""
            SELECT attempt_id, topic_tag, selected_index, is_correct, source_file, source_page
            FROM question_attempts
            WHERE attempt_id IN ({placeholders})
              AND (selected_index IS NULL OR selected_index >= 0)
            ORDER BY id ASC
            """,
            tuple(att_ids),
        ).fetchall()

    # Map topic_stats for mastery enrichment (strictly matched within same subject + document)
    stats_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for ts in (topic_stats_lookup or []):
        t_doc = (ts.get("file") or clean_file or "Unscoped Notes").strip().lower()
        t_key = _normalize_outline_topic_key(ts.get("topic") or "") or (ts.get("topic") or "").strip().lower()
        if t_key and (t_key, t_doc) not in stats_by_key:
            stats_by_key[(t_key, t_doc)] = ts

    qs_by_attempt: Dict[str, List[Dict[str, Any]]] = {}
    for qr in q_rows:
        qs_by_attempt.setdefault(str(qr["attempt_id"]), []).append(dict(qr))

    # Aggregate strictly from actual recorded attempts, keyed by (doc_lower, topic_key)
    topic_buckets: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for ar in att_rows:
        aid = str(ar["id"])
        att_doc = (ar["source_file"] or "").strip()
        q_list = qs_by_attempt.get(aid) or []
        att_created = str(ar["created_at"] or "")

        if q_list:
            for q in q_list:
                q_doc = (q.get("source_file") or att_doc or clean_file or "Unscoped Notes").strip()
                if q_doc in arch_set:
                    continue
                if clean_file:
                    if q_doc != clean_file:
                        continue
                elif act_set and q_doc and q_doc != "Unscoped Notes" and q_doc not in act_set:
                    continue

                raw_tag = str(q.get("topic_tag") or ar["topic"] or "General").strip() or "General"
                t_key = _normalize_outline_topic_key(raw_tag) or raw_tag.lower()
                doc_lower = q_doc.lower()
                b_key = (doc_lower, t_key)

                if b_key not in topic_buckets:
                    topic_buckets[b_key] = {
                        "topic": raw_tag,
                        "topic_key": t_key,
                        "file": q_doc or "Unscoped Notes",
                        "page": int(q.get("source_page") or 1),
                        "correct": 0,
                        "total": 0,
                        "attempt_map": {},
                        "attempt_order": [],
                    }
                b = topic_buckets[b_key]
                is_c = 1 if int(q.get("is_correct") or 0) == 1 else 0
                b["total"] += 1
                b["correct"] += is_c
                if aid not in b["attempt_map"]:
                    b["attempt_map"][aid] = {"id": aid, "created_at": att_created, "correct": 0, "total": 0}
                    b["attempt_order"].append(aid)
                b["attempt_map"][aid]["correct"] += is_c
                b["attempt_map"][aid]["total"] += 1
        elif int(ar["total"] or 0) > 0:
            # Fallback for legacy persisted quiz_attempts without child question_attempts
            q_doc = (att_doc or clean_file or "Unscoped Notes").strip()
            if q_doc in arch_set:
                continue
            if clean_file and q_doc != clean_file:
                continue
            elif not clean_file and act_set and q_doc and q_doc != "Unscoped Notes" and q_doc not in act_set:
                continue

            raw_tag = str(ar["topic"] or "General").strip() or "General"
            t_key = _normalize_outline_topic_key(raw_tag) or raw_tag.lower()
            b_key = (q_doc.lower(), t_key)
            if b_key not in topic_buckets:
                topic_buckets[b_key] = {
                    "topic": raw_tag,
                    "topic_key": t_key,
                    "file": q_doc or "Unscoped Notes",
                    "page": 1,
                    "correct": 0,
                    "total": 0,
                    "attempt_map": {},
                    "attempt_order": [],
                }
            b = topic_buckets[b_key]
            q_tot = int(ar["total"] or 0)
            q_cor = min(q_tot, max(0, int(ar["score"] or 0)))
            b["total"] += q_tot
            b["correct"] += q_cor
            if aid not in b["attempt_map"]:
                b["attempt_map"][aid] = {"id": aid, "created_at": att_created, "correct": 0, "total": 0}
                b["attempt_order"].append(aid)
            b["attempt_map"][aid]["correct"] += q_cor
            b["attempt_map"][aid]["total"] += q_tot

    if not topic_buckets:
        return []

    grouped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for (doc_lower, t_key), b in topic_buckets.items():
        if b["total"] <= 0 or not b["attempt_order"]:
            continue
        attempt_cnt = len(b["attempt_order"])
        latest_id = b["attempt_order"][-1]
        latest_info = b["attempt_map"][latest_id]
        latest_tot = max(1, int(latest_info["total"]))
        latest_corr = int(latest_info["correct"])
        latest_acc = round((latest_corr / latest_tot) * 100)
        acc_pct = round((b["correct"] / b["total"]) * 100)

        matched_ts = stats_by_key.get((t_key, doc_lower)) or stats_by_key.get((t_key, ""))
        if attempt_cnt >= 2:
            prev_accs = [
                round((b["attempt_map"][a]["correct"] / max(1, b["attempt_map"][a]["total"])) * 100)
                for a in b["attempt_order"][:-1]
            ]
            prev_avg = sum(prev_accs) / len(prev_accs)
            delta = round(latest_acc - prev_avg)
            trend = "improving" if delta >= 5 else ("declining" if delta <= -5 else "stable")
        else:
            delta = 0
            trend = "single_attempt"

        if matched_ts and matched_ts.get("total", 0) > 0:
            m_status = matched_ts.get("mastery_status") or "Insufficient Evidence"
            m_score = matched_ts.get("mastery_score")
            ev_note = matched_ts.get("evidence_note") or ""
            rec_action = matched_ts.get("recommended_action") or _build_topic_recommendation(
                b["topic"], m_status, acc_pct, trend, subject_id, source_file=b["file"]
            )
            display_topic = matched_ts.get("topic") or b["topic"]
            page_num = int(matched_ts.get("page") or b["page"] or 1)
        else:
            # Compute consistent Phase 2 evidence status for recorded topic attempts
            recent_pct = latest_acc
            cons_pct = min(100, round((attempt_cnt / max(1, int(cfg["min_attempts_for_strong"]))) * 100))
            m_score = round(cfg["weight_overall"] * acc_pct + cfg["weight_recent"] * recent_pct + cfg["weight_consistency"] * cons_pct)
            if b["total"] < int(cfg["min_questions_for_evidence"]):
                m_status = "Insufficient Evidence"
                ev_note = f"Only {b['total']} question(s) answered across {attempt_cnt} attempt(s) — needs >= {int(cfg['min_questions_for_evidence'])} to diagnose."
            elif (
                b["total"] >= int(cfg["min_questions_for_strong"])
                and attempt_cnt >= int(cfg["min_attempts_for_strong"])
                and m_score >= float(cfg["strong_score_threshold"])
                and recent_pct >= float(cfg["strong_recent_threshold"])
            ):
                m_status = "Strong"
                ev_note = f"Consistent strong performance across {attempt_cnt} attempts ({b['correct']}/{b['total']})."
            elif m_score >= float(cfg["improving_score_threshold"]):
                m_status = "Improving"
                ev_note = f"Moderate or recovering accuracy ({b['correct']}/{b['total']}, {acc_pct}%)."
            else:
                m_status = "Needs Revision"
                ev_note = f"Accuracy {acc_pct}% ({b['correct']}/{b['total']}) indicates gaps needing revision."
            rec_action = _build_topic_recommendation(
                b["topic"], m_status, acc_pct, trend, subject_id, source_file=b["file"]
            )
            display_topic = b["topic"]
            page_num = int(b["page"] or 1)

        row_obj = {
            "topic": display_topic,
            "subject_id": subject_id,
            "subject_name": sub_display,
            "file": b["file"],
            "page": page_num,
            "attempt_count": attempt_cnt,
            "correct": b["correct"],
            "total": b["total"],
            "accuracy_pct": acc_pct,
            "latest_attempt_id": latest_id,
            "latest_attempt_at": latest_info["created_at"],
            "latest_score": f"{latest_corr}/{latest_tot}",
            "latest_accuracy_pct": latest_acc,
            "mastery_score": m_score,
            "mastery_status": m_status,
            "trend": trend,
            "trend_delta": delta,
            "evidence_note": ev_note,
            "recommended_action": rec_action,
        }

        g_key = (subject_id, b["file"])
        if g_key not in grouped:
            grouped[g_key] = {
                "subject_id": subject_id,
                "subject_name": sub_display,
                "document": b["file"],
                "total_topics": 0,
                "strong_count": 0,
                "improving_count": 0,
                "needs_revision_count": 0,
                "insufficient_evidence_count": 0,
                "questions_attempted": 0,
                "questions_correct": 0,
                "latest_attempt_at": "",
                "topics": [],
            }
        g = grouped[g_key]
        g["topics"].append(row_obj)
        g["total_topics"] += 1
        g["questions_attempted"] += b["total"]
        g["questions_correct"] += b["correct"]
        if latest_info["created_at"] > g["latest_attempt_at"]:
            g["latest_attempt_at"] = latest_info["created_at"]
        if m_status == "Strong":
            g["strong_count"] += 1
        elif m_status == "Improving":
            g["improving_count"] += 1
        elif m_status == "Needs Revision":
            g["needs_revision_count"] += 1
        else:
            g["insufficient_evidence_count"] += 1

    out_groups = list(grouped.values())
    for g in out_groups:
        g["topics"].sort(key=lambda x: (str(x.get("latest_attempt_at") or ""), str(x.get("topic") or "")), reverse=True)
    out_groups.sort(key=lambda g: (str(g.get("latest_attempt_at") or ""), str(g.get("subject_name") or ""), str(g.get("document") or "")), reverse=True)
    return out_groups


def compute_multi_subject_learning_progress(
    student_id: str,
    subject_progress_list: List[Dict[str, Any]],
    mastery_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Combine per-subject progress payloads for one student while preserving Subject + Document groups."""
    cfg = {**DEFAULT_MASTERY_CONFIG, **(mastery_config or {})}
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID

    all_topics: List[Dict[str, Any]] = []
    all_groups: List[Dict[str, Any]] = []
    all_history_groups: List[Dict[str, Any]] = []
    all_attempts: List[Dict[str, Any]] = []
    raw_q_total = 0
    raw_q_corr = 0

    for p in subject_progress_list:
        all_topics.extend(p.get("topic_stats") or [])
        all_groups.extend(p.get("document_groups") or [])
        all_history_groups.extend(p.get("history_groups") or [])
        all_attempts.extend(p.get("recent_attempts") or [])
        gd = p.get("gap_detector") or {}
        raw_q_total += int(gd.get("questions_attempted") or 0)
        raw_q_corr += int(gd.get("questions_correct") or 0)

    all_history_groups.sort(
        key=lambda g: (str(g.get("latest_attempt_at") or ""), str(g.get("subject_name") or ""), str(g.get("document") or "")),
        reverse=True,
    )

    all_attempts.sort(key=lambda a: str(a.get("created_at") or ""), reverse=True)
    gap_strong = [t for t in all_topics if t.get("mastery_status") == "Strong"]
    gap_improving = [t for t in all_topics if t.get("mastery_status") == "Improving"]
    gap_needs_revision = [t for t in all_topics if t.get("mastery_status") == "Needs Revision"]
    gap_insufficient = [t for t in all_topics if t.get("mastery_status") == "Insufficient Evidence"]
    gap_not_assessed = [t for t in all_topics if t.get("mastery_status") == "Not Assessed"]

    assessed_topics = [t for t in all_topics if int(t.get("total") or 0) > 0]
    total_basis = len(all_topics)
    mastered_pct = min(100, round((len(gap_strong) / total_basis) * 100)) if total_basis > 0 else 0
    coverage_pct = min(100, round((len(assessed_topics) / total_basis) * 100)) if total_basis > 0 else 0
    acc_pct = round((raw_q_corr / raw_q_total) * 100) if raw_q_total > 0 else None

    sample_rules = (subject_progress_list[0].get("gap_detector") or {}).get("mastery_rules") if subject_progress_list else None
    sample_expl = (subject_progress_list[0].get("gap_detector") or {}).get("metric_explanations") if subject_progress_list else None
    if not sample_rules:
        sample_rules = {
            "formula": (
                f"{round(cfg['weight_overall']*100)}% Overall Accuracy + "
                f"{round(cfg['weight_recent']*100)}% Recent Accuracy (last {cfg['recent_window']} Qs) + "
                f"{round(cfg['weight_consistency']*100)}% Attempt Consistency"
            ),
            "min_questions_for_evidence": cfg["min_questions_for_evidence"],
            "min_questions_for_strong": cfg["min_questions_for_strong"],
            "min_attempts_for_strong": cfg["min_attempts_for_strong"],
            "strong_score_threshold": cfg["strong_score_threshold"],
            "strong_recent_threshold": cfg["strong_recent_threshold"],
            "improving_score_threshold": cfg["improving_score_threshold"],
        }
    if not sample_expl:
        sample_expl = {
            "strong": "Topics with >=5 questions across >=2 attempts and >=80% mastery score.",
            "improving": "Topics with >=3 questions showing moderate accuracy or recovery.",
            "needs_revision": "Topics needing targeted review based on low or declining quiz accuracy.",
            "insufficient_evidence": "Topics attempted in quizzes but still needing more questions or attempts before confirming mastery.",
            "not_assessed": "Active topics in this selected scope with 0 quiz questions attempted so far.",
            "overall_progress": "Percentage of active topics classified as Strong (verified mastery).",
            "assessed_coverage": "Percentage of active topics with at least 1 quiz question attempted.",
        }

    return {
        "subject_id": "__all__",
        "subject_name": "All Subjects",
        "student_id": sid,
        "source_document": "",
        "has_sufficient_data": raw_q_total > 0,
        "insufficient_data_message": "" if raw_q_total > 0 else "Not enough data yet.",
        "topic_stats": all_topics,
        "document_groups": all_groups,
        "history_groups": all_history_groups,
        "summary_counts": {
            "total_topics": total_basis,
            "assessed": len(assessed_topics),
            "mastered": len(gap_strong),
            "gap_improving": len(gap_improving),
            "needs_revision": len(gap_needs_revision),
            "insufficient_evidence": len(gap_insufficient),
            "gap_not_assessed": len(gap_not_assessed),
        },
        "gap_detector": {
            "overall_progress_pct": mastered_pct,
            "assessed_coverage_pct": coverage_pct,
            "overall_accuracy_pct": acc_pct,
            "questions_attempted": raw_q_total,
            "questions_correct": raw_q_corr,
            "strong_topics": gap_strong,
            "improving_topics": gap_improving,
            "needs_revision_topics": gap_needs_revision,
            "insufficient_evidence_topics": gap_insufficient,
            "not_assessed_topics": gap_not_assessed,
            "metric_explanations": sample_expl,
            "mastery_rules": sample_rules,
        },
        "weak_topics": [t for t in all_topics if t.get("status") == "Needs attention"],
        "strong_topics": [t for t in all_topics if t.get("status") == "Strong"],
        "recent_attempts": all_attempts[:15],
    }


# -----------------------------------------------------------------------------
# Personal Learning Profile Helpers
# -----------------------------------------------------------------------------

def _row_to_learning_profile(row: sqlite3.Row) -> Dict[str, Any]:
    """Convert a SQLite student_learning_profiles row to an API-safe dictionary."""
    try:
        subjects = json.loads(row["subjects_of_interest_json"] or "[]")
        if not isinstance(subjects, list):
            subjects = []
    except Exception:
        subjects = []
    try:
        exams = json.loads(row["upcoming_exam_dates_json"] or "[]")
        if not isinstance(exams, list):
            exams = []
    except Exception:
        exams = []
    return {
        "student_id": row["student_id"],
        "education_level": row["education_level"],
        "course_or_class": row["course_or_class"] or "",
        "subjects_of_interest": [str(s).strip() for s in subjects if str(s).strip()],
        "learning_goal": row["learning_goal"] or "",
        "upcoming_exam_dates": [
            {
                "label": str(item.get("label") or "Exam").strip(),
                "date": str(item.get("date") or "").strip(),
            }
            for item in exams
            if isinstance(item, dict) and str(item.get("date") or "").strip()
        ],
        "preferred_explanation_style": row["preferred_explanation_style"],
        "daily_study_hours": row["daily_study_hours"],
        "timezone": (str(row["timezone"] or "").strip() if "timezone" in row.keys() else ""),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def get_student_learning_profile(
    student_id: str = DEFAULT_STUDENT_ID,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Load persisted Personal Learning Profile for a specific student, or None if not set up yet."""
    target = db_path or DB_PATH
    init_db(target)
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    with get_conn(target) as conn:
        row = conn.execute(
            "SELECT * FROM student_learning_profiles WHERE student_id = ?",
            (sid,),
        ).fetchone()
        return _row_to_learning_profile(row) if row else None


def upsert_student_learning_profile(
    student_id: str,
    profile_data: Dict[str, Any],
    merge_existing: bool = False,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create or update a student's persistent learning profile scoped strictly to student_id.
    When merge_existing=True and a profile already exists, omitted keys preserve existing saved values.
    """
    target = db_path or DB_PATH
    init_db(target)
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    now = utc_now_iso()

    with get_conn(target) as conn:
        _ensure_student_in_conn(conn, sid)
        existing_row = conn.execute(
            "SELECT * FROM student_learning_profiles WHERE student_id = ?",
            (sid,),
        ).fetchone()
        existing = _row_to_learning_profile(existing_row) if existing_row else None

        if merge_existing and existing:
            merged = dict(existing)
            merged.update(profile_data)
        else:
            merged = dict(profile_data)

        education_level = merged.get("education_level") or "Other"
        course_or_class = str(merged.get("course_or_class") or "").strip()
        subjects_of_interest = merged.get("subjects_of_interest") or []
        learning_goal = str(merged.get("learning_goal") or "").strip()
        upcoming_exam_dates = merged.get("upcoming_exam_dates") or []
        preferred_explanation_style = merged.get("preferred_explanation_style") or "Detailed"
        daily_study_hours = merged.get("daily_study_hours")
        raw_tz = merged.get("timezone") if "timezone" in merged else (existing.get("timezone", "") if existing else "")
        tz_clean = normalize_iana_timezone(raw_tz) if str(raw_tz or "").strip() else ""
        if str(raw_tz or "").strip() and not tz_clean:
            raise ValueError(f"Invalid IANA timezone '{raw_tz}'.")
        created_at = existing["created_at"] if existing else now

        conn.execute(
            """
            INSERT INTO student_learning_profiles (
                student_id,
                education_level,
                course_or_class,
                subjects_of_interest_json,
                learning_goal,
                upcoming_exam_dates_json,
                preferred_explanation_style,
                daily_study_hours,
                timezone,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                education_level = excluded.education_level,
                course_or_class = excluded.course_or_class,
                subjects_of_interest_json = excluded.subjects_of_interest_json,
                learning_goal = excluded.learning_goal,
                upcoming_exam_dates_json = excluded.upcoming_exam_dates_json,
                preferred_explanation_style = excluded.preferred_explanation_style,
                daily_study_hours = excluded.daily_study_hours,
                timezone = excluded.timezone,
                updated_at = excluded.updated_at
            """,
            (
                sid,
                education_level,
                course_or_class,
                json.dumps(subjects_of_interest, ensure_ascii=False),
                learning_goal,
                json.dumps(upcoming_exam_dates, ensure_ascii=False),
                preferred_explanation_style,
                daily_study_hours,
                tz_clean or "",
                created_at,
                now,
            ),
        )
        _bump_report_epoch_in_conn(conn, sid)
        saved_row = conn.execute(
            "SELECT * FROM student_learning_profiles WHERE student_id = ?",
            (sid,),
        ).fetchone()
        return _row_to_learning_profile(saved_row)


# -----------------------------------------------------------------------------
# Phase 6A: Pomodoro Focus Timer Persistence & State Engine
# -----------------------------------------------------------------------------

POMODORO_DEFAULT_FOCUS_MIN = 25
POMODORO_DEFAULT_SHORT_BREAK_MIN = 5
POMODORO_DEFAULT_LONG_BREAK_MIN = 15
POMODORO_CYCLE_TARGET = 4
POMODORO_SESSION_TYPES = ("focus", "short_break", "long_break")


def _parse_iso_utc(raw_iso: Optional[str]) -> Optional[datetime.datetime]:
    """Parse an ISO-8601 timestamp cleanly into an aware UTC datetime."""
    raw = str(raw_iso or "").strip()
    if not raw:
        return None
    try:
        dt = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc)
    except ValueError:
        return None


def _norm_now_utc(now_dt: Optional[datetime.datetime] = None) -> datetime.datetime:
    if now_dt is None:
        return datetime.datetime.now(datetime.timezone.utc)
    if now_dt.tzinfo is None:
        return now_dt.replace(tzinfo=datetime.timezone.utc)
    return now_dt.astimezone(datetime.timezone.utc)


def get_pomodoro_preferences(student_id: str = DEFAULT_STUDENT_ID) -> Dict[str, Any]:
    """Return Pomodoro timer duration preferences for `student_id` with sensible defaults."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        row = conn.execute(
            "SELECT * FROM pomodoro_preferences WHERE student_id = ?",
            (sid,),
        ).fetchone()
        if row:
            return {
                "student_id": sid,
                "focus_minutes": int(row["focus_minutes"]),
                "short_break_minutes": int(row["short_break_minutes"]),
                "long_break_minutes": int(row["long_break_minutes"]),
                "updated_at": row["updated_at"],
            }
    return {
        "student_id": sid,
        "focus_minutes": POMODORO_DEFAULT_FOCUS_MIN,
        "short_break_minutes": POMODORO_DEFAULT_SHORT_BREAK_MIN,
        "long_break_minutes": POMODORO_DEFAULT_LONG_BREAK_MIN,
        "updated_at": "",
    }


def upsert_pomodoro_preferences(
    student_id: str,
    *,
    focus_minutes: int,
    short_break_minutes: int,
    long_break_minutes: int,
) -> Dict[str, Any]:
    """Validate and persist Pomodoro duration settings strictly scoped to `student_id`."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    f_min = int(focus_minutes)
    sb_min = int(short_break_minutes)
    lb_min = int(long_break_minutes)
    if f_min < 1 or f_min > 90:
        raise ValueError("Focus duration must be between 1 and 90 minutes.")
    if sb_min < 1 or sb_min > 30:
        raise ValueError("Short break duration must be between 1 and 30 minutes.")
    if lb_min < 1 or lb_min > 60:
        raise ValueError("Long break duration must be between 1 and 60 minutes.")

    now_iso = utc_now_iso()
    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        conn.execute(
            """
            INSERT INTO pomodoro_preferences (
                student_id, focus_minutes, short_break_minutes, long_break_minutes, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(student_id) DO UPDATE SET
                focus_minutes = excluded.focus_minutes,
                short_break_minutes = excluded.short_break_minutes,
                long_break_minutes = excluded.long_break_minutes,
                updated_at = excluded.updated_at
            """,
            (sid, f_min, sb_min, lb_min, now_iso),
        )
    return {
        "student_id": sid,
        "focus_minutes": f_min,
        "short_break_minutes": sb_min,
        "long_break_minutes": lb_min,
        "updated_at": now_iso,
    }


def _serialize_pomodoro_session(row: sqlite3.Row, now_dt: Optional[datetime.datetime] = None) -> Dict[str, Any]:
    d = dict(row)
    now_ref = _norm_now_utc(now_dt)
    planned = max(1, int(d.get("planned_duration_seconds") or 1500))
    status = str(d.get("status") or "cancelled")
    rem = int(d.get("remaining_seconds") or 0)
    elapsed = int(d.get("actual_active_seconds") or 0)

    if status == "running":
        end_dt = _parse_iso_utc(d.get("expected_end_timestamp"))
        if end_dt is not None:
            diff = (end_dt - now_ref).total_seconds()
            rem = max(0, min(planned, int(diff + 0.999))) if diff > 0 else 0
            elapsed = max(0, min(planned, planned - rem))
    elif status == "paused":
        rem = max(0, min(planned, rem))
        elapsed = max(0, min(planned, planned - rem))
    elif status == "completed":
        rem = 0
        elapsed = int(d.get("actual_active_seconds") or planned)

    d["planned_duration_seconds"] = planned
    d["remaining_seconds"] = rem
    d["actual_active_seconds"] = elapsed
    d["can_complete"] = bool(status == "running" and rem <= 2)
    raw_lbl = str(d.get("linked_task_label") or "").strip()
    if raw_lbl:
        if " — " in raw_lbl:
            sub_part, top_part = raw_lbl.split(" — ", 1)
            clean_top, _ = planner_engine.clean_topic_title_and_unit(top_part)
            d["linked_task_label"] = f"{sub_part} — {clean_top or top_part}"
        else:
            clean_top, _ = planner_engine.clean_topic_title_and_unit(raw_lbl)
            d["linked_task_label"] = clean_top or raw_lbl
    return d


def _compute_cycle_info_in_conn(conn: sqlite3.Connection, sid: str) -> Dict[str, Any]:
    """
    Count completed `focus` sessions since the last completed/skipped `long_break`
    so every 4 completed focus sessions cleanly offers a 15-min long break without forcing it.
    """
    rows = conn.execute(
        """
        SELECT session_type, status, completion_timestamp, updated_at
        FROM pomodoro_sessions
        WHERE student_id = ? AND status IN ('completed', 'skipped')
        ORDER BY COALESCE(NULLIF(completion_timestamp, ''), updated_at) DESC, created_at DESC
        LIMIT 40
        """,
        (sid,),
    ).fetchall()

    completed_in_cycle = 0
    last_completed_type = ""
    for idx_r, r in enumerate(rows):
        stype = r["session_type"]
        st = r["status"]
        if idx_r == 0 and st == "completed":
            last_completed_type = stype
        if stype == "long_break":
            # Reset cycle cleanly after completing (or skipping) a long break
            break
        if stype == "focus" and st == "completed":
            completed_in_cycle += 1

    cycle_capped = min(POMODORO_CYCLE_TARGET, completed_in_cycle)
    offer_long_break = bool(completed_in_cycle >= POMODORO_CYCLE_TARGET and last_completed_type == "focus")
    if offer_long_break:
        next_suggested = "long_break"
    elif last_completed_type == "focus":
        next_suggested = "short_break"
    else:
        next_suggested = "focus"

    return {
        "completed_in_cycle": cycle_capped,
        "target_cycle": POMODORO_CYCLE_TARGET,
        "offer_long_break": offer_long_break,
        "next_suggested_mode": next_suggested,
        "last_completed_type": last_completed_type,
    }


def get_pomodoro_state(
    student_id: str = DEFAULT_STUDENT_ID,
    now_dt: Optional[datetime.datetime] = None,
    history_limit: int = 30,
) -> Dict[str, Any]:
    """Return active Pomodoro session (if any), cycle progress, preferences, and completed focus history."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    now_ref = _norm_now_utc(now_dt)
    prefs = get_pomodoro_preferences(sid)

    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        active_row = conn.execute(
            """
            SELECT * FROM pomodoro_sessions
            WHERE student_id = ? AND status IN ('running', 'paused')
            ORDER BY updated_at DESC LIMIT 1
            """,
            (sid,),
        ).fetchone()
        active_session = _serialize_pomodoro_session(active_row, now_ref) if active_row else None

        hist_rows = conn.execute(
            """
            SELECT * FROM pomodoro_sessions
            WHERE student_id = ? AND session_type = 'focus' AND status = 'completed'
            ORDER BY COALESCE(NULLIF(completion_timestamp, ''), created_at) DESC
            LIMIT ?
            """,
            (sid, max(1, min(100, int(history_limit)))),
        ).fetchall()
        history = [_serialize_pomodoro_session(r, now_ref) for r in hist_rows]

        totals_row = conn.execute(
            """
            SELECT
                COUNT(*) AS completed_focus_count,
                COALESCE(SUM(actual_active_seconds), 0) AS total_focus_seconds
            FROM pomodoro_sessions
            WHERE student_id = ? AND session_type = 'focus' AND status = 'completed'
            """,
            (sid,),
        ).fetchone()

        cycle = _compute_cycle_info_in_conn(conn, sid)

    return {
        "student_id": sid,
        "server_now": now_ref.isoformat(),
        "preferences": prefs,
        "active_session": active_session,
        "cycle": cycle,
        "history": history,
        "summary": {
            "completed_focus_count": int(totals_row["completed_focus_count"] or 0),
            "total_focus_seconds": int(totals_row["total_focus_seconds"] or 0),
        },
    }


def start_pomodoro_session(
    student_id: str,
    *,
    session_type: str = "focus",
    duration_minutes: Optional[int] = None,
    linked_task_id: Optional[int] = None,
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """Start a timestamp-anchored Pomodoro session scoped strictly to `student_id`."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_type = str(session_type or "focus").strip().lower()
    if clean_type not in POMODORO_SESSION_TYPES:
        raise ValueError(f"Invalid session_type '{session_type}'. Must be focus, short_break, or long_break.")

    prefs = get_pomodoro_preferences(sid)
    if duration_minutes is None:
        dur_min = (
            prefs["focus_minutes"]
            if clean_type == "focus"
            else (prefs["short_break_minutes"] if clean_type == "short_break" else prefs["long_break_minutes"])
        )
    else:
        dur_min = int(duration_minutes)

    max_allowed = 90 if clean_type == "focus" else (30 if clean_type == "short_break" else 60)
    if dur_min < 1 or dur_min > max_allowed:
        raise ValueError(f"Duration for {clean_type} must be between 1 and {max_allowed} minutes.")

    planned_sec = dur_min * 60
    task_id_val: Optional[int] = None
    task_label = ""
    task_sub_id = ""
    if linked_task_id is not None:
        tid = int(linked_task_id)
        if not verify_task_ownership(tid, sid):
            raise PermissionError("Unauthorized or missing study task.")
        with get_conn() as conn:
            t_row = conn.execute(
                """
                SELECT st.id, st.topic, st.subject_id, st.subject_name, s.name AS subj_display
                FROM study_tasks st
                LEFT JOIN subjects s ON st.subject_id = s.id
                WHERE st.id = ?
                """,
                (tid,),
            ).fetchone()
            if not t_row:
                raise PermissionError("Study task not found.")
            task_id_val = int(t_row["id"])
            task_sub_id = str(t_row["subject_id"] or "")
            sub_lbl = str(t_row["subj_display"] or t_row["subject_name"] or "").strip()
            raw_topic = str(t_row["topic"] or "").strip()
            clean_topic, _ = planner_engine.clean_topic_title_and_unit(raw_topic)
            t_topic = clean_topic or raw_topic
            task_label = f"{sub_lbl} — {t_topic}" if (sub_lbl and t_topic) else (t_topic or sub_lbl)

    now_ref = _norm_now_utc(now_dt)
    now_iso = now_ref.isoformat()
    end_iso = (now_ref + datetime.timedelta(seconds=planned_sec)).isoformat()
    sess_id = f"pom_{uuid.uuid4().hex[:14]}"

    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        existing_active = conn.execute(
            "SELECT id, status FROM pomodoro_sessions WHERE student_id = ? AND status IN ('running', 'paused') LIMIT 1",
            (sid,),
        ).fetchone()
        if existing_active:
            raise RuntimeError("An active Pomodoro session is already in progress. Pause, reset, or cancel it first.")

        cycle = _compute_cycle_info_in_conn(conn, sid)
        conn.execute(
            """
            INSERT INTO pomodoro_sessions (
                id, student_id, session_type, status, planned_duration_seconds,
                actual_active_seconds, remaining_seconds, start_timestamp, expected_end_timestamp,
                paused_at, completion_timestamp, linked_task_id, linked_task_label, linked_subject_id,
                cycle_completed_count, created_at, updated_at
            ) VALUES (?, ?, ?, 'running', ?, 0, ?, ?, ?, '', '', ?, ?, ?, ?, ?, ?)
            """,
            (
                sess_id,
                sid,
                clean_type,
                planned_sec,
                planned_sec,
                now_iso,
                end_iso,
                task_id_val,
                task_label,
                task_sub_id,
                int(cycle["completed_in_cycle"]),
                now_iso,
                now_iso,
            ),
        )
        saved_row = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (sess_id,)).fetchone()
        return _serialize_pomodoro_session(saved_row, now_ref)


def pause_pomodoro_session(
    student_id: str,
    session_id: str,
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """Pause an owned running session, preserving exact remaining seconds calculated from expected_end_timestamp."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_id = (session_id or "").strip()
    now_ref = _norm_now_utc(now_dt)
    now_iso = now_ref.isoformat()

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        if not row or (row["student_id"] or DEFAULT_STUDENT_ID) != sid:
            return {"ok": False, "status": "not_found", "error": "Timer session not found."}
        if row["status"] != "running":
            return {"ok": False, "status": row["status"], "error": f"Cannot pause session with status '{row['status']}'."}

        ser = _serialize_pomodoro_session(row, now_ref)
        rem = int(ser["remaining_seconds"])
        elapsed = int(ser["actual_active_seconds"])
        conn.execute(
            """
            UPDATE pomodoro_sessions
            SET status = 'paused', remaining_seconds = ?, actual_active_seconds = ?,
                paused_at = ?, expected_end_timestamp = '', updated_at = ?
            WHERE id = ? AND student_id = ? AND status = 'running'
            """,
            (rem, elapsed, now_iso, now_iso, clean_id, sid),
        )
        upd = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        return {"ok": True, "session": _serialize_pomodoro_session(upd, now_ref)}


def resume_pomodoro_session(
    student_id: str,
    session_id: str,
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """Resume an owned paused session from its preserved remaining duration using fresh timestamps."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_id = (session_id or "").strip()
    now_ref = _norm_now_utc(now_dt)
    now_iso = now_ref.isoformat()

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        if not row or (row["student_id"] or DEFAULT_STUDENT_ID) != sid:
            return {"ok": False, "status": "not_found", "error": "Timer session not found."}
        if row["status"] != "paused":
            return {"ok": False, "status": row["status"], "error": f"Cannot resume session with status '{row['status']}'."}

        rem = max(0, int(row["remaining_seconds"] or 0))
        new_end_iso = (now_ref + datetime.timedelta(seconds=rem)).isoformat()
        conn.execute(
            """
            UPDATE pomodoro_sessions
            SET status = 'running', expected_end_timestamp = ?, paused_at = '', updated_at = ?
            WHERE id = ? AND student_id = ? AND status = 'paused'
            """,
            (new_end_iso, now_iso, clean_id, sid),
        )
        upd = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        return {"ok": True, "session": _serialize_pomodoro_session(upd, now_ref)}


def finish_pomodoro_session_early(
    student_id: str,
    session_id: str,
    *,
    new_status: str = "cancelled",
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """Reset, cancel, or skip a running/paused Pomodoro session without counting it as completed focus."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_id = (session_id or "").strip()
    if new_status not in ("cancelled", "skipped"):
        raise ValueError("Early stop status must be 'cancelled' or 'skipped'.")
    now_ref = _norm_now_utc(now_dt)
    now_iso = now_ref.isoformat()

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        if not row or (row["student_id"] or DEFAULT_STUDENT_ID) != sid:
            return {"ok": False, "status": "not_found", "error": "Timer session not found."}
        if row["status"] not in ("running", "paused"):
            return {"ok": False, "status": row["status"], "error": f"Session already {row['status']}."}

        ser = _serialize_pomodoro_session(row, now_ref)
        elapsed = int(ser["actual_active_seconds"])
        # Never credit partial/reset/cancelled focus sessions as full planned completions
        elapsed = min(elapsed, max(0, int(row["planned_duration_seconds"] or 0) - 1))
        conn.execute(
            """
            UPDATE pomodoro_sessions
            SET status = ?, actual_active_seconds = ?, remaining_seconds = 0,
                expected_end_timestamp = '', completion_timestamp = '', updated_at = ?
            WHERE id = ? AND student_id = ? AND status IN ('running', 'paused')
            """,
            (new_status, elapsed, now_iso, clean_id, sid),
        )
        upd = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        return {"ok": True, "session": _serialize_pomodoro_session(upd, now_ref)}


def complete_pomodoro_session(
    student_id: str,
    session_id: str,
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """
    Validate elapsed server timestamps and atomically mark a running Pomodoro session as `completed`.
    Guarantees:
    - Rejects premature completion when remaining time > 2 seconds.
    - Prevents duplicate completion on concurrent requests or browser reloads (`WHERE status = 'running'`).
    - Never alters linked study_tasks status or mastery scores.
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    clean_id = (session_id or "").strip()
    now_ref = _norm_now_utc(now_dt)
    now_iso = now_ref.isoformat()

    with get_conn() as conn:
        row = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        if not row or (row["student_id"] or DEFAULT_STUDENT_ID) != sid:
            return {"ok": False, "reason": "not_found", "error": "Timer session not found."}

        cur_status = str(row["status"] or "")
        if cur_status == "completed":
            return {
                "ok": False,
                "reason": "already_completed",
                "error": "This timer session was already completed.",
                "session": _serialize_pomodoro_session(row, now_ref),
            }
        if cur_status != "running":
            return {
                "ok": False,
                "reason": "invalid_state",
                "error": f"Cannot complete a session with status '{cur_status}'.",
                "session": _serialize_pomodoro_session(row, now_ref),
            }

        end_dt = _parse_iso_utc(row["expected_end_timestamp"])
        if end_dt is None:
            return {"ok": False, "reason": "invalid_state", "error": "Missing expected end timestamp."}

        rem_exact = (end_dt - now_ref).total_seconds()
        if rem_exact > 2.0:
            return {
                "ok": False,
                "reason": "not_elapsed",
                "remaining_seconds": int(rem_exact),
                "error": f"Timer has {int(rem_exact)}s remaining and cannot be completed prematurely.",
            }

        planned = max(1, int(row["planned_duration_seconds"] or 1500))
        active_sec = max(0, planned - max(0, int(round(rem_exact))))
        prev_cycle = _compute_cycle_info_in_conn(conn, sid)
        new_cycle_count = (
            min(POMODORO_CYCLE_TARGET, int(prev_cycle["completed_in_cycle"]) + 1)
            if row["session_type"] == "focus"
            else (0 if row["session_type"] == "long_break" else int(prev_cycle["completed_in_cycle"]))
        )

        cur_upd = conn.execute(
            """
            UPDATE pomodoro_sessions
            SET status = 'completed',
                actual_active_seconds = ?,
                remaining_seconds = 0,
                completion_timestamp = ?,
                cycle_completed_count = ?,
                updated_at = ?
            WHERE id = ? AND student_id = ? AND status = 'running'
            """,
            (active_sec, now_iso, new_cycle_count, now_iso, clean_id, sid),
        )
        if cur_upd.rowcount == 0:
            latest = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
            return {
                "ok": False,
                "reason": "already_completed",
                "error": "This timer session was already finalized.",
                "session": _serialize_pomodoro_session(latest, now_ref) if latest else None,
            }

        upd_row = conn.execute("SELECT * FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        _record_pomodoro_activity_in_conn(conn, sid, upd_row)
        _bump_report_epoch_in_conn(conn, sid)
        return {"ok": True, "session": _serialize_pomodoro_session(upd_row, now_ref)}


def clear_pomodoro_history(student_id: str) -> Dict[str, Any]:
    """Safely delete non-active Pomodoro session history and associated streak activity events."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id FROM pomodoro_sessions WHERE student_id = ? AND status IN ('completed', 'cancelled', 'skipped')",
            (sid,),
        ).fetchall()
        sess_ids = [r["id"] for r in rows]
        if sess_ids:
            placeholders = ",".join("?" for _ in sess_ids)
            conn.execute(
                f"DELETE FROM study_activity_events WHERE student_id = ? AND source_table = 'pomodoro_sessions' AND source_id IN ({placeholders})",
                (sid,) + tuple(sess_ids),
            )
        cur = conn.execute(
            "DELETE FROM pomodoro_sessions WHERE student_id = ? AND status IN ('completed', 'cancelled', 'skipped')",
            (sid,),
        )
        deleted = int(cur.rowcount or 0)
        if deleted > 0:
            _bump_report_epoch_in_conn(conn, sid)
    return {"deleted_sessions": deleted, "already_empty": deleted == 0}


def delete_pomodoro_session(session_id: str, student_id: str) -> Dict[str, Any]:
    """Safely delete one completed/cancelled/skipped Pomodoro session owned by `student_id` and sync streak events."""
    init_db()
    clean_id = (session_id or "").strip()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    if not clean_id:
        return {"ok": False, "status": "not_found", "deleted": False}

    with get_conn() as conn:
        row = conn.execute("SELECT id, student_id, status FROM pomodoro_sessions WHERE id = ?", (clean_id,)).fetchone()
        if not row:
            return {"ok": False, "status": "not_found", "deleted": False, "already_deleted": True}
        owner = (row["student_id"] or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
        if owner != sid:
            return {"ok": False, "status": "forbidden", "deleted": False}
        if row["status"] in ("running", "paused"):
            return {"ok": False, "status": "active", "deleted": False, "error": "Cannot delete an active timer session."}

        conn.execute(
            "DELETE FROM study_activity_events WHERE student_id = ? AND source_table = 'pomodoro_sessions' AND source_id = ?",
            (sid, clean_id),
        )
        cur = conn.execute("DELETE FROM pomodoro_sessions WHERE id = ? AND student_id = ?", (clean_id, sid))
        if cur.rowcount > 0:
            _bump_report_epoch_in_conn(conn, sid)
        return {"ok": cur.rowcount > 0, "status": "deleted" if cur.rowcount > 0 else "not_found", "deleted": cur.rowcount > 0}


# -----------------------------------------------------------------------------
# Phase 6B: Daily Study Streaks & Timezone Engine
# -----------------------------------------------------------------------------

DEFAULT_TIMEZONE = "UTC"
STREAK_MIN_FOCUS_SECONDS = 20 * 60
STREAK_MIN_QUIZ_ANSWERED = 3


def normalize_iana_timezone(tz_raw: Optional[str]) -> Optional[str]:
    """Validate and return an exact IANA timezone name (or None if invalid/empty)."""
    clean = str(tz_raw or "").strip()
    if not clean:
        return None
    try:
        ZoneInfo(clean)
        return clean
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        return None


def get_student_timezone_info(
    student_id: str = DEFAULT_STUDENT_ID,
    tz_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve the authoritative student timezone:
    1. Explicit valid `tz_override` (used in unit tests or explicit API queries when allowed).
    2. Student's configured `timezone` in `student_learning_profiles`.
    3. Safe documented default `'UTC'` (never hardcoded to a single region such as IST).
    """
    if tz_override:
        ov = normalize_iana_timezone(tz_override)
        if ov:
            return {"timezone": ov, "source": "override", "is_default": False}

    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    with get_conn() as conn:
        row = conn.execute(
            "SELECT timezone FROM student_learning_profiles WHERE student_id = ?",
            (sid,),
        ).fetchone()
        raw_tz = str(row["timezone"] or "").strip() if row else ""
        valid_tz = normalize_iana_timezone(raw_tz)
        if valid_tz:
            return {"timezone": valid_tz, "source": "profile", "is_default": False}

    return {"timezone": DEFAULT_TIMEZONE, "source": "default_utc", "is_default": True}


def _record_pomodoro_activity_in_conn(
    conn: sqlite3.Connection,
    sid: str,
    session_row: Optional[sqlite3.Row],
) -> bool:
    """Idempotently record a qualifying completed Pomodoro focus session (>= 20 active min)."""
    if not session_row:
        return False
    if str(session_row["session_type"] or "") != "focus":
        return False
    if str(session_row["status"] or "") != "completed":
        return False
    active_sec = int(session_row["actual_active_seconds"] or 0)
    if active_sec < STREAK_MIN_FOCUS_SECONDS:
        return False
    occurred_at = str(session_row["completion_timestamp"] or session_row["updated_at"] or "").strip()
    if _parse_iso_utc(occurred_at) is None:
        return False

    ev_id = f"act_pom_{session_row['id']}"
    now_iso = utc_now_iso()
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO study_activity_events (
            id, student_id, activity_type, source_table, source_id,
            subject_id, duration_seconds, answered_count, occurred_at, created_at
        ) VALUES (?, ?, 'pomodoro_focus', 'pomodoro_sessions', ?, ?, ?, 0, ?, ?)
        """,
        (
            ev_id,
            sid,
            str(session_row["id"]),
            str(session_row["linked_subject_id"] or ""),
            active_sec,
            occurred_at,
            now_iso,
        ),
    )
    return cur.rowcount > 0


def _record_quiz_activity_in_conn(
    conn: sqlite3.Connection,
    *,
    sid: str,
    attempt_id: str,
    subject_id: str,
    answered_count: int,
    occurred_at: str,
) -> bool:
    """Idempotently record a qualifying submitted quiz attempt (>= 3 answered questions)."""
    if int(answered_count or 0) < STREAK_MIN_QUIZ_ANSWERED:
        return False
    if _parse_iso_utc(occurred_at) is None:
        return False

    ev_id = f"act_quiz_{attempt_id}"
    now_iso = utc_now_iso()
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO study_activity_events (
            id, student_id, activity_type, source_table, source_id,
            subject_id, duration_seconds, answered_count, occurred_at, created_at
        ) VALUES (?, ?, 'quiz_attempt', 'quiz_attempts', ?, ?, 0, ?, ?, ?)
        """,
        (ev_id, sid, attempt_id, subject_id or "", int(answered_count), occurred_at, now_iso),
    )
    return cur.rowcount > 0


def _reconcile_student_activities_in_conn(conn: sqlite3.Connection, sid: str) -> None:
    """
    Reconcile `study_activity_events` strictly from source-of-truth tables (`pomodoro_sessions` and
    `quiz_attempts` + `question_attempts`) inside a SQLite transaction:
    - Removes orphaned or non-qualifying activity rows (e.g., deleted quizzes/sessions).
    - Idempotently backfills any pre-existing qualifying sessions/quizzes without duplicating.
    """
    conn.execute(
        """
        DELETE FROM study_activity_events
        WHERE student_id = ?
          AND source_table = 'pomodoro_sessions'
          AND NOT EXISTS (
              SELECT 1 FROM pomodoro_sessions ps
              WHERE ps.id = study_activity_events.source_id
                AND ps.student_id = study_activity_events.student_id
                AND ps.session_type = 'focus'
                AND ps.status = 'completed'
                AND ps.actual_active_seconds >= ?
          )
        """,
        (sid, STREAK_MIN_FOCUS_SECONDS),
    )
    conn.execute(
        """
        DELETE FROM study_activity_events
        WHERE student_id = ?
          AND source_table = 'quiz_attempts'
          AND NOT EXISTS (
              SELECT 1 FROM quiz_attempts qa
              WHERE qa.id = study_activity_events.source_id
                AND qa.student_id = study_activity_events.student_id
                AND (
                    SELECT COUNT(*) FROM question_attempts qqa
                    WHERE qqa.attempt_id = qa.id
                      AND qqa.selected_index IS NOT NULL
                      AND qqa.selected_index >= 0
                ) >= ?
          )
        """,
        (sid, STREAK_MIN_QUIZ_ANSWERED),
    )

    pom_rows = conn.execute(
        """
        SELECT * FROM pomodoro_sessions
        WHERE student_id = ?
          AND session_type = 'focus'
          AND status = 'completed'
          AND actual_active_seconds >= ?
        """,
        (sid, STREAK_MIN_FOCUS_SECONDS),
    ).fetchall()
    for pr in pom_rows:
        _record_pomodoro_activity_in_conn(conn, sid, pr)

    quiz_rows = conn.execute(
        """
        SELECT qa.id, qa.subject_id, qa.created_at,
               (
                   SELECT COUNT(*) FROM question_attempts qqa
                   WHERE qqa.attempt_id = qa.id
                     AND qqa.selected_index IS NOT NULL
                     AND qqa.selected_index >= 0
               ) AS answered_count
        FROM quiz_attempts qa
        WHERE qa.student_id = ?
        """,
        (sid,),
    ).fetchall()
    for qr in quiz_rows:
        if int(qr["answered_count"] or 0) >= STREAK_MIN_QUIZ_ANSWERED:
            _record_quiz_activity_in_conn(
                conn,
                sid=sid,
                attempt_id=str(qr["id"]),
                subject_id=str(qr["subject_id"] or ""),
                answered_count=int(qr["answered_count"]),
                occurred_at=str(qr["created_at"] or ""),
            )


def get_student_streak_summary(
    student_id: str = DEFAULT_STUDENT_ID,
    *,
    now_dt: Optional[datetime.datetime] = None,
    tz_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Calculate honest Daily Study Streak statistics from UTC activity events converted into
    the student's local calendar dates (handling midnight boundaries, DST, and empty histories).
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    tz_info = get_student_timezone_info(sid, tz_override=tz_override)
    tz_obj = ZoneInfo(tz_info["timezone"])
    now_ref = _norm_now_utc(now_dt)
    today_local = now_ref.astimezone(tz_obj).date()
    yesterday_local = today_local - datetime.timedelta(days=1)

    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        _reconcile_student_activities_in_conn(conn, sid)
        rows = conn.execute(
            """
            SELECT id, activity_type, source_table, source_id, subject_id,
                   duration_seconds, answered_count, occurred_at
            FROM study_activity_events
            WHERE student_id = ?
            ORDER BY occurred_at ASC
            """,
            (sid,),
        ).fetchall()

    by_date: Dict[datetime.date, Dict[str, int]] = {}
    qualifying_events = 0
    for r in rows:
        dt_utc = _parse_iso_utc(r["occurred_at"])
        if dt_utc is None:
            continue
        local_day = dt_utc.astimezone(tz_obj).date()
        # Exclude future-dated events strictly
        if local_day > today_local:
            continue
        qualifying_events += 1
        bucket = by_date.setdefault(
            local_day,
            {"focus_count": 0, "quiz_count": 0, "activity_count": 0, "focus_seconds": 0},
        )
        bucket["activity_count"] += 1
        if r["activity_type"] == "pomodoro_focus":
            bucket["focus_count"] += 1
            bucket["focus_seconds"] += int(r["duration_seconds"] or 0)
        elif r["activity_type"] == "quiz_attempt":
            bucket["quiz_count"] += 1

    active_dates = sorted(by_date.keys())
    active_set = set(active_dates)
    studied_today = today_local in active_set
    studied_yesterday = yesterday_local in active_set

    longest_streak = 0
    running = 0
    prev_d: Optional[datetime.date] = None
    for d in active_dates:
        if prev_d is not None and d == prev_d + datetime.timedelta(days=1):
            running += 1
        else:
            running = 1
        if running > longest_streak:
            longest_streak = running
        prev_d = d

    current_streak = 0
    anchor = today_local if studied_today else (yesterday_local if studied_yesterday else None)
    if anchor is not None:
        cursor = anchor
        while cursor in active_set:
            current_streak += 1
            cursor = cursor - datetime.timedelta(days=1)

    weekly_calendar: List[Dict[str, Any]] = []
    for offset in range(6, -1, -1):
        d = today_local - datetime.timedelta(days=offset)
        stats = by_date.get(d)
        weekly_calendar.append({
            "date": d.isoformat(),
            "weekday": d.strftime("%a"),
            "day_num": d.day,
            "is_today": d == today_local,
            "active": bool(stats),
            "focus_count": stats["focus_count"] if stats else 0,
            "quiz_count": stats["quiz_count"] if stats else 0,
            "activity_count": stats["activity_count"] if stats else 0,
            "focus_minutes": round((stats["focus_seconds"] if stats else 0) / 60),
        })

    if studied_today:
        streak_status = "active_today"
        status_label = "Studied today"
        status_message = "Qualifying study recorded today — your streak is up to date."
    elif current_streak > 0:
        streak_status = "at_risk"
        status_label = "Not yet studied"
        status_message = "Complete a focus session or quiz to keep your streak going."
    else:
        streak_status = "inactive"
        status_label = "Not yet studied"
        status_message = "Complete a focus session or quiz to keep your streak going."

    return {
        "student_id": sid,
        "current_streak": current_streak,
        "longest_streak": longest_streak,
        "studied_today": studied_today,
        "studied_yesterday": studied_yesterday,
        "total_active_days": len(active_dates),
        "qualifying_events_count": qualifying_events,
        "streak_status": streak_status,
        "today_status_label": status_label,
        "status_message": status_message,
        "today_local": today_local.isoformat(),
        "timezone": tz_info["timezone"],
        "timezone_source": tz_info["source"],
        "weekly_calendar": weekly_calendar,
        "rules": {
            "min_focus_minutes": STREAK_MIN_FOCUS_SECONDS // 60,
            "min_quiz_answered": STREAK_MIN_QUIZ_ANSWERED,
            "counts": [
                "Completed Pomodoro focus session with at least 20 minutes of active focus time",
                "Submitted quiz attempt with at least 3 answered questions",
            ],
            "excluded": [
                "Paused time, cancelled/reset/skipped timers, or focus sessions under 20 minutes",
                "Opening notes, generating quizzes, viewing flashcards, or visiting pages",
            ],
        },
    }


# -----------------------------------------------------------------------------
# Phase 7: Weekly Learning Report & Progress Insights Engine
# -----------------------------------------------------------------------------

def _bump_report_epoch_in_conn(conn: sqlite3.Connection, student_id: str) -> None:
    """Increment per-student cache invalidation token inside active mutation transaction."""
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    _ensure_student_in_conn(conn, sid)
    conn.execute(
        "UPDATE students SET report_epoch = COALESCE(report_epoch, 0) + 1 WHERE id = ?",
        (sid,),
    )


def get_student_report_epoch(student_id: str = DEFAULT_STUDENT_ID) -> int:
    """Read current invalidation epoch for `student_id`."""
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    with get_conn() as conn:
        row = conn.execute("SELECT report_epoch FROM students WHERE id = ?", (sid,)).fetchone()
        return int(row["report_epoch"] or 0) if row else 0


def _format_week_range_label(monday_d: datetime.date, sunday_d: datetime.date) -> str:
    if monday_d.year == sunday_d.year:
        if monday_d.month == sunday_d.month:
            return f"{monday_d.day} – {sunday_d.day} {sunday_d.strftime('%B %Y')}"
        return f"{monday_d.day} {monday_d.strftime('%B')} – {sunday_d.day} {sunday_d.strftime('%B %Y')}"
    return f"{monday_d.day} {monday_d.strftime('%B %Y')} – {sunday_d.day} {sunday_d.strftime('%B %Y')}"


def resolve_weekly_report_window(
    tz_name: str,
    week_start: Optional[str] = None,
    now_dt: Optional[datetime.datetime] = None,
) -> Dict[str, Any]:
    """
    Resolve Monday–Sunday local calendar bounds in `tz_name`.
    Rejects malformed dates and future weeks strictly beyond the current week.
    """
    tz_obj = ZoneInfo(normalize_iana_timezone(tz_name) or DEFAULT_TIMEZONE)
    now_ref = _norm_now_utc(now_dt)
    today_local = now_ref.astimezone(tz_obj).date()
    current_monday = today_local - datetime.timedelta(days=today_local.weekday())
    current_sunday = current_monday + datetime.timedelta(days=6)

    if week_start is not None and str(week_start).strip():
        raw_ws = str(week_start).strip()
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_ws):
            raise ValueError("Invalid week_start format. Expected YYYY-MM-DD.")
        try:
            parsed = datetime.date.fromisoformat(raw_ws)
        except ValueError:
            raise ValueError(f"Invalid calendar date '{raw_ws}' for week_start.")
        if parsed > current_sunday:
            raise ValueError("Cannot generate a weekly report for a future week.")
        week_monday = parsed - datetime.timedelta(days=parsed.weekday())
        if week_monday > current_monday:
            raise ValueError("Cannot generate a weekly report for a future week.")
    else:
        week_monday = current_monday

    week_sunday = week_monday + datetime.timedelta(days=6)
    is_current_week = week_monday == current_monday
    elapsed_days = (today_local - week_monday).days + 1 if is_current_week else 7
    elapsed_days = max(1, min(7, elapsed_days))
    max_included_local = min(week_sunday, today_local)

    # Padded UTC window bounds for indexed SQL pre-filtering (+- 1 day safety margin around timezone edges)
    start_utc_dt = datetime.datetime.combine(week_monday - datetime.timedelta(days=1), datetime.time.min, tzinfo=tz_obj).astimezone(datetime.timezone.utc)
    end_utc_dt = datetime.datetime.combine(week_sunday + datetime.timedelta(days=2), datetime.time.min, tzinfo=tz_obj).astimezone(datetime.timezone.utc)

    return {
        "tz_obj": tz_obj,
        "today_local": today_local,
        "week_monday": week_monday,
        "week_sunday": week_sunday,
        "max_included_local": max_included_local,
        "is_current_week": is_current_week,
        "elapsed_days": elapsed_days,
        "week_start": week_monday.isoformat(),
        "week_end": week_sunday.isoformat(),
        "date_range_label": _format_week_range_label(week_monday, week_sunday),
        "prev_week_start": (week_monday - datetime.timedelta(days=7)).isoformat(),
        "next_week_start": (week_monday + datetime.timedelta(days=7)).isoformat() if week_monday < current_monday else None,
        "can_go_next": week_monday < current_monday,
        "sql_start_utc": start_utc_dt.isoformat(),
        "sql_end_utc": end_utc_dt.isoformat(),
    }


def _aggregate_weekly_study_time_in_conn(
    conn: sqlite3.Connection,
    sid: str,
    window: Dict[str, Any],
    *,
    subject_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute Pomodoro focus study-time analytics strictly from completed focus sessions."""
    tz_obj = window["tz_obj"]
    w_mon = window["week_monday"]
    w_max = window["max_included_local"]
    today_local = window["today_local"]

    params: List[Any] = [sid, window["sql_start_utc"], window["sql_end_utc"]]
    sub_clause = ""
    if subject_filter:
        sub_clause = "AND linked_subject_id = ?"
        params.append(subject_filter)

    rows = conn.execute(
        f"""
        SELECT id, session_type, status, actual_active_seconds, completion_timestamp, linked_subject_id
        FROM pomodoro_sessions
        WHERE student_id = ?
          AND session_type = 'focus'
          AND status = 'completed'
          AND COALESCE(completion_timestamp, '') >= ?
          AND COALESCE(completion_timestamp, '') < ?
          {sub_clause}
        ORDER BY completion_timestamp ASC
        """,
        tuple(params),
    ).fetchall()

    seen_ids = set()
    daily_buckets: Dict[datetime.date, Dict[str, int]] = {}
    qualifying_sec = 0
    total_recorded_sec = 0
    qualifying_count = 0
    short_count = 0

    for r in rows:
        sess_id = str(r["id"] or "")
        if not sess_id or sess_id in seen_ids:
            continue
        dt_utc = _parse_iso_utc(r["completion_timestamp"])
        if dt_utc is None:
            continue
        local_day = dt_utc.astimezone(tz_obj).date()
        if local_day < w_mon or local_day > w_max:
            continue
        seen_ids.add(sess_id)
        active_sec = max(0, int(r["actual_active_seconds"] or 0))
        total_recorded_sec += active_sec
        b = daily_buckets.setdefault(
            local_day,
            {"qualifying_seconds": 0, "total_seconds": 0, "qualifying_sessions": 0, "short_sessions": 0},
        )
        b["total_seconds"] += active_sec
        if active_sec >= STREAK_MIN_FOCUS_SECONDS:
            qualifying_count += 1
            qualifying_sec += active_sec
            b["qualifying_seconds"] += active_sec
            b["qualifying_sessions"] += 1
        else:
            short_count += 1
            b["short_sessions"] += 1

    daily_breakdown = []
    study_days_with_focus = 0
    for offset in range(7):
        d = w_mon + datetime.timedelta(days=offset)
        b = daily_buckets.get(d)
        q_min = round((b["qualifying_seconds"] if b else 0) / 60)
        tot_min = round((b["total_seconds"] if b else 0) / 60)
        q_sess = b["qualifying_sessions"] if b else 0
        if q_sess > 0:
            study_days_with_focus += 1
        daily_breakdown.append({
            "date": d.isoformat(),
            "weekday": d.strftime("%a"),
            "day_num": d.day,
            "is_today": d == today_local,
            "is_future": d > today_local,
            "qualifying_minutes": q_min,
            "total_recorded_minutes": tot_min,
            "qualifying_sessions": q_sess,
            "short_sessions": b["short_sessions"] if b else 0,
        })

    qualifying_min = round(qualifying_sec / 60)
    total_recorded_min = round(total_recorded_sec / 60)
    avg_qual_min = round((qualifying_sec / qualifying_count) / 60) if qualifying_count > 0 else None

    return {
        "qualifying_focus_seconds": qualifying_sec,
        "qualifying_focus_minutes": qualifying_min,
        "qualifying_sessions_count": qualifying_count,
        "average_focus_minutes": avg_qual_min,
        "total_recorded_focus_seconds": total_recorded_sec,
        "total_recorded_focus_minutes": total_recorded_min,
        "short_sessions_count": short_count,
        "focus_study_days": study_days_with_focus,
        "min_qualifying_minutes": STREAK_MIN_FOCUS_SECONDS // 60,
        "daily_breakdown": daily_breakdown,
        "honesty_note": "Focus duration records active timer minutes (excluding pauses, breaks, cancellations, and skips) and does not prove attention or comprehension.",
    }


def _aggregate_weekly_quizzes_in_conn(
    conn: sqlite3.Connection,
    sid: str,
    window: Dict[str, Any],
    *,
    subject_filter: Optional[str] = None,
    document_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate completed quiz accuracy, subject/topic breakdowns, and scope-safe metrics."""
    tz_obj = window["tz_obj"]
    w_mon = window["week_monday"]
    w_max = window["max_included_local"]

    clauses = ["qa.student_id = ?", "qa.created_at >= ?", "qa.created_at < ?"]
    params: List[Any] = [sid, window["sql_start_utc"], window["sql_end_utc"]]
    if subject_filter:
        clauses.append("qa.subject_id = ?")
        params.append(subject_filter)
    if document_filter:
        clauses.append("COALESCE(qa.source_file, '') = ?")
        params.append(document_filter)
    where_sql = " AND ".join(clauses)

    att_rows = conn.execute(
        f"""
        SELECT qa.id, qa.subject_id, COALESCE(s.name, qa.subject_id) AS subject_name,
               COALESCE(qa.source_file, '') AS source_file, qa.topic, qa.submission_token, qa.created_at
        FROM quiz_attempts qa
        LEFT JOIN subjects s ON qa.subject_id = s.id
        WHERE {where_sql}
        ORDER BY qa.created_at ASC
        """,
        tuple(params),
    ).fetchall()

    seen_att_ids = set()
    seen_tokens = set()
    valid_attempts: List[Dict[str, Any]] = []
    att_id_to_meta: Dict[str, Dict[str, Any]] = {}

    for r in att_rows:
        aid = str(r["id"] or "")
        tok = str(r["submission_token"] or "").strip()
        if not aid or aid in seen_att_ids:
            continue
        if tok and tok in seen_tokens:
            continue
        dt_utc = _parse_iso_utc(r["created_at"])
        if dt_utc is None:
            continue
        local_day = dt_utc.astimezone(tz_obj).date()
        if local_day < w_mon or local_day > w_max:
            continue
        seen_att_ids.add(aid)
        if tok:
            seen_tokens.add(tok)
        meta = dict(r)
        meta["local_date"] = local_day.isoformat()
        att_id_to_meta[aid] = meta
        valid_attempts.append(meta)

    if not valid_attempts:
        return {
            "quizzes_completed": 0,
            "questions_answered": 0,
            "correct_answers": 0,
            "accuracy_pct": None,
            "has_sufficient_data": False,
            "subject_breakdown": [],
            "topic_breakdown": [],
            "subject_ids": [],
        }

    placeholders = ",".join("?" for _ in att_id_to_meta)
    q_rows = conn.execute(
        f"""
        SELECT attempt_id, topic_tag, selected_index, is_correct
        FROM question_attempts
        WHERE attempt_id IN ({placeholders})
          AND selected_index IS NOT NULL
          AND selected_index >= 0
        """,
        tuple(att_id_to_meta.keys()),
    ).fetchall()

    per_attempt_counts: Dict[str, Tuple[int, int]] = {}
    subj_map: Dict[str, Dict[str, Any]] = {}
    topic_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    for qr in q_rows:
        aid = str(qr["attempt_id"])
        meta = att_id_to_meta.get(aid)
        if not meta:
            continue
        is_c = 1 if int(qr["is_correct"] or 0) == 1 else 0
        cur_a, cur_c = per_attempt_counts.get(aid, (0, 0))
        per_attempt_counts[aid] = (cur_a + 1, cur_c + is_c)

        sub_id = str(meta["subject_id"] or "")
        sub_name = str(meta["subject_name"] or sub_id)
        doc_name = str(meta["source_file"] or "").strip()
        t_tag = str(qr["topic_tag"] or meta.get("topic") or "General").strip() or "General"

        sb = subj_map.setdefault(
            sub_id,
            {"subject_id": sub_id, "subject_name": sub_name, "attempt_ids": set(), "questions_answered": 0, "correct_answers": 0},
        )
        sb["attempt_ids"].add(aid)
        sb["questions_answered"] += 1
        sb["correct_answers"] += is_c

        tk = (sub_id, doc_name, t_tag.lower())
        tb = topic_map.setdefault(
            tk,
            {
                "subject_id": sub_id,
                "subject_name": sub_name,
                "document": doc_name,
                "topic": t_tag,
                "questions_answered": 0,
                "correct_answers": 0,
            },
        )
        tb["questions_answered"] += 1
        tb["correct_answers"] += is_c

    # Exclude incomplete attempts with zero answered questions
    completed_quizzes = sum(1 for aid in att_id_to_meta if per_attempt_counts.get(aid, (0, 0))[0] > 0)
    total_answered = sum(v[0] for v in per_attempt_counts.values())
    total_correct = sum(v[1] for v in per_attempt_counts.values())
    overall_acc = round((total_correct / total_answered) * 100) if total_answered > 0 else None

    subject_breakdown = []
    for sb in subj_map.values():
        qa_cnt = sb["questions_answered"]
        ca_cnt = sb["correct_answers"]
        subject_breakdown.append({
            "subject_id": sb["subject_id"],
            "subject_name": sb["subject_name"],
            "quizzes_completed": len(sb["attempt_ids"]),
            "questions_answered": qa_cnt,
            "correct_answers": ca_cnt,
            "accuracy_pct": round((ca_cnt / qa_cnt) * 100) if qa_cnt > 0 else None,
        })
    subject_breakdown.sort(key=lambda x: (-x["questions_answered"], x["subject_name"]))

    topic_breakdown = []
    for tb in topic_map.values():
        qa_cnt = tb["questions_answered"]
        ca_cnt = tb["correct_answers"]
        suff = qa_cnt >= 3
        topic_breakdown.append({
            "subject_id": tb["subject_id"],
            "subject_name": tb["subject_name"],
            "document": tb["document"],
            "topic": tb["topic"],
            "questions_answered": qa_cnt,
            "correct_answers": ca_cnt,
            "accuracy_pct": round((ca_cnt / qa_cnt) * 100) if qa_cnt > 0 else None,
            "sufficient_evidence": suff,
        })
    topic_breakdown.sort(key=lambda x: (-x["questions_answered"], x["topic"]))

    return {
        "quizzes_completed": completed_quizzes,
        "questions_answered": total_answered,
        "correct_answers": total_correct,
        "accuracy_pct": overall_acc,
        "has_sufficient_data": total_answered >= 3 and completed_quizzes >= 1,
        "subject_breakdown": subject_breakdown,
        "topic_breakdown": topic_breakdown,
        "subject_ids": sorted(subj_map.keys()),
    }


def _aggregate_weekly_planner_in_conn(
    conn: sqlite3.Connection,
    sid: str,
    window: Dict[str, Any],
    *,
    subject_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute Study Planner compliance strictly from original_scheduled_date inside selected week."""
    w_mon_iso = window["week_monday"].isoformat()
    w_sun_iso = window["week_sunday"].isoformat()

    clauses = [
        "sp.student_id = ?",
        "sp.status = 'active'",
        "COALESCE(NULLIF(st.original_scheduled_date, ''), st.scheduled_date) >= ?",
        "COALESCE(NULLIF(st.original_scheduled_date, ''), st.scheduled_date) <= ?",
    ]
    params: List[Any] = [sid, w_mon_iso, w_sun_iso]
    if subject_filter:
        clauses.append("st.subject_id = ?")
        params.append(subject_filter)
    where_sql = " AND ".join(clauses)

    rows = conn.execute(
        f"""
        SELECT st.id, st.subject_id, st.subject_name, st.topic, st.source_file,
               st.activity_type, st.status, st.scheduled_date,
               COALESCE(NULLIF(st.original_scheduled_date, ''), st.scheduled_date) AS orig_date
        FROM study_tasks st
        JOIN study_plans sp ON st.plan_id = sp.id
        WHERE {where_sql}
        ORDER BY orig_date ASC, st.id ASC
        """,
        tuple(params),
    ).fetchall()

    scheduled = len(rows)
    completed = sum(1 for r in rows if r["status"] == "completed")
    skipped = sum(1 for r in rows if r["status"] == "skipped")
    missed = sum(1 for r in rows if r["status"] == "missed")
    pending = sum(1 for r in rows if r["status"] in ("pending", "rescheduled"))
    rescheduled_out = sum(
        1 for r in rows
        if (str(r["scheduled_date"] or "")[:10] > w_sun_iso or str(r["scheduled_date"] or "")[:10] < w_mon_iso)
    )
    comp_pct = round((completed / scheduled) * 100) if scheduled > 0 else None

    pending_tasks = [
        {
            "id": int(r["id"]),
            "subject_id": str(r["subject_id"] or ""),
            "subject_name": str(r["subject_name"] or ""),
            "topic": str(r["topic"] or ""),
            "source_file": str(r["source_file"] or ""),
            "activity_type": str(r["activity_type"] or "revision"),
            "status": str(r["status"] or "pending"),
            "scheduled_date": str(r["scheduled_date"] or ""),
            "original_scheduled_date": str(r["orig_date"] or ""),
        }
        for r in rows
        if r["status"] in ("pending", "missed", "rescheduled")
    ]

    return {
        "scheduled_count": scheduled,
        "completed_count": completed,
        "skipped_count": skipped,
        "missed_count": missed,
        "pending_count": pending,
        "rescheduled_out_count": rescheduled_out,
        "completion_pct": comp_pct,
        "status_label": f"{comp_pct}%" if comp_pct is not None else "No scheduled tasks",
        "pending_tasks": pending_tasks,
        "honesty_note": "Planner completion tracks tasks you explicitly marked Done against their original scheduled week; opening Tutor or a quiz never auto-completes planner tasks.",
    }


def _build_weekly_recommendations(
    *,
    mastery_data: Dict[str, Any],
    planner_data: Dict[str, Any],
    study_time_data: Dict[str, Any],
    consistency_data: Dict[str, Any],
    profile: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build 3-5 factual, non-duplicating next-step recommendations without altering approved study plans."""
    recs: List[Dict[str, Any]] = []
    pending_tasks = planner_data.get("pending_tasks") or []
    scheduled_topic_keys = {
        planner_engine.normalize_topic_comparison_key(t.get("topic") or "")
        for t in pending_tasks
        if t.get("topic")
    }

    # 1. Incomplete or missed scheduled task already in active Study Planner
    if pending_tasks:
        first_t = pending_tasks[0]
        clean_top, _ = planner_engine.clean_topic_title_and_unit(first_t.get("topic") or "")
        recs.append({
            "id": f"rec_task_{first_t['id']}",
            "category": "planner",
            "title": f"Continue scheduled task: {clean_top or first_t['topic']}",
            "reason": f"Originally scheduled for {first_t['original_scheduled_date']} in {first_t['subject_name'] or first_t['subject_id']} ({first_t['status']}).",
            "action_label": "Open Study Planner",
            "target_screen": "planner",
            "subject_id": first_t["subject_id"],
            "document": first_t["source_file"],
            "topic": first_t["topic"],
        })

    # 2. Needs Revision topics from Phase 2 (skip if already scheduled as pending task)
    for t in mastery_data.get("needs_revision_topics") or []:
        if len(recs) >= 4:
            break
        t_key = planner_engine.normalize_topic_comparison_key(t.get("topic") or "")
        if t_key and t_key in scheduled_topic_keys:
            continue
        acc = t.get("accuracy_pct")
        tot = int(t.get("total") or 0)
        recs.append({
            "id": f"rec_rev_{t.get('subject_id', '')}_{t_key[:20]}",
            "category": "revision",
            "title": f"Revise {t.get('topic')}",
            "reason": f"Classified as Needs Revision ({t.get('correct', 0)}/{tot} correct, {acc}% accuracy in {t.get('subject_name') or t.get('subject_id')}).",
            "action_label": "Review in AI Tutor",
            "target_screen": "tutor",
            "subject_id": t.get("subject_id") or "",
            "document": t.get("file") or "",
            "topic": t.get("topic") or "",
        })

    # 3. Insufficient Evidence / Not Assessed topics -> suggest short practice quiz
    assess_candidates = list(mastery_data.get("insufficient_evidence_topics") or []) + list(
        mastery_data.get("not_assessed_topics") or []
    )
    for t in assess_candidates:
        if len(recs) >= 4:
            break
        t_key = planner_engine.normalize_topic_comparison_key(t.get("topic") or "")
        if t_key and t_key in scheduled_topic_keys:
            continue
        tot = int(t.get("total") or 0)
        reason = (
            f"Only {tot} quiz question(s) recorded so far — take a short quiz to build reliable mastery evidence."
            if tot > 0
            else f"Not assessed in quizzes yet ({t.get('subject_name') or t.get('subject_id')})."
        )
        recs.append({
            "id": f"rec_quiz_{t.get('subject_id', '')}_{t_key[:20]}",
            "category": "assessment",
            "title": f"Quiz on {t.get('topic')}",
            "reason": reason,
            "action_label": "Take Practice Quiz",
            "target_screen": "quiz",
            "subject_id": t.get("subject_id") or "",
            "document": t.get("file") or "",
            "topic": t.get("topic") or "",
        })

    # 4. Focus-time & consistency pacing tip respecting Learning Profile daily_study_hours
    daily_hrs = profile.get("daily_study_hours") if isinstance(profile, dict) else None
    active_days = int(consistency_data.get("weekly_active_days") or 0)
    qual_sessions = int(study_time_data.get("qualifying_sessions_count") or 0)
    if active_days <= 2 or qual_sessions == 0:
        if daily_hrs:
            target_sessions = max(1, min(3, round((float(daily_hrs) * 60) / 25)))
            pace_reason = f"With your {daily_hrs} hr/day preference, aiming for {target_sessions} focused 25-min session(s) across 3+ days helps steady progress."
        else:
            pace_reason = "Aim for even 25-minute focus sessions spread across several days rather than one long session."
        recs.append({
            "id": "rec_focus_pace",
            "category": "focus",
            "title": "Build steady focus blocks",
            "reason": pace_reason,
            "action_label": "Open Focus Timer",
            "target_screen": "pomodoro",
            "subject_id": "",
            "document": "",
            "topic": "",
        })

    return recs[:5]


def build_deterministic_weekly_summary(report_facts: Dict[str, Any]) -> Dict[str, Any]:
    """Build a strictly fact-grounded summary for both offline fallback and no-activity states."""
    st = report_facts.get("study_time") or {}
    qz = report_facts.get("quiz_performance") or {}
    pl = report_facts.get("study_planner") or {}
    co = report_facts.get("consistency") or {}
    ms = report_facts.get("topic_mastery") or {}
    comp = (qz.get("previous_week_comparison") or {}) if isinstance(qz, dict) else {}

    q_sess = int(st.get("qualifying_sessions_count") or 0)
    q_min = int(st.get("qualifying_focus_minutes") or 0)
    tot_min = int(st.get("total_recorded_focus_minutes") or 0)
    qz_done = int(qz.get("quizzes_completed") or 0)
    qz_ans = int(qz.get("questions_answered") or 0)
    qz_acc = qz.get("accuracy_pct")
    active_days = int(co.get("weekly_active_days") or 0)
    elapsed_days = int(co.get("elapsed_days") or 7)
    sched_cnt = int(pl.get("scheduled_count") or 0)
    comp_cnt = int(pl.get("completed_count") or 0)

    has_any = (q_sess > 0) or (tot_min > 0) or (qz_done > 0) or (sched_cnt > 0)
    if not has_any:
        return {
            "source": "deterministic_fallback",
            "ai_available": False,
            "has_sufficient_data": False,
            "your_week_at_a_glance": "No completed focus sessions, submitted quizzes, or scheduled study tasks were recorded for this week.",
            "what_went_well": "Not enough data yet — complete a 20+ minute focus session or submit a quiz with 3+ answered questions to track weekly highlights.",
            "needs_attention": "No assessment gaps detected yet because no quiz evidence was recorded.",
            "suggested_focus_next_week": "Start a 25-minute Focus Timer session or take a short Diagnostic Quiz in one of your active subjects.",
        }

    parts = []
    if q_sess > 0:
        parts.append(f"{q_sess} qualifying focus session(s) ({q_min} active min)")
    elif tot_min > 0:
        parts.append(f"{tot_min} min of short (<20m) focus timers")
    if qz_done > 0:
        acc_str = f" with {qz_acc}% accuracy across {qz_ans} answered questions" if qz_acc is not None else ""
        parts.append(f"{qz_done} completed quiz attempt(s){acc_str}")
    if sched_cnt > 0:
        parts.append(f"{comp_cnt}/{sched_cnt} scheduled study task(s) completed")

    glance = (
        f"You recorded {' and '.join(parts)} across {active_days} of {elapsed_days} elapsed day(s)."
        if parts
        else f"You had {active_days} active study day(s) out of {elapsed_days} elapsed day(s)."
    )

    strong_cnt = len(ms.get("strong_topics") or [])
    imp_cnt = len(ms.get("improving_topics") or [])
    well_items = []
    if comp.get("is_comparable") and comp.get("accuracy_delta_pct") is not None:
        delta = int(comp["accuracy_delta_pct"])
        if delta > 0:
            well_items.append(f"Quiz accuracy rose by +{delta} percentage points compared to the previous week.")
    if strong_cnt > 0 or imp_cnt > 0:
        well_items.append(f"{strong_cnt} Strong and {imp_cnt} Improving topic(s) backed by quiz evidence.")
    if active_days >= 3:
        well_items.append(f"Consistent study habit on {active_days} day(s) this week ({co.get('consistency_pct', 0)}%).")
    what_went_well = " ".join(well_items) if well_items else "You logged initial study activity this week. Add more completed sessions and quizzes to reveal trend highlights."

    rev_topics = ms.get("needs_revision_topics") or []
    insuff_topics = ms.get("insufficient_evidence_topics") or []
    pending_cnt = int(pl.get("pending_count") or 0) + int(pl.get("missed_count") or 0)
    attn_items = []
    if rev_topics:
        top_names = ", ".join(str(t.get("topic") or "") for t in rev_topics[:2])
        attn_items.append(f"{len(rev_topics)} topic(s) need targeted revision ({top_names}).")
    if insuff_topics:
        attn_items.append(f"{len(insuff_topics)} attempted topic(s) still have insufficient quiz evidence.")
    if comp.get("is_comparable") and comp.get("accuracy_delta_pct") is not None and int(comp["accuracy_delta_pct"]) < 0:
        attn_items.append(f"Quiz accuracy dipped by {comp['accuracy_delta_pct']} percentage points versus last week.")
    if pending_cnt > 0:
        attn_items.append(f"{pending_cnt} scheduled study task(s) from this week remain pending.")
    needs_attention = " ".join(attn_items) if attn_items else "No critical gaps flagged in your current records."

    next_items = []
    for r in (report_facts.get("recommendations") or [])[:2]:
        next_items.append(f"{r['title']} ({r['action_label']}).")
    suggested = " ".join(next_items) if next_items else "Maintain regular 25-minute focus sessions and short practice quizzes next week."

    return {
        "source": "deterministic_fallback",
        "ai_available": False,
        "has_sufficient_data": True,
        "your_week_at_a_glance": glance,
        "what_went_well": what_went_well,
        "needs_attention": needs_attention,
        "suggested_focus_next_week": suggested,
    }


def build_weekly_learning_report_facts(
    student_id: str,
    *,
    subject_id: Optional[str] = None,
    source_file: str = "",
    week_start: Optional[str] = None,
    progress_payload: Optional[Dict[str, Any]] = None,
    now_dt: Optional[datetime.datetime] = None,
    tz_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Aggregate verified Phase 1–6B records into a clean Weekly Learning Report (Monday–Sunday)
    scoped strictly to `student_id` (plus optional `subject_id` / `source_file`).
    """
    init_db()
    sid = (student_id or DEFAULT_STUDENT_ID).strip() or DEFAULT_STUDENT_ID
    tz_info = get_student_timezone_info(sid, tz_override=tz_override)
    window = resolve_weekly_report_window(tz_info["timezone"], week_start=week_start, now_dt=now_dt)

    prev_week_dt = window["week_monday"] - datetime.timedelta(days=7)
    prev_window = resolve_weekly_report_window(
        tz_info["timezone"],
        week_start=prev_week_dt.isoformat(),
        now_dt=now_dt,
    )

    clean_sub = (subject_id or "").strip()
    sub_filter = None if clean_sub in ("", "__all__", "all") else clean_sub
    doc_filter = (source_file or "").strip() or None
    if sub_filter is None:
        doc_filter = None

    streak_summary = get_student_streak_summary(sid, now_dt=now_dt, tz_override=tz_override)
    profile = get_student_learning_profile(sid)

    with get_conn() as conn:
        _ensure_student_in_conn(conn, sid)
        _reconcile_student_activities_in_conn(conn, sid)
        epoch = int((conn.execute("SELECT report_epoch FROM students WHERE id = ?", (sid,)).fetchone() or {"report_epoch": 0})["report_epoch"] or 0)

        study_time_cur = _aggregate_weekly_study_time_in_conn(conn, sid, window, subject_filter=sub_filter)
        study_time_prev = _aggregate_weekly_study_time_in_conn(conn, sid, prev_window, subject_filter=sub_filter)

        quiz_cur = _aggregate_weekly_quizzes_in_conn(conn, sid, window, subject_filter=sub_filter, document_filter=doc_filter)
        quiz_prev = _aggregate_weekly_quizzes_in_conn(conn, sid, prev_window, subject_filter=sub_filter, document_filter=doc_filter)

        planner_cur = _aggregate_weekly_planner_in_conn(conn, sid, window, subject_filter=sub_filter)

        # Consistency calendar strictly over selected Monday..Sunday
        act_rows = conn.execute(
            """
            SELECT activity_type, occurred_at
            FROM study_activity_events
            WHERE student_id = ? AND occurred_at >= ? AND occurred_at < ?
            """,
            (sid, window["sql_start_utc"], window["sql_end_utc"]),
        ).fetchall()

    tz_obj = window["tz_obj"]
    act_by_date: Dict[datetime.date, Dict[str, int]] = {}
    for ar in act_rows:
        dt_u = _parse_iso_utc(ar["occurred_at"])
        if not dt_u:
            continue
        ld = dt_u.astimezone(tz_obj).date()
        if ld < window["week_monday"] or ld > window["max_included_local"]:
            continue
        b = act_by_date.setdefault(ld, {"focus_count": 0, "quiz_count": 0, "activity_count": 0})
        b["activity_count"] += 1
        if ar["activity_type"] == "pomodoro_focus":
            b["focus_count"] += 1
        elif ar["activity_type"] == "quiz_attempt":
            b["quiz_count"] += 1

    weekly_calendar = []
    for offset in range(7):
        d = window["week_monday"] + datetime.timedelta(days=offset)
        b = act_by_date.get(d)
        weekly_calendar.append({
            "date": d.isoformat(),
            "weekday": d.strftime("%a"),
            "day_num": d.day,
            "is_today": d == window["today_local"],
            "is_future": d > window["today_local"],
            "active": bool(b),
            "focus_count": b["focus_count"] if b else 0,
            "quiz_count": b["quiz_count"] if b else 0,
            "activity_count": b["activity_count"] if b else 0,
        })

    weekly_active_days = len(act_by_date)
    elapsed_days = window["elapsed_days"]
    consistency_pct = min(100, round((weekly_active_days / elapsed_days) * 100)) if elapsed_days > 0 else 0

    consistency_data = {
        "weekly_active_days": weekly_active_days,
        "elapsed_days": elapsed_days,
        "consistency_pct": consistency_pct,
        "current_streak": streak_summary["current_streak"],
        "longest_streak": streak_summary["longest_streak"],
        "studied_today": streak_summary["studied_today"],
        "weekly_calendar": weekly_calendar,
    }

    # Previous-week quiz comparison (ONLY when comparable subjects and sufficient answered questions)
    cur_subs = set(quiz_cur.get("subject_ids") or [])
    prev_subs = set(quiz_prev.get("subject_ids") or [])
    same_or_overlapping_scope = bool(cur_subs & prev_subs) if (cur_subs and prev_subs) else False
    is_comparable = bool(
        quiz_cur.get("has_sufficient_data")
        and quiz_prev.get("has_sufficient_data")
        and same_or_overlapping_scope
    )
    if is_comparable and quiz_cur["accuracy_pct"] is not None and quiz_prev["accuracy_pct"] is not None:
        acc_delta = int(quiz_cur["accuracy_pct"]) - int(quiz_prev["accuracy_pct"])
        comp_note = f"Compared against previous week ({prev_window['date_range_label']}) across overlapping subject assessments."
    else:
        acc_delta = None
        if not quiz_cur.get("has_sufficient_data") or not quiz_prev.get("has_sufficient_data"):
            comp_note = "Not enough comparable quiz data across both weeks (requires >= 3 answered questions in each week)."
        else:
            comp_note = "Quizzes were taken in different subjects across weeks — accuracy change is omitted rather than mixing incomparable sets."

    quiz_cur["previous_week_comparison"] = {
        "prev_week_start": prev_window["week_start"],
        "prev_date_range_label": prev_window["date_range_label"],
        "prev_quizzes_completed": quiz_prev["quizzes_completed"],
        "prev_questions_answered": quiz_prev["questions_answered"],
        "prev_accuracy_pct": quiz_prev["accuracy_pct"],
        "is_comparable": is_comparable,
        "accuracy_delta_pct": acc_delta,
        "comparison_note": comp_note,
    }

    study_time_cur["previous_week_comparison"] = {
        "prev_qualifying_focus_minutes": study_time_prev["qualifying_focus_minutes"],
        "prev_qualifying_sessions_count": study_time_prev["qualifying_sessions_count"],
        "minutes_delta": (
            study_time_cur["qualifying_focus_minutes"] - study_time_prev["qualifying_focus_minutes"]
            if study_time_prev["qualifying_sessions_count"] > 0 or study_time_cur["qualifying_sessions_count"] > 0
            else None
        ),
    }

    # Phase 2 Topic Mastery (strictly reusing compute_learning_progress output without competing calculation)
    gap = (progress_payload or {}).get("gap_detector") or {}
    cur_topic_map = {
        (t["subject_id"], t["document"], t["topic"].lower()): t
        for t in (quiz_cur.get("topic_breakdown") or [])
        if t.get("sufficient_evidence")
    }
    prev_topic_map = {
        (t["subject_id"], t["document"], t["topic"].lower()): t
        for t in (quiz_prev.get("topic_breakdown") or [])
        if t.get("sufficient_evidence")
    }
    topic_changes = []
    for tk, cur_t in cur_topic_map.items():
        prev_t = prev_topic_map.get(tk)
        if prev_t and cur_t["accuracy_pct"] is not None and prev_t["accuracy_pct"] is not None:
            topic_changes.append({
                "subject_id": cur_t["subject_id"],
                "subject_name": cur_t["subject_name"],
                "document": cur_t["document"],
                "topic": cur_t["topic"],
                "current_accuracy_pct": cur_t["accuracy_pct"],
                "previous_accuracy_pct": prev_t["accuracy_pct"],
                "delta_pct": cur_t["accuracy_pct"] - prev_t["accuracy_pct"],
            })

    strong_t = list(gap.get("strong_topics") or [])
    improving_t = list(gap.get("improving_topics") or [])
    needs_rev_t = list(gap.get("needs_revision_topics") or [])
    insuff_t = list(gap.get("insufficient_evidence_topics") or [])
    not_assessed_t = list(gap.get("not_assessed_topics") or [])

    topic_mastery = {
        "strong_topics": strong_t,
        "improving_topics": improving_t,
        "needs_revision_topics": needs_rev_t,
        "insufficient_evidence_topics": insuff_t,
        "not_assessed_topics": not_assessed_t,
        "counts": {
            "strong": len(strong_t),
            "improving": len(improving_t),
            "needs_revision": len(needs_rev_t),
            "insufficient_evidence": len(insuff_t),
            "not_assessed": len(not_assessed_t),
            "total": len(strong_t) + len(improving_t) + len(needs_rev_t) + len(insuff_t) + len(not_assessed_t),
        },
        "weekly_topic_changes": topic_changes,
        "mastery_rules": gap.get("mastery_rules") or {},
    }

    recommendations = _build_weekly_recommendations(
        mastery_data=topic_mastery,
        planner_data=planner_cur,
        study_time_data=study_time_cur,
        consistency_data=consistency_data,
        profile=profile,
    )

    facts = {
        "student_id": sid,
        "report_epoch": epoch,
        "scope": {
            "subject_id": sub_filter or "__all__",
            "source_file": doc_filter or "",
        },
        "week": {
            "week_start": window["week_start"],
            "week_end": window["week_end"],
            "date_range_label": window["date_range_label"],
            "is_current_week": window["is_current_week"],
            "elapsed_days": elapsed_days,
            "prev_week_start": window["prev_week_start"],
            "next_week_start": window["next_week_start"],
            "can_go_next": window["can_go_next"],
            "timezone": tz_info["timezone"],
            "timezone_source": tz_info["source"],
        },
        "study_time": study_time_cur,
        "quiz_performance": quiz_cur,
        "topic_mastery": topic_mastery,
        "study_planner": planner_cur,
        "consistency": consistency_data,
        "recommendations": recommendations,
        "profile_style": (profile or {}).get("preferred_explanation_style") or "Detailed",
    }
    facts["ai_summary"] = build_deterministic_weekly_summary(facts)
    return facts
