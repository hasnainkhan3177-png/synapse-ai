"""
SYNAPSE AI — SQLite to PostgreSQL Migration & Parity Verification Script
=========================================================================
Read-only against SQLite source DB. Requires `psycopg` (v3) when running
against a live PostgreSQL target; supports `--dry-run` locally to verify
SQLite integrity, foreign keys, and row counts across all 28 tables.

Usage:
  python scripts/migrate_sqlite_to_postgres.py --dry-run
  python scripts/migrate_sqlite_to_postgres.py --sqlite data/synapse.db --postgres postgresql://user:pass@host:5432/synapse
"""

import argparse
import os
import sqlite3
import sys
from typing import List, Tuple

TABLES_IN_FK_ORDER: List[str] = [
    "students",
    "auth_sessions",
    "student_learning_profiles",
    "subjects",
    "documents",
    "topics",
    "chunks",
    "syllabus_modules",
    "syllabus_topics",
    "note_topic_mappings",
    "question_papers",
    "extracted_questions",
    "quizzes",
    "quiz_attempts",
    "question_attempts",
    "answer_evaluations",
    "study_plans",
    "study_tasks",
    "flashcard_decks",
    "flashcard_reviews",
    "agent_runs",
    "agent_pending_approvals",
    "pomodoro_preferences",
    "pomodoro_sessions",
    "topic_study_events",
    "conversations",
    "chat_messages",
    "study_activity_events",
]

IDENTITY_TABLES: List[str] = [
    "documents",
    "chunks",
    "note_topic_mappings",
    "question_attempts",
    "study_tasks",
    "topic_study_events",
    "chat_messages",
]

BOOLEAN_COLUMNS = {
    "students": {"is_active"},
    "documents": {"is_archived"},
    "syllabus_topics": {"has_notes", "is_verified"},
    "extracted_questions": {"needs_manual_review"},
    "quizzes": {"is_diagnostic"},
    "quiz_attempts": {"is_diagnostic"},
    "question_attempts": {"is_correct"},
    "study_plans": {"is_starter_plan", "adaptation_needed"},
    "study_tasks": {"manually_edited"},
    "conversations": {"last_was_outline"},
}


def inspect_sqlite_source(sqlite_path: str) -> Tuple[List[Tuple[str, int]], List[str]]:
    if not os.path.exists(sqlite_path):
        raise FileNotFoundError(f"SQLite file not found: {sqlite_path}")
    conn = sqlite3.connect(f"file:{os.path.abspath(sqlite_path)}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        ic = conn.execute("PRAGMA integrity_check;").fetchone()[0]
        if str(ic).lower() != "ok":
            raise RuntimeError(f"SQLite integrity check failed: {ic}")
        fk = conn.execute("PRAGMA foreign_key_check;").fetchall()
        if fk:
            raise RuntimeError(f"SQLite foreign key violations present: {[dict(r) for r in fk]}")

        existing = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        counts: List[Tuple[str, int]] = []
        missing: List[str] = []
        for tbl in TABLES_IN_FK_ORDER:
            if tbl not in existing:
                missing.append(tbl)
                continue
            cnt = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            counts.append((tbl, cnt))
        return counts, missing
    finally:
        conn.close()


def migrate_sqlite_to_postgres(sqlite_path: str, pg_dsn: str, apply_schema: bool = False) -> None:
    try:
        import psycopg  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "psycopg (v3) is required for live PostgreSQL migration. Install with: pip install 'psycopg[binary]>=3.2'"
        ) from exc

    counts, missing = inspect_sqlite_source(sqlite_path)
    if missing:
        raise RuntimeError(f"Source SQLite DB is missing expected tables: {missing}")

    src = sqlite3.connect(f"file:{os.path.abspath(sqlite_path)}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    try:
        with psycopg.connect(pg_dsn) as pg:
            with pg.cursor() as cur:
                if apply_schema:
                    schema_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "postgres_schema.sql")
                    with open(schema_path, "r", encoding="utf-8") as f:
                        cur.execute(f.read())

                for tbl, expected_cnt in counts:
                    rows = src.execute(f"SELECT * FROM {tbl}").fetchall()
                    if not rows:
                        continue
                    cols = list(rows[0].keys())
                    bool_cols = BOOLEAN_COLUMNS.get(tbl, set())
                    col_list = ", ".join(cols)
                    placeholders = ", ".join(["%s"] * len(cols))
                    sql = f"INSERT INTO {tbl} ({col_list}) VALUES ({placeholders}) ON CONFLICT DO NOTHING"
                    batch = []
                    for r in rows:
                        vals = []
                        for c in cols:
                            v = r[c]
                            if c in bool_cols and v is not None:
                                v = bool(v)
                            elif c.endswith("_at") and v == "":
                                v = None
                            vals.append(v)
                        batch.append(tuple(vals))
                    cur.executemany(sql, batch)

                for id_tbl in IDENTITY_TABLES:
                    cur.execute(
                        f"SELECT setval(pg_get_serial_sequence('{id_tbl}', 'id'), COALESCE((SELECT MAX(id) FROM {id_tbl}), 1), true)"
                    )

                for tbl, expected_cnt in counts:
                    cur.execute(f"SELECT COUNT(*) FROM {tbl}")
                    pg_cnt = int(cur.fetchone()[0])
                    if pg_cnt < expected_cnt:
                        raise RuntimeError(f"Parity mismatch in '{tbl}': sqlite={expected_cnt}, postgres={pg_cnt}")
            pg.commit()
    finally:
        src.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Migrate SYNAPSE AI SQLite DB to PostgreSQL.")
    parser.add_argument(
        "--sqlite",
        default=os.path.join(os.environ.get("SYNAPSE_DATA_DIR") or "data", "synapse.db"),
        help="Path to source SQLite DB",
    )
    parser.add_argument("--postgres", default=os.environ.get("DATABASE_URL", ""), help="PostgreSQL connection URI")
    parser.add_argument("--apply-schema", action="store_true", help="Apply docs/postgres_schema.sql before copying")
    parser.add_argument("--dry-run", action="store_true", help="Validate SQLite source & print row counts without connecting to Postgres")
    args = parser.parse_args()

    counts, missing = inspect_sqlite_source(args.sqlite)
    print(f"SQLite source verified: {args.sqlite} (integrity=ok, foreign_key_check=0)")
    if missing:
        print(f"Missing tables: {missing}")
    for tbl, cnt in counts:
        print(f"  {tbl:<28} {cnt:>6} row(s)")

    if args.dry_run:
        print("Dry-run complete. No changes written.")
        return 0

    if not args.postgres:
        print("Error: --postgres DSN or DATABASE_URL is required unless --dry-run is set.", file=sys.stderr)
        return 2

    migrate_sqlite_to_postgres(args.sqlite, args.postgres, apply_schema=args.apply_schema)
    print("Migration and per-table parity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
