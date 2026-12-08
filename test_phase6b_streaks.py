"""
Phase 6B Verification Suite — Daily Study Streaks
Covers all 28 activity qualification, streak calculation, timezone/midnight/DST,
deletion/recalculation, idempotency, cross-student isolation, and SQLite integrity requirements.
"""

import datetime
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import app as app_module
import db


class TestPhase6BStreaks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_phase6b.db")
        app_module.DATA_DIR = cls.tmp_dir.name
        app_module.SUBJECTS_DIR = os.path.join(cls.tmp_dir.name, "subjects")
        app_module.METADATA_FILE = os.path.join(cls.tmp_dir.name, "subjects.json")
        os.makedirs(app_module.SUBJECTS_DIR, exist_ok=True)
        db.init_db()
        app_module.app.config["TESTING"] = True
        cls.client = app_module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        db.DB_PATH = cls.orig_db_path
        app_module.DATA_DIR = cls.orig_data_dir
        app_module.SUBJECTS_DIR = cls.orig_subj_dir
        app_module.METADATA_FILE = cls.orig_meta_file
        cls.tmp_dir.cleanup()

    def setUp(self):
        with db.get_conn() as conn:
            conn.execute("DELETE FROM study_activity_events")
            conn.execute("DELETE FROM pomodoro_sessions")
            conn.execute("DELETE FROM pomodoro_preferences")
            conn.execute("DELETE FROM question_attempts")
            conn.execute("DELETE FROM quiz_attempts")
            conn.execute("DELETE FROM quizzes")
            conn.execute("DELETE FROM study_tasks")
            conn.execute("DELETE FROM study_plans")
            conn.execute("DELETE FROM student_learning_profiles")

    def _ensure_sub(self, student_id: str, subject_id: str = "sub-1"):
        with db.get_conn() as conn:
            db._ensure_student_in_conn(conn, student_id)
            conn.execute(
                "INSERT OR IGNORE INTO subjects (id, student_id, name, created_at) VALUES (?, ?, ?, ?)",
                (subject_id, student_id, "Algorithms", db.utc_now_iso()),
            )

    def _make_focus_session(self, student_id: str, minutes: int, end_utc: datetime.datetime, pause_minutes: int = 0) -> str:
        start_utc = end_utc - datetime.timedelta(minutes=minutes + pause_minutes)
        s = db.start_pomodoro_session(student_id, session_type="focus", duration_minutes=minutes, now_dt=start_utc)
        if pause_minutes > 0:
            pause_at = start_utc + datetime.timedelta(minutes=max(1, minutes // 2))
            db.pause_pomodoro_session(student_id, s["id"], now_dt=pause_at)
            resume_at = pause_at + datetime.timedelta(minutes=pause_minutes)
            db.resume_pomodoro_session(student_id, s["id"], now_dt=resume_at)
        res = db.complete_pomodoro_session(student_id, s["id"], now_dt=end_utc)
        self.assertTrue(res["ok"], res)
        return s["id"]

    def _make_quiz_attempt(
        self,
        student_id: str,
        subject_id: str,
        answered: int,
        unanswered: int = 0,
        created_at: str = "",
        submission_token: str = "",
    ) -> str:
        self._ensure_sub(student_id, subject_id)
        answers = [
            {
                "question_id": f"q{i}",
                "topic_tag": "Trees",
                "question": f"Q{i}",
                "options": ["A", "B", "C", "D"],
                "selected_index": 0,
                "correct_index": 0,
            }
            for i in range(answered)
        ] + [
            {
                "question_id": f"uq{j}",
                "topic_tag": "Trees",
                "question": f"UQ{j}",
                "options": ["A", "B", "C", "D"],
                "selected_index": -1,
                "correct_index": 1,
            }
            for j in range(unanswered)
        ]
        res = db.save_quiz_attempt(
            subject_id=subject_id,
            quiz_id=None,
            topic="Trees",
            difficulty="medium",
            is_diagnostic=False,
            answers=answers,
            student_id=student_id,
            submission_token=submission_token,
        )
        att_id = res["attempt_id"]
        if created_at:
            with db.get_conn() as conn:
                conn.execute("UPDATE quiz_attempts SET created_at = ? WHERE id = ?", (created_at, att_id))
                conn.execute(
                    "UPDATE study_activity_events SET occurred_at = ? WHERE source_table = 'quiz_attempts' AND source_id = ?",
                    (created_at, att_id),
                )
        return att_id

    # --- 1..10: Activity Qualification ---

    def test_01_05_focus_qualification_and_exclusions(self):
        now = datetime.datetime(2026, 12, 6, 14, 0, tzinfo=datetime.timezone.utc)
        # 19-min focus + 15-min pause (34m wall clock, 19m active < 20m) -> MUST NOT count
        self._make_focus_session("stu-foc", 19, now - datetime.timedelta(hours=3), pause_minutes=15)
        st = db.get_student_streak_summary("stu-foc", now_dt=now)
        self.assertEqual(st["current_streak"], 0)
        self.assertEqual(st["qualifying_events_count"], 0)

        # Cancelled 25-min focus -> MUST NOT count
        s_can = db.start_pomodoro_session("stu-foc", session_type="focus", duration_minutes=25, now_dt=now - datetime.timedelta(hours=2))
        db.finish_pomodoro_session_early("stu-foc", s_can["id"], new_status="cancelled", now_dt=now - datetime.timedelta(hours=1, minutes=40))

        # Completed 25-min Long Break / Short Break -> MUST NOT count
        s_brk = db.start_pomodoro_session("stu-foc", session_type="long_break", duration_minutes=25, now_dt=now - datetime.timedelta(hours=1, minutes=30))
        db.complete_pomodoro_session("stu-foc", s_brk["id"], now_dt=now - datetime.timedelta(hours=1, minutes=5))
        # Skipped break -> MUST NOT count
        s_skp = db.start_pomodoro_session("stu-foc", session_type="short_break", duration_minutes=5, now_dt=now - datetime.timedelta(minutes=50))
        db.finish_pomodoro_session_early("stu-foc", s_skp["id"], new_status="skipped", now_dt=now - datetime.timedelta(minutes=49))

        st_still_zero = db.get_student_streak_summary("stu-foc", now_dt=now)
        self.assertEqual(st_still_zero["current_streak"], 0)
        self.assertEqual(st_still_zero["qualifying_events_count"], 0)

        # Completed 25-min Focus (with pause excluded cleanly) -> COUNTS!
        self._make_focus_session("stu-foc", 25, now, pause_minutes=10)
        st_ok = db.get_student_streak_summary("stu-foc", now_dt=now)
        self.assertEqual(st_ok["current_streak"], 1)
        self.assertEqual(st_ok["longest_streak"], 1)
        self.assertEqual(st_ok["total_active_days"], 1)
        self.assertTrue(st_ok["studied_today"])
        self.assertEqual(st_ok["qualifying_events_count"], 1)

    def test_06_10_quiz_qualification_duplicate_prevention_and_non_learning_exclusion(self):
        self._ensure_sub("stu-qz", "sub-qz")
        now = datetime.datetime(2026, 12, 6, 15, 0, tzinfo=datetime.timezone.utc)

        # Opening/creating a quiz record without submitting does NOT count
        with db.get_conn() as conn:
            conn.execute(
                """
                INSERT INTO quizzes (id, subject_id, source_file, topic, difficulty, is_diagnostic, questions_json, created_at)
                VALUES ('qz_open', 'sub-qz', '', 'Trees', 'medium', 0, '[]', ?)
                """,
                (now.isoformat(),),
            )
        # Page visits & profile reads do NOT count
        self.client.get("/", headers={"X-Student-Id": "stu-qz"})
        self.client.get("/profile", headers={"X-Student-Id": "stu-qz"})
        self.client.get("/streaks", headers={"X-Student-Id": "stu-qz"})

        # Quiz with only 2 answered + 2 unanswered (< 3 answered) does NOT count
        self._make_quiz_attempt("stu-qz", "sub-qz", answered=2, unanswered=2, created_at=now.isoformat())
        st_under = db.get_student_streak_summary("stu-qz", now_dt=now)
        self.assertEqual(st_under["current_streak"], 0)
        self.assertEqual(st_under["qualifying_events_count"], 0)

        # Submit quiz via HTTP endpoint with 3 answered questions + submission_token (duplicate blocked)
        create_sub = self.client.post(
            "/subjects",
            headers={"X-Student-Id": "stu-qz"},
            json={"name": "Quiz Streak Subject"},
        )
        self.assertEqual(create_sub.status_code, 201)
        real_sub_id = create_sub.get_json()["id"]

        with patch("app._get_validated_outline_report", return_value={"outline": []}), \
             patch("app._get_reliable_subject_chunks", return_value=[]):
            payload = {
                "subject": real_sub_id,
                "topic": "Trees",
                "difficulty": "medium",
                "submission_token": "tok_unique_1",
                "answers": [
                    {"question": "Q1", "options": ["A", "B", "C", "D"], "selected_index": 0, "correct_index": 0},
                    {"question": "Q2", "options": ["A", "B", "C", "D"], "selected_index": 1, "correct_index": 1},
                    {"question": "Q3", "options": ["A", "B", "C", "D"], "selected_index": 2, "correct_index": 0},
                ],
            }
            r1 = self.client.post("/quiz/attempts", headers={"X-Student-Id": "stu-qz"}, json=payload)
            self.assertEqual(r1.status_code, 201)
            self.assertEqual(r1.get_json()["streak"]["current_streak"], 1)

            # Duplicate replay rejected cleanly with 409; activity count remains 1
            r2 = self.client.post("/quiz/attempts", headers={"X-Student-Id": "stu-qz"}, json=payload)
            self.assertEqual(r2.status_code, 409)

        st_after = self.client.get("/streaks", headers={"X-Student-Id": "stu-qz"}).get_json()
        self.assertEqual(st_after["qualifying_events_count"], 1)
        self.assertEqual(st_after["total_active_days"], 1)

    # --- 11..18: Streak Math, Boundaries & Future Exclusion ---

    def test_11_18_streak_math_gaps_longest_multi_event_and_future(self):
        # Empty user state
        empty = db.get_student_streak_summary("stu-empty")
        self.assertEqual(empty["current_streak"], 0)
        self.assertEqual(empty["longest_streak"], 0)
        self.assertEqual(empty["total_active_days"], 0)
        self.assertFalse(empty["studied_today"])
        self.assertEqual(len(empty["weekly_calendar"]), 7)

        self._ensure_sub("stu-math", "sub-m")
        today = datetime.datetime(2026, 12, 6, 16, 0, tzinfo=datetime.timezone.utc)
        # Historical 4-day streak: Nov 25, 26, 27, 28
        for d_off in (11, 10, 9, 8):
            dt = today - datetime.timedelta(days=d_off)
            self._make_focus_session("stu-math", 20, dt)
        # Missed Nov 29..Dec 3, then active Dec 4, Dec 5 (yesterday), Dec 6 (today)
        for d_off in (2, 1, 0):
            dt = today - datetime.timedelta(days=d_off)
            self._make_focus_session("stu-math", 25, dt)
        # Multiple activities on today (quiz + another focus) -> still counts as ONE active day!
        self._make_focus_session("stu-math", 22, today + datetime.timedelta(minutes=30))
        self._make_quiz_attempt("stu-math", "sub-m", answered=4, created_at=(today + datetime.timedelta(minutes=45)).isoformat())
        # Future-dated activity (+3 days) -> MUST be excluded!
        self._make_quiz_attempt("stu-math", "sub-m", answered=4, created_at=(today + datetime.timedelta(days=3)).isoformat())

        st_today = db.get_student_streak_summary("stu-math", now_dt=today + datetime.timedelta(hours=1))
        self.assertEqual(st_today["current_streak"], 3)
        self.assertEqual(st_today["longest_streak"], 4)
        self.assertEqual(st_today["total_active_days"], 7)
        self.assertTrue(st_today["studied_today"])

        # Tomorrow before studying (yesterday Dec 6 active, today Dec 7 inactive) -> streak preserved at 3!
        tomorrow = today + datetime.timedelta(days=1)
        st_tmrw = db.get_student_streak_summary("stu-math", now_dt=tomorrow)
        self.assertEqual(st_tmrw["current_streak"], 3)
        self.assertFalse(st_tmrw["studied_today"])
        self.assertTrue(st_tmrw["studied_yesterday"])
        self.assertEqual(st_tmrw["streak_status"], "at_risk")

        # Two days later with no study (neither Dec 8 nor Dec 7 active) -> current_streak resets to 0, longest remains 4!
        day_after = today + datetime.timedelta(days=2)
        st_broken = db.get_student_streak_summary("stu-math", now_dt=day_after)
        self.assertEqual(st_broken["current_streak"], 0)
        self.assertEqual(st_broken["longest_streak"], 4)

    # --- 19..21: Timezones, Midnight Boundaries & DST Transitions ---

    def test_19_21_timezone_midnight_isolation_and_dst_transitions(self):
        # Event at 2026-12-06 20:00 UTC -> Dec 6 in UTC & America/New_York, Dec 7 in Asia/Kolkata (+05:30 = 01:30 Dec 7)
        ev_utc = datetime.datetime(2026, 12, 6, 20, 0, tzinfo=datetime.timezone.utc)
        now_utc = datetime.datetime(2026, 12, 7, 1, 0, tzinfo=datetime.timezone.utc)

        self._make_focus_session("stu-in", 25, ev_utc)
        self._make_focus_session("stu-ny", 25, ev_utc)
        self._make_focus_session("stu-def", 25, ev_utc)

        db.upsert_student_learning_profile("stu-in", {"education_level": "Undergraduate", "preferred_explanation_style": "Detailed", "timezone": "Asia/Kolkata"})
        db.upsert_student_learning_profile("stu-ny", {"education_level": "Undergraduate", "preferred_explanation_style": "Detailed", "timezone": "America/New_York"})

        # Invalid timezone rejected with 400
        bad_tz = self.client.put(
            "/profile",
            headers={"X-Student-Id": "stu-in"},
            json={"timezone": "Invalid/Mars_City"},
        )
        self.assertEqual(bad_tz.status_code, 400)

        st_in = db.get_student_streak_summary("stu-in", now_dt=now_utc)
        st_ny = db.get_student_streak_summary("stu-ny", now_dt=now_utc)
        st_def = db.get_student_streak_summary("stu-def", now_dt=now_utc)

        # In IST, now_utc (06:30 Dec 7) and ev_utc (01:30 Dec 7) are both Dec 7 -> studied_today=True!
        self.assertEqual(st_in["timezone"], "Asia/Kolkata")
        self.assertEqual(st_in["today_local"], "2026-12-07")
        self.assertTrue(st_in["studied_today"])
        self.assertEqual(st_in["total_active_days"], 1)

        # In NY, now_utc (20:00 Dec 6 EST) and ev_utc (15:00 Dec 6 EST) are both Dec 6 -> today_local=2026-12-06, studied_today=True!
        self.assertEqual(st_ny["timezone"], "America/New_York")
        self.assertEqual(st_ny["today_local"], "2026-12-06")
        self.assertTrue(st_ny["studied_today"])

        # Unconfigured student defaults safely to UTC (today_local=2026-12-07, ev_utc was Dec 6 UTC -> studied_yesterday)
        self.assertEqual(st_def["timezone"], "UTC")
        self.assertEqual(st_def["timezone_source"], "default_utc")
        self.assertFalse(st_def["studied_today"])
        self.assertTrue(st_def["studied_yesterday"])

        # DST Spring-Forward transition (America/New_York 2026-03-08 is a 23-hour day)
        db.upsert_student_learning_profile("stu-dst", {"education_level": "Other", "preferred_explanation_style": "Detailed", "timezone": "America/New_York"})
        # Mar 7 18:00 EST (23:00 UTC), Mar 8 18:00 EDT (22:00 UTC — only 23 hours later!), Mar 9 18:00 EDT (22:00 UTC)
        d1 = datetime.datetime(2026, 3, 7, 23, 0, tzinfo=datetime.timezone.utc)
        d2 = datetime.datetime(2026, 3, 8, 22, 0, tzinfo=datetime.timezone.utc)
        d3 = datetime.datetime(2026, 3, 9, 22, 0, tzinfo=datetime.timezone.utc)
        for dt in (d1, d2, d3):
            self._make_focus_session("stu-dst", 20, dt)
        st_dst = db.get_student_streak_summary("stu-dst", now_dt=d3 + datetime.timedelta(minutes=10))
        self.assertEqual(st_dst["current_streak"], 3)
        self.assertEqual(st_dst["longest_streak"], 3)
        self.assertEqual(st_dst["total_active_days"], 3)

    # --- 22..28: Idempotency, Deletions, Ownership & Integrity ---

    def test_22_28_deletion_recalculation_isolation_and_integrity(self):
        self._ensure_sub("stu-del-a", "sub-da")
        self._ensure_sub("stu-del-b", "sub-db")

        # Seed active study plan to confirm it stays untouched
        plan = db.save_approved_study_plan(
            subject_id="sub-da",
            exam_date=None,
            days=2,
            hours_per_day=1.0,
            student_id="stu-del-a",
            tasks=[{"day": 1, "scheduled_date": "2026-12-06", "topic": "Graphs", "activity_type": "quiz", "duration_minutes": 30}],
        )

        # Create 1 qualifying focus session & 1 qualifying quiz attempt on different days for stu-del-a
        now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        yesterday = now - datetime.timedelta(days=1)
        sess_id = self._make_focus_session("stu-del-a", 25, yesterday)
        att_id = self._make_quiz_attempt("stu-del-a", "sub-da", answered=3, created_at=now.isoformat())

        # Create independent qualifying session for stu-del-b
        self._make_focus_session("stu-del-b", 25, now)

        # Idempotent reconciliation keeps exact count = 2
        with db.get_conn() as conn:
            db._reconcile_student_activities_in_conn(conn, "stu-del-a")
            db._reconcile_student_activities_in_conn(conn, "stu-del-a")

        st_a1 = self.client.get("/streaks", headers={"X-Student-Id": "stu-del-a"}).get_json()
        self.assertEqual(st_a1["current_streak"], 2)
        self.assertEqual(st_a1["qualifying_events_count"], 2)

        # Clients cannot directly POST arbitrary streak events
        post_reject = self.client.post("/streaks", headers={"X-Student-Id": "stu-del-a"}, json={"date": "2026-12-01"})
        self.assertEqual(post_reject.status_code, 405)

        # Student B cannot delete Student A's session or quiz attempt
        self.assertEqual(
            self.client.delete(f"/pomodoro/sessions/{sess_id}", headers={"X-Student-Id": "stu-del-b"}).status_code,
            403,
        )
        self.assertEqual(
            self.client.delete(f"/quiz/attempts/{att_id}", headers={"X-Student-Id": "stu-del-b"}).status_code,
            403,
        )

        # Delete Student A's qualifying quiz -> streak recalculates from 2 -> 1 (yesterday's focus still active!)
        with patch("app._get_validated_outline_report", return_value={"outline": []}), \
             patch("app._get_reliable_subject_chunks", return_value=[]):
            del_q = self.client.delete(f"/quiz/attempts/{att_id}", headers={"X-Student-Id": "stu-del-a"})
        self.assertEqual(del_q.status_code, 200)
        self.assertEqual(del_q.get_json()["streak"]["current_streak"], 1)
        self.assertFalse(del_q.get_json()["streak"]["studied_today"])

        # Delete Student A's qualifying focus session -> streak recalculates from 1 -> 0!
        del_p = self.client.delete(f"/pomodoro/sessions/{sess_id}", headers={"X-Student-Id": "stu-del-a"})
        self.assertEqual(del_p.status_code, 200)
        self.assertEqual(del_p.get_json()["streak"]["current_streak"], 0)
        self.assertEqual(del_p.get_json()["streak"]["total_active_days"], 0)

        # Student B's streak remains intact (1 day); Student A's Study Plan remains intact!
        st_b = self.client.get("/streaks", headers={"X-Student-Id": "stu-del-b"}).get_json()
        self.assertEqual(st_b["current_streak"], 1)
        with db.get_conn() as conn:
            self.assertIsNotNone(conn.execute("SELECT 1 FROM study_plans WHERE id = ?", (plan["id"],)).fetchone())

        # Frontend contract + JS syntax check + SQLite integrity
        root = os.path.dirname(os.path.abspath(__file__))
        node_bin = shutil.which("node")
        if node_bin:
            for rel in ("static/js/api.js", "static/js/app.js"):
                proc = subprocess.run([node_bin, "--check", os.path.join(root, rel)], capture_output=True, text=True, timeout=10)
                self.assertEqual(proc.returncode, 0, proc.stderr)
        with sqlite3.connect(db.DB_PATH) as conn:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
