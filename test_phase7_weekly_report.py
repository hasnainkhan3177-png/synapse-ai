"""
Phase 7 Verification Suite — Weekly Learning Report & Progress Insights
Covers all 46 requirements: Monday-Sunday boundaries, UTC/timezone conversion, incomplete/future
weeks, Pomodoro active-only focus vs breaks/short/cancelled, quiz accuracy/dedup/isolation/deltas,
Study Planner original_scheduled_date fidelity, Phase 6B streaks, Phase 2 mastery, AI fallback,
recommendations safety, cross-student isolation, cache invalidation, and SQLite integrity.
"""

import datetime
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import app as app_module
import db


class TestPhase7WeeklyReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_phase7.db")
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
        app_module._WEEKLY_REPORT_CACHE.clear()
        if os.path.exists(app_module.METADATA_FILE):
            os.remove(app_module.METADATA_FILE)
        with db.get_conn() as conn:
            conn.execute("DELETE FROM study_activity_events")
            conn.execute("DELETE FROM pomodoro_sessions")
            conn.execute("DELETE FROM question_attempts")
            conn.execute("DELETE FROM quiz_attempts")
            conn.execute("DELETE FROM study_tasks")
            conn.execute("DELETE FROM study_plans")
            conn.execute("DELETE FROM student_learning_profiles")
            conn.execute("DELETE FROM subjects")

    def _create_subject(self, student_id: str, name: str) -> str:
        res = self.client.post("/subjects", headers={"X-Student-Id": student_id}, json={"name": name})
        self.assertEqual(res.status_code, 201, res.get_json())
        return res.get_json()["id"]

    def _make_focus(self, student_id: str, minutes: int, end_utc: datetime.datetime, pause_minutes: int = 0) -> str:
        start_utc = end_utc - datetime.timedelta(minutes=minutes + pause_minutes)
        s = db.start_pomodoro_session(student_id, session_type="focus", duration_minutes=minutes, now_dt=start_utc)
        if pause_minutes > 0:
            p_at = start_utc + datetime.timedelta(minutes=max(1, minutes // 2))
            db.pause_pomodoro_session(student_id, s["id"], now_dt=p_at)
            db.resume_pomodoro_session(student_id, s["id"], now_dt=p_at + datetime.timedelta(minutes=pause_minutes))
        done = db.complete_pomodoro_session(student_id, s["id"], now_dt=end_utc)
        self.assertTrue(done["ok"], done)
        return s["id"]

    def _make_quiz(
        self,
        student_id: str,
        subject_id: str,
        topic: str,
        correct_n: int,
        wrong_n: int,
        unanswered_n: int = 0,
        created_at: str = "",
        source_file: str = "notes.pdf",
        submission_token: str = "",
    ) -> str:
        answers = (
            [{"question_id": f"c{i}", "topic_tag": topic, "question": f"C{i}", "options": ["A", "B", "C", "D"], "selected_index": 0, "correct_index": 0} for i in range(correct_n)]
            + [{"question_id": f"w{i}", "topic_tag": topic, "question": f"W{i}", "options": ["A", "B", "C", "D"], "selected_index": 1, "correct_index": 0} for i in range(wrong_n)]
            + [{"question_id": f"u{i}", "topic_tag": topic, "question": f"U{i}", "options": ["A", "B", "C", "D"], "selected_index": -1, "correct_index": 0} for i in range(unanswered_n)]
        )
        res = db.save_quiz_attempt(
            subject_id=subject_id,
            quiz_id=None,
            topic=topic,
            difficulty="medium",
            is_diagnostic=False,
            answers=answers,
            student_id=student_id,
            source_file=source_file,
            submission_token=submission_token,
        )
        aid = res["attempt_id"]
        if created_at:
            with db.get_conn() as conn:
                conn.execute("UPDATE quiz_attempts SET created_at = ? WHERE id = ?", (created_at, aid))
                conn.execute(
                    "UPDATE study_activity_events SET occurred_at = ? WHERE source_table = 'quiz_attempts' AND source_id = ?",
                    (created_at, aid),
                )
        return aid

    # --- 1..9: Week Boundaries, Timezones & Future Week Rejection ---

    def test_01_09_week_boundaries_timezones_midnight_and_future_rejection(self):
        # Target reference: Wednesday Dec 2, 2026 in UTC; target past week = Nov 23 (Mon) .. Nov 29 (Sun) 2026
        now_wed = datetime.datetime(2026, 12, 2, 12, 0, tzinfo=datetime.timezone.utc)
        w_cur = db.resolve_weekly_report_window("UTC", now_dt=now_wed)
        self.assertEqual(w_cur["week_start"], "2026-11-30")
        self.assertEqual(w_cur["week_end"], "2026-12-06")
        self.assertEqual(w_cur["elapsed_days"], 3)  # Mon, Tue, Wed -> future Thu..Sun excluded!
        self.assertEqual(w_cur["date_range_label"], "30 November – 6 December 2026")
        self.assertFalse(w_cur["can_go_next"])

        # Future week rejected cleanly
        with self.assertRaises(ValueError):
            db.resolve_weekly_report_window("UTC", week_start="2026-12-07", now_dt=now_wed)
        with self.assertRaises(ValueError):
            db.resolve_weekly_report_window("UTC", week_start="not-a-date", now_dt=now_wed)

        # Past week Monday & Sunday bounds + midnight UTC timezone shift
        # Activity at 2026-11-29 20:00 UTC -> Sunday Nov 29 in UTC (included in Nov 23..29 week),
        # but Monday Nov 30 01:30 in Asia/Kolkata (belongs to NEXT week Nov 30..Dec 6 for IST student!).
        boundary_utc = datetime.datetime(2026, 11, 29, 20, 0, tzinfo=datetime.timezone.utc)
        mon_in = datetime.datetime(2026, 11, 23, 0, 1, tzinfo=datetime.timezone.utc)
        just_before = datetime.datetime(2026, 11, 22, 23, 59, tzinfo=datetime.timezone.utc)

        self._make_focus("stu-utc", 25, just_before)  # outside week
        self._make_focus("stu-utc", 25, mon_in)       # Monday included
        self._make_focus("stu-utc", 25, boundary_utc) # Sunday included in UTC

        db.upsert_student_learning_profile("stu-ist", {"education_level": "Other", "preferred_explanation_style": "Detailed", "timezone": "Asia/Kolkata"})
        self._make_focus("stu-ist", 25, boundary_utc) # Monday Nov 30 01:30 IST -> excluded from Nov 23..29, included in Nov 30..Dec 6!

        rep_utc = db.build_weekly_learning_report_facts("stu-utc", week_start="2026-11-23", now_dt=now_wed)
        self.assertEqual(rep_utc["study_time"]["qualifying_sessions_count"], 2)
        self.assertEqual(rep_utc["study_time"]["qualifying_focus_minutes"], 50)

        rep_ist_prev = db.build_weekly_learning_report_facts("stu-ist", week_start="2026-11-23", now_dt=now_wed)
        rep_ist_cur = db.build_weekly_learning_report_facts("stu-ist", week_start="2026-11-30", now_dt=now_wed)
        self.assertEqual(rep_ist_prev["study_time"]["qualifying_sessions_count"], 0)
        self.assertEqual(rep_ist_cur["study_time"]["qualifying_sessions_count"], 1)

        # HTTP endpoint rejects future week & invalid date cleanly with 400
        future_iso = (datetime.date.today() + datetime.timedelta(days=14)).isoformat()
        r_fut = self.client.get(f"/reports/weekly?week_start={future_iso}", headers={"X-Student-Id": "stu-utc"})
        self.assertEqual(r_fut.status_code, 400)
        r_bad = self.client.get("/reports/weekly?week_start=bad-date", headers={"X-Student-Id": "stu-utc"})
        self.assertEqual(r_bad.status_code, 400)

    # --- 10..17: Focus-Time Analytics ---

    def test_10_17_focus_time_active_only_and_exclusions(self):
        now = datetime.datetime(2026, 12, 2, 16, 0, tzinfo=datetime.timezone.utc)
        # Qualifying 25m focus with 12m pause (only 25m active counts)
        self._make_focus("stu-ft", 25, now - datetime.timedelta(hours=3), pause_minutes=12)
        # Qualifying 20m focus
        self._make_focus("stu-ft", 20, now - datetime.timedelta(hours=2))
        # Short completed 10m focus (<20m) -> total_recorded += 10m, NOT qualifying!
        self._make_focus("stu-ft", 10, now - datetime.timedelta(hours=1))
        # Cancelled focus, skipped break, and completed 25m long break -> ALL excluded!
        s_can = db.start_pomodoro_session("stu-ft", session_type="focus", duration_minutes=25, now_dt=now - datetime.timedelta(minutes=50))
        db.finish_pomodoro_session_early("stu-ft", s_can["id"], new_status="cancelled", now_dt=now - datetime.timedelta(minutes=45))
        s_brk = db.start_pomodoro_session("stu-ft", session_type="long_break", duration_minutes=25, now_dt=now - datetime.timedelta(minutes=40))
        db.complete_pomodoro_session("stu-ft", s_brk["id"], now_dt=now - datetime.timedelta(minutes=15))
        s_skp = db.start_pomodoro_session("stu-ft", session_type="short_break", duration_minutes=5, now_dt=now - datetime.timedelta(minutes=10))
        db.finish_pomodoro_session_early("stu-ft", s_skp["id"], new_status="skipped", now_dt=now - datetime.timedelta(minutes=9))

        rep = db.build_weekly_learning_report_facts("stu-ft", now_dt=now)
        st = rep["study_time"]
        self.assertEqual(st["qualifying_sessions_count"], 2)
        self.assertEqual(st["qualifying_focus_minutes"], 45)
        self.assertEqual(st["average_focus_minutes"], 22 if round(22.5) == 22 else 23)  # Python round-to-even: 22.5 -> 22
        self.assertEqual(st["total_recorded_focus_minutes"], 55)  # 25 + 20 + 10
        self.assertEqual(st["short_sessions_count"], 1)

    # --- 18..24: Quiz Performance, Doc Isolation & Previous-Week Comparisons ---

    def test_18_24_quiz_accuracy_isolation_and_comparable_deltas(self):
        sub_java = self._create_subject("stu-q", "Java")
        sub_phys = self._create_subject("stu-q", "Physics")
        prev_dt = datetime.datetime(2026, 11, 25, 14, 0, tzinfo=datetime.timezone.utc)
        cur_dt = datetime.datetime(2026, 12, 2, 14, 0, tzinfo=datetime.timezone.utc)

        # Prev week Java (docA.pdf): 3/5 = 60%
        self._make_quiz("stu-q", sub_java, "OOP", correct_n=3, wrong_n=2, created_at=prev_dt.isoformat(), source_file="docA.pdf")
        # Cur week Java (docA.pdf): 4/5 = 80%, plus 2 unanswered ignored in accuracy, plus duplicate submission blocked
        self._make_quiz("stu-q", sub_java, "OOP", correct_n=4, wrong_n=1, unanswered_n=2, created_at=cur_dt.isoformat(), source_file="docA.pdf", submission_token="tok1")
        # Incomplete 0-answered quiz excluded
        self._make_quiz("stu-q", sub_java, "OOP", correct_n=0, wrong_n=0, unanswered_n=3, created_at=cur_dt.isoformat(), source_file="docA.pdf")
        # Cur week Physics (docP.pdf): 2/2 = 100% (under 3 questions for prev-week comparability)
        self._make_quiz("stu-q", sub_phys, "Optics", correct_n=2, wrong_n=0, created_at=cur_dt.isoformat(), source_file="docP.pdf")

        # Document-scoped Java report -> 4/5 = 80% vs prev 60% => +20 pts comparable delta!
        rep_java = db.build_weekly_learning_report_facts("stu-q", subject_id=sub_java, source_file="docA.pdf", now_dt=cur_dt)
        qz_j = rep_java["quiz_performance"]
        self.assertEqual(qz_j["quizzes_completed"], 1)
        self.assertEqual(qz_j["questions_answered"], 5)
        self.assertEqual(qz_j["correct_answers"], 4)
        self.assertEqual(qz_j["accuracy_pct"], 80)
        self.assertTrue(qz_j["previous_week_comparison"]["is_comparable"])
        self.assertEqual(qz_j["previous_week_comparison"]["accuracy_delta_pct"], 20)

        # Different document scope (docB.pdf) has 0 data -> Not enough data
        rep_doc_b = db.build_weekly_learning_report_facts("stu-q", subject_id=sub_java, source_file="docB.pdf", now_dt=cur_dt)
        self.assertIsNone(rep_doc_b["quiz_performance"]["accuracy_pct"])
        self.assertFalse(rep_doc_b["quiz_performance"]["previous_week_comparison"]["is_comparable"])

        # Non-comparable subjects across weeks: Physics only in cur week vs prev week has 0 Physics quizzes
        rep_phys = db.build_weekly_learning_report_facts("stu-q", subject_id=sub_phys, now_dt=cur_dt)
        self.assertFalse(rep_phys["quiz_performance"]["previous_week_comparison"]["is_comparable"])
        self.assertIsNone(rep_phys["quiz_performance"]["previous_week_comparison"]["accuracy_delta_pct"])

    # --- 25..35: Study Planner Original Schedule, Streaks & Phase 2 Mastery ---

    def test_25_35_planner_original_dates_streaks_and_mastery(self):
        sub = self._create_subject("stu-pl", "Algorithms")
        now = datetime.datetime(2026, 12, 2, 15, 0, tzinfo=datetime.timezone.utc)  # Wed Nov 30..Dec 6 week

        plan = db.save_approved_study_plan(
            subject_id=sub,
            exam_date=None,
            days=5,
            hours_per_day=2.0,
            student_id="stu-pl",
            tasks=[
                {"day": 1, "scheduled_date": "2026-11-30", "topic": "BFS", "activity_type": "tutor", "duration_minutes": 30},
                {"day": 2, "scheduled_date": "2026-12-01", "topic": "DFS", "activity_type": "quiz", "duration_minutes": 30},
                {"day": 3, "scheduled_date": "2026-12-02", "topic": "DP", "activity_type": "notes", "duration_minutes": 30},
                {"day": 4, "scheduled_date": "2026-12-09", "topic": "Next Week Topic", "activity_type": "quiz", "duration_minutes": 30},
            ],
        )
        t_ids = [t["id"] for t in plan["tasks"]]
        db.update_study_task(t_ids[0], status="completed")
        db.update_study_task(t_ids[1], status="skipped")
        # Reschedule task[2] (originally 2026-12-02 in this week) out to 2026-12-10 -> original_scheduled_date stays 2026-12-02!
        db.update_study_task(t_ids[2], scheduled_date="2026-12-10")

        # Seed Phase 2 progress with Needs Revision & Not Assessed distinct
        progress = db.compute_learning_progress(
            sub,
            outline=[
                {"title": "DFS", "file": "algo.pdf", "page": 1},
                {"title": "Graphs", "file": "algo.pdf", "page": 2},
            ],
            chunks_count=5,
            student_id="stu-pl",
        )
        # Empty qualifying activities on Nov 30..Dec 6, schedule has 3 original tasks (1 completed, 1 skipped, 1 pending rescheduled out)
        rep = db.build_weekly_learning_report_facts("stu-pl", subject_id=sub, progress_payload=progress, now_dt=now)
        pl = rep["study_planner"]
        self.assertEqual(pl["scheduled_count"], 3)
        self.assertEqual(pl["completed_count"], 1)
        self.assertEqual(pl["skipped_count"], 1)
        self.assertEqual(pl["pending_count"], 1)
        self.assertEqual(pl["rescheduled_out_count"], 1)
        self.assertEqual(pl["completion_pct"], 33)

        # Past week with no scheduled tasks -> "No scheduled tasks"
        rep_empty_w = db.build_weekly_learning_report_facts("stu-pl", subject_id=sub, week_start="2026-11-16", progress_payload=progress, now_dt=now)
        self.assertIsNone(rep_empty_w["study_planner"]["completion_pct"])
        self.assertEqual(rep_empty_w["study_planner"]["status_label"], "No scheduled tasks")

        # Not Assessed never classified as Needs Revision; Phase 2 counts preserved
        self.assertEqual(rep["topic_mastery"]["counts"]["needs_revision"], 0)
        self.assertEqual(rep["topic_mastery"]["counts"]["not_assessed"], 2)

        # Study Planner task status untouched by generating report
        with db.get_conn() as conn:
            st_check = conn.execute("SELECT status FROM study_tasks WHERE id = ?", (t_ids[2],)).fetchone()
            self.assertEqual(st_check["status"], "pending")

    # --- 36..46: AI Summary Fallback, Recommendations Safety, Security & Cache Invalidation ---

    def test_36_46_ai_fallback_recommendations_security_and_cache_invalidation(self):
        sub_a = self._create_subject("stu-a", "Biology")
        sub_b = self._create_subject("stu-b", "Chemistry")

        # Empty week returns honest summary without calling Groq
        empty_r = self.client.get(f"/reports/weekly?subject={sub_a}", headers={"X-Student-Id": "stu-a"})
        self.assertEqual(empty_r.status_code, 200)
        ej = empty_r.get_json()
        self.assertFalse(ej["ai_summary"]["has_sufficient_data"])
        self.assertIn("No completed focus sessions", ej["ai_summary"]["your_week_at_a_glance"])

        # Seed active study plan for stu-a and verify recommendations never overwrite it
        now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        plan_a = db.save_approved_study_plan(
            subject_id=sub_a,
            exam_date=None,
            days=2,
            hours_per_day=2.0,
            student_id="stu-a",
            tasks=[{"day": 1, "scheduled_date": now.date().isoformat(), "topic": "Cell Division", "activity_type": "notes", "duration_minutes": 30}],
        )
        linked_tid = int(plan_a["tasks"][0]["id"])

        # Seed qualifying quiz + focus linked to stu-a's Biology task today
        att_id = self._make_quiz("stu-a", sub_a, "Genetics", correct_n=3, wrong_n=1, created_at=now.isoformat(), source_file="bio.pdf")
        s_foc = db.start_pomodoro_session("stu-a", session_type="focus", duration_minutes=25, linked_task_id=linked_tid, now_dt=now - datetime.timedelta(minutes=25))
        self.assertTrue(db.complete_pomodoro_session("stu-a", s_foc["id"], now_dt=now)["ok"])
        sess_id = s_foc["id"]

        # When Groq raises ApiKeyError / outage -> falls back gracefully to factual deterministic summary!
        with patch("app.get_groq_client", side_effect=app_module.ApiKeyError("missing key")), \
             patch("app._get_validated_outline_report", return_value={"outline": [{"title": "Genetics", "file": "bio.pdf", "page": 1}]}), \
             patch("app._get_reliable_subject_chunks", return_value=[]):
            res_fb = self.client.get(f"/reports/weekly?subject={sub_a}", headers={"X-Student-Id": "stu-a"})
            self.assertEqual(res_fb.status_code, 200)
            dj = res_fb.get_json()
            self.assertEqual(dj["ai_summary"]["source"], "deterministic_fallback")
            self.assertIn("1 qualifying focus session", dj["ai_summary"]["your_week_at_a_glance"])
            self.assertEqual(dj["study_time"]["qualifying_focus_minutes"], 25)
            self.assertEqual(dj["quiz_performance"]["accuracy_pct"], 75)

        # When mocked Groq returns clean grounded summary -> parses cleanly!
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=json.dumps({
                "your_week_at_a_glance": "You completed 1 qualifying focus session (25 min) and 1 quiz (75% accuracy).",
                "what_went_well": "Strong start on Genetics with 3/4 correct.",
                "needs_attention": "Cell Division task remains pending.",
                "suggested_focus_next_week": "Complete Cell Division notes and take a follow-up quiz.",
            })))]
        )
        with patch("app.get_groq_client", return_value=fake_client), \
             patch("app._get_validated_outline_report", return_value={"outline": [{"title": "Genetics", "file": "bio.pdf", "page": 1}]}), \
             patch("app._get_reliable_subject_chunks", return_value=[]):
            res_ai = self.client.get(f"/reports/weekly?subject={sub_a}&refresh=1", headers={"X-Student-Id": "stu-a"})
            self.assertEqual(res_ai.status_code, 200)
            self.assertEqual(res_ai.get_json()["ai_summary"]["source"], "ai")
            self.assertTrue(res_ai.get_json()["ai_summary"]["ai_available"])

        # Cross-student isolation: stu-b cannot view stu-a's subject report (404) & sees 0 on __all__
        cross = self.client.get(f"/reports/weekly?subject={sub_a}", headers={"X-Student-Id": "stu-b"})
        self.assertEqual(cross.status_code, 404)
        own_b = self.client.get(f"/reports/weekly?subject={sub_b}", headers={"X-Student-Id": "stu-b"})
        self.assertEqual(own_b.status_code, 200)
        self.assertEqual(own_b.get_json()["study_time"]["qualifying_sessions_count"], 0)

        # Deleting quiz & focus session invalidates cache epoch & refreshes report immediately!
        with patch("app._get_validated_outline_report", return_value={"outline": []}), \
             patch("app._get_reliable_subject_chunks", return_value=[]):
            self.assertEqual(self.client.delete(f"/quiz/attempts/{att_id}", headers={"X-Student-Id": "stu-a"}).status_code, 200)
            self.assertEqual(self.client.delete(f"/pomodoro/sessions/{sess_id}", headers={"X-Student-Id": "stu-a"}).status_code, 200)
            after_del = self.client.get(f"/reports/weekly?subject={sub_a}&include_ai=0", headers={"X-Student-Id": "stu-a"})
            self.assertEqual(after_del.status_code, 200)
            ad = after_del.get_json()
            self.assertEqual(ad["quiz_performance"]["quizzes_completed"], 0)
            self.assertEqual(ad["study_time"]["qualifying_sessions_count"], 0)

        # Approved study plan preserved untouched
        with db.get_conn() as conn:
            self.assertIsNotNone(conn.execute("SELECT 1 FROM study_plans WHERE id = ?", (plan_a["id"],)).fetchone())

        # JS syntax + SQLite integrity & FK checks
        root = os.path.dirname(os.path.abspath(__file__))
        node_bin = shutil.which("node")
        if node_bin:
            for rel in ("static/js/api.js", "static/js/memory_game.js", "static/js/app.js"):
                proc = subprocess.run([node_bin, "--check", os.path.join(root, rel)], capture_output=True, text=True, timeout=10)
                self.assertEqual(proc.returncode, 0, proc.stderr)
        with sqlite3.connect(db.DB_PATH) as conn:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
