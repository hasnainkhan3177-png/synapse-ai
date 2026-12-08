"""
Phase 6A Verification Suite — Pomodoro Focus Timer
Covers timestamp truth, reload/pause/resume/sleep catch-up, cycle & long-break rules,
premature/duplicate completion prevention, Study Planner non-auto-completion & linking,
cross-student isolation, safe history deletion, and Phase 1–5 data preservation.
"""

import datetime
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest

import app as app_module
import db


class TestPhase6APomodoro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_phase6a.db")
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
            conn.execute("DELETE FROM pomodoro_sessions")
            conn.execute("DELETE FROM pomodoro_preferences")
            conn.execute("DELETE FROM study_tasks")
            conn.execute("DELETE FROM study_plans")
            conn.execute("DELETE FROM quiz_attempts")

    def _seed_subject_plan_and_quiz(self, student_id: str, subject_id: str = "sub-java"):
        with db.get_conn() as conn:
            db._ensure_student_in_conn(conn, student_id)
            conn.execute(
                """
                INSERT OR IGNORE INTO subjects (id, student_id, name, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (subject_id, student_id, "Java", db.utc_now_iso()),
            )
        plan_res = db.save_approved_study_plan(
            subject_id=subject_id,
            exam_date=None,
            days=4,
            hours_per_day=2.0,
            student_id=student_id,
            is_starter_plan=True,
            tasks=[
                {
                    "day_number": 1,
                    "planned_date": "2026-12-06",
                    "topic": "Variables and Data Types",
                    "activity_type": "tutor",
                    "duration_minutes": 25,
                    "priority_tier": "high",
                    "priority_reason": "Foundational topic",
                }
            ],
        )
        task_id = int(plan_res["tasks"][0]["id"])
        attempt_res = db.save_quiz_attempt(
            subject_id=subject_id,
            quiz_id=None,
            topic="OOP",
            difficulty="medium",
            is_diagnostic=False,
            answers=[{"question_id": "q1", "topic": "OOP", "selected_index": 0, "correct_index": 0, "is_correct": True}],
            student_id=student_id,
        )
        return task_id, str(attempt_res["attempt_id"]), str(plan_res["id"])

    def test_01_preferences_defaults_and_validation(self):
        res = self.client.get("/pomodoro/preferences", headers={"X-Student-Id": "stu-pref"})
        self.assertEqual(res.status_code, 200)
        d = res.get_json()
        self.assertEqual(d["focus_minutes"], 25)
        self.assertEqual(d["short_break_minutes"], 5)
        self.assertEqual(d["long_break_minutes"], 15)

        upd = self.client.put(
            "/pomodoro/preferences",
            headers={"X-Student-Id": "stu-pref"},
            json={"focus_minutes": 30, "short_break_minutes": 7, "long_break_minutes": 20},
        )
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(upd.get_json()["focus_minutes"], 30)

        bad = self.client.put(
            "/pomodoro/preferences",
            headers={"X-Student-Id": "stu-pref"},
            json={"focus_minutes": 120, "short_break_minutes": 5, "long_break_minutes": 15},
        )
        self.assertEqual(bad.status_code, 400)

        bad2 = self.client.put(
            "/pomodoro/preferences",
            headers={"X-Student-Id": "stu-pref"},
            json={"focus_minutes": 25, "short_break_minutes": 45, "long_break_minutes": 15},
        )
        self.assertEqual(bad2.status_code, 400)

    def test_02_start_pause_resume_reload_and_sleep_catchup(self):
        t0 = datetime.datetime(2026, 12, 6, 10, 0, 0, tzinfo=datetime.timezone.utc)
        sess = db.start_pomodoro_session("stu-time", session_type="focus", now_dt=t0)
        self.assertEqual(sess["status"], "running")
        self.assertEqual(sess["planned_duration_seconds"], 1500)
        self.assertEqual(sess["remaining_seconds"], 1500)

        # Simulated reload 6 minutes later -> calculated strictly from timestamp (19 min = 1140s)
        t_reload = t0 + datetime.timedelta(minutes=6)
        state_reload = db.get_pomodoro_state("stu-time", now_dt=t_reload)
        self.assertEqual(state_reload["active_session"]["remaining_seconds"], 1140)
        self.assertEqual(state_reload["active_session"]["actual_active_seconds"], 360)

        # Pause at +6m -> preserves 1140s exact remaining
        paused = db.pause_pomodoro_session("stu-time", sess["id"], now_dt=t_reload)
        self.assertTrue(paused["ok"])
        self.assertEqual(paused["session"]["status"], "paused")
        self.assertEqual(paused["session"]["remaining_seconds"], 1140)

        # Even if paused for 2 hours, reload still shows 1140s remaining
        t_after_pause = t_reload + datetime.timedelta(hours=2)
        state_paused = db.get_pomodoro_state("stu-time", now_dt=t_after_pause)
        self.assertEqual(state_paused["active_session"]["status"], "paused")
        self.assertEqual(state_paused["active_session"]["remaining_seconds"], 1140)

        # Resume at t_after_pause -> new expected_end_timestamp = t_after_pause + 1140s
        resumed = db.resume_pomodoro_session("stu-time", sess["id"], now_dt=t_after_pause)
        self.assertTrue(resumed["ok"])
        self.assertEqual(resumed["session"]["status"], "running")
        self.assertEqual(resumed["session"]["remaining_seconds"], 1140)

        # Background throttling / sleep wakeup past end (+20m after resume > 19m left)
        t_wake = t_after_pause + datetime.timedelta(minutes=20)
        state_wake = db.get_pomodoro_state("stu-time", now_dt=t_wake)
        self.assertEqual(state_wake["active_session"]["remaining_seconds"], 0)
        self.assertTrue(state_wake["active_session"]["can_complete"])

        # Complete once cleanly
        done = db.complete_pomodoro_session("stu-time", sess["id"], now_dt=t_wake)
        self.assertTrue(done["ok"])
        self.assertEqual(done["session"]["status"], "completed")

        # Duplicate completion must be rejected cleanly
        dup = db.complete_pomodoro_session("stu-time", sess["id"], now_dt=t_wake)
        self.assertFalse(dup["ok"])
        self.assertEqual(dup["reason"], "already_completed")

    def test_03_premature_completion_and_single_active_session_guard(self):
        start_res = self.client.post(
            "/pomodoro/start",
            headers={"X-Student-Id": "stu-guard"},
            json={"session_type": "focus"},
        )
        self.assertEqual(start_res.status_code, 201)
        sess_id = start_res.get_json()["session"]["id"]

        # Cannot start a second simultaneous active timer
        second_res = self.client.post(
            "/pomodoro/start",
            headers={"X-Student-Id": "stu-guard"},
            json={"session_type": "short_break"},
        )
        self.assertEqual(second_res.status_code, 409)

        # Cannot complete prematurely (~1500s left)
        premature = self.client.post(
            "/pomodoro/complete",
            headers={"X-Student-Id": "stu-guard"},
            json={"session_id": sess_id},
        )
        self.assertEqual(premature.status_code, 400)
        self.assertEqual(premature.get_json()["reason"], "not_elapsed")

        # Reset / Cancel does not count toward completed focus stats
        reset_res = self.client.post(
            "/pomodoro/reset",
            headers={"X-Student-Id": "stu-guard"},
            json={"session_id": sess_id},
        )
        self.assertEqual(reset_res.status_code, 200)
        st = reset_res.get_json()["state"]
        self.assertIsNone(st["active_session"])
        self.assertEqual(st["summary"]["completed_focus_count"], 0)
        self.assertEqual(st["summary"]["total_focus_seconds"], 0)
        self.assertEqual(len(st["history"]), 0)

    def test_04_four_session_cycle_and_breaks_never_counted_as_focus(self):
        t = datetime.datetime(2026, 12, 6, 8, 0, 0, tzinfo=datetime.timezone.utc)
        for i in range(4):
            s = db.start_pomodoro_session("stu-cycle", session_type="focus", duration_minutes=25, now_dt=t)
            t += datetime.timedelta(minutes=25)
            done = db.complete_pomodoro_session("stu-cycle", s["id"], now_dt=t)
            self.assertTrue(done["ok"])

            if i < 3:
                sb = db.start_pomodoro_session("stu-cycle", session_type="short_break", duration_minutes=5, now_dt=t)
                t += datetime.timedelta(minutes=5)
                if i == 1:
                    # Test skipping one break
                    db.finish_pomodoro_session_early("stu-cycle", sb["id"], new_status="skipped", now_dt=t)
                else:
                    db.complete_pomodoro_session("stu-cycle", sb["id"], now_dt=t)

        # After 4 completed focus sessions, long break is offered (never auto-started)
        st = db.get_pomodoro_state("stu-cycle", now_dt=t)
        self.assertIsNone(st["active_session"])
        self.assertEqual(st["cycle"]["completed_in_cycle"], 4)
        self.assertTrue(st["cycle"]["offer_long_break"])
        self.assertEqual(st["cycle"]["next_suggested_mode"], "long_break")
        # Summary counts ONLY the 4 focus sessions (4 * 1500s = 6000s), NEVER short breaks
        self.assertEqual(st["summary"]["completed_focus_count"], 4)
        self.assertEqual(st["summary"]["total_focus_seconds"], 6000)

        # Start and complete Long Break -> cycle resets cleanly to 0
        lb = db.start_pomodoro_session("stu-cycle", session_type="long_break", duration_minutes=15, now_dt=t)
        t += datetime.timedelta(minutes=15)
        db.complete_pomodoro_session("stu-cycle", lb["id"], now_dt=t)
        st_after_lb = db.get_pomodoro_state("stu-cycle", now_dt=t)
        self.assertEqual(st_after_lb["cycle"]["completed_in_cycle"], 0)
        self.assertFalse(st_after_lb["cycle"]["offer_long_break"])
        self.assertEqual(st_after_lb["cycle"]["next_suggested_mode"], "focus")
        self.assertEqual(st_after_lb["summary"]["completed_focus_count"], 4)

    def test_05_planner_task_link_never_auto_completes_task_and_isolation(self):
        task_id, attempt_id, plan_id = self._seed_subject_plan_and_quiz("stu-a", "sub-java-a")
        self._seed_subject_plan_and_quiz("stu-b", "sub-java-b")

        # Cross-student task link blocked (stu-b cannot link stu-a's task)
        bad_link = self.client.post(
            "/pomodoro/start",
            headers={"X-Student-Id": "stu-b"},
            json={"session_type": "focus", "linked_task_id": task_id},
        )
        self.assertEqual(bad_link.status_code, 403)

        # Valid link for stu-a
        t0 = datetime.datetime(2026, 12, 6, 12, 0, 0, tzinfo=datetime.timezone.utc)
        sess = db.start_pomodoro_session("stu-a", session_type="focus", linked_task_id=task_id, now_dt=t0)
        self.assertIn("Variables and Data Types", sess["linked_task_label"])

        # Stu-b cannot pause or complete stu-a's session
        pause_cross = self.client.post(
            "/pomodoro/pause",
            headers={"X-Student-Id": "stu-b"},
            json={"session_id": sess["id"]},
        )
        self.assertEqual(pause_cross.status_code, 404)

        # Complete stu-a's focus session
        done = db.complete_pomodoro_session("stu-a", sess["id"], now_dt=t0 + datetime.timedelta(minutes=25))
        self.assertTrue(done["ok"])

        # Linked Study Planner task MUST remain pending (never auto-completed!)
        with db.get_conn() as conn:
            t_row = conn.execute("SELECT status FROM study_tasks WHERE id = ?", (task_id,)).fetchone()
            self.assertEqual(t_row["status"], "pending")

        # Start another active session for stu-a, then test explicit confirmation & scoped history clear
        active_s2 = db.start_pomodoro_session("stu-a", session_type="short_break", now_dt=t0 + datetime.timedelta(minutes=26))

        # Missing confirm -> 400
        no_confirm = self.client.post(
            "/pomodoro/history/clear",
            headers={"X-Student-Id": "stu-a"},
            json={},
        )
        self.assertEqual(no_confirm.status_code, 400)

        # Conflicting header vs body student -> 403
        mismatch = self.client.post(
            "/pomodoro/history/clear",
            headers={"X-Student-Id": "stu-a"},
            json={"confirm": True, "student_id": "stu-b"},
        )
        self.assertEqual(mismatch.status_code, 403)

        # Valid clear deletes completed history ONLY, keeps active_s2, study plan, and quiz attempt intact
        ok_clear = self.client.post(
            "/pomodoro/history/clear",
            headers={"X-Student-Id": "stu-a"},
            json={"confirm": True},
        )
        self.assertEqual(ok_clear.status_code, 200)
        self.assertEqual(ok_clear.get_json()["deleted_sessions"], 1)
        st_a = ok_clear.get_json()["state"]
        self.assertEqual(st_a["active_session"]["id"], active_s2["id"])
        self.assertEqual(len(st_a["history"]), 0)

        with db.get_conn() as conn:
            p_exists = conn.execute("SELECT 1 FROM study_plans WHERE id = ?", (plan_id,)).fetchone()
            q_exists = conn.execute("SELECT 1 FROM quiz_attempts WHERE id = ?", (attempt_id,)).fetchone()
            self.assertIsNotNone(p_exists)
            self.assertIsNotNone(q_exists)

    def test_06_sqlite_integrity_and_foreign_keys(self):
        with sqlite3.connect(db.DB_PATH) as conn:
            ic = conn.execute("PRAGMA integrity_check").fetchone()[0]
            self.assertEqual(ic, "ok")
            fk = conn.execute("PRAGMA foreign_key_check").fetchall()
            self.assertEqual(fk, [])

    def test_07_frontend_contracts_and_js_syntax(self):
        root = os.path.dirname(os.path.abspath(__file__))
        node_bin = shutil.which("node")
        if node_bin:
            for rel in ("static/js/api.js", "static/js/app.js"):
                proc = subprocess.run([node_bin, "--check", os.path.join(root, rel)], capture_output=True, text=True, timeout=10)
                self.assertEqual(proc.returncode, 0, f"node --check failed for {rel}: {proc.stderr}")

        with open(os.path.join(root, "templates/index.html"), "r", encoding="utf-8") as fh:
            html = fh.read()
        self.assertIn('id="screen-pomodoro"', html)
        self.assertIn('data-screen="pomodoro"', html)
        self.assertIn("pomo-clear-history-btn", html)

        with open(os.path.join(root, "static/js/app.js"), "r", encoding="utf-8") as fh:
            js = fh.read()
        self.assertIn("expected_end_timestamp", js)
        self.assertIn("visibilitychange", js)
        self.assertIn("startFocusForPlannerTask", js)
        self.assertIn("completePomodoroSessionIfDue", js)
        self.assertIn("_cleanPomodoroTopicTitle", js)

    def test_08_clean_task_selector_labels_without_mutating_tasks(self):
        # Seed pre-existing numbered tasks similar to existing approved plan rows
        with db.get_conn() as conn:
            db._ensure_student_in_conn(conn, "stu-clean")
            conn.execute(
                "INSERT OR IGNORE INTO subjects (id, student_id, name, created_at) VALUES (?, ?, ?, ?)",
                ("sub-j", "stu-clean", "My Subject", db.utc_now_iso()),
            )
        plan = db.save_approved_study_plan(
            subject_id="sub-j",
            exam_date=None,
            days=3,
            hours_per_day=2.0,
            student_id="stu-clean",
            tasks=[
                {
                    "day": 1,
                    "scheduled_date": "2026-12-07",
                    "topic": "1. Primitive data types",
                    "activity_type": "quiz",
                    "duration_minutes": 30,
                },
                {
                    "day": 2,
                    "scheduled_date": "2026-12-08",
                    "topic": "1. The Primitive Data Types",
                    "activity_type": "notes",
                    "duration_minutes": 30,
                },
            ],
        )
        t1_id = int(plan["tasks"][0]["id"])
        t2_id = int(plan["tasks"][1]["id"])

        # Linking either numbered task produces a clean label without modifying DB task rows
        s1 = db.start_pomodoro_session("stu-clean", session_type="focus", linked_task_id=t1_id)
        self.assertEqual(s1["linked_task_id"], t1_id)
        self.assertEqual(s1["linked_task_label"], "My Subject — Primitive data types")
        db.finish_pomodoro_session_early("stu-clean", s1["id"], new_status="cancelled")

        # General focus without linked task also works seamlessly
        s_gen = db.start_pomodoro_session("stu-clean", session_type="focus", linked_task_id=None)
        self.assertIsNone(s_gen["linked_task_id"])
        self.assertEqual(s_gen["linked_task_label"], "")
        db.finish_pomodoro_session_early("stu-clean", s_gen["id"], new_status="cancelled")

        # Existing approved task rows (IDs, topics, scheduled_date, status, subject) stay untouched
        with db.get_conn() as conn:
            rows = conn.execute(
                "SELECT id, subject_id, scheduled_date, topic, status FROM study_tasks WHERE plan_id = ? ORDER BY id",
                (plan["id"],),
            ).fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["id"], t1_id)
            self.assertEqual(rows[0]["topic"], "1. Primitive data types")
            self.assertEqual(rows[0]["scheduled_date"], "2026-12-07")
            self.assertEqual(rows[0]["status"], "pending")
            self.assertEqual(rows[1]["id"], t2_id)
            self.assertEqual(rows[1]["topic"], "1. The Primitive Data Types")
            self.assertEqual(rows[1]["scheduled_date"], "2026-12-08")
            self.assertEqual(rows[1]["status"], "pending")


if __name__ == "__main__":
    unittest.main(verbosity=2)
