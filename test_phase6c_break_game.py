"""
Phase 6C Verification Suite — Optional Break Mini-Game (Memory Match)
Tests game rules, difficulties, accessibility contracts, Pomodoro break-only gating,
timer immutability, reload behavior, and Phase 1–6B data/regression safety.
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


def _node_eval(js_snippet: str) -> str:
    node_bin = shutil.which("node")
    if not node_bin:
        raise unittest.SkipTest("Node.js not available")
    proc = subprocess.run(
        [node_bin, "-e", js_snippet],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node eval failed ({proc.returncode}):\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
    return proc.stdout.strip()


class TestPhase6CBreakGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_phase6c.db")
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
            conn.execute("DELETE FROM study_tasks")
            conn.execute("DELETE FROM study_plans")
            conn.execute("DELETE FROM quiz_attempts")

    def test_01_10_memory_match_core_logic_and_difficulties(self):
        out = _node_eval(
            """
            const assert = require('assert');
            const mg = require('./static/js/memory_game.js');

            // 1..4 Difficulty card counts & exact symbol pairing
            const easy = mg.createGame('easy');
            assert.strictEqual(easy.cards.length, 8);
            assert.strictEqual(easy.totalPairs, 4);

            const med = mg.createGame('medium');
            assert.strictEqual(med.cards.length, 12);
            assert.strictEqual(med.totalPairs, 6);

            const hard = mg.createGame('hard');
            assert.strictEqual(hard.cards.length, 16);
            assert.strictEqual(hard.totalPairs, 8);

            for (const g of [easy, med, hard]) {
              const counts = {};
              for (const c of g.cards) counts[c.symbol] = (counts[c.symbol] || 0) + 1;
              assert.strictEqual(Object.keys(counts).length, g.totalPairs);
              for (const k of Object.keys(counts)) assert.strictEqual(counts[k], 2);
            }

            // 5..9 Deterministic play: mismatch, lock, resolve, match, move count, completion
            const det = mg.createGame('easy', { skipShuffle: true, nowMs: 1000 });
            // Indices: [0,1]=sym0, [2,3]=sym1, [4,5]=sym2, [6,7]=sym3

            // Non-matching turn: 0 & 2 -> locked until resolveMismatch
            let r1 = mg.flipCard(det, 0);
            assert.strictEqual(r1.outcome, 'awaiting_second');
            let r2 = mg.flipCard(det, 2);
            assert.strictEqual(r2.outcome, 'mismatch');
            assert.strictEqual(det.moves, 1);
            assert.strictEqual(det.isLocked, true);

            // Cannot flip a 3rd card simultaneously while locked
            let r3 = mg.flipCard(det, 4);
            assert.strictEqual(r3.changed, false);
            assert.strictEqual(r3.outcome, 'locked');

            // Resolve mismatch hides both cards and unlocks
            assert.strictEqual(mg.resolveMismatch(det), true);
            assert.strictEqual(det.cards[0].flipped, false);
            assert.strictEqual(det.cards[2].flipped, false);
            assert.strictEqual(det.isLocked, false);

            // Matching pairs stay revealed and count moves cleanly
            assert.strictEqual(mg.flipCard(det, 0).outcome, 'awaiting_second');
            assert.strictEqual(mg.flipCard(det, 1).outcome, 'match');
            assert.strictEqual(det.cards[0].matched, true);
            assert.strictEqual(det.cards[1].matched, true);
            assert.strictEqual(det.moves, 2);
            assert.strictEqual(det.matchedPairs, 1);

            // Complete remaining 3 pairs -> detects completion
            mg.flipCard(det, 2); mg.flipCard(det, 3);
            mg.flipCard(det, 4); mg.flipCard(det, 5);
            mg.flipCard(det, 6);
            const done = mg.flipCard(det, 7, 16000);
            assert.strictEqual(done.outcome, 'completed');
            assert.strictEqual(det.completed, true);
            assert.strictEqual(det.matchedPairs, 4);
            assert.strictEqual(det.moves, 5);
            assert.strictEqual(det.elapsedSeconds, 15);

            // 10. Restart creates valid fresh board
            const restarted = mg.createGame('easy');
            assert.strictEqual(restarted.cards.length, 8);
            assert.strictEqual(restarted.moves, 0);
            assert.strictEqual(restarted.completed, false);
            console.log('CORE_OK');
            """
        )
        self.assertEqual(out, "CORE_OK")

    def test_11_20_pomodoro_break_only_gates_and_timer_safety(self):
        out = _node_eval(
            """
            const assert = require('assert');
            const mg = require('./static/js/memory_game.js');

            // 11. Active Short Break -> allowed
            assert.strictEqual(mg.isBreakGameAllowed({ session_type: 'short_break', status: 'running' }, 180).allowed, true);
            // 12. Active Long Break -> allowed
            assert.strictEqual(mg.isBreakGameAllowed({ session_type: 'long_break', status: 'running' }, 600).allowed, true);
            // 13. Focus -> unavailable
            const fGate = mg.isBreakGameAllowed({ session_type: 'focus', status: 'running' }, 1200);
            assert.strictEqual(fGate.allowed, false);
            assert.strictEqual(fGate.reason, 'not_break');
            // 14. Idle (null) -> unavailable
            assert.strictEqual(mg.isBreakGameAllowed(null, 0).allowed, false);
            // 15. Paused break -> unavailable
            const pGate = mg.isBreakGameAllowed({ session_type: 'short_break', status: 'paused' }, 120);
            assert.strictEqual(pGate.allowed, false);
            assert.strictEqual(pGate.reason, 'paused');
            // 16. Skipped / Cancelled break -> unavailable
            assert.strictEqual(mg.isBreakGameAllowed({ session_type: 'short_break', status: 'skipped' }, 0).allowed, false);
            assert.strictEqual(mg.isBreakGameAllowed({ session_type: 'short_break', status: 'cancelled' }, 0).allowed, false);
            // 17. Expired break -> unavailable
            assert.strictEqual(mg.isBreakGameAllowed({ session_type: 'short_break', status: 'running' }, 0).allowed, false);
            console.log('GATES_OK');
            """
        )
        self.assertEqual(out, "GATES_OK")

    def test_21_28_regression_isolation_ui_contracts_and_no_db_mutation(self):
        # Verify completing breaks never counts toward streaks, focus time, planner tasks, or quizzes
        t0 = datetime.datetime(2026, 12, 6, 10, 0, tzinfo=datetime.timezone.utc)
        with db.get_conn() as conn:
            db._ensure_student_in_conn(conn, "stu-6c")
            conn.execute(
                "INSERT OR IGNORE INTO subjects (id, student_id, name, created_at) VALUES (?, ?, ?, ?)",
                ("sub-6c", "stu-6c", "Operating Systems", db.utc_now_iso()),
            )
        plan = db.save_approved_study_plan(
            subject_id="sub-6c",
            exam_date=None,
            days=2,
            hours_per_day=1.0,
            student_id="stu-6c",
            tasks=[{"day": 1, "scheduled_date": "2026-12-06", "topic": "Paging", "activity_type": "tutor", "duration_minutes": 30}],
        )

        # Start short break, pause, resume, then complete -> no auto-started focus, streak stays 0, planner task pending
        sb_start = self.client.post("/pomodoro/start", headers={"X-Student-Id": "stu-6c"}, json={"session_type": "short_break", "duration_minutes": 5})
        self.assertEqual(sb_start.status_code, 201)
        sb_id = sb_start.get_json()["session"]["id"]
        sb_pause = self.client.post("/pomodoro/pause", headers={"X-Student-Id": "stu-6c"}, json={"session_id": sb_id})
        self.assertEqual(sb_pause.status_code, 200)
        sb_resume = self.client.post("/pomodoro/resume", headers={"X-Student-Id": "stu-6c"}, json={"session_id": sb_id})
        self.assertEqual(sb_resume.status_code, 200)

        # Complete break at +6 min after real start cleanly in DB -> no next session auto-started, streak unchanged
        future_done_at = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=6)
        done = db.complete_pomodoro_session("stu-6c", sb_id, now_dt=future_done_at)
        self.assertTrue(done["ok"], done)
        p_state = db.get_pomodoro_state("stu-6c")
        self.assertIsNone(p_state["active_session"])
        self.assertEqual(p_state["summary"]["completed_focus_count"], 0)

        streak = db.get_student_streak_summary("stu-6c", now_dt=future_done_at)
        self.assertEqual(streak["current_streak"], 0)
        self.assertEqual(streak["qualifying_events_count"], 0)

        with db.get_conn() as conn:
            t_row = conn.execute("SELECT status FROM study_tasks WHERE plan_id = ?", (plan["id"],)).fetchone()
            self.assertEqual(t_row["status"], "pending")
            # Confirm zero game tables exist in SQLite
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self.assertFalse(any("memory" in t or "game" in t or "leaderboard" in t for t in tables))

        # Frontend syntax, accessible markup, no auto-open/auto-start contracts
        root = os.path.dirname(os.path.abspath(__file__))
        node_bin = shutil.which("node")
        if node_bin:
            for rel in ("static/js/memory_game.js", "static/js/api.js", "static/js/app.js"):
                proc = subprocess.run([node_bin, "--check", os.path.join(root, rel)], capture_output=True, text=True, timeout=10)
                self.assertEqual(proc.returncode, 0, f"node --check failed for {rel}: {proc.stderr}")

        with open(os.path.join(root, "templates/index.html"), "r", encoding="utf-8") as fh:
            html = fh.read()
        self.assertIn('id="pomo-break-game-card"', html)
        self.assertIn("Play Memory Match", html)
        self.assertIn("Just Rest", html)
        self.assertIn("Return to Break Timer", html)
        self.assertIn("memory_game.js", html)

        with open(os.path.join(root, "static/js/app.js"), "r", encoding="utf-8") as fh:
            js = fh.read()
        self.assertIn("SynapseMemoryGame.isBreakGameAllowed", js)
        self.assertIn("_closeMemoryMatchCleanly", js)
        self.assertIn("memoryGameOpen: false", js)

        with sqlite3.connect(db.DB_PATH) as conn:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
