"""
Phase 11 Final Audit Security & Bug-Fix Test Suite (Isolated Temp DB & Storage)
================================================================================
Tests:
1. Unauthenticated / X-Student-Id spoofing rejection when SYNAPSE_REQUIRE_AUTH=true
2. Registration, login, HttpOnly/SameSite session cookies, CSRF validation, logout, lockout, password change
3. Real two-student isolation across routes (including /upload, /syllabus/map-notes, /evaluate, /orchestrator/*)
4. Fixed data-integrity & validation bugs (upload reset preservation, malformed quiz/plan/eval inputs -> 400)
5. Security headers, Cache-Control, per-student GET /subjects scoping, papers_engine student scoping
6. Production mode guard & static SW hygiene
"""

import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = "mock_groq_api_key_for_testing"

import app as app_module
import db
import papers_engine


class TestPhase11FinalAuditSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp(prefix="synapse_p11_audit_")
        cls.orig_db_path = db.DB_PATH
        cls.orig_subjects_dir = app_module.SUBJECTS_DIR
        cls.orig_metadata_file = app_module.METADATA_FILE
        cls.orig_testing = app_module.app.config.get("TESTING", False)

        db.DB_PATH = os.path.join(cls.temp_dir, "audit_test.db")
        app_module.SUBJECTS_DIR = os.path.join(cls.temp_dir, "subjects")
        app_module.METADATA_FILE = os.path.join(app_module.SUBJECTS_DIR, "metadata.json")
        os.makedirs(app_module.SUBJECTS_DIR, exist_ok=True)
        db.init_db()
        app_module.app.config["TESTING"] = True

    @classmethod
    def tearDownClass(cls):
        app_module.app.config["TESTING"] = cls.orig_testing
        db.DB_PATH = cls.orig_db_path
        app_module.SUBJECTS_DIR = cls.orig_subjects_dir
        app_module.METADATA_FILE = cls.orig_metadata_file
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def setUp(self):
        app_module._AUTH_RATE_BUCKETS.clear()
        with db.get_conn() as conn:
            for tbl in (
                "auth_sessions", "chat_messages", "conversations", "study_activity_events",
                "pomodoro_sessions", "pomodoro_preferences", "topic_study_events",
                "agent_pending_approvals", "agent_runs", "flashcard_reviews", "flashcard_decks",
                "study_tasks", "study_plans", "answer_evaluations", "question_attempts",
                "quiz_attempts", "quizzes", "extracted_questions", "question_papers",
                "note_topic_mappings", "syllabus_topics", "syllabus_modules",
                "chunks", "topics", "documents", "student_learning_profiles", "subjects",
            ):
                conn.execute(f"DELETE FROM {tbl}")
            conn.execute("DELETE FROM students WHERE id != ?", (db.DEFAULT_STUDENT_ID,))
        if os.path.exists(app_module.SUBJECTS_DIR):
            shutil.rmtree(app_module.SUBJECTS_DIR)
        os.makedirs(app_module.SUBJECTS_DIR, exist_ok=True)
        app_module.write_metadata([])
        app_module.init_default_subject_if_needed()

    def test_01_auth_blocks_unauthenticated_and_header_spoofing_when_required(self):
        with patch.dict(os.environ, {"SYNAPSE_REQUIRE_AUTH": "true", "SYNAPSE_ALLOW_HEADER_AUTH": "false"}):
            client = app_module.app.test_client()

            # Health & public shell remain accessible; JSON index requires auth
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertTrue(h.get_json()["db_ok"])
            self.assertTrue(h.get_json()["auth_required"])
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/?format=json").status_code, 401)

            protected_calls = [
                ("get", "/subjects", None),
                ("get", "/profile", None),
                ("get", "/learning/progress?subject=my-subject", None),
                ("get", "/pomodoro/state", None),
                ("get", "/reports/weekly", None),
                ("post", "/subjects", {"name": "Hack"}),
                ("post", "/ask", {"question": "hi", "subject": "my-subject"}),
                ("post", "/evaluate", {"question": "q", "answer": "a"}),
                ("post", "/orchestrator/run", {"goal": "plan"}),
            ]
            for method, path, payload in protected_calls:
                kwargs = {"headers": {"X-Student-Id": "local-student"}}
                if payload is not None:
                    kwargs["json"] = payload
                res = getattr(client, method)(path, **kwargs)
                self.assertEqual(res.status_code, 401, f"{method.upper()} {path} should reject spoofed X-Student-Id with 401")
                self.assertTrue(res.get_json().get("auth_required"))

    def test_02_register_login_csrf_logout_and_lockout(self):
        with patch.dict(os.environ, {"SYNAPSE_REQUIRE_AUTH": "true", "SYNAPSE_ALLOW_HEADER_AUTH": "false"}):
            client = app_module.app.test_client()

            # Weak / invalid registrations rejected
            self.assertEqual(client.post("/auth/register", json={"name": "A", "email": "bad", "password": "123"}).status_code, 400)
            self.assertEqual(client.post("/auth/register", json={"name": "Alice", "email": "alice@example.com", "password": "password"}).status_code, 400)

            reg = client.post("/auth/register", json={
                "name": "Alice Tester",
                "email": "alice@example.com",
                "username": "alice_t",
                "password": "StrongPassword!99",
            })
            self.assertEqual(reg.status_code, 201)
            reg_data = reg.get_json()
            self.assertTrue(reg_data["authenticated"])
            csrf = reg_data["csrf_token"]
            self.assertTrue(len(csrf) >= 16)
            set_cookie = reg.headers.get("Set-Cookie", "")
            self.assertIn("HttpOnly", set_cookie)
            self.assertIn("SameSite=Lax", set_cookie)

            # Duplicate email rejected
            dup = client.post("/auth/register", json={
                "name": "Alice 2",
                "email": "ALICE@example.com",
                "password": "AnotherStrongPassword!9",
            })
            self.assertEqual(dup.status_code, 409)

            # Mutating route without CSRF must return 403
            no_csrf = client.post("/subjects", json={"name": "Physics 101"})
            self.assertEqual(no_csrf.status_code, 403)
            bad_csrf = client.post("/subjects", json={"name": "Physics 101"}, headers={"X-CSRF-Token": "wrong-token"})
            self.assertEqual(bad_csrf.status_code, 403)

            # With valid CSRF succeeds
            ok_sub = client.post("/subjects", json={"name": "Physics 101"}, headers={"X-CSRF-Token": csrf})
            self.assertEqual(ok_sub.status_code, 201)

            # Logout revokes session
            out = client.post("/auth/logout", headers={"X-CSRF-Token": csrf})
            self.assertEqual(out.status_code, 200)
            self.assertEqual(client.get("/subjects").status_code, 401)

            # Brute-force lockout after 5 wrong logins
            for _ in range(4):
                bad_login = client.post("/auth/login", json={"identifier": "alice@example.com", "password": "wrong"})
                self.assertEqual(bad_login.status_code, 401)
            locked = client.post("/auth/login", json={"identifier": "alice@example.com", "password": "wrong"})
            self.assertEqual(locked.status_code, 429)

            # Clear lock in DB for password change test, login with right password
            with db.get_conn() as conn:
                conn.execute("UPDATE students SET failed_login_attempts = 0, locked_until = '' WHERE lower(email) = 'alice@example.com'")
            good_login = client.post("/auth/login", json={"identifier": "alice_t", "password": "StrongPassword!99"})
            self.assertEqual(good_login.status_code, 200)
            csrf2 = good_login.get_json()["csrf_token"]

            # Change password & verify new password works
            ch_pw = client.post(
                "/auth/change-password",
                headers={"X-CSRF-Token": csrf2},
                json={"current_password": "StrongPassword!99", "new_password": "EvenStronger!2026"},
            )
            self.assertEqual(ch_pw.status_code, 200)
            client.post("/auth/logout", headers={"X-CSRF-Token": csrf2})
            self.assertEqual(client.post("/auth/login", json={"identifier": "alice@example.com", "password": "StrongPassword!99"}).status_code, 401)
            self.assertEqual(client.post("/auth/login", json={"identifier": "alice@example.com", "password": "EvenStronger!2026"}).status_code, 200)

    def test_03_two_authenticated_students_isolation_and_bug_fixes(self):
        with patch.dict(os.environ, {"SYNAPSE_REQUIRE_AUTH": "true", "SYNAPSE_ALLOW_HEADER_AUTH": "false"}):
            c_a = app_module.app.test_client()
            c_b = app_module.app.test_client()

            ra = c_a.post("/auth/register", json={"name": "Student A", "email": "a@example.com", "password": "AlphaPassword!1"}).get_json()
            rb = c_b.post("/auth/register", json={"name": "Student B", "email": "b@example.com", "password": "BetaPassword!2"}).get_json()
            csrf_a = ra["csrf_token"]
            csrf_b = rb["csrf_token"]
            aid = ra["student"]["id"]

            sub_a = c_a.post("/subjects", headers={"X-CSRF-Token": csrf_a}, json={"name": "Alice Secret Course"}).get_json()["id"]
            c_b.post("/subjects", headers={"X-CSRF-Token": csrf_b}, json={"name": "Bob Own Course"}).get_json()

            # Upload valid TXT note to Student A's subject
            up_ok = c_a.post(
                "/upload",
                headers={"X-CSRF-Token": csrf_a},
                data={"subject": sub_a, "files": (io.BytesIO(b"Java Inheritance\nPolymorphism extends base classes clearly."), "java.txt")},
                content_type="multipart/form-data",
            )
            self.assertEqual(up_ok.status_code, 200)
            self.assertEqual(up_ok.get_json()["subject_id"], sub_a)

            # Bug fix: Upload with reset=true and invalid file MUST return 400 and PRESERVE existing notes
            up_bad_reset = c_a.post(
                "/upload",
                headers={"X-CSRF-Token": csrf_a},
                data={"subject": sub_a, "reset": "true", "files": (io.BytesIO(b"bad"), "malware.exe")},
                content_type="multipart/form-data",
            )
            self.assertEqual(up_bad_reset.status_code, 400)
            files_after = c_a.get(f"/subjects/{sub_a}/files").get_json()
            self.assertEqual(len(files_after), 1)
            self.assertEqual(files_after[0]["name"], "java.txt")

            # Student B CANNOT access/mutate Student A's subject even when forging X-Student-Id header!
            hdr_b_forged = {"X-CSRF-Token": csrf_b, "X-Student-Id": aid}
            self.assertEqual(
                c_b.post(
                    "/upload",
                    headers=hdr_b_forged,
                    data={"subject": sub_a, "files": (io.BytesIO(b"Evil override"), "evil.txt")},
                    content_type="multipart/form-data",
                ).status_code,
                404,
            )
            self.assertEqual(c_b.post("/syllabus/map-notes", headers=hdr_b_forged, json={"subject": sub_a}).status_code, 404)
            self.assertEqual(c_b.post("/evaluate", headers=hdr_b_forged, json={"subject": sub_a, "question": "Q?", "answer": "Ans"}).status_code, 404)
            self.assertEqual(c_b.post("/orchestrator/run", headers=hdr_b_forged, json={"subject": sub_a, "goal": "plan"}).status_code, 404)
            self.assertEqual(c_b.get(f"/orchestrator/runs?subject={sub_a}", headers={"X-Student-Id": aid}).status_code, 404)

            # Bug fix: Malformed inputs return 400 cleanly instead of unhandled 500
            bad_quiz_dur = c_a.post(
                "/quiz/attempts",
                headers={"X-CSRF-Token": csrf_a},
                json={
                    "subject": sub_a,
                    "topic": "Java Inheritance",
                    "duration_seconds": "not-an-int",
                    "answers": [{"question": "Q", "options": ["A", "B", "C", "D"], "selected_index": 0, "correct_index": 0}],
                },
            )
            self.assertEqual(bad_quiz_dur.status_code, 400)

            bad_plan_days = c_a.post(
                "/study-plan/approve",
                headers={"X-CSRF-Token": csrf_a},
                json={"subject": sub_a, "days": "bad", "hours_per_day": 2, "plan": [{"day": 1, "topic": "Java", "hours": 1}]},
            )
            self.assertEqual(bad_plan_days.status_code, 400)

            bad_eval_score = c_a.post(
                "/evaluate",
                headers={"X-CSRF-Token": csrf_a},
                json={"subject": sub_a, "question": "What is Java?", "answer": "A language.", "max_score": "NaN"},
            )
            self.assertEqual(bad_eval_score.status_code, 400)

            # Security headers & no-store cache control present
            subs_resp = c_a.get("/subjects")
            self.assertEqual(subs_resp.status_code, 200)
            self.assertEqual(subs_resp.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(subs_resp.headers.get("X-Frame-Options"), "SAMEORIGIN")
            self.assertIn("no-store", subs_resp.headers.get("Cache-Control", ""))

            # Student A attempts quiz -> papers_engine scopes practised flag cleanly to Student A only
            c_a.post(
                "/quiz/attempts",
                headers={"X-CSRF-Token": csrf_a},
                json={
                    "subject": sub_a,
                    "document": "java.txt",
                    "topic": "Java Inheritance",
                    "answers": [{"question": "Q1", "options": ["A", "B", "C", "D"], "selected_index": 0, "correct_index": 0, "topic_tag": "Java Inheritance"}],
                },
            )
            # Bob's GET /subjects has 0 readiness/quiz influence from Alice or local-student
            bob_subs = c_b.get("/subjects").get_json()
            self.assertTrue(all(s["readiness_score"] == 0 for s in bob_subs))

    def test_04_papers_engine_student_scoping_and_sw_assets(self):
        papers_engine.save_question_paper(
            subject_id="my-subject",
            filename="p2024.pdf",
            file_bytes=b"paper-bytes-1",
            exam_year="2024",
            session_label="Jan",
            pages=[(1, "1. Explain Polymorphism in Java? (10 Marks)")],
            topic_candidates=[{"id": "t1", "title": "Polymorphism", "subtopics": [], "module_title": "M1"}],
            student_id="stu_p1",
        )
        # Only stu_p2 answered a question on Polymorphism; stu_p1 must still see it as unpractised
        with db.get_conn() as conn:
            db._ensure_student_in_conn(conn, "stu_p2")
            conn.execute(
                "INSERT INTO quiz_attempts (id, student_id, subject_id, topic, score, total, created_at) VALUES (?, ?, ?, ?, 1, 1, ?)",
                ("att_p2", "stu_p2", "my-subject", "Polymorphism", db.utc_now_iso()),
            )
            conn.execute(
                "INSERT INTO question_attempts (attempt_id, student_id, subject_id, question_index, question_text, topic_tag, correct_index, is_correct) VALUES (?, ?, ?, 0, 'Q', 'Polymorphism', 0, 1)",
                ("att_p2", "stu_p2", "my-subject"),
            )
        intel_p1 = papers_engine.get_papers_intelligence("my-subject", [], student_id="stu_p1")
        self.assertEqual(len(intel_p1["unpractised_topics"]), 1)
        intel_p2 = papers_engine.get_papers_intelligence("my-subject", [], student_id="stu_p2")
        self.assertEqual(len(intel_p2["unpractised_topics"]), 0)

        with open(os.path.join(BASE_DIR, "static", "sw.js"), "r", encoding="utf-8") as f:
            sw_txt = f.read()
        self.assertNotIn("caches.match(event.request)\n  )", sw_txt)
        self.assertIn("synapse-ai-shell-v32", sw_txt)

    def test_05_python_app_runtime_enforces_auth_even_with_transitive_unittest_import(self):
        # Even when numpy/scipy transitively keeps 'unittest' in sys.modules,
        # running as `python app.py` / `gunicorn` (TESTING=False, __main__=app.py) MUST require auth!
        orig_testing = app_module.app.config.get("TESTING", False)
        fake_main = MagicMock(__file__=os.path.join(BASE_DIR, "app.py"))
        env_clean = {k: v for k, v in os.environ.items() if k not in ("SYNAPSE_ALLOW_HEADER_AUTH", "SYNAPSE_REQUIRE_AUTH", "FLASK_ENV", "SYNAPSE_PRODUCTION")}
        try:
            app_module.app.config["TESTING"] = False
            with patch.dict(os.environ, env_clean, clear=True), \
                 patch.dict(sys.modules, {"__main__": fake_main}), \
                 patch.object(sys, "argv", ["app.py"]):
                self.assertFalse(app_module._is_test_runner_process())
                self.assertFalse(app_module._allow_header_auth())
                c = app_module.app.test_client()
                me = c.get("/auth/me").get_json()
                self.assertTrue(me["auth_required"])
                self.assertFalse(me["allow_dev_bypass"])
                self.assertEqual(c.get("/subjects", headers={"X-Student-Id": "local-student"}).status_code, 401)
                html = c.get("/").get_data(as_text=True)
                self.assertIn('<body class="auth-locked">', html)
                self.assertIn('<div id="auth-gate-modal" class="auth-gate-backdrop" role="dialog"', html)
                self.assertNotIn('id="auth-gate-modal" class="auth-gate-backdrop" role="dialog" aria-modal="true" aria-labelledby="auth-gate-title" hidden', html)
        finally:
            app_module.app.config["TESTING"] = orig_testing


if __name__ == "__main__":
    unittest.main(verbosity=2)
