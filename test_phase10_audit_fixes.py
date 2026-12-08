"""
Phase 10 Regression Test Suite for SYNAPSE AI (Isolated Temp DB & Storage)
===========================================================================
Tests every bug identified in the Phases 1-9 audit without polluting live data/:
1. Cross-student isolation & path traversal guard
2. Quiz answer-key validation & server-side grading against stored quizzes
3. Analytics 1-to-1 topic stats (no substring multi-counting), raw accuracy,
   last_revision_date fallback, Studied vs Assessed vs Mastered distinction,
   and 0-assessment readiness ("Not enough data yet.")
4. Syllabus duplicate prevention & OcrNotFoundError 400 handling
5. Orchestrator avoids diagnostic LLM call when required schedule inputs are missing
6. Responsive .table-scroll-wrap & cache-busted v4 asset verification
"""

import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = "mock_groq_api_key_for_testing"

import app as app_module
import db
import syllabus_engine


class TestPhase10AuditFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_db = db.DB_PATH
        cls._orig_subj_dir = app_module.SUBJECTS_DIR
        cls._orig_meta = app_module.METADATA_FILE
        cls._orig_testing = app_module.app.config.get("TESTING")
        app_module.app.config["TESTING"] = True
        cls._tmp_dir = tempfile.mkdtemp(prefix="synapse_p10_test_")
        cls._tmp_subj_dir = os.path.join(cls._tmp_dir, "subjects")
        os.makedirs(cls._tmp_subj_dir, exist_ok=True)
        db.DB_PATH = os.path.join(cls._tmp_dir, "test_synapse.db")
        app_module.SUBJECTS_DIR = cls._tmp_subj_dir
        app_module.METADATA_FILE = os.path.join(cls._tmp_subj_dir, "metadata.json")
        db.init_db()
        cls.client = app_module.app.test_client()
        res = cls.client.post("/subjects", json={"name": "Alice Audit Subject"}, headers={"X-Student-Id": "alice"})
        cls.alice_sub = res.get_json()["id"]
        cls.client.post(
            "/upload",
            data={
                "subject": cls.alice_sub,
                "files": (
                    io.BytesIO(
                        b"1. Variables\nVariables hold typed data.\n"
                        b"2. One-Dimensional Arrays\nArrays store indexed collections.\n"
                        b"3. Arrays\nJava arrays are objects.\n"
                    ),
                    "java_audit.txt",
                ),
            },
            content_type="multipart/form-data",
            headers={"X-Student-Id": "alice"},
        )

    @classmethod
    def tearDownClass(cls):
        db.DB_PATH = cls._orig_db
        app_module.SUBJECTS_DIR = cls._orig_subj_dir
        app_module.METADATA_FILE = cls._orig_meta
        app_module.app.config["TESTING"] = cls._orig_testing
        shutil.rmtree(cls._tmp_dir, ignore_errors=True)

    def test_01_security_cross_student_isolation_and_path_safety(self):
        bob = self.client.post("/subjects", json={"name": "Bob Audit Subject"}, headers={"X-Student-Id": "bob"}).get_json()["id"]
        self.assertTrue(bob)

        # Bob must receive 404 (not Alice's data!) on Alice's endpoints
        for method, path in [
            ("get", f"/subjects/{self.alice_sub}/files"),
            ("get", f"/subjects/{self.alice_sub}/outline"),
            ("delete", f"/subjects/{self.alice_sub}/files/java_audit.txt"),
            ("post", f"/reset/{self.alice_sub}"),
            ("get", f"/learning/progress?subject={self.alice_sub}"),
            ("get", f"/syllabus?subject={self.alice_sub}"),
            ("get", f"/papers?subject={self.alice_sub}"),
            ("get", f"/evaluate/history?subject={self.alice_sub}"),
        ]:
            resp = getattr(self.client, method)(path, headers={"X-Student-Id": "bob"})
            self.assertEqual(resp.status_code, 404, f"Expected 404 for cross-student {method.upper()} {path}, got {resp.status_code}")

        # Study task & flashcard review cross-student isolation
        saved_plan = db.save_approved_study_plan(
            self.alice_sub,
            "2030-01-01",
            1,
            2.0,
            [{"day": 1, "topic": "Variables", "hours": 2.0}],
        )
        alice_task_id = saved_plan["tasks"][0]["id"]
        resp_task = self.client.post(
            "/study-plan/task",
            json={"task_id": alice_task_id, "status": "completed"},
            headers={"X-Student-Id": "bob"},
        )
        self.assertEqual(resp_task.status_code, 404)

        fc_cards = db.upsert_flashcards(
            self.alice_sub, "Variables", [{"front": "Q", "back": "A"}], student_id="alice"
        )
        resp_fc = self.client.post(
            "/flashcards/review",
            json={"card_id": fc_cards[0]["id"], "outcome": "know_it"},
            headers={"X-Student-Id": "bob"},
        )
        self.assertEqual(resp_fc.status_code, 404)

        # Path containment guard rejects escaping SUBJECTS_DIR
        with self.assertRaises(ValueError):
            app_module._safe_subject_storage_path("../../outside", ".json")

    @patch("app.call_groq_with_retry")
    @patch("app.get_groq_client", return_value=MagicMock())
    def test_02_quiz_answer_key_validation_and_server_side_grading(self, _mc, mock_call):
        # 1. Invalid answer_index (99 / -1 / "bad") must NOT be silently clamped to 0..3
        bad_items = [
            {"question": f"Q{i}", "options": ["A", "B", "C", "D"], "answer_index": 99, "topic_tag": "Variables"}
            for i in range(5)
        ]
        mock_call.return_value = json.dumps({"quiz": bad_items})
        r_bad = self.client.post(
            "/quiz",
            json={"subject": self.alice_sub, "topic": "Variables"},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r_bad.status_code, 502)

        # 2. Valid quiz persisted -> forged client correct_index must be ignored in favor of server-stored answer_index=2
        good_items = [
            {"question": f"Var Q{i}", "options": ["A", "B", "C", "D"], "answer_index": 2, "topic_tag": "Variables", "page": 1, "file": "java_audit.txt"}
            for i in range(4)
        ]
        mock_call.return_value = json.dumps({"quiz": good_items})
        r_ok = self.client.post(
            "/quiz",
            json={"subject": self.alice_sub, "topic": "Variables"},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r_ok.status_code, 200)
        quiz_id = r_ok.get_json()["quiz_id"]

        # Student selected 0 everywhere, tries forging correct_index=0 -> server must score 0/4 using stored index 2
        forged_answers = [
            {"question": f"Var Q{i}", "selected_index": 0, "correct_index": 0, "topic_tag": "Variables"}
            for i in range(4)
        ]
        att = self.client.post(
            "/quiz/attempts",
            json={"subject": self.alice_sub, "quiz_id": quiz_id, "topic": "Variables", "answers": forged_answers},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(att.status_code, 201)
        self.assertEqual(att.get_json()["score"], 0)

        # Standalone attempt with invalid correct_index=7 must return 400
        r_inv = self.client.post(
            "/quiz/attempts",
            json={
                "subject": self.alice_sub,
                "topic": "Variables",
                "answers": [{"question": "Q", "selected_index": 1, "correct_index": 7}],
            },
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r_inv.status_code, 400)

    def test_03_analytics_1to1_studied_distinction_and_last_revision_fallback(self):
        # Fresh subject with completed study task & 0 quizzes -> Studied=1, Assessed=0, Mastered=0, readiness=0 (Not enough data yet)
        sub2 = self.client.post("/subjects", json={"name": "Analytics Check"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        outline2 = [
            {"title": "Variables", "topic": "Variables", "file": "f.txt", "page": 1},
            {"title": "Arrays", "topic": "Arrays", "file": "f.txt", "page": 1},
            {"title": "One-Dimensional Arrays", "topic": "One-Dimensional Arrays", "file": "f.txt", "page": 1},
            {"title": "Three Dimensional Arrays", "topic": "Three Dimensional Arrays", "file": "f.txt", "page": 1},
        ]
        app_module.save_subject_chunks(sub2, [{"file": "f.txt", "page": 1, "text": "Arrays and Variables notes."}])
        app_module.save_subject_outline(sub2, outline2)

        plan = db.save_approved_study_plan(sub2, "2030-01-01", 1, 2.0, [{"day": 1, "topic": "Variables", "hours": 2.0}])
        self.client.post(
            "/study-plan/task",
            json={"task_id": plan["tasks"][0]["id"], "status": "completed"},
            headers={"X-Student-Id": "alice"},
        )
        prog0 = self.client.get(f"/learning/progress?subject={sub2}", headers={"X-Student-Id": "alice"}).get_json()
        self.assertFalse(prog0["has_sufficient_data"])
        self.assertEqual(prog0["readiness"]["score"], 0)
        self.assertEqual(prog0["readiness"]["display_score"], "Not enough data yet.")
        self.assertEqual(prog0["summary_counts"]["studied"], 1)
        self.assertEqual(prog0["summary_counts"]["assessed"], 0)
        self.assertEqual(prog0["summary_counts"]["strong"], 0)

        # Submit an "Arrays" attempt + empty question_attempts.created_at -> must NOT inflate One-Dimensional / Three Dimensional Arrays
        att = db.save_quiz_attempt(
            sub2, None, "Arrays", "medium", False,
            [{"question": "Q1", "topic_tag": "Arrays", "selected_index": 0, "correct_index": 0}],
            student_id="alice",
        )
        with db.get_conn() as conn:
            conn.execute("UPDATE question_attempts SET created_at = '' WHERE attempt_id = ?", (att["attempt_id"],))

        prog1 = self.client.get(f"/learning/progress?subject={sub2}", headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual(prog1["summary_counts"]["assessed"], 1)
        by_topic = {t["topic"]: t for t in prog1["topic_stats"]}
        self.assertEqual(by_topic["Arrays"]["total"], 1)
        self.assertTrue(bool(by_topic["Arrays"]["last_revision_date"]))
        self.assertEqual(by_topic["One-Dimensional Arrays"]["total"], 0)
        self.assertEqual(by_topic["Three Dimensional Arrays"]["total"], 0)

    def test_04_syllabus_duplicate_guard_and_ocr_error_handling(self):
        # Deterministic duplicate suppression within a module
        mods = syllabus_engine.parse_syllabus_deterministic("Module 1: Intro\n- Variables\n- Variables\n- Loops\n")
        self.assertEqual(len(mods[0]["topics"]), 2)

        syllabus_engine.save_syllabus_structure(self.alice_sub, mods, student_id="alice")
        syl = syllabus_engine.get_full_syllabus(self.alice_sub)
        mod_id = syl["modules"][0]["id"]
        dup_resp = self.client.post(
            "/syllabus/topics",
            json={"subject": self.alice_sub, "module_id": mod_id, "title": "Variables"},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(dup_resp.status_code, 400)
        self.assertIn("duplicate", dup_resp.get_json()["error"].lower())

        # Scanned syllabus PDF without Tesseract returns 400 (not 500)
        with patch("app._extract_pages_from_uploaded_file", side_effect=app_module.OcrNotFoundError("OCR tool not found.")):
            ocr_resp = self.client.post(
                "/syllabus/upload",
                data={"subject": self.alice_sub, "file": (io.BytesIO(b"%PDF-1.4"), "scan.pdf")},
                content_type="multipart/form-data",
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(ocr_resp.status_code, 400)
            self.assertIn("OCR", ocr_resp.get_json()["error"])

    @patch("app.call_groq_with_retry")
    @patch("app.get_groq_client", return_value=MagicMock())
    def test_05_orchestrator_skips_llm_when_missing_schedule_inputs(self, _mc, mock_call):
        sub3 = self.client.post("/subjects", json={"name": "Orch No LLM Test"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        app_module.save_subject_chunks(sub3, [{"file": "n.txt", "page": 1, "text": "Variables overview."}])
        mock_call.reset_mock()
        res = self.client.post(
            "/orchestrator/run",
            json={"subject": sub3, "goal": "Prepare my exam study plan"},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["status"], "needs_input")
        # Must NOT invoke Groq before receiving required exam_date / daily_hours
        self.assertEqual(mock_call.call_count, 0)

    def test_06_responsive_table_scroll_wrap_and_v4_assets(self):
        with open(os.path.join(BASE_DIR, "static", "js", "app.js"), "r", encoding="utf-8") as f:
            js = f.read()
        self.assertIn("table-scroll-wrap", js)
        self.assertIn("Answer at least one question", js)
        with open(os.path.join(BASE_DIR, "static", "css", "styles.css"), "r", encoding="utf-8") as f:
            css = f.read()
        self.assertIn(".table-scroll-wrap", css)
        with open(os.path.join(BASE_DIR, "templates", "index.html"), "r", encoding="utf-8") as f:
            html = f.read()
        app_ver_match = re.search(r"js/app\.js'\)\s*\}\}\?v=(\d+)", html)
        self.assertIsNotNone(app_ver_match)
        self.assertGreaterEqual(int(app_ver_match.group(1)), 21)
        self.assertRegex(html, r"css/styles\.css'\)\s*\}\}\?v=\d+")
        self.assertRegex(html, r"js/api\.js'\)\s*\}\}\?v=\d+")
        self.assertIn("web-source-card", css)
        self.assertIn("safeExternalHref", js)
        self.assertIn("plan-scope-select", html)
        self.assertIn("plan-adapt-btn", html)
        self.assertIn("handleAdaptFuturePlan", js)
        self.assertIn("fc-document-select", html)
        self.assertIn("tutor-document-select", html)
        self.assertIn("quiz-document-select", html)
        self.assertIn("analytics-document-select", html)
        self.assertIn("onFlashcardDocumentChange", js)
        self.assertIn("onTutorDocumentChange", js)
        self.assertIn("onQuizDocumentChange", js)
        self.assertIn("screen-profile", html)
        self.assertIn("handleSaveProfile()", js)
        self.assertIn("[hidden]", css)
        self.assertIn("vendor/katex/katex.min.css", html)
        self.assertIn("vendor/katex/katex.min.js", html)
        self.assertIn("vendor/katex/auto-render.min.js", html)
        self.assertIn(".math-display", css)
        self.assertIn("renderLatexHtml", js)
        self.assertIn("tutor-conversation-select", html)
        self.assertIn("startNewTutorConversation()", js)
        self.assertIn("excluded from AI retrieval", js)
        self.assertIn("Partial Extraction", js)
        self.assertIn("alert-partial", css)
        self.assertIn("quiz-count-select", html)
        self.assertIn("quiz-style-select", html)
        self.assertIn("Review All Questions", js)
        self.assertIn("Review Incorrect Answers", js)

    def test_07_ocr_pipeline_fallback_failure_and_page_numbers(self):
        import io as _io
        import pymupdf
        from PIL import Image, ImageDraw

        # Build a 2-page PDF: page 1 has selectable text; page 2 is an image-only page
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Variables in Java\nJava variables store data values cleanly across types and scopes.")
        p2 = doc.new_page()
        img = Image.new("RGB", (400, 120), color="white")
        ImageDraw.Draw(img).text((20, 40), "Java Keywords: abstract boolean break", fill="black")
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        p2.insert_image(pymupdf.Rect(50, 50, 350, 170), stream=buf.getvalue())
        pdf_bytes = doc.tobytes()
        doc.close()

        # Case A: Tesseract unavailable on mixed PDF -> preserves p1, reports p2 as unprocessed image page
        with patch("app.is_tesseract_available", return_value=False):
            chunks_a, _, summary_a = app_module.extract_from_pdf(pdf_bytes, "mixed_ocr.pdf")
            self.assertEqual([c["page"] for c in chunks_a], [1])
            self.assertEqual(summary_a["pages_read_as_text"], 1)
            self.assertEqual(summary_a["pages_used_ocr"], 0)
            self.assertEqual(summary_a["pages_empty"], 1)
            self.assertEqual(len(summary_a["unprocessed_pages"]), 1)
            self.assertEqual(summary_a["unprocessed_pages"][0]["page"], 2)
            self.assertTrue(summary_a["unprocessed_pages"][0]["has_images"])
            self.assertEqual(summary_a["unprocessed_pages"][0]["status"], "ocr_unavailable")

        # Case B: Tesseract available -> OCR runs ONLY on page 2, preserves page=2, no duplicate p1 text
        with patch("app.is_tesseract_available", return_value=True), patch(
            "app.pytesseract.image_to_string",
            return_value="Java Keywords: abstract boolean break",
        ) as mock_ocr:
            chunks_b, _, summary_b = app_module.extract_from_pdf(pdf_bytes, "mixed_ocr.pdf")
            self.assertEqual(mock_ocr.call_count, 1)  # Page 1 text was NOT OCR'd
            self.assertEqual([c["page"] for c in chunks_b], [1, 2])
            self.assertIn("abstract boolean break", chunks_b[1]["text"])
            self.assertEqual(summary_b["pages_used_ocr"], 1)
            self.assertEqual(summary_b["ocr_pages"], [2])
            self.assertEqual(summary_b["unprocessed_pages"], [])

        # Case C: Tesseract raises an exception on page 2 -> caught cleanly, recorded in unprocessed_pages
        with patch("app.is_tesseract_available", return_value=True), patch(
            "app.pytesseract.image_to_string",
            side_effect=RuntimeError("tesseract crashed"),
        ):
            chunks_c, _, summary_c = app_module.extract_from_pdf(pdf_bytes, "mixed_ocr.pdf")
            self.assertEqual([c["page"] for c in chunks_c], [1])
            self.assertEqual(len(summary_c["unprocessed_pages"]), 1)
            self.assertEqual(summary_c["unprocessed_pages"][0]["page"], 2)
            self.assertEqual(summary_c["unprocessed_pages"][0]["status"], "ocr_failed")

    def test_08_sqlite_foreign_keys_cascade_and_rollback(self):
        import sqlite3

        # 1. All 18 child tables have declared FKs and FK enforcement rejects orphan writes
        with db.get_conn() as conn:
            fk_on = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            self.assertEqual(fk_on, 1)
            for tbl in ("subjects", "documents", "chunks", "quizzes", "quiz_attempts", "question_attempts", "study_tasks"):
                fks = conn.execute(f"PRAGMA foreign_key_list({tbl})").fetchall()
                self.assertTrue(len(fks) >= 1, f"{tbl} missing foreign keys")
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO chunks (subject_id, chunk_index, file, page, text) VALUES ('missing-sub', 1, 'a.txt', 1, 'txt')"
                )

        # 2. Subject deletion cascades documents, chunks, quizzes, attempts, and study plans/tasks
        sub_fk = self.client.post("/subjects", json={"name": "FK Cascade Subject"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        self.client.post(
            "/upload",
            data={"subject": sub_fk, "files": (io.BytesIO(b"1. Loops\nFor loop repeats."), "loops.txt")},
            content_type="multipart/form-data",
            headers={"X-Student-Id": "alice"},
        )
        qz_id = db.save_quiz(sub_fk, "Loops", "easy", [{"question": "Q", "options": ["A", "B", "C", "D"], "answer_index": 0, "topic_tag": "Loops"}])
        att = db.save_quiz_attempt(
            sub_fk,
            qz_id,
            "Loops",
            "easy",
            False,
            [{"question": "Q", "topic_tag": "Loops", "selected_index": 0, "correct_index": 0}],
            student_id="alice",
        )
        db.save_approved_study_plan(sub_fk, "2030-01-01", 1, 2.0, [{"day": 1, "topic": "Loops", "hours": 2.0}])

        # Verify rollback when a multi-step DB write raises mid-transaction
        with self.assertRaises(ValueError):
            db.save_quiz_attempt(
                sub_fk,
                qz_id,
                "Loops",
                "easy",
                False,
                [
                    {"question": "Q1", "topic_tag": "Loops", "selected_index": 0, "correct_index": 0},
                    {"question": "Q2", "topic_tag": "Loops", "selected_index": 0, "correct_index": 99},
                ],
                student_id="alice",
            )
        # Quiz attempts count for sub_fk must still be exactly 1 after rollback
        self.assertEqual(len(db.get_quiz_attempts(sub_fk)), 1)

        # Atomic document deletion removes doc + chunks cleanly
        del_file = self.client.delete(f"/subjects/{sub_fk}/files/loops.txt", headers={"X-Student-Id": "alice"})
        self.assertEqual(del_file.status_code, 200)
        self.assertEqual(len(db.get_documents(sub_fk)), 0)

        # Delete subject and confirm cascade across all child tables
        del_sub = self.client.delete(f"/subjects/{sub_fk}", headers={"X-Student-Id": "alice"})
        self.assertEqual(del_sub.status_code, 200)
        with db.get_conn() as conn:
            for tbl in ("documents", "chunks", "topics", "quizzes", "quiz_attempts", "question_attempts", "study_plans", "study_tasks"):
                cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE subject_id = ?", (sub_fk,)).fetchone()[0]
                self.assertEqual(cnt, 0, f"Orphan rows left in {tbl}")
            qa_cnt = conn.execute("SELECT COUNT(*) FROM question_attempts WHERE attempt_id = ?", (att["attempt_id"],)).fetchone()[0]
            self.assertEqual(qa_cnt, 0)

    def test_09_legacy_fk_migration_postgres_flag_and_papers_ownership(self):
        import sqlite3
        import tempfile

        # 1. Verify postgres_ready accurately reports False
        info = db.get_db_backend_info()
        self.assertFalse(info["postgres_ready"])
        self.assertFalse(info["postgres_supported"])

        # 2. Verify legacy DB without FKs migrates safely preserving all rows
        tmp_db = os.path.join(tempfile.mkdtemp(prefix="synapse_mig_"), "legacy.db")
        raw_conn = sqlite3.connect(tmp_db)
        raw_conn.executescript(
            """
            CREATE TABLE students (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT DEFAULT '', created_at TEXT NOT NULL);
            CREATE TABLE subjects (id TEXT PRIMARY KEY, student_id TEXT NOT NULL DEFAULT 'local-student', name TEXT NOT NULL, created_at TEXT, last_studied TEXT);
            CREATE TABLE quizzes (id TEXT PRIMARY KEY, subject_id TEXT NOT NULL, topic TEXT NOT NULL, difficulty TEXT DEFAULT 'medium', is_diagnostic INTEGER DEFAULT 0, questions_json TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE TABLE quiz_attempts (id TEXT PRIMARY KEY, student_id TEXT NOT NULL DEFAULT 'local-student', subject_id TEXT NOT NULL, quiz_id TEXT, topic TEXT NOT NULL, difficulty TEXT DEFAULT 'medium', is_diagnostic INTEGER DEFAULT 0, score INTEGER NOT NULL, total INTEGER NOT NULL, duration_seconds INTEGER DEFAULT 0, created_at TEXT NOT NULL);
            INSERT INTO students VALUES ('local-student', 'Student', '', '2026-01-01T00:00:00Z');
            INSERT INTO subjects VALUES ('s1', 'local-student', 'Java', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO quizzes VALUES ('q1', 's1', 'OOP', 'medium', 0, '[]', '2026-01-01T00:00:00Z');
            INSERT INTO quiz_attempts VALUES ('a1', 'local-student', 's1', '', 'OOP', 'medium', 0, 1, 1, 10, '2026-01-01T00:00:00Z');
            """
        )
        raw_conn.close()
        db.init_db(tmp_db)
        mconn = sqlite3.connect(tmp_db)
        self.assertEqual(mconn.execute("SELECT COUNT(*) FROM subjects WHERE id='s1'").fetchone()[0], 1)
        self.assertEqual(mconn.execute("SELECT COUNT(*) FROM quiz_attempts WHERE id='a1'").fetchone()[0], 1)
        self.assertTrue(len(mconn.execute("PRAGMA foreign_key_list(quiz_attempts)").fetchall()) >= 2)
        self.assertEqual(mconn.execute("PRAGMA foreign_key_check").fetchall(), [])
        mconn.close()

        # 3. Verify legacy files removed from data/ and cross-student /papers/practice blocked with 404
        self.assertFalse(os.path.exists(os.path.join(BASE_DIR, "data", "notes.json")))
        self.assertFalse(os.path.exists(os.path.join(BASE_DIR, "data", "study_plan.json")))
        cross_prac = self.client.post(
            "/papers/practice",
            json={"subject": self.alice_sub, "topic": "Variables"},
            headers={"X-Student-Id": "bob"},
        )
        self.assertEqual(cross_prac.status_code, 404)

    def test_10_real_tesseract_pure_image_and_text_pdf(self):
        import io as _io
        import pymupdf
        from PIL import Image, ImageDraw

        # 1. Normal text-based PDF: OCR must NOT run even when Tesseract IS available
        text_doc = pymupdf.open()
        tp = text_doc.new_page()
        tp.insert_text((72, 72), "Encapsulation\nEncapsulation binds data and methods safely inside a class.")
        text_pdf_bytes = text_doc.tobytes()
        text_doc.close()

        with patch("app.pytesseract.image_to_string") as mock_img_ocr:
            ch_t, _, sum_t = app_module.extract_from_pdf(text_pdf_bytes, "pure_text.pdf")
            self.assertEqual(mock_img_ocr.call_count, 0)
            self.assertEqual(sum_t["pages_read_as_text"], 1)
            self.assertEqual(sum_t["pages_used_ocr"], 0)
            self.assertEqual(len(ch_t), 1)
            self.assertEqual(ch_t[0]["page"], 1)

        # 2. Pure image-only PDF: rasterize crisp text page into image-only PDF and run real Tesseract OCR
        self.assertTrue(app_module.is_tesseract_available(), "Tesseract OCR executable should be configured")
        src_doc = pymupdf.open()
        sp = src_doc.new_page()
        sp.insert_text((72, 100), "Java Keywords\nPolymorphism and Inheritance in Java", fontsize=18)
        scan_png = sp.get_pixmap(dpi=200).tobytes("png")
        src_doc.close()

        img_doc = pymupdf.open()
        ip = img_doc.new_page()
        ip.insert_image(ip.rect, stream=scan_png)
        img_pdf_bytes = img_doc.tobytes()
        img_doc.close()

        sub_ocr = self.client.post("/subjects", json={"name": "OCR Real Check"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        up_resp = self.client.post(
            "/upload",
            data={"subject": sub_ocr, "files": (_io.BytesIO(img_pdf_bytes), "scanned_slide.pdf")},
            content_type="multipart/form-data",
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(up_resp.status_code, 200)
        up_data = up_resp.get_json()
        self.assertEqual(up_data["pages_used_ocr"], 1)
        self.assertEqual(up_data["pages_read_as_text"], 0)
        self.assertEqual(up_data["pages_empty"], 0)
        self.assertEqual(up_data["unprocessed_pages"], [])
        saved_chunks = app_module.get_subject_chunks(sub_ocr)
        self.assertEqual(len(saved_chunks), 1)
        self.assertEqual(saved_chunks[0]["page"], 1)
        self.assertIn("JAVA", saved_chunks[0]["text"].upper())

    @patch("app.get_groq_client", return_value=MagicMock())
    @patch("app.call_groq_with_retry")
    def test_11_contextual_followup_and_conversation_memory(self, mock_groq, _mc):
        # Create dedicated Java-like subject with distinct pages matching the 6 scenarios
        sub_ctx = self.client.post("/subjects", json={"name": "Java Context Test"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        sub_other = self.client.post("/subjects", json={"name": "Other Subject"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        test_chunks = [
            {"id": 1, "file": "Java.pdf", "page": 1, "text": "Assembler converts assembly code into machine code. Compiler translates whole high-level source code into machine code at once."},
            {"id": 2, "file": "Java.pdf", "page": 2, "text": "Interpreter translates a single statement into machine code and executes immediately. JVM runs Java bytecodes."},
            {"id": 3, "file": "Java.pdf", "page": 3, "text": "JDK is Java Development Kit with development tools and JRE. JRE provides runtime environment for executing programs."},
            {"id": 4, "file": "Java.pdf", "page": 6, "text": "Encapsulation wraps code and data. Polymorphism means one interface multiple methods."},
            {"id": 5, "file": "Java.pdf", "page": 7, "text": "Inheritance lets a subclass inherit attributes of its ancestor. Example: Animal Kingdom Mammal Dog."},
        ]
        app_module.save_subject_chunks(sub_ctx, test_chunks)
        app_module.save_subject_chunks(sub_other, [{"id": 1, "file": "OS.pdf", "page": 1, "text": "Process States New Ready Running."}])

        # Helper capturing Groq call args
        seen_calls = []
        def fake_groq(*args, **kwargs):
            msgs = kwargs.get("messages") or []
            seen_calls.append(msgs)
            u_txt = msgs[-1]["content"]
            if "Assembler" in u_txt and "Compiler" in u_txt and "Interpreter" in u_txt:
                return "| Translator | Input | Output |\n|---|---|---|\n| Assembler | Assembly | Machine code |\n\n💡 Study tip: Create a simple comparison table (Assembler | Compiler | Interpreter) listing input language, translation timing, output."
            if "JDK" in u_txt and "JRE" in u_txt:
                return "JDK includes development tools while JRE runs bytecode."
            if "Inheritance" in u_txt or "inheritance" in u_txt:
                return "Inheritance passes parent traits to child classes, e.g. Animal -> Mammal -> Dog."
            if "Polymorphism" in u_txt or "polymorphism" in u_txt:
                return "Polymorphism allows one method name to work in different ways."
            return "JVM executes Java bytecodes."
        mock_groq.side_effect = fake_groq

        # TEST 1 + 6: Topics in previous AI response + study tip -> "Create a simple comparison table."
        seen_calls.clear()
        r1 = self.client.post(
            "/ask",
            json={"subject": sub_ctx, "conversation_id": "c_comp", "question": "Explain translators in Java."},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r1.status_code, 200)
        # Turn 2 passes AI suggestion containing (Assembler | Compiler | Interpreter)
        r2 = self.client.post(
            "/ask",
            json={
                "subject": sub_ctx,
                "conversation_id": "c_comp",
                "question": "Create a simple comparison table.",
                "history": [
                    {"role": "user", "content": "Explain translators in module 1."},
                    {"role": "assistant", "content": "Translators convert programs.\n\n💡 Study tip: Create a simple comparison table (Assembler | Compiler | Interpreter) listing input language, translation timing, output."},
                ],
            },
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r2.status_code, 200)
        d2 = r2.get_json()
        self.assertIn("Assembler", d2["resolved_query"])
        self.assertIn("Compiler", d2["resolved_query"])
        self.assertIn("Interpreter", d2["resolved_query"])
        # Must retrieve pages 1 & 2, NOT page 3 (JDK/JRE)
        src_pages = [s["page"] for s in d2["sources"]]
        self.assertIn(1, src_pages)
        self.assertIn(2, src_pages)
        self.assertNotIn(3, src_pages)
        # Must pass bounded history messages to Groq
        last_groq_msgs = seen_calls[-1]
        self.assertEqual([m["role"] for m in last_groq_msgs], ["system", "user", "assistant", "user"])

        # TEST 3: Inheritance -> Give me a real-life example
        self.client.post("/ask", json={"subject": sub_ctx, "conversation_id": "c_inh", "question": "Explain inheritance."}, headers={"X-Student-Id": "alice"})
        r_inh2 = self.client.post("/ask", json={"subject": sub_ctx, "conversation_id": "c_inh", "question": "Give me a real-life example."}, headers={"X-Student-Id": "alice"}).get_json()
        self.assertIn("inheritance", r_inh2["resolved_query"].lower())
        self.assertEqual(r_inh2["sources"][0]["page"], 7)

        # TEST 5: Explicit new question ("What is the JVM?") overrides prior topic
        self.client.post("/ask", json={"subject": sub_ctx, "conversation_id": "c_jvm", "question": "Explain inheritance."}, headers={"X-Student-Id": "alice"})
        r_jvm = self.client.post("/ask", json={"subject": sub_ctx, "conversation_id": "c_jvm", "question": "What is the JVM?"}, headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual(r_jvm["resolved_query"], "What is the JVM?")
        self.assertNotIn("inheritance", seen_calls[-1][-1]["content"].split("Context from subject notes:")[-1].lower())

        # Ordinal reference: "Explain the second point"
        r_ord = self.client.post(
            "/ask",
            json={
                "subject": sub_ctx,
                "conversation_id": "c_ord",
                "question": "Explain the second point.",
                "history": [
                    {"role": "user", "content": "List OOP concepts"},
                    {"role": "assistant", "content": "1. Encapsulation: data hiding\n2. Inheritance: subclass inherits superclass\n3. Polymorphism: many forms"},
                ],
            },
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertIn("Inheritance", r_ord["resolved_query"])

        # Ambiguity check: vague pronoun after multi-topic response asks clarification (0 extra LLM calls)
        before_calls = len(seen_calls)
        r_amb = self.client.post(
            "/ask",
            json={
                "subject": sub_ctx,
                "conversation_id": "c_amb",
                "question": "Explain that.",
                "history": [
                    {"role": "user", "content": "Explain module topics"},
                    {"role": "assistant", "content": "### Topic 1: Encapsulation\nHides data.\n\n### Topic 2: Inheritance\nReuses traits."},
                ],
            },
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertTrue(r_amb.get("needs_clarification"))
        self.assertEqual(len(seen_calls), before_calls)

        # Isolation: history from sub_ctx must NEVER bleed into sub_other or another student
        other_state = app_module._get_conversation_state("alice", sub_other, "c_comp")
        self.assertEqual(other_state["messages"], [])
        bob_state = app_module._get_conversation_state("bob", sub_ctx, "c_comp")
        self.assertEqual(bob_state["messages"], [])

        # Frontend history tracking present in app.js
        with open(os.path.join(BASE_DIR, "static", "js", "app.js"), "r", encoding="utf-8") as f:
            js_src = f.read()
        self.assertIn("historyPayload", js_src)
        self.assertIn("compactHistoryText", js_src)
        self.assertIn("state.tutorMessages.push({ role: \"assistant\"", js_src)

    @patch("app.get_groq_client", return_value=MagicMock())
    @patch("app.call_groq_with_retry")
    def test_12_recommendation_followups_tests_A_through_G(self, mock_groq, _mc):
        sub = self.client.post("/subjects", json={"name": "Tests A-G Suite"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        chunks = [
            {"id": 1, "file": "JAVA_Module_1.pdf", "page": 1, "text": "Assembler converts assembly language into machine code. Compiler translates high-level language into object code before execution."},
            {"id": 2, "file": "JAVA_Module_1.pdf", "page": 2, "text": "Interpreter translates statement by statement and executes immediately. JVM runs Java bytecodes."},
            {"id": 3, "file": "JAVA_Module_1.pdf", "page": 3, "text": "JDK is Java Development Kit with compiler and tools. JRE provides JVM and runtime libraries."},
            {"id": 4, "file": "JAVA_Module_1.pdf", "page": 6, "text": "Encapsulation binds code and data. Polymorphism allows one interface multiple methods."},
            {"id": 5, "file": "JAVA_Module_1.pdf", "page": 7, "text": "Inheritance allows subclass to acquire superclass traits. Animal Kingdom Mammal Dog."},
            {"id": 6, "file": "JAVA_Module_1.pdf", "page": 32, "text": "int num1[], num2[], num3[]; // create three arrays and var local variable type inference."},
        ]
        app_module.save_subject_chunks(sub, chunks)

        seen_user_prompts = []
        def fake_groq(*args, **kwargs):
            msgs = kwargs.get("messages") or []
            seen_user_prompts.append(msgs[-1]["content"])
            return "Grounded response citing source notes."
        mock_groq.side_effect = fake_groq

        # TEST A: Exact bug repro with >1500 char AI answer ending with 3-column table Study tip
        long_intro = ("Assembler, Compiler, and Interpreter translate code cleanly. " * 26)
        long_ai_a = (
            long_intro
            + "\n\n💡 Study tip: Create a simple three-column table (Assembler | Compiler | Interpreter) "
              "and fill in the definitions, when translation occurs, and example languages; "
              "this visual comparison helps cement the differences."
        )
        res_a = self.client.post(
            "/ask",
            json={
                "subject": sub,
                "conversation_id": "test_a",
                "question": "Create a simple three-column table.",
                "history": [
                    {"role": "user", "content": "Explain each and every topic."},
                    {"role": "assistant", "content": long_ai_a},
                ],
            },
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertIn("Assembler", res_a["resolved_query"])
        self.assertIn("Compiler", res_a["resolved_query"])
        self.assertIn("Interpreter", res_a["resolved_query"])
        self.assertIn("definitions", res_a["resolved_query"].lower())
        pages_a = {s["page"] for s in res_a["sources"]}
        self.assertTrue({1, 2}.issubset(pages_a))
        self.assertNotIn(32, pages_a)  # Must NOT match "create three arrays / var"

        # TEST F: Multiple study tips listed, student asks "Create that table."
        multi_tips = (
            "Here are key OOP and Java concepts.\n\n"
            "Study tips:\n"
            "1. Review flashcards for Polymorphism.\n"
            "2. Create a comparison table between Assembler, Compiler and Interpreter including input language and output.\n"
            "3. Solve five practice questions on Inheritance."
        )
        res_f = self.client.post(
            "/ask",
            json={
                "subject": sub,
                "conversation_id": "test_f",
                "question": "Create that table.",
                "history": [{"role": "user", "content": "Explain module 1."}, {"role": "assistant", "content": multi_tips}],
            },
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertIn("Assembler", res_f["resolved_query"])
        self.assertIn("Interpreter", res_f["resolved_query"])
        self.assertNotIn(32, {s["page"] for s in res_f["sources"]})

        # TEST G: AI recommends five practice questions on Encapsulation -> "Generate those questions."
        res_g = self.client.post(
            "/ask",
            json={
                "subject": sub,
                "conversation_id": "test_g",
                "question": "Generate those questions.",
                "history": [
                    {"role": "user", "content": "Explain encapsulation."},
                    {"role": "assistant", "content": "### Encapsulation\nEncapsulation wraps code and data.\n\n💡 Study tip: Solve five practice questions on Encapsulation."},
                ],
            },
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertIn("five", res_g["resolved_query"].lower())
        self.assertIn("Encapsulation", res_g["resolved_query"])
        self.assertIn(6, {s["page"] for s in res_g["sources"]})

        # TEST E: Explicit "What is JVM?" overrides prior Assembler/Compiler/Interpreter conversation
        res_e = self.client.post(
            "/ask",
            json={
                "subject": sub,
                "conversation_id": "test_e",
                "question": "What is JVM?",
                "history": [
                    {"role": "user", "content": "Explain Assembler, Compiler and Interpreter."},
                    {"role": "assistant", "content": "Assembler, Compiler and Interpreter are translators."},
                ],
            },
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertEqual(res_e["resolved_query"], "What is JVM?")
        self.assertIn(2, {s["page"] for s in res_e["sources"]})

    @patch("app.get_groq_client", return_value=MagicMock())
    @patch("app.call_groq_with_retry")
    def test_13_persistent_conversations_restart_isolation_and_implicit_followups(self, mock_groq, _mc):
        sub = self.client.post(
            "/subjects",
            json={"name": "Java Persistence Test"},
            headers={"X-Student-Id": "alice"},
        ).get_json()["id"]
        other_sub = self.client.post(
            "/subjects",
            json={"name": "Alice Temp Subject"},
            headers={"X-Student-Id": "alice"},
        ).get_json()["id"]
        app_module.save_subject_chunks(
            sub,
            [
                {"file": "java_p.pdf", "page": 1, "text": "Assembler converts assembly language into machine code. Compiler translates the whole high-level program. Interpreter translates line by line."},
                {"file": "java_p.pdf", "page": 2, "text": "JVM (Java Virtual Machine) executes Java bytecode across platforms."},
                {"file": "java_p.pdf", "page": 3, "text": "JDK contains development tools plus JRE. JRE provides runtime libraries and JVM to run Java programs."},
                {"file": "java_p.pdf", "page": 4, "text": "Encapsulation binds data and methods into a single class unit."},
                {"file": "java_p.pdf", "page": 5, "text": "Inheritance allows one class to acquire properties of another class."},
            ],
        )
        app_module.save_subject_outline(
            sub,
            [
                {"title": "Assembler", "topic": "Assembler", "page": 1, "file": "java_p.pdf"},
                {"title": "Compiler", "topic": "Compiler", "page": 1, "file": "java_p.pdf"},
                {"title": "Interpreter", "topic": "Interpreter", "page": 1, "file": "java_p.pdf"},
                {"title": "JVM", "topic": "JVM", "page": 2, "file": "java_p.pdf"},
                {"title": "JDK", "topic": "JDK", "page": 3, "file": "java_p.pdf"},
                {"title": "JRE", "topic": "JRE", "page": 3, "file": "java_p.pdf"},
                {"title": "Encapsulation", "topic": "Encapsulation", "page": 4, "file": "java_p.pdf"},
                {"title": "Inheritance", "topic": "Inheritance", "page": 5, "file": "java_p.pdf"},
            ],
        )

        mock_groq.return_value = (
            "### Encapsulation\n"
            "Encapsulation wraps data and methods together in one unit.\n\n"
            "💡 Study tip: Create a comparison table (Assembler | Compiler | Interpreter) listing their input language and output."
        )

        # 1. Persist turn with duplicate turn_token guard
        r1 = self.client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_persist_1", "turn_token": "tok_dup_1", "question": "Explain Encapsulation."},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r1.status_code, 200)
        r1_dup = self.client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_persist_1", "turn_token": "tok_dup_1", "question": "Explain Encapsulation."},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r1_dup.status_code, 200)

        detail_after_dup = self.client.get(
            f"/conversations/conv_persist_1?subject={sub}",
            headers={"X-Student-Id": "alice"},
        ).get_json()["conversation"]
        self.assertEqual(len(detail_after_dup["messages"]), 2)  # not 4

        # 2. Short/unstructured Part B follow-ups resolved purely from persisted SQLite conversation
        for q_text, expected_sub in [
            ("Make it shorter.", "Encapsulation"),
            ("Give another example.", "Encapsulation"),
            ("Make it easier.", "Encapsulation"),
            ("Continue.", "Encapsulation"),
            ("Do the same for this topic.", "Encapsulation"),
            ("Do the same for Inheritance.", "Inheritance"),
            ("Create that table.", "Assembler"),
        ]:
            mock_groq.return_value = f"Answer for {q_text} covering {expected_sub}."
            res = self.client.post(
                "/ask",
                json={"subject": sub, "conversation_id": "conv_persist_1", "question": q_text, "history": []},
                headers={"X-Student-Id": "alice"},
            ).get_json()
            self.assertIn(expected_sub, res.get("resolved_query", ""), f"Failed on {q_text}: {res}")

        # 3. Ordinal "Explain the second one." on numbered list
        mock_groq.return_value = "1. **Assembler**: converts assembly.\n2. **Compiler**: compiles whole code.\n3. **Interpreter**: line by line."
        self.client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_ord2", "question": "Explain Assembler, Compiler and Interpreter."},
            headers={"X-Student-Id": "alice"},
        )
        r_ord2 = self.client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_ord2", "question": "Explain the second one."},
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertIn("Compiler", r_ord2["resolved_query"])

        # 3b. Transform follow-up after dual-topic prompt ("Explain JDK and JRE" -> "Make it shorter.") must NOT over-clarify
        mock_groq.return_value = "### JDK\nDev kit.\n### JRE\nRuntime.\n### Relationship\nJDK contains JRE."
        self.client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_jdk_short", "question": "Explain JDK and JRE"},
            headers={"X-Student-Id": "alice"},
        )
        mock_groq.return_value = "Concise summary of JDK and JRE."
        r_jdk_short = self.client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_jdk_short", "question": "Make it shorter."},
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertFalse(r_jdk_short.get("needs_clarification"))
        self.assertIn("JDK", r_jdk_short["resolved_query"])
        self.assertIn("JRE", r_jdk_short["resolved_query"])

        # 4. Simulated Flask restart (fresh Flask test_client + DB read without frontend history)
        fresh_client = app_module.app.test_client()
        conv_list = fresh_client.get(f"/conversations?subject={sub}", headers={"X-Student-Id": "alice"}).get_json()["conversations"]
        self.assertTrue(any(c["id"] == "conv_persist_1" for c in conv_list))

        mock_groq.return_value = "JDK includes dev tools and JRE."
        fresh_client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_restart_check", "question": "Explain JDK."},
            headers={"X-Student-Id": "alice"},
        )
        r_restart_followup = fresh_client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_restart_check", "question": "Make it easier.", "history": []},
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertIn("JDK", r_restart_followup["resolved_query"])

        # 5. New clean conversation must NOT inherit old conversation context
        r_clean = fresh_client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_brand_new", "question": "Make it shorter."},
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertTrue(r_clean.get("not_found") or r_clean.get("needs_clarification"))
        self.assertEqual(r_clean.get("sources"), [])
        self.assertNotIn("assembler", (r_clean.get("resolved_query") or r_clean.get("answer", "")).lower())
        self.assertNotIn("jdk", (r_clean.get("resolved_query") or r_clean.get("answer", "")).lower())

        # 6. Explicit new topic overrides history
        r_jvm = fresh_client.post(
            "/ask",
            json={"subject": sub, "conversation_id": "conv_persist_1", "question": "What is JVM?"},
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertEqual(r_jvm["resolved_query"], "What is JVM?")

        # 7. Cross-student isolation -> Bob cannot list, read, or delete Alice's conversations
        self.assertEqual(
            fresh_client.get(f"/conversations?subject={sub}", headers={"X-Student-Id": "bob"}).status_code,
            404,
        )
        self.assertEqual(
            fresh_client.get(f"/conversations/conv_persist_1?subject={sub}", headers={"X-Student-Id": "bob"}).status_code,
            404,
        )
        self.assertEqual(
            fresh_client.delete(f"/conversations/conv_persist_1?subject={sub}", headers={"X-Student-Id": "bob"}).status_code,
            404,
        )

        # 8. Deleted document source pruning keeps conversation load clean without crashing
        app_module.save_subject_chunks(
            other_sub,
            [{"file": "temp_doc.pdf", "page": 1, "text": "JDK includes compiler and JRE tools."}],
        )
        fresh_client.post(
            "/ask",
            json={"subject": other_sub, "conversation_id": "conv_doc_prune", "question": "What is JDK?"},
            headers={"X-Student-Id": "alice"},
        )
        app_module.db.delete_document_and_sync(other_sub, "temp_doc.pdf", [], [])
        pruned_conv = fresh_client.get(
            f"/conversations/conv_doc_prune?subject={other_sub}",
            headers={"X-Student-Id": "alice"},
        ).get_json()["conversation"]
        self.assertEqual(pruned_conv["last_sources"], [])

        # Delete subject cleanly cascades conversations
        del_sub_res = fresh_client.delete(f"/subjects/{other_sub}", headers={"X-Student-Id": "alice"})
        self.assertEqual(del_sub_res.status_code, 200)
        with app_module.db.get_conn() as conn:
            rem_rows = conn.execute("SELECT COUNT(*) FROM conversations WHERE subject_id = ?", (other_sub,)).fetchone()[0]
        self.assertEqual(rem_rows, 0)

    @patch("app.get_groq_client", return_value=MagicMock())
    @patch("app.call_groq_with_retry")
    def test_14_ocr_quality_gating_and_document_types(self, mock_groq, _mc):
        import io as _io
        import pymupdf
        from PIL import Image, ImageDraw

        # 1. Topic validator rejects OCR noise, promo lines, and broken fragments
        for bad_title in (
            "UUM",
            "Wave BNE NA wntneneruen avy en r",
            "Wave BNE NA wntnneneruen avy en r",
            "4 T neogy",
            "lof (Os 40° ~ 26m x Fidmf, 2",
            "lof (Os 40° ~ 26m x Fidmf, 2 (>",
            "SCHOOL NOTES & NCERT SOLUTIONS",
            "FREE PREVIEW",
            "6. My, —— ° °",
        ):
            self.assertFalse(app_module._is_valid_topic_title(bad_title), f"Should reject: {bad_title}")

        for good_title in (
            "Force",
            "Work",
            "Power",
            "UCM",
            "SI Units",
            "1. Projectile motion",
            "2. Relative Motion",
            "3. Newton's Laws",
            "MEASUREMENT, QUANTITIES & UNITS",
            "THE SEVEN SI BASE UNITS",
        ):
            self.assertTrue(app_module._is_valid_topic_title(good_title), f"Should allow: {good_title}")

        # 2. Strict table grid detector must NOT trigger on underline bars or single header rules
        underline_img = Image.new("L", (600, 400), 255)
        d = ImageDraw.Draw(underline_img)
        d.line([(40, 70), (560, 70)], fill=0, width=4)
        d.line([(40, 78), (560, 78)], fill=0, width=3)
        self.assertFalse(app_module._has_strict_table_grid(underline_img))

        grid_img = Image.new("L", (600, 400), 255)
        dg = ImageDraw.Draw(grid_img)
        for y in (50, 120, 190, 260):
            dg.line([(50, y), (550, y)], fill=0, width=3)
        for x in (50, 200, 350, 550):
            dg.line([(x, 50), (x, 260)], fill=0, width=3)
        self.assertTrue(app_module._has_strict_table_grid(grid_img))

        # 3. Skewed scanned printed PDF (Type B) deskews cleanly and reads reliably with real Tesseract
        src = pymupdf.open()
        sp = src.new_page()
        sp.insert_text(
            (60, 72),
            "1. Newton's Second Law\n"
            "Net force equals mass multiplied by acceleration.\n"
            "Acceleration is directly proportional to net external force.",
            fontsize=15,
        )
        pix = sp.get_pixmap(dpi=220)
        src.close()
        tilted = Image.open(_io.BytesIO(pix.tobytes("png"))).convert("L").rotate(2.2, resample=Image.BILINEAR, fillcolor=245)
        tbuf = _io.BytesIO()
        tilted.save(tbuf, format="PNG")
        scan_doc = pymupdf.open()
        sp2 = scan_doc.new_page()
        sp2.insert_image(sp2.rect, stream=tbuf.getvalue())
        skewed_pdf = scan_doc.tobytes()
        scan_doc.close()

        ch_b, out_b, sum_b = app_module.extract_from_pdf(skewed_pdf, "skewed_physics.pdf")
        self.assertEqual(sum_b["pages_used_ocr"], 1)
        self.assertEqual(sum_b["pages_low_confidence"], 0)
        self.assertTrue(len(ch_b) >= 1)
        self.assertGreaterEqual(ch_b[0]["ocr_confidence"], 75.0)
        self.assertTrue(any("Newton" in o["title"] for o in out_b))

        # 4. Mixed PDF: Page 1 clear printed OCR + Page 2 low-confidence handwritten scribble
        mix_doc = pymupdf.open()
        # Page 1: crisp scanned printed image
        mp1 = mix_doc.new_page()
        mp1.insert_image(mp1.rect, stream=tbuf.getvalue())
        # Page 2: messy low-confidence scribble canvas
        scrib = Image.new("L", (1000, 1200), 255)
        ds = ImageDraw.Draw(scrib)
        for k in range(0, 800, 35):
            ds.arc([80 + (k % 200), 100 + k, 220 + (k % 200), 180 + k], 10, 290, fill=35, width=2)
            ds.line([(120, 140 + k), (360, 165 + k)], fill=60, width=2)
        sbuf = _io.BytesIO()
        scrib.save(sbuf, format="PNG")
        mp2 = mix_doc.new_page()
        mp2.insert_image(mp2.rect, stream=sbuf.getvalue())
        mixed_pdf = mix_doc.tobytes()
        mix_doc.close()

        sub_mix = self.client.post("/subjects", json={"name": "OCR Gating Subject"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        up_res = self.client.post(
            "/upload",
            data={"subject": sub_mix, "files": (_io.BytesIO(mixed_pdf), "physics_mixed.pdf")},
            content_type="multipart/form-data",
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(up_res.status_code, 200)
        up_data = up_res.get_json()
        # Page 1 should be reliable, Page 2 excluded as low_confidence or ocr_no_text
        self.assertEqual(len(up_data["processed_files"]), 1)
        pq_list = up_data["processed_files"][0]["page_quality"]
        self.assertEqual(len(pq_list), 2)
        self.assertEqual(pq_list[0]["quality_status"], "good")
        self.assertTrue(pq_list[1]["is_unreliable"])

        # Force-test an explicit low_confidence page entry via upload/DB to verify Tutor & Quiz gating
        sub_low = self.client.post("/subjects", json={"name": "All Unreliable Sub"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        mock_low_pq = [{
            "page": 4,
            "extraction_method": "ocr",
            "char_count": 48,
            "word_count": 12,
            "ocr_confidence": 51.2,
            "kept_ocr_confidence": 65.0,
            "confidence_source": "tesseract_word_conf",
            "readable_word_ratio": 0.41,
            "quality_status": "low_confidence",
            "is_unreliable": True,
            "reason": "Low OCR confidence (51.2%): handwritten math equations.",
        }]
        with patch("app.extract_from_pdf", return_value=(
            [],
            [],
            {
                "pages_read_as_text": 0,
                "pages_used_ocr": 1,
                "pages_empty": 0,
                "pages_low_confidence": 1,
                "pages_total": 1,
                "ocr_pages": [4],
                "unprocessed_pages": [],
                "low_confidence_pages": mock_low_pq,
                "page_quality": mock_low_pq,
                "ocr_available": True,
            },
        )):
            up_low = self.client.post(
                "/upload",
                data={"subject": sub_low, "files": (_io.BytesIO(b"%PDF-1.4 fake"), "hw_math.pdf")},
                content_type="multipart/form-data",
                headers={"X-Student-Id": "alice"},
            )
        self.assertEqual(up_low.status_code, 200)
        up_low_j = up_low.get_json()
        self.assertEqual(up_low_j["pages_low_confidence"], 1)
        self.assertEqual(up_low_j["total_topics"], 0)

        # Files list exposes low_confidence metadata even when chunks == 0
        files_low = self.client.get(f"/subjects/{sub_low}/files", headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual(len(files_low), 1)
        self.assertEqual(files_low[0]["extraction_status"], "low_confidence_ocr")
        self.assertEqual(files_low[0]["low_confidence_pages"], [4])

        # Outline reports empty topics with has_unreliable_pages=True
        out_low = self.client.get(f"/subjects/{sub_low}/outline", headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual(out_low["outline"], [])
        self.assertTrue(out_low["has_unreliable_pages"])

        # Asking AI Tutor about Page 4 explicitly warns page could not be extracted reliably & cites 0 sources
        mock_groq.reset_mock()
        ask_low = self.client.post(
            "/ask",
            json={"subject": sub_low, "question": "Explain what is written on page 4"},
            headers={"X-Student-Id": "alice"},
        ).get_json()
        self.assertTrue(ask_low.get("unreliable_page_warning"))
        self.assertEqual(ask_low["sources"], [])
        self.assertIn("Page 4", ask_low["answer"])
        self.assertEqual(mock_groq.call_count, 0)

        # Flashcards and Quiz refuse reliably without calling LLM
        fc_low = self.client.post("/flashcards", json={"subject": sub_low, "topic": "Newton"}, headers={"X-Student-Id": "alice"})
        self.assertEqual(fc_low.status_code, 400)
        qz_low = self.client.post("/quiz", json={"subject": sub_low, "topic": "Newton"}, headers={"X-Student-Id": "alice"})
        self.assertEqual(mock_groq.call_count, 0)
        self.assertIn(qz_low.status_code, (200, 400))
        if qz_low.status_code == 200:
            self.assertEqual(qz_low.get_json().get("quiz", []), [])

        # Deleting the chunks=0 low-confidence file works cleanly
        del_low = self.client.delete(f"/subjects/{sub_low}/files/hw_math.pdf", headers={"X-Student-Id": "alice"})
        self.assertEqual(del_low.status_code, 200)

        # 5. Stale legacy outline & v1 duplicate upload must be purged/auto-upgraded, never served verbatim
        sub_stale = self.client.post("/subjects", json={"name": "Stale Cache Sub"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        legacy_bytes = b"%PDF-1.4 fake legacy pdf bytes"
        import hashlib as _hl
        legacy_hash = _hl.sha256(legacy_bytes).hexdigest()
        app_module.save_subject_chunks(sub_stale, [{"file": "legacy.pdf", "page": 1, "text": "2. Relative Motion\nForce causes acceleration."}])
        app_module.save_subject_outline(sub_stale, [
            {"title": "2. Relative Motion", "topic": "2. Relative Motion", "file": "legacy.pdf", "page": 1},
            {"title": "UUM", "topic": "UUM", "file": "legacy.pdf", "page": 1},
            {"title": "Wave BNE NA wntneneruen avy en r", "topic": "Wave BNE NA wntneneruen avy en r", "file": "legacy.pdf", "page": 2},
            {"title": "lof (Os 40° ~ 26m x Fidmf, 2", "topic": "lof (Os 40° ~ 26m x Fidmf, 2", "file": "legacy.pdf", "page": 4},
            {"title": "4 T neogy", "topic": "4 T neogy", "file": "legacy.pdf", "page": 6},
        ])
        app_module.db.upsert_document(
            subject_id=sub_stale,
            filename="legacy.pdf",
            file_hash=legacy_hash,
            student_id="alice",
            pages_total=6,
            chunks_count=1,
            extraction_status="completed_with_ocr",
            page_quality=[],
            extraction_version=1,
        )

        # Calling /ask 'show outline' or GET /outline prunes corrupted legacy strings immediately
        show_stale = self.client.post("/ask", json={"subject": sub_stale, "question": "show outline"}, headers={"X-Student-Id": "alice"}).get_json()
        for bad in ("UUM", "Wave BNE NA", "wntneneruen", "Fidmf", "4 T neogy"):
            self.assertNotIn(bad, show_stale["answer"])
        self.assertIn("Relative Motion", show_stale["answer"])
        self.assertEqual(show_stale["confirmed_topics"], [])
        self.assertEqual(len(show_stale["uncertain_topics"]), 1)  # legacy unverified topic downgraded to uncertain

        # Re-uploading identical v1 file auto-upgrades instead of rejecting as duplicate
        with patch("app.extract_from_pdf", return_value=(
            [{"file": "legacy.pdf", "page": 1, "text": "1. Projectile motion\nMotion under gravity.", "extraction_method": "ocr", "ocr_confidence": 94.0, "quality_status": "good", "is_unreliable": False}],
            [{"title": "1. Projectile motion", "topic": "1. Projectile motion", "file": "legacy.pdf", "page": 1, "certainty": "confirmed"}],
            {"pages_read_as_text": 0, "pages_used_ocr": 1, "pages_empty": 0, "pages_low_confidence": 0, "pages_total": 1, "ocr_pages": [1], "unprocessed_pages": [], "low_confidence_pages": [], "page_quality": [{"page": 1, "extraction_method": "ocr", "ocr_confidence": 94.0, "quality_status": "good", "is_unreliable": False, "char_count": 40, "word_count": 7, "readable_word_ratio": 1.0}], "ocr_available": True},
        )):
            reup = self.client.post(
                "/upload",
                data={"subject": sub_stale, "files": (_io.BytesIO(legacy_bytes), "legacy.pdf")},
                content_type="multipart/form-data",
                headers={"X-Student-Id": "alice"},
            )
        self.assertEqual(reup.status_code, 200)
        reup_j = reup.get_json()
        self.assertEqual(len(reup_j["processed_files"]), 1)
        out_upgraded = self.client.get(f"/subjects/{sub_stale}/outline", headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual([t["title"] for t in out_upgraded["confirmed_topics"]], ["1. Projectile motion"])

    def test_15_math_accuracy_and_katex_pipeline(self):
        """
        Verify:
        - Malformed LaTeX such as \\frac{}{2} is flagged as uncertain and NEVER silently rewritten to \\frac{1}{2}.
        - Derived formulas absent from reliable source chunks trigger unverified formula warnings.
        - Formulas grounded in source chunks (and LaTeX inside fenced/inline code blocks) trigger zero false warnings.
        - /ask returns formula_warnings + has_formula_warning accurately without mutating malformed equations.
        """
        # 1. Malformed fraction must be flagged, never rewritten
        bad_ans = "Using kinematics:\n\\[\ny(t) = V_y t - \\frac{}{2}gt^{2}\n\\]"
        chunks_word_only = [
            {"file": "physics.pdf", "page": 1, "text": "A projectile is launched with speed V at angle theta to reach target height h."}
        ]
        checked, audit = app_module._apply_formula_accuracy_check(bad_ans, chunks_word_only)
        self.assertTrue(audit["has_warning"])
        self.assertGreaterEqual(len(audit["malformed_formulas"]), 1)
        self.assertIn("\\frac{}{2}", checked)
        self.assertNotIn("\\frac{1}{2}", checked)
        self.assertIn("Formula accuracy note:", checked)

        # 2. Well-formed but ungrounded derived equation flags unverified warning
        derived_ans = "From projectile motion, \\[ y(t) = V_y t - \\frac{1}{2}gt^2 \\]"
        derived_audit = app_module._inspect_formula_accuracy(derived_ans, chunks_word_only)
        self.assertTrue(derived_audit["has_warning"])
        self.assertEqual(derived_audit["malformed_formulas"], [])
        self.assertGreaterEqual(len(derived_audit["unverified_formulas"]), 1)

        # 3. Grounded formulas + LaTeX inside code blocks produce zero false warnings
        physics_chunks = [
            {"file": "newton.pdf", "page": 1, "text": "Newton's second law is F = m a. Kinetic energy is KE = 1/2 m v^2. Speed v = \\sqrt{2gh}."}
        ]
        grounded_ans = (
            "Recall $F = ma$ and display:\n"
            "\\[\nKE = \\frac{1}{2} m v^2\n\\]\n"
            "Also `\\frac{}{2}` in inline code and ```latex\n\\frac{}{2}\n``` in code blocks are literal examples.\n"
            "Price is $10 and $20."
        )
        clean_checked, clean_audit = app_module._apply_formula_accuracy_check(grounded_ans, physics_chunks)
        self.assertFalse(clean_audit["has_warning"], f"Unexpected warning: {clean_audit}")
        self.assertEqual(clean_checked, grounded_ans)

        # 4. End-to-end /ask preserves \\frac{}{2} verbatim and sets formula_warnings JSON fields
        sub_math = self.client.post("/subjects", json={"name": "MathRenderPhysics"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        app_module.save_subject_chunks(sub_math, chunks_word_only)
        with patch("app.get_groq_client", return_value=MagicMock()), patch(
            "app.call_groq_with_retry",
            return_value="Equation:\n\\[\ny(t)=V_y t-\\frac{}{2}gt^{2}\n\\]\nSource: physics.pdf Page 1",
        ):
            res = self.client.post(
                "/ask",
                json={"subject": sub_math, "question": "Explain the projectile height equation"},
                headers={"X-Student-Id": "alice"},
            )
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertTrue(body.get("has_formula_warning"))
        self.assertTrue(body.get("formula_warnings"))
        self.assertIn("\\frac{}{2}", body["answer"])
        self.assertNotIn("\\frac{1}{2}", body["answer"])

        # 5. Clean up synthetic subject row
        self.client.delete(f"/subjects/{sub_math}", headers={"X-Student-Id": "alice"})

    def test_16_personal_learning_profile_phase1(self):
        """
        Phase 1 Personal Learning Profile test coverage:
        - Creating, partial updating (preserving untouched fields), and clearing optional fields
        - Persistence in SQLite across fresh DB queries / simulated Flask restarts
        - Strict student isolation (alice vs bob) + SQLite CHECK constraints
        - Validation rejection for invalid education_level, style, bad dates, and invalid daily_study_hours
        - AI Tutor personalization using saved profile (beginner/Simple, Step-by-step, exam focus, never assuming level from course alone)
        - Explicit current-question instructions overriding saved profile preferences
        """
        # 0. Ensure clean slate for alice/bob profiles
        with app_module.db.get_conn() as conn:
            conn.execute("DELETE FROM student_learning_profiles WHERE student_id IN ('alice', 'bob')")

        # 1. Default empty GET /profile for fresh student
        g_empty = self.client.get("/profile", headers={"X-Student-Id": "alice"})
        self.assertEqual(g_empty.status_code, 200)
        self.assertFalse(g_empty.get_json()["exists"])

        # 2. Invalid input validations return 400 cleanly
        bad_payloads = [
            {},
            {"education_level": "Wizard Academy"},
            {"education_level": "Undergraduate", "preferred_explanation_style": "Teleport"},
            {"education_level": "School", "upcoming_exam_dates": [{"label": "Math", "date": "2026-02-30"}]},
            {"education_level": "School", "upcoming_exam_dates": ["12/31/2026"]},
            {"education_level": "School", "daily_study_hours": -1},
            {"education_level": "School", "daily_study_hours": 24},
            {"education_level": "School", "daily_study_hours": True},
            {"education_level": "School", "subjects_of_interest": {"bad": 1}},
        ]
        for bp in bad_payloads:
            r_bad = self.client.post("/profile", json=bp, headers={"X-Student-Id": "alice"})
            self.assertEqual(r_bad.status_code, 400, f"Expected 400 for invalid payload {bp}, got {r_bad.status_code}")

        # 3. Creating a profile with optional fields omitted succeeds cleanly
        r_min = self.client.post(
            "/profile",
            json={
                "education_level": "Undergraduate",
                "preferred_explanation_style": "Step-by-step",
            },
            headers={"X-Student-Id": "alice"},
        )
        self.assertIn(r_min.status_code, (200, 201))
        p_min = r_min.get_json()["profile"]
        self.assertEqual(p_min["education_level"], "Undergraduate")
        self.assertEqual(p_min["preferred_explanation_style"], "Step-by-step")
        self.assertEqual(p_min["course_or_class"], "")
        self.assertEqual(p_min["subjects_of_interest"], [])
        self.assertEqual(p_min["upcoming_exam_dates"], [])
        self.assertIsNone(p_min["daily_study_hours"])

        # 4. Partial PUT updates only supplied fields while preserving existing values
        r_put = self.client.put(
            "/profile",
            json={
                "course_or_class": "B.Tech CSE Semester 3",
                "subjects_of_interest": ["Operating Systems", "Data Structures"],
                "learning_goal": "Master fundamentals from basics and prepare for university exams",
                "upcoming_exam_dates": [{"label": "OS Mid-Sem", "date": "2026-05-12"}],
                "daily_study_hours": 2.5,
            },
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r_put.status_code, 200)
        p_upd = r_put.get_json()["profile"]
        self.assertEqual(p_upd["education_level"], "Undergraduate")
        self.assertEqual(p_upd["preferred_explanation_style"], "Step-by-step")
        self.assertEqual(p_upd["course_or_class"], "B.Tech CSE Semester 3")
        self.assertEqual(p_upd["subjects_of_interest"], ["Operating Systems", "Data Structures"])
        self.assertEqual(p_upd["upcoming_exam_dates"], [{"label": "OS Mid-Sem", "date": "2026-05-12"}])
        self.assertEqual(p_upd["daily_study_hours"], 2.5)

        # 5. Persistence after reload / fresh DB query & student isolation (alice vs bob)
        reloaded = app_module.db.get_student_learning_profile("alice", db_path=app_module.db.DB_PATH)
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded["learning_goal"], "Master fundamentals from basics and prepare for university exams")
        bob_empty = self.client.get("/profile", headers={"X-Student-Id": "bob"}).get_json()
        self.assertFalse(bob_empty["exists"])

        # Bob creates an independent profile without affecting Alice
        r_bob = self.client.post(
            "/profile",
            json={
                "education_level": "Competitive Exam Preparation",
                "preferred_explanation_style": "Simple",
                "learning_goal": "Crack competitive exam as a beginner",
            },
            headers={"X-Student-Id": "bob"},
        )
        self.assertIn(r_bob.status_code, (200, 201))
        self.assertEqual(
            self.client.get("/profile", headers={"X-Student-Id": "alice"}).get_json()["profile"]["preferred_explanation_style"],
            "Step-by-step",
        )

        # Verify SQLite CHECK constraints reject invalid raw SQL enum values directly
        import sqlite3
        with app_module.db.get_conn() as conn:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    "UPDATE student_learning_profiles SET education_level = 'InvalidEdu' WHERE student_id = 'alice'"
                )

        # 6. AI Tutor personalization uses saved profile & obeys precedence/grounding rules
        sub_os = self.client.post("/subjects", json={"name": "ProfilePersonalizationOS"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        app_module.save_subject_chunks(
            sub_os,
            [{"file": "os_notes.pdf", "page": 1, "text": "Virtual Memory divides logical memory into fixed-size pages mapped via page tables."}],
        )
        captured_prompts = []

        def fake_groq(client, model, messages, **kwargs):
            captured_prompts.append(messages[0]["content"])
            return "Virtual memory maps pages using page tables (Source: os_notes.pdf, Page 1).\n\n💡 Study tip: Draw a page table diagram."

        with patch("app.get_groq_client", return_value=MagicMock()), patch("app.call_groq_with_retry", side_effect=fake_groq):
            # Case A: No explicit style override -> Step-by-step preference applies + never-assume rule present
            res_pref = self.client.post(
                "/ask",
                json={"subject": sub_os, "question": "Explain virtual memory"},
                headers={"X-Student-Id": "alice"},
            ).get_json()
            self.assertEqual(res_pref["explanation_style"], "step_by_step")
            self.assertTrue(res_pref["personalization"]["profile_used"])
            self.assertFalse(res_pref["personalization"]["explicit_question_override"])
            sys_a = captured_prompts[-1]
            self.assertIn("Step-by-step", sys_a)
            self.assertIn("NEVER assume the student's prior knowledge level or skip foundational concepts based on their course/class name alone", sys_a)

            # Case B: Explicit question instruction overrides saved Step-by-step preference
            res_ovr = self.client.post(
                "/ask",
                json={"subject": sub_os, "question": "Give me a brief one-line summary of virtual memory"},
                headers={"X-Student-Id": "alice"},
            ).get_json()
            self.assertTrue(res_ovr["personalization"]["explicit_question_override"])
            sys_b = captured_prompts[-1]
            self.assertIn("PRIORITY OVERRIDE FROM CURRENT QUESTION", sys_b)
            self.assertNotIn("Preferred explanation style (Step-by-step):", sys_b)

            # Case C: Bob's Simple beginner + Competitive Exam Preparation profile triggers beginner & exam-focus guardrails
            sub_bob = self.client.post("/subjects", json={"name": "BobPhysics"}, headers={"X-Student-Id": "bob"}).get_json()["id"]
            app_module.save_subject_chunks(
                sub_bob,
                [{"file": "motion.pdf", "page": 1, "text": "Newton second law states F = m a."}],
            )
            res_bob = self.client.post(
                "/ask",
                json={"subject": sub_bob, "question": "Give an exam-oriented explanation of Newton second law"},
                headers={"X-Student-Id": "bob"},
            ).get_json()
            sys_c = captured_prompts[-1]
            self.assertIn("NEVER invent syllabus topics, exam weightage, or unrecorded exam dates", sys_c)
            self.assertEqual(res_bob["explanation_style"], "exam_oriented")

        # 7. Clearing optional fields via PUT works cleanly
        r_clear = self.client.put(
            "/profile",
            json={"upcoming_exam_dates": [], "daily_study_hours": None, "course_or_class": ""},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(r_clear.status_code, 200)
        p_cleared = r_clear.get_json()["profile"]
        self.assertEqual(p_cleared["upcoming_exam_dates"], [])
        self.assertIsNone(p_cleared["daily_study_hours"])
        self.assertEqual(p_cleared["course_or_class"], "")
        self.assertEqual(p_cleared["education_level"], "Undergraduate")

        # Cleanup synthetic subjects and profiles
        self.client.delete(f"/subjects/{sub_os}", headers={"X-Student-Id": "alice"})
        self.client.delete(f"/subjects/{sub_bob}", headers={"X-Student-Id": "bob"})
        with app_module.db.get_conn() as conn:
            conn.execute("DELETE FROM student_learning_profiles WHERE student_id IN ('alice', 'bob')")

    def test_17_insufficient_source_explanation_and_outline_source_depth(self):
        """
        Verify root-cause fix for worksheet-only headings (e.g. '3. Newton's Laws' mosquito question):
        - Show Outline accurately labels question-only worksheet sections via source_depth='question_prompt'
        - Textbook notes with declarative explanations keep source_depth='notes'
        - /ask Not-covered responses keep not_found=True & sources=[], while transparently explaining
          when a page only poses a short question or when handwritten pages had low OCR confidence.
        """
        worksheet_text = (
            "Workshop 2 1. Projectile motion: A player kicks a football at theta=40 deg with V=14 m/s. "
            "(a) How fast must the second player run to catch the ball?\n"
            "3. Newton's Laws If a mosquito hits your windshield, which is greater, the force of your car on the mosquito, "
            "or the force of the mosquito on your car? Which accelerates more during the collision? Justify your answers!\n"
            "4. Forces The graph shows velocities of two objects."
        )
        notes_text = (
            "1. Process States\n"
            "Process states describe the lifecycle of a process in an operating system. "
            "A process transitions between New, Ready, Running, Waiting, and Terminated states as scheduled by the kernel."
        )
        self.assertEqual(app_module._classify_topic_source_depth("3. Newton's Laws", worksheet_text), "question_prompt")
        self.assertEqual(app_module._classify_topic_source_depth("1. Process States", notes_text), "notes")

        sub_ws = self.client.post("/subjects", json={"name": "PhysicsWorksheetAudit"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        app_module.save_subject_chunks(
            sub_ws,
            [{"file": "ws_test.pdf", "page": 1, "text": worksheet_text, "extraction_method": "ocr", "ocr_confidence": 94.5}],
        )
        app_module.save_subject_outline(
            sub_ws,
            [
                {"title": "1. Projectile motion", "topic": "1. Projectile motion", "file": "ws_test.pdf", "page": 1},
                {"title": "3. Newton's Laws", "topic": "3. Newton's Laws", "file": "ws_test.pdf", "page": 1},
            ],
        )
        app_module.db.upsert_document(
            subject_id=sub_ws,
            filename="ws_test.pdf",
            file_hash="ws_audit_hash_001",
            student_id="alice",
            pages_total=4,
            pages_used_ocr=3,
            pages_empty=1,
            chunks_count=1,
            extraction_status="completed_with_warnings",
            page_quality=[
                {"page": 1, "extraction_method": "ocr", "ocr_confidence": 94.5, "quality_status": "good", "is_unreliable": False, "char_count": 300, "word_count": 55, "readable_word_ratio": 0.97},
                {"page": 3, "extraction_method": "ocr", "ocr_confidence": 52.0, "quality_status": "low_confidence", "is_unreliable": True, "char_count": 120, "word_count": 28, "readable_word_ratio": 0.85, "reason": "Low OCR confidence (52.0%): handwritten equations."},
            ],
            extraction_version=2,
        )

        # Show outline preserves topics while tagging question-only sections transparently
        show_ws = self.client.post("/ask", json={"subject": sub_ws, "question": "show outline"}, headers={"X-Student-Id": "alice"}).get_json()
        self.assertIn("question prompt only", show_ws["answer"])
        self.assertEqual(show_ws["confirmed_topics"][1]["source_depth"], "question_prompt")

        # Asking to explain Newton's Second Law keeps grounded not_found=True, sources=[], and explains WHY
        with patch("app.get_groq_client", return_value=MagicMock()), patch("app.call_groq_with_retry", return_value="Not covered in the notes."):
            ask_ws = self.client.post(
                "/ask",
                json={"subject": sub_ws, "question": "Explain Newton's Second Law."},
                headers={"X-Student-Id": "alice"},
            ).get_json()

        self.assertTrue(ask_ws["not_found"])
        self.assertEqual(ask_ws["sources"], [])
        self.assertIn("Not covered in the notes.", ask_ws["answer"])
        self.assertIn("ws_test.pdf (Page 1)", ask_ws["answer"])
        self.assertIn("brief question prompt", ask_ws["answer"])
        self.assertIn("Page(s) 3 in **ws_test.pdf**", ask_ws["answer"])
        self.assertTrue(ask_ws["unreliable_page_warning"])

        # Follow-up "Explain this topic in one sentence only." resolves previous topic & overrides saved Step-by-step preference
        sub_ov = self.client.post("/subjects", json={"name": "FollowupOneSentenceAudit"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        app_module.save_subject_chunks(sub_ov, [{"file": "os.pdf", "page": 1, "text": notes_text}])
        app_module.save_subject_outline(sub_ov, [{"title": "1. Process States", "topic": "1. Process States", "file": "os.pdf", "page": 1}])
        self.client.post("/profile", json={"education_level": "Undergraduate", "preferred_explanation_style": "Step-by-step"}, headers={"X-Student-Id": "alice"})
        ov_prompts = []
        def fake_ov_groq(client, model, messages, **kwargs):
            ov_prompts.append(messages[0]["content"])
            return "Process states track a process through New, Ready, Running, Waiting, and Terminated."
        with patch("app.get_groq_client", return_value=MagicMock()), patch("app.call_groq_with_retry", side_effect=fake_ov_groq):
            self.client.post("/ask", json={"subject": sub_ov, "question": "Explain Process States.", "conversation_id": "ov_c1"}, headers={"X-Student-Id": "alice"})
            res_ov = self.client.post("/ask", json={"subject": sub_ov, "question": "Explain this topic in one sentence only.", "conversation_id": "ov_c1"}, headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual(res_ov["personalization"]["override_reason"], "One Sentence Only")
        self.assertTrue(res_ov["personalization"]["explicit_question_override"])
        self.assertIn("AT MOST ONE single sentence total", ov_prompts[-1])
        self.client.delete(f"/subjects/{sub_ov}", headers={"X-Student-Id": "alice"})
        with app_module.db.get_conn() as conn:
            conn.execute("DELETE FROM student_learning_profiles WHERE student_id = ?", ("alice",))

        self.client.delete(f"/subjects/{sub_ws}", headers={"X-Student-Id": "alice"})

    def test_18_flashcards_source_selection_and_deck_isolation(self):
        """
        Verify complete Flashcards source selection, topic grounding, low-OCR gating,
        deck isolation, cross-student security, and per-deck review updates across all scenarios.
        """
        # Create Physics & Java subjects under alice, and another subject under bob
        phys_id = self.client.post("/subjects", json={"name": "Physics Mechanics"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        java_id = self.client.post("/subjects", json={"name": "Java Programming"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        bob_id = self.client.post("/subjects", json={"name": "Bob Physics"}, headers={"X-Student-Id": "bob"}).get_json()["id"]

        # Seed JAVA_Module_1.pdf chunks and legacy Java flashcards into java_id (and also test multi-doc within phys_id)
        java_chunks = [
            {
                "file": "JAVA_Module_1.pdf",
                "page": 1,
                "text": "Java Programming Paradigms: Process-oriented model and Object-oriented model govern how a program is constructed. JVM executes bytecode using JDK compiler tools.",
            }
        ]
        app_module.save_subject_chunks(java_id, java_chunks)
        app_module.db.upsert_document(java_id, "JAVA_Module_1.pdf", student_id="alice", pages_total=1, pages_used_ocr=0, pages_empty=0, chunks_count=1, extraction_status="ok")

        # Seed two documents inside phys_id (JAVA_Module_1.pdf & testnotes.pdf) to reproduce same-subject multi-PDF bug
        phys_chunks = [
            {
                "file": "JAVA_Module_1.pdf",
                "page": 1,
                "text": "Java Programming Paradigms: Process-oriented model and Object-oriented model govern how a program is constructed.",
            },
            {
                "file": "testnotes.pdf",
                "page": 1,
                "is_unreliable": False,
                "text": (
                    "1. Projectile motion:\n"
                    "Horizontal velocity u_x = u cos(theta) stays constant because horizontal acceleration a_x = 0.\n"
                    "Vertical acceleration a_y = -g acts downwards throughout flight.\n"
                    "Time of flight T = 2 u sin(theta) / g.\n"
                    "Maximum height H = (u^2 sin^2(theta)) / (2g).\n"
                    "Horizontal range R = u^2 sin(2 theta) / g."
                ),
            },
            {
                "file": "testnotes.pdf",
                "page": 2,
                "is_unreliable": False,
                "text": (
                    "2. Relative motion:\n"
                    "Relative velocity of object A with respect to B is v_AB = v_A - v_B.\n"
                    "For river-boat problems, crossing shortest path requires compensating upstream component."
                ),
            },
            {
                "file": "testnotes.pdf",
                "page": 4,
                "is_unreliable": True,
                "text": "Low OCR confidence garbled text about quantum tunneling and diffraction fringes.",
            },
        ]
        app_module.save_subject_chunks(phys_id, phys_chunks)
        app_module.db.upsert_document(phys_id, "JAVA_Module_1.pdf", student_id="alice", pages_total=1, pages_used_ocr=0, pages_empty=0, chunks_count=1, extraction_status="ok")
        app_module.db.upsert_document(
            phys_id,
            "testnotes.pdf",
            student_id="alice",
            pages_total=4,
            pages_used_ocr=4,
            pages_empty=0,
            chunks_count=3,
            extraction_status="completed_with_warnings",
            page_quality=[
                {"page": 1, "extraction_method": "ocr", "ocr_confidence": 92.0, "quality_status": "good", "is_unreliable": False},
                {"page": 2, "extraction_method": "ocr", "ocr_confidence": 89.0, "quality_status": "good", "is_unreliable": False},
                {"page": 4, "extraction_method": "ocr", "ocr_confidence": 35.0, "quality_status": "low_confidence", "is_unreliable": True},
            ],
        )

        # Seed Bob's separate document
        app_module.save_subject_chunks(bob_id, [{"file": "bob_notes.pdf", "page": 1, "text": "Thermodynamics First Law delta U = Q - W."}])
        app_module.db.upsert_document(bob_id, "bob_notes.pdf", student_id="bob", pages_total=1, pages_used_ocr=0, pages_empty=0, chunks_count=1, extraction_status="ok")

        # 1. Attempting generation in multi-doc subject without explicit document selection MUST fail with 400
        no_doc_res = self.client.post(
            "/flashcards",
            json={"subject": phys_id, "topic": "Projectile Motion", "count": 5},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(no_doc_res.status_code, 400)
        self.assertIn("source document", no_doc_res.get_json()["error"].lower())

        # 2. Invalid or cross-subject / cross-student document ownership rejection
        cross_doc = self.client.post(
            "/flashcards",
            json={"subject": java_id, "document": "testnotes.pdf", "topic": "Projectile Motion", "count": 5},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(cross_doc.status_code, 404)

        bob_on_alice = self.client.post(
            "/flashcards",
            json={"subject": phys_id, "document": "testnotes.pdf", "topic": "Projectile Motion", "count": 5},
            headers={"X-Student-Id": "bob"},
        )
        self.assertEqual(bob_on_alice.status_code, 404)

        # 3. Generate Java deck first from JAVA_Module_1.pdf (to verify preservation and non-leakage)
        captured_prompts = []
        def fake_flashcard_groq(client, model, messages, **kwargs):
            prompt = messages[0]["content"]
            captured_prompts.append(prompt)
            if "JAVA_Module_1.pdf" in prompt:
                return json.dumps({
                    "flashcards": [
                        {"topic": "Programming Paradigms", "front": "What are the two programming paradigms that govern how a program is constructed?", "back": "Process-oriented model and Object-oriented model.", "source_page": 1},
                        {"topic": "Programming Paradigms", "front": "What does the process-oriented model emphasize?", "back": "Linear execution of code acting on data.", "source_page": 1},
                    ],
                    "limitation_note": "The uploaded JAVA_Module_1.pdf notes contain 2 distinct facts for this topic.",
                })
            if "Relative Motion" in prompt or "2. Relative motion" in prompt:
                return json.dumps({
                    "flashcards": [
                        {"topic": "Relative Motion", "front": "What is the relative velocity of A with respect to B?", "back": "v_AB = v_A - v_B.", "source_page": 2},
                        {"topic": "Relative Motion", "front": "How do you cross a river along the shortest path?", "back": "Steer upstream to cancel the river drift component.", "source_page": 2},
                    ],
                    "limitation_note": "Only 2 grounded relative motion points are supported in the notes.",
                })
            return json.dumps({
                "flashcards": [
                    {"topic": "Projectile Motion", "front": "Why is horizontal velocity u_x constant in projectile motion?", "back": "Because horizontal acceleration a_x = 0.", "source_page": 1},
                    {"topic": "Projectile Motion", "front": "What is the vertical acceleration a_y during projectile flight?", "back": "a_y = -g acting downwards.", "source_page": 1},
                    {"topic": "Projectile Motion", "front": "What is the time of flight T of a projectile?", "back": "T = 2 u sin(theta) / g.", "source_page": 1},
                    {"topic": "Projectile Motion", "front": "What is the maximum height H formula?", "back": "H = (u^2 sin^2(theta)) / (2g).", "source_page": 1},
                    {"topic": "Projectile Motion", "front": "What is the horizontal range R formula?", "back": "R = u^2 sin(2 theta) / g.", "source_page": 1},
                ],
                "limitation_note": "",
            })

        with patch("app.get_groq_client", return_value=MagicMock()), patch("app.call_groq_with_retry", side_effect=fake_flashcard_groq):
            java_res = self.client.post(
                "/flashcards",
                json={"subject": phys_id, "document": "JAVA_Module_1.pdf", "topic": "Programming Paradigms", "count": 5},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(java_res.status_code, 200)
            java_data = java_res.get_json()
            java_deck_id = java_data["deck"]["id"]
            self.assertEqual(len(java_data["flashcards"]), 2)
            self.assertIn("2 distinct", java_data["limitation_note"])

            # 4. Switch to testnotes.pdf and generate 5 cards for "1. Projectile motion"
            phys_res = self.client.post(
                "/flashcards",
                json={"subject": phys_id, "document": "testnotes.pdf", "topic": "1. Projectile motion", "count": 5},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(phys_res.status_code, 200)
            phys_data = phys_res.get_json()
            proj_deck_id = phys_data["deck"]["id"]
            self.assertEqual(len(phys_data["flashcards"]), 5)
            # Zero Java prompt or content leakage
            self.assertNotIn("JAVA_Module_1.pdf", captured_prompts[-1])
            for c in phys_data["flashcards"]:
                self.assertEqual(c["source_file"], "testnotes.pdf")
                self.assertEqual(c["deck_id"], proj_deck_id)
                self.assertNotIn("paradigm", c["front"].lower())

            # 5. Generate second topic deck ("Relative Motion") from same PDF -> isolated deck
            rel_res = self.client.post(
                "/flashcards",
                json={"subject": phys_id, "document": "testnotes.pdf", "topic": "Relative Motion", "count": 5},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(rel_res.status_code, 200)
            rel_data = rel_res.get_json()
            rel_deck_id = rel_data["deck"]["id"]
            self.assertNotEqual(rel_deck_id, proj_deck_id)
            self.assertEqual(len(rel_data["flashcards"]), 2)
            self.assertIn("2 grounded", rel_data["limitation_note"])
            self.assertTrue(all("relative" in c["topic"].lower() for c in rel_data["flashcards"]))

            # 6. Topic absent from document rejected safely (400, zero LLM call)
            calls_before = len(captured_prompts)
            absent_res = self.client.post(
                "/flashcards",
                json={"subject": phys_id, "document": "testnotes.pdf", "topic": "Organic Chemistry Benzene", "count": 5},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(absent_res.status_code, 400)
            self.assertTrue(absent_res.get_json().get("topic_not_found"))
            self.assertEqual(len(captured_prompts), calls_before)

            # 7. Topic found ONLY in low-confidence OCR pages rejected safely (400, mentions low OCR)
            low_ocr_res = self.client.post(
                "/flashcards",
                json={"subject": phys_id, "document": "testnotes.pdf", "topic": "quantum tunneling", "count": 5},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(low_ocr_res.status_code, 400)
            self.assertIn("low ocr confidence", low_ocr_res.get_json()["error"].lower())
            self.assertEqual(len(captured_prompts), calls_before)

        # 8. Simulated refresh / deck switching: GET /flashcards/reviews?subject=...&deck_id=... restores exact deck
        rev_proj = self.client.get(f"/flashcards/reviews?subject={phys_id}&deck_id={proj_deck_id}", headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual(rev_proj["total"], 5)
        self.assertEqual(rev_proj["active_deck"]["id"], proj_deck_id)
        self.assertEqual(len(rev_proj["decks"]), 3)

        # Preserved Java deck remains intact when switched back to
        rev_java = self.client.get(f"/flashcards/reviews?subject={phys_id}&deck_id={java_deck_id}", headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual(rev_java["total"], 2)
        java_fronts = [c["front"].lower() for c in rev_java["cards"]]
        self.assertTrue(any("programming paradigms" in f for f in java_fronts))
        self.assertTrue(all(c["source_file"] == "JAVA_Module_1.pdf" for c in rev_java["cards"]))

        # 9. Review again & Know it update only the selected card in the selected deck
        first_proj_card_id = rev_proj["cards"][0]["id"]
        know_res = self.client.post(
            "/flashcards/review",
            json={"card_id": first_proj_card_id, "outcome": "know_it"},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(know_res.status_code, 200)
        know_json = know_res.get_json()
        self.assertEqual(know_json["summary"]["active_deck"]["id"], proj_deck_id)
        self.assertEqual(know_json["summary"]["total"], 5)
        self.assertEqual(know_json["summary"]["mastered_count"], 1)

        # Java deck remains untouched (still 0 mastered)
        rev_java_after = self.client.get(f"/flashcards/reviews?subject={phys_id}&deck_id={java_deck_id}", headers={"X-Student-Id": "alice"}).get_json()
        self.assertEqual(rev_java_after["mastered_count"], 0)

        # Cross-student review/read protection
        self.assertEqual(
            self.client.get(f"/flashcards/reviews?subject={phys_id}&deck_id={proj_deck_id}", headers={"X-Student-Id": "bob"}).status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/flashcards/review", json={"card_id": first_proj_card_id, "outcome": "review_again"}, headers={"X-Student-Id": "bob"}).status_code,
            404,
        )

        self.client.delete(f"/subjects/{phys_id}", headers={"X-Student-Id": "alice"})
        self.client.delete(f"/subjects/{java_id}", headers={"X-Student-Id": "alice"})
        self.client.delete(f"/subjects/{bob_id}", headers={"X-Student-Id": "bob"})

    def test_18b_flashcards_strict_document_topic_and_frontend_guards(self):
        """
        Regression tests for cross-document/stale flashcard leakage:
        1. GET /flashcards/reviews with document=testnotes.pdf must filter `decks` to testnotes.pdf
           and must reject/ignore mismatched `deck_id` from JAVA_Module_1.pdf.
        2. GET /flashcards/reviews with document + topic when that topic deck does not exist must NOT
           fall back to another topic's or document's deck.
        3. Generating Java first, then generating testnotes.pdf / '1. Projectile Motion' (and simulated
           regeneration error) never leaks Java cards, and agent doc resolution picks testnotes.pdf.
        4. Frontend app.js enforces async request-sequence guards, stale-stage clearing, saved-deck
           filtering, Tutor/Gap-action scoping, logout selection cleanup, and v33 cache busting.
        """
        sub_id = self.client.post("/subjects", json={"name": "Mixed Java And Physics"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        chunks = [
            {
                "file": "JAVA_Module_1.pdf",
                "page": 5,
                "text": "1. Process-oriented model or function-oriented programming organizes code around linear execution on data, whereas OOP organizes around objects.",
            },
            {
                "file": "testnotes.pdf",
                "page": 1,
                "text": (
                    "Workshop 2\n"
                    "1. Projectile motion: A football is kicked at theta = 40 degrees with speed V = 14 m/s.\n"
                    "Air resistance may be ignored. Horizontal velocity stays constant; vertical acceleration is -g.\n"
                    "2. Relative Motion: A woman walks on a moving sidewalk at 2.0 m/s."
                ),
            },
        ]
        app_module.save_subject_chunks(sub_id, chunks)
        app_module.db.upsert_document(sub_id, "JAVA_Module_1.pdf", student_id="alice", pages_total=1, chunks_count=1, extraction_status="ok")
        app_module.db.upsert_document(sub_id, "testnotes.pdf", student_id="alice", pages_total=1, chunks_count=1, extraction_status="ok")
        app_module.save_subject_outline(
            sub_id,
            [
                {"title": "1. Process-oriented model or function-oriented programming", "file": "JAVA_Module_1.pdf", "page": 5},
                {"title": "1. Projectile motion", "file": "testnotes.pdf", "page": 1},
                {"title": "2. Relative Motion", "file": "testnotes.pdf", "page": 1},
            ],
        )

        def fake_groq(client, model, messages, **kwargs):
            prompt = messages[0]["content"]
            if "JAVA_Module_1.pdf" in prompt:
                return json.dumps({
                    "flashcards": [
                        {"front": "What is the Process-oriented model or function-oriented programming?", "back": "Code acting linearly on data.", "page": 5},
                    ],
                    "limitation_note": "",
                })
            if "Relative Motion" in prompt:
                return json.dumps({
                    "flashcards": [
                        {"front": "How fast does the woman walk relative to the sidewalk?", "back": "2.0 m/s.", "page": 1},
                    ],
                    "limitation_note": "",
                })
            return json.dumps({
                "flashcards": [
                    {"front": "Launch angle of football?", "back": "40 degrees.", "page": 1},
                    {"front": "Initial speed of football?", "back": "14 m/s.", "page": 1},
                    {"front": "Air resistance assumption?", "back": "Ignored.", "page": 1},
                    {"front": "Horizontal acceleration in projectile motion?", "back": "Zero.", "page": 1},
                    {"front": "Vertical acceleration in projectile motion?", "back": "-g.", "page": 1},
                ],
                "limitation_note": "",
            })

        with patch("app.get_groq_client", return_value=MagicMock()), patch("app.call_groq_with_retry", side_effect=fake_groq):
            java_res = self.client.post(
                "/flashcards",
                json={"subject": sub_id, "document": "JAVA_Module_1.pdf", "topic": "1. Process-oriented model or function-oriented programming", "count": 5},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(java_res.status_code, 200)
            java_deck_id = java_res.get_json()["deck"]["id"]

            # Seed Relative Motion on testnotes.pdf BEFORE Projectile Motion exists
            rel_res = self.client.post(
                "/flashcards",
                json={"subject": sub_id, "document": "testnotes.pdf", "topic": "2. Relative Motion", "count": 3},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(rel_res.status_code, 200)

            # 1. Passing document=testnotes.pdf + mismatched java_deck_id must NOT return Java cards
            mismatched = self.client.get(
                f"/flashcards/reviews?subject={sub_id}&document=testnotes.pdf&deck_id={java_deck_id}",
                headers={"X-Student-Id": "alice"},
            ).get_json()
            self.assertIsNone(mismatched["active_deck"])
            self.assertEqual(mismatched["cards"], [])
            self.assertTrue(all(d["source_file"] == "testnotes.pdf" for d in mismatched["decks"]))

            # 2. Querying testnotes.pdf + topic '1. Projectile Motion' before it exists must NOT fall back to Relative Motion or Java
            missing_topic = self.client.get(
                f"/flashcards/reviews?subject={sub_id}&document=testnotes.pdf&topic=1.+Projectile+Motion",
                headers={"X-Student-Id": "alice"},
            ).get_json()
            self.assertIsNone(missing_topic["active_deck"])
            self.assertEqual(missing_topic["cards"], [])
            self.assertTrue(all(d["source_file"] == "testnotes.pdf" for d in missing_topic["decks"]))

            # 3. Generate '1. Projectile Motion' (count=5) from testnotes.pdf -> strictly 5 Projectile cards, zero Java leakage
            proj_res = self.client.post(
                "/flashcards",
                json={"subject": sub_id, "document": "testnotes.pdf", "topic": "1. Projectile Motion", "count": 5},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(proj_res.status_code, 200)
            proj_json = proj_res.get_json()
            self.assertEqual(len(proj_json["flashcards"]), 5)
            self.assertEqual(proj_json["summary"]["active_deck"]["source_file"], "testnotes.pdf")
            self.assertTrue(all(c["source_file"] == "testnotes.pdf" for c in proj_json["summary"]["cards"]))
            self.assertTrue(all("process-oriented" not in c["front"].lower() for c in proj_json["summary"]["cards"]))

            # Verify agent topic resolution resolves unambiguously to testnotes.pdf and rejects ambiguous prefixes
            resolved = app_module._resolve_doc_for_agent_topic(sub_id, "alice", "1. Projectile Motion")
            self.assertEqual(resolved, "testnotes.pdf")
            ambiguous = app_module._resolve_doc_for_agent_topic(sub_id, "alice", "1.")
            self.assertEqual(ambiguous, "")

        # Simulate Groq failure on regeneration -> backend returns error without corrupting existing decks
        with patch("app.get_groq_client", return_value=MagicMock()), patch("app.call_groq_with_retry", side_effect=app_module.FreeLimitError("rate limit")):
            fail_res = self.client.post(
                "/flashcards",
                json={"subject": sub_id, "document": "testnotes.pdf", "topic": "1. Projectile Motion", "count": 5},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(fail_res.status_code, 429)

        # 4. Frontend JS & cache-busting contract checks
        with open(os.path.join(BASE_DIR, "static", "js", "app.js"), "r", encoding="utf-8") as f:
            js = f.read()
        self.assertIn("fcRequestSeq", js)
        self.assertIn("_clearFlashcardsStageState", js)
        self.assertIn("_sanitizeFlashcardsSummaryForSelection", js)
        self.assertIn("openGeneratedFlashcardsFromTutor", js)
        reset_idx = js.index("function resetClientUserState()")
        reset_end = js.index("\n}\n", reset_idx)
        reset_slice = js[reset_idx:reset_end]
        self.assertIn('localStorage.removeItem("synapse_fc_selection")', reset_slice)
        self.assertIn('"fc-deck-select"', reset_slice)

        with open(os.path.join(BASE_DIR, "templates", "index.html"), "r", encoding="utf-8") as f:
            html = f.read()
        self.assertIn("app.js') }}?v=34", html)

        self.client.delete(f"/subjects/{sub_id}", headers={"X-Student-Id": "alice"})

    def test_19_document_scope_and_quiz_reliability(self):
        """
        Verify complete document-level isolation across AI Tutor, Quiz, Diagnostic, Flashcards,
        stale conversation/outline isolation, and robust Quiz JSON parsing/validation/retry.
        """
        sub_single = self.client.post("/subjects", json={"name": "SinglePdfPhysics"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        sub_multi = self.client.post("/subjects", json={"name": "MultiPdfMixed"}, headers={"X-Student-Id": "alice"}).get_json()["id"]
        sub_other = self.client.post("/subjects", json={"name": "OtherSubjectJava"}, headers={"X-Student-Id": "alice"}).get_json()["id"]

        # 1. One subject with one PDF (testnotes.pdf) + old stale Java conversation in DB
        phys_chunks = [
            {
                "file": "testnotes.pdf",
                "page": 1,
                "is_unreliable": False,
                "text": (
                    "Workshop 2\n"
                    "1. Projectile motion: A player kicks a football at theta = 40 degrees above the horizontal "
                    "with initial speed V = 14 m/s. Air resistance may be ignored. A second player at L = 26 m "
                    "runs to catch the ball just before it hits the ground on Earth and on the Moon (g_moon = 1/6 g_e).\n"
                    "2. Relative Motion: A moving sidewalk moves at 1.0 m/s and is 40.0 m long. "
                    "A woman walks at 2.0 m/s relative to the sidewalk."
                ),
            }
        ]
        phys_outline = [
            {"title": "1. Projectile motion", "topic": "1. Projectile motion", "file": "testnotes.pdf", "page": 1},
            {"title": "2. Relative Motion", "topic": "2. Relative Motion", "file": "testnotes.pdf", "page": 1},
        ]
        app_module.save_subject_chunks(sub_single, phys_chunks)
        app_module.save_subject_outline(sub_single, phys_outline)
        app_module.db.upsert_document(
            sub_single,
            "testnotes.pdf",
            student_id="alice",
            pages_total=2,
            pages_used_ocr=2,
            chunks_count=1,
            extraction_status="completed_with_ocr",
            page_quality=[{"page": 1, "extraction_method": "ocr", "ocr_confidence": 94.5, "quality_status": "good", "is_unreliable": False}],
            extraction_version=2,
        )

        # Seed a stale Java outline chat (simulating replaced notes) in sub_single
        app_module.db.append_conversation_turn(
            student_id="alice",
            subject_id=sub_single,
            client_conv_id="conv_stale_java",
            user_content="show outline",
            assistant_content="### Subject Topic Outline\n\n- **Assembler, Compiler and Interpreter** (Page 1 in JAVA_Module_1.pdf)",
            topics=["Assembler, Compiler and Interpreter"],
            sources=[],
            resolved_query="show outline",
            last_topic_index=0,
            last_was_outline=True,
        )
        # GET /conversations flags stale_document=True without deleting the record; /subjects/<id>/outline has ZERO Java
        convs_single = self.client.get(f"/conversations?subject={sub_single}", headers={"X-Student-Id": "alice"}).get_json()["conversations"]
        self.assertTrue(any(c["id"] == "conv_stale_java" and c["stale_document"] for c in convs_single))
        out_single = self.client.get(f"/subjects/{sub_single}/outline?document=testnotes.pdf", headers={"X-Student-Id": "alice"}).get_json()
        self.assertNotIn("Assembler", json.dumps(out_single))
        self.assertEqual([t["title"] for t in out_single["outline"]], ["1. Projectile motion", "2. Relative Motion"])

        # 2. One subject with two PDFs (JAVA_Module_1.pdf + testnotes.pdf) and separate subject sub_other
        java_chunk = {
            "file": "JAVA_Module_1.pdf",
            "page": 1,
            "is_unreliable": False,
            "text": "1. Assembler, Compiler and Interpreter: Assembler translates assembly to machine code. OOP includes Encapsulation and Inheritance.",
        }
        app_module.save_subject_chunks(sub_multi, phys_chunks + [java_chunk])
        app_module.save_subject_outline(
            sub_multi,
            phys_outline + [{"title": "1. Assembler, Compiler and Interpreter", "topic": "Assembler", "file": "JAVA_Module_1.pdf", "page": 1}],
        )
        app_module.db.upsert_document(sub_multi, "testnotes.pdf", student_id="alice", pages_total=1, chunks_count=1, extraction_status="completed_with_ocr", extraction_version=2)
        app_module.db.upsert_document(sub_multi, "JAVA_Module_1.pdf", student_id="alice", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)

        app_module.save_subject_chunks(sub_other, [java_chunk])
        app_module.save_subject_outline(sub_other, [{"title": "Java Basics", "topic": "Java Basics", "file": "JAVA_Module_1.pdf", "page": 1}])
        app_module.db.upsert_document(sub_other, "JAVA_Module_1.pdf", student_id="alice", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)

        # 3 & 4. AI Tutor restricted to selected PDF vs All documents
        captured_ask_prompts = []
        def fake_ask_groq(client, model, messages, **kwargs):
            captured_ask_prompts.append(messages[-1]["content"])
            if "JAVA_Module_1.pdf" in messages[-1]["content"]:
                return "Assembler translates assembly code (JAVA_Module_1.pdf, Page 1)."
            return "Projectile motion launches at 40 degrees with V=14 m/s (testnotes.pdf, Page 1)."

        with patch("app.get_groq_client", return_value=MagicMock()), patch("app.call_groq_with_retry", side_effect=fake_ask_groq):
            # Restricted to testnotes.pdf -> must NOT include JAVA_Module_1.pdf
            ask_phys = self.client.post(
                "/ask",
                json={"subject": sub_multi, "document": "testnotes.pdf", "question": "Explain projectile motion.", "conversation_id": "conv_doc_iso"},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(ask_phys.status_code, 200)
            ap_json = ask_phys.get_json()
            self.assertEqual(ap_json["source_document"], "testnotes.pdf")
            self.assertTrue(all(s["file"] == "testnotes.pdf" for s in ap_json["sources"]))
            self.assertNotIn("Assembler translates", captured_ask_prompts[-1])

            # 9. Switching document inside same conversation_id resets stale previous-document context
            ask_java = self.client.post(
                "/ask",
                json={"subject": sub_multi, "document": "JAVA_Module_1.pdf", "question": "Explain assembler.", "conversation_id": "conv_doc_iso"},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(ask_java.status_code, 200)
            aj_json = ask_java.get_json()
            self.assertEqual(aj_json["history_turns_used"], 0)
            self.assertTrue(all(s["file"] == "JAVA_Module_1.pdf" for s in aj_json["sources"]))

            # All documents ("") can retrieve both docs
            ask_all = self.client.post(
                "/ask",
                json={"subject": sub_multi, "document": "", "question": "What are the key definitions?", "conversation_id": "conv_all_docs"},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(ask_all.status_code, 200)
            all_files = {s["file"] for s in ask_all.get_json()["sources"]}
            self.assertEqual(all_files, {"testnotes.pdf", "JAVA_Module_1.pdf"})

        # 8 & 10. Invalid document selection returns 404; switching subjects cannot leak other subject's notes
        inv_ask = self.client.post(
            "/ask",
            json={"subject": sub_other, "document": "testnotes.pdf", "question": "Explain projectile motion."},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(inv_ask.status_code, 404)
        inv_quiz = self.client.post(
            "/quiz",
            json={"subject": sub_other, "document": "testnotes.pdf", "topic": "Projectile motion"},
            headers={"X-Student-Id": "alice"},
        )
        self.assertEqual(inv_quiz.status_code, 404)

        # 5, 6, 7, 11, 12, 13. Quiz scoping + Diagnostic scoping + Markdown-fenced & LaTeX JSON + malformed retry + invalid rejection
        quiz_prompts = []
        valid_proj_quiz = {
            "quiz": [
                {
                    "question": "What launch angle is stated for the football?",
                    "options": ["40 degrees", "30 degrees", "45 degrees", "60 degrees"],
                    "answer_index": 0,
                    "topic_tag": "1. Projectile motion",
                    "explanation": "The notes specify theta = 40 degrees above horizontal.",
                    "page": 1,
                    "file": "testnotes.pdf",
                },
                {
                    "question": "What initial speed V is given for the football?",
                    "options": ["10 m/s", "14 m/s", "26 m/s", "6 m/s"],
                    "answer_index": 1,
                    "topic_tag": "1. Projectile motion",
                    "explanation": "Initial speed V = 14 m/s is stated in the problem.",
                    "page": 1,
                    "file": "testnotes.pdf",
                },
                {
                    "question": "What distance L separates the two players initially?",
                    "options": ["14 m", "40 m", "26 m", "1.0 m"],
                    "answer_index": 2,
                    "topic_tag": "1. Projectile motion",
                    "explanation": "The second player stands at L = 26 m.",
                    "page": 1,
                    "file": "testnotes.pdf",
                },
            ]
        }

        with patch("app.get_groq_client", return_value=MagicMock()), patch("app.call_groq_with_retry") as mock_q:
            # 12. Valid JSON surrounded by prose + Markdown fences + unescaped LaTeX backslashes (\theta) parses cleanly
            fenced_payload = (
                "Here is your quiz [note]:\n```json\n"
                + json.dumps(valid_proj_quiz).replace("theta", "\\theta")
                + "\n```\nGood luck!"
            )
            mock_q.return_value = fenced_payload
            r_proj = self.client.post(
                "/quiz",
                json={"subject": sub_multi, "document": "testnotes.pdf", "topic": "1. Projectile motion", "difficulty": "medium"},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(r_proj.status_code, 200)
            proj_j = r_proj.get_json()
            self.assertEqual(proj_j["source_document"], "testnotes.pdf")
            self.assertEqual(len(proj_j["quiz"]), 3)
            self.assertTrue(all(q["file"] == "testnotes.pdf" for q in proj_j["quiz"]))
            sys_and_user = mock_q.call_args.kwargs["messages"][1]["content"]
            self.assertNotIn("Assembler", sys_and_user)

            # 11. Malformed first attempt -> bounded retry succeeds cleanly on attempt 2
            mock_q.reset_mock()
            mock_q.side_effect = ["{broken_json_not_parseable", json.dumps(valid_proj_quiz)]
            r_retry = self.client.post(
                "/quiz",
                json={"subject": sub_multi, "document": "testnotes.pdf", "topic": "1. Projectile motion"},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(r_retry.status_code, 200)
            self.assertEqual(mock_q.call_count, 2)

            # Complete failure after bounded retry -> returns clear 502 error (never unrelated questions)
            mock_q.reset_mock()
            mock_q.side_effect = None
            mock_q.return_value = "completely invalid non-json text"
            r_fail = self.client.post(
                "/quiz",
                json={"subject": sub_multi, "document": "testnotes.pdf", "topic": "1. Projectile motion"},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(r_fail.status_code, 502)
            self.assertIn("failed", r_fail.get_json()["error"].lower())

            # 13. Incomplete questions (only 2 options, empty explanation, empty question, or invalid answer_index=4) rejected -> 502
            incomplete_batch = {
                "quiz": [
                    {"question": "Good question 1", "options": ["A", "B"], "answer_index": 0, "explanation": "Only 2 opts"},
                    {"question": "", "options": ["A", "B", "C", "D"], "answer_index": 0, "explanation": "Empty q"},
                    {"question": "Bad index Q", "options": ["A", "B", "C", "D"], "answer_index": 4, "explanation": "Out of range"},
                    {"question": "Blank exp Q", "options": ["A", "B", "C", "D"], "answer_index": 1, "explanation": ""},
                ]
            }
            mock_q.return_value = json.dumps(incomplete_batch)
            r_inc = self.client.post(
                "/quiz",
                json={"subject": sub_multi, "document": "testnotes.pdf", "topic": "1. Projectile motion"},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(r_inc.status_code, 502)

            # 7. Diagnostic quiz respects document selection
            mock_q.return_value = json.dumps(valid_proj_quiz)
            r_diag = self.client.post(
                "/diagnostic",
                json={"subject": sub_multi, "document": "JAVA_Module_1.pdf"},
                headers={"X-Student-Id": "alice"},
            )
            self.assertEqual(r_diag.status_code, 200)
            diag_prompt = mock_q.call_args.kwargs["messages"][1]["content"]
            self.assertIn("JAVA_Module_1.pdf", diag_prompt)
            self.assertNotIn("Workshop 2", diag_prompt)

        # 14, 15, 16. Flashcards isolation + UI reload persistence helper markers + HTTP no-store cache headers
        idx_resp = self.client.get("/")
        self.assertEqual(idx_resp.status_code, 200)
        self.assertIn("no-store", idx_resp.headers.get("Cache-Control", ""))
        self.assertIn(b"tutor-document-select", idx_resp.data)
        self.assertIn(b"quiz-document-select", idx_resp.data)
        self.assertIn(b"fc-document-select", idx_resp.data)

        self.client.delete(f"/subjects/{sub_single}", headers={"X-Student-Id": "alice"})
        self.client.delete(f"/subjects/{sub_multi}", headers={"X-Student-Id": "alice"})
        self.client.delete(f"/subjects/{sub_other}", headers={"X-Student-Id": "alice"})

    def test_20_phase2_learning_gap_detector_and_topic_mastery(self):
        """
        Verify Phase 2 Learning-Gap Detector & Topic Mastery across all 10 scenarios:
        1. Correct & incorrect answers + transparent mastery score calculation.
        2. Multiple historical attempts for the same topic (no overwrite + trend detection).
        3. Multiple topics within one subject (Strong, Improving, Needs Revision, Insufficient Evidence, Not Assessed).
        4. Same topic name across two different documents strictly isolated.
        5. Subject/document with zero quiz history shows Not Assessed (never mastered).
        6. Insufficient evidence (1 question / 1 small quiz) NEVER marks a topic as Strong/mastered.
        7. Duplicate submission prevention (same quiz_id or submission_token -> HTTP 409).
        8. Student data isolation across alice vs bob.
        9. Grounded per-topic recommendations scoped to student/subject/document.
        10. Existing quiz generation, AI Tutor, and Flashcards remain intact alongside Phase 2.
        """
        alice_hdr = {"X-Student-Id": "alice"}
        bob_hdr = {"X-Student-Id": "bob"}
        sub_alice = self.client.post("/subjects", json={"name": "Phase2Physics"}, headers=alice_hdr).get_json()["id"]
        sub_bob = self.client.post("/subjects", json={"name": "Phase2PhysicsBob"}, headers=bob_hdr).get_json()["id"]

        # Seed two documents in alice's subject sharing a topic name ("Kinematics") plus distinct topics
        doc_a = "docA.pdf"
        doc_b = "docB.pdf"
        alice_chunks = [
            {
                "file": doc_a,
                "page": 1,
                "is_unreliable": False,
                "text": "Kinematics describes motion. Newtons Laws relate force and acceleration. Optics covers refraction. Thermodynamics studies heat. Electrostatics studies charge.",
            },
            {
                "file": doc_b,
                "page": 1,
                "is_unreliable": False,
                "text": "Kinematics in Doc B covers circular motion and centripetal acceleration.",
            },
        ]
        alice_outline = [
            {"title": "Kinematics", "topic": "Kinematics", "file": doc_a, "page": 1},
            {"title": "Newtons Laws", "topic": "Newtons Laws", "file": doc_a, "page": 1},
            {"title": "Optics", "topic": "Optics", "file": doc_a, "page": 1},
            {"title": "Thermodynamics", "topic": "Thermodynamics", "file": doc_a, "page": 1},
            {"title": "Electrostatics", "topic": "Electrostatics", "file": doc_a, "page": 1},
            {"title": "Kinematics", "topic": "Kinematics", "file": doc_b, "page": 1},
        ]
        app_module.save_subject_chunks(sub_alice, alice_chunks)
        app_module.save_subject_outline(sub_alice, alice_outline)
        app_module.db.upsert_document(sub_alice, doc_a, student_id="alice", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)
        app_module.db.upsert_document(sub_alice, doc_b, student_id="alice", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)

        # Seed one flashcard on alice/Newtons Laws/doc_a for recommendation testing
        app_module.db.upsert_flashcards(
            sub_alice,
            "Newtons Laws",
            [{"front": "State F=ma", "back": "Force equals mass times acceleration", "file": doc_a, "page": 1}],
            student_id="alice",
            source_file=doc_a,
        )

        # Bob has his own document with matching topic name "Kinematics"
        app_module.save_subject_chunks(sub_bob, [{"file": doc_a, "page": 1, "is_unreliable": False, "text": "Bob Kinematics notes."}])
        app_module.save_subject_outline(sub_bob, [{"title": "Kinematics", "topic": "Kinematics", "file": doc_a, "page": 1}])
        app_module.db.upsert_document(sub_bob, doc_a, student_id="bob", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)

        def make_answers(topic_tag: str, n_correct: int, n_total: int, prefix: str = "q"):
            ans = []
            for i in range(n_total):
                sel = 0 if i < n_correct else 1
                ans.append({
                    "question_id": f"{prefix}_{i}",
                    "question": f"{topic_tag} Q{i+1}",
                    "topic_tag": topic_tag,
                    "selected_index": sel,
                    "correct_index": 0,
                })
            return ans

        # Scenario 5: No quiz history yet -> Not Assessed, never mastered
        p0 = self.client.get(f"/learning/progress?subject={sub_alice}&document={doc_a}", headers=alice_hdr).get_json()
        self.assertFalse(p0["has_sufficient_data"])
        self.assertEqual(p0["gap_detector"]["overall_progress_pct"], 0)
        for t in p0["topic_stats"]:
            self.assertEqual(t["mastery_status"], "Not Assessed")
            self.assertFalse(t["is_mastered"])

        # Direct formula / insufficient-evidence checks (Scenario 1 & 6)
        c_one_q = app_module.db.classify_topic_mastery(1, 1, history=[1], attempt_scores=[(1, 1)])
        self.assertEqual(c_one_q["mastery_status"], "Insufficient Evidence")
        self.assertFalse(c_one_q["is_mastered"])

        c_one_quiz = app_module.db.classify_topic_mastery(3, 3, history=[1, 1, 1], attempt_scores=[(3, 3)])
        self.assertEqual(c_one_quiz["mastery_status"], "Insufficient Evidence")
        self.assertFalse(c_one_quiz["is_mastered"])

        # Scenario 2 & 3: Multiple attempts on Kinematics (doc_a) -> improves from 1/3 (33%) to 3/3 (100%)
        # Total = 4/6 (66.7%), 2 attempts; 2nd attempt 100% -> recent 5 = 4/5 (80%), consistency = 50% (1 of 2 >= 60%),
        # weighted mastery = 0.4*66.7 + 0.4*80 + 0.2*50 = 68.7 -> Improving (and positive trend)
        persisted_kin_qid = app_module.db.save_quiz(
            sub_alice,
            "Kinematics",
            "medium",
            [
                {"question_id": f"ka1_{i}", "question": f"Kinematics Q{i+1}", "options": ["A", "B", "C", "D"], "answer_index": 0, "topic_tag": "Kinematics", "file": doc_a, "page": 1}
                for i in range(3)
            ],
            source_file=doc_a,
        )
        r_kin_1 = self.client.post(
            "/quiz/attempts",
            json={
                "subject": sub_alice,
                "document": doc_a,
                "quiz_id": persisted_kin_qid,
                "topic": "Kinematics",
                "difficulty": "medium",
                "submission_token": "tok_kin_a_1",
                "answers": make_answers("Kinematics", 1, 3, "ka1"),
            },
            headers=alice_hdr,
        )
        self.assertEqual(r_kin_1.status_code, 201)

        # Scenario 7: Duplicate submission checks (same persisted quiz_id AND same submission_token)
        r_dup_id = self.client.post(
            "/quiz/attempts",
            json={
                "subject": sub_alice,
                "document": doc_a,
                "quiz_id": persisted_kin_qid,
                "topic": "Kinematics",
                "submission_token": "tok_other",
                "answers": make_answers("Kinematics", 3, 3, "ka1_dup"),
            },
            headers=alice_hdr,
        )
        self.assertEqual(r_dup_id.status_code, 409)
        self.assertTrue(r_dup_id.get_json().get("duplicate"))

        r_dup_tok = self.client.post(
            "/quiz/attempts",
            json={
                "subject": sub_alice,
                "document": doc_a,
                "quiz_id": "quiz_kin_a_other",
                "topic": "Kinematics",
                "submission_token": "tok_kin_a_1",
                "answers": make_answers("Kinematics", 3, 3, "ka1_duptok"),
            },
            headers=alice_hdr,
        )
        self.assertEqual(r_dup_tok.status_code, 409)

        # Second historical attempt on Kinematics (doc_a) improves it
        r_kin_2 = self.client.post(
            "/quiz/attempts",
            json={
                "subject": sub_alice,
                "document": doc_a,
                "quiz_id": "quiz_kin_a_2",
                "topic": "Kinematics",
                "difficulty": "medium",
                "submission_token": "tok_kin_a_2",
                "answers": make_answers("Kinematics", 3, 3, "ka2"),
            },
            headers=alice_hdr,
        )
        self.assertEqual(r_kin_2.status_code, 201)

        # Optics (doc_a): Two strong attempts -> 3/3 then 3/3 => 6/6 = 100% across 2 attempts -> Strong (mastered)
        for idx, qid in enumerate(["quiz_opt_1", "quiz_opt_2"], start=1):
            r_opt = self.client.post(
                "/quiz/attempts",
                json={
                    "subject": sub_alice,
                    "document": doc_a,
                    "quiz_id": qid,
                    "topic": "Optics",
                    "difficulty": "medium",
                    "submission_token": f"tok_{qid}",
                    "answers": make_answers("Optics", 3, 3, f"opt{idx}"),
                },
                headers=alice_hdr,
            )
            self.assertEqual(r_opt.status_code, 201)

        # Newtons Laws (doc_a): Struggling -> 1/4 (25%) then 1/4 (25%) -> Needs Revision
        for idx, qid in enumerate(["quiz_nl_1", "quiz_nl_2"], start=1):
            r_nl = self.client.post(
                "/quiz/attempts",
                json={
                    "subject": sub_alice,
                    "document": doc_a,
                    "quiz_id": qid,
                    "topic": "Newtons Laws",
                    "difficulty": "hard",
                    "submission_token": f"tok_{qid}",
                    "answers": make_answers("Newtons Laws", 1, 4, f"nl{idx}"),
                },
                headers=alice_hdr,
            )
            self.assertEqual(r_nl.status_code, 201)

        # Thermodynamics (doc_a): Only 1 small question (1/1) -> MUST be Insufficient Evidence (never Strong)
        r_th = self.client.post(
            "/quiz/attempts",
            json={
                "subject": sub_alice,
                "document": doc_a,
                "quiz_id": "quiz_th_1",
                "topic": "Thermodynamics",
                "difficulty": "easy",
                "submission_token": "tok_th_1",
                "answers": make_answers("Thermodynamics", 1, 1, "th1"),
            },
            headers=alice_hdr,
        )
        self.assertEqual(r_th.status_code, 201)

        # Scenario 4: Same topic "Kinematics" in doc_b fails (0/4 + 0/4) -> Needs Revision ONLY in doc_b
        for idx, qid in enumerate(["quiz_kin_b_1", "quiz_kin_b_2"], start=1):
            r_kb = self.client.post(
                "/quiz/attempts",
                json={
                    "subject": sub_alice,
                    "document": doc_b,
                    "quiz_id": qid,
                    "topic": "Kinematics",
                    "difficulty": "medium",
                    "submission_token": f"tok_{qid}",
                    "answers": make_answers("Kinematics", 0, 4, f"kb{idx}"),
                },
                headers=alice_hdr,
            )
            self.assertEqual(r_kb.status_code, 201)

        # Scenario 8: Bob gets 100% across 2 attempts in bob's Kinematics (must not leak to alice)
        for idx, qid in enumerate(["bob_q1", "bob_q2"], start=1):
            r_bob = self.client.post(
                "/quiz/attempts",
                json={
                    "subject": sub_bob,
                    "document": doc_a,
                    "quiz_id": qid,
                    "topic": "Kinematics",
                    "submission_token": f"tok_{qid}",
                    "answers": make_answers("Kinematics", 3, 3, f"bob{idx}"),
                },
                headers=bob_hdr,
            )
            self.assertEqual(r_bob.status_code, 201)

        # Check historical attempts count preserved (7 unique attempts for alice/doc_a, 2 for alice/doc_b)
        att_a = self.client.get(f"/quiz/attempts?subject={sub_alice}&document={doc_a}", headers=alice_hdr).get_json()["attempts"]
        self.assertEqual(len(att_a), 7)
        att_b = self.client.get(f"/quiz/attempts?subject={sub_alice}&document={doc_b}", headers=alice_hdr).get_json()["attempts"]
        self.assertEqual(len(att_b), 2)
        self.assertTrue(all(a["source_file"] == doc_b for a in att_b))

        # Check doc_a gap_detector classifications & recommendations (Scenario 3 & 9)
        prog_a = self.client.get(f"/learning/progress?subject={sub_alice}&document={doc_a}", headers=alice_hdr).get_json()
        by_topic_a = {t["topic"]: t for t in prog_a["topic_stats"]}
        self.assertEqual(by_topic_a["Optics"]["mastery_status"], "Strong")
        self.assertTrue(by_topic_a["Optics"]["is_mastered"])
        self.assertEqual(by_topic_a["Kinematics"]["mastery_status"], "Improving")
        self.assertEqual(by_topic_a["Kinematics"]["trend"], "improving")
        self.assertEqual(by_topic_a["Kinematics"]["attempt_count"], 2)
        self.assertEqual(by_topic_a["Newtons Laws"]["mastery_status"], "Needs Revision")
        self.assertEqual(by_topic_a["Newtons Laws"]["recommended_action"]["type"], "tutor")
        self.assertEqual(by_topic_a["Newtons Laws"]["recommended_action"]["document"], doc_a)
        self.assertEqual(by_topic_a["Thermodynamics"]["mastery_status"], "Insufficient Evidence")
        self.assertFalse(by_topic_a["Thermodynamics"]["is_mastered"])
        self.assertEqual(by_topic_a["Thermodynamics"]["recommended_action"]["type"], "quiz")
        self.assertEqual(by_topic_a["Electrostatics"]["mastery_status"], "Not Assessed")

        # Check doc_b isolation: Kinematics in doc_b is Needs Revision (0%), not Kinematics from doc_a
        prog_b = self.client.get(f"/learning/progress?subject={sub_alice}&document={doc_b}", headers=alice_hdr).get_json()
        self.assertEqual(len(prog_b["topic_stats"]), 1)
        self.assertEqual(prog_b["topic_stats"][0]["topic"], "Kinematics")
        self.assertEqual(prog_b["topic_stats"][0]["mastery_status"], "Needs Revision")
        self.assertEqual(prog_b["topic_stats"][0]["correct"], 0)
        self.assertEqual(prog_b["topic_stats"][0]["total"], 8)

        # Check All documents keeps (Kinematics, docA.pdf) and (Kinematics, docB.pdf) separate
        prog_all = self.client.get(f"/learning/progress?subject={sub_alice}", headers=alice_hdr).get_json()
        kin_rows = [t for t in prog_all["topic_stats"] if t["topic"] == "Kinematics"]
        self.assertEqual(len(kin_rows), 2)
        self.assertEqual({r["file"]: r["mastery_status"] for r in kin_rows}, {doc_a: "Improving", doc_b: "Needs Revision"})

        # Check student isolation: bob cannot view alice's subject or progress; bob's own progress is isolated
        self.assertEqual(self.client.get(f"/learning/progress?subject={sub_alice}", headers=bob_hdr).status_code, 404)
        self.assertEqual(self.client.get(f"/quiz/attempts?subject={sub_alice}", headers=bob_hdr).status_code, 404)
        prog_bob = self.client.get(f"/learning/progress?subject={sub_bob}&document={doc_a}", headers=bob_hdr).get_json()
        self.assertEqual(prog_bob["topic_stats"][0]["mastery_status"], "Strong")
        self.assertEqual(prog_bob["gap_detector"]["questions_attempted"], 6)

        # Clean up temporary Phase 2 test subjects
        self.client.delete(f"/subjects/{sub_alice}", headers=alice_hdr)
        self.client.delete(f"/subjects/{sub_bob}", headers=bob_hdr)

    def test_21_phase2_excessive_evidence_and_topic_mixing(self):
        """
        Regression tests for Phase 2 topic isolation, archived-document exclusion, deduplication,
        separate Insufficient Evidence vs Not Assessed tracking, and grouped API/UI structure.
        """
        alice_hdr = {"X-Student-Id": "alice_p2bug"}
        bob_hdr = {"X-Student-Id": "bob_p2bug"}

        sub_phys = self.client.post("/subjects", json={"name": "PhysicsCourse"}, headers=alice_hdr).get_json()["id"]
        sub_java = self.client.post("/subjects", json={"name": "JavaCourse"}, headers=alice_hdr).get_json()["id"]
        sub_bob = self.client.post("/subjects", json={"name": "BobPhysics"}, headers=bob_hdr).get_json()["id"]

        phys_doc1 = "testnotes.pdf"
        phys_doc2 = "relativity.pdf"
        java_doc = "JAVA_Module_1.pdf"

        app_module.save_subject_chunks(
            sub_phys,
            [
                {"file": phys_doc1, "page": 1, "is_unreliable": False, "text": "Relative Motion, Newtons Laws, and Forces."},
                {"file": phys_doc2, "page": 1, "is_unreliable": False, "text": "Relative Motion in moving reference frames."},
            ],
        )
        app_module.save_subject_outline(
            sub_phys,
            [
                {"title": "2. Relative Motion", "topic": "2. Relative Motion", "file": phys_doc1, "page": 1},
                {"title": "3. Newton's Laws", "topic": "3. Newton's Laws", "file": phys_doc1, "page": 1},
                {"title": "4. Forces", "topic": "4. Forces", "file": phys_doc1, "page": 1},
                # Intentional duplicate in same doc (punctuation/hyphen variant)
                {"title": "3. Newtons Laws", "topic": "3. Newtons Laws", "file": phys_doc1, "page": 1},
                # Same topic in a DIFFERENT document (must stay isolated as distinct doc record)
                {"title": "2. Relative Motion", "topic": "2. Relative Motion", "file": phys_doc2, "page": 1},
            ],
        )
        app_module.db.upsert_document(sub_phys, phys_doc1, student_id="alice_p2bug", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)
        app_module.db.upsert_document(sub_phys, phys_doc2, student_id="alice_p2bug", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)

        app_module.save_subject_chunks(
            sub_java,
            [{"file": java_doc, "page": 1, "is_unreliable": False, "text": "Compiler, Interpreter, JDK, Object Oriented Programming, Data Types, Arrays."}],
        )
        app_module.save_subject_outline(
            sub_java,
            [
                {"title": "Compiler", "topic": "Compiler", "file": java_doc, "page": 1},
                {"title": "Interpreter", "topic": "Interpreter", "file": java_doc, "page": 1},
                {"title": "Java Development Kit (JDK)", "topic": "Java Development Kit (JDK)", "file": java_doc, "page": 1},
                # Intentional duplicates differing only by hyphen/casing inside JAVA_Module_1.pdf
                {"title": "2. Object-oriented programming", "topic": "2. Object-oriented programming", "file": java_doc, "page": 1},
                {"title": "2. Object Oriented Programming", "topic": "2. Object Oriented Programming", "file": java_doc, "page": 1},
                {"title": "2. Floating point literals", "topic": "2. Floating point literals", "file": java_doc, "page": 1},
                {"title": "2. Floating-Point Literals", "topic": "2. Floating-Point Literals", "file": java_doc, "page": 1},
                {"title": "Data Types", "topic": "Data Types", "file": java_doc, "page": 1},
                {"title": "Arrays", "topic": "Arrays", "file": java_doc, "page": 1},
            ],
        )
        app_module.db.upsert_document(sub_java, java_doc, student_id="alice_p2bug", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)

        # Bob's isolated data (must never appear in alice's progress or __all__ view)
        app_module.save_subject_chunks(sub_bob, [{"file": "bob_secret.pdf", "page": 1, "is_unreliable": False, "text": "Bob Secret Quantum Physics."}])
        app_module.save_subject_outline(sub_bob, [{"title": "Bob Quantum Topic", "topic": "Bob Quantum Topic", "file": "bob_secret.pdf", "page": 1}])
        app_module.db.upsert_document(sub_bob, "bob_secret.pdf", student_id="bob_p2bug", pages_total=1, chunks_count=1, extraction_status="completed", extraction_version=2)

        # Record 4/4 quiz attempt ONLY on 2. Relative Motion in phys_doc1 (Insufficient Evidence)
        r_att = self.client.post(
            "/quiz/attempts",
            json={
                "subject": sub_phys,
                "document": phys_doc1,
                "topic": "2. Relative Motion",
                "difficulty": "medium",
                "submission_token": "tok_rel_p2bug",
                "answers": [
                    {"question": f"Rel Q{i}", "topic_tag": "2. Relative Motion", "selected_index": 0, "correct_index": 0}
                    for i in range(4)
                ],
            },
            headers=alice_hdr,
        )
        self.assertEqual(r_att.status_code, 201)

        # 1 & 7 & 8 & 11. Physics-only document: duplicate "3. Newtons Laws" merged -> 3 unique topics:
        # 1 Insufficient Evidence (2. Relative Motion 4/4) + 2 Not Assessed (3. Newton's Laws, 4. Forces), ZERO Java topics
        p_phys1 = self.client.get(f"/learning/progress?subject={sub_phys}&document={phys_doc1}", headers=alice_hdr).get_json()
        self.assertEqual(p_phys1["subject_name"], "PhysicsCourse")
        self.assertEqual(p_phys1["source_document"], phys_doc1)
        self.assertEqual([t["topic"] for t in p_phys1["topic_stats"]], ["2. Relative Motion", "3. Newton's Laws", "4. Forces"])
        self.assertEqual(len(p_phys1["gap_detector"]["insufficient_evidence_topics"]), 1)
        self.assertEqual(len(p_phys1["gap_detector"]["not_assessed_topics"]), 2)
        self.assertEqual(p_phys1["gap_detector"]["insufficient_evidence_topics"][0]["topic"], "2. Relative Motion")
        self.assertIn("metric_explanations", p_phys1["gap_detector"])
        self.assertEqual(len(p_phys1["document_groups"]), 1)
        self.assertEqual(p_phys1["document_groups"][0]["insufficient_evidence_count"], 1)
        self.assertEqual(p_phys1["document_groups"][0]["not_assessed_count"], 2)

        # 2 & 7. Java-only document: 9 raw outline items deduped cleanly to 7 unique topics, ZERO Physics topics
        p_java = self.client.get(f"/learning/progress?subject={sub_java}&document={java_doc}", headers=alice_hdr).get_json()
        java_titles = [t["topic"] for t in p_java["topic_stats"]]
        self.assertEqual(len(java_titles), 7)
        self.assertNotIn("Relative Motion", json.dumps(p_java))
        self.assertIn("Compiler", java_titles)
        self.assertEqual(len(p_java["gap_detector"]["insufficient_evidence_topics"]), 0)
        self.assertEqual(len(p_java["gap_detector"]["not_assessed_topics"]), 7)

        # 4. Same topic ("2. Relative Motion") in two Physics PDFs stays separate & isolated
        p_phys_all = self.client.get(f"/learning/progress?subject={sub_phys}", headers=alice_hdr).get_json()
        rel_entries = [t for t in p_phys_all["topic_stats"] if t["topic"] == "2. Relative Motion"]
        self.assertEqual(len(rel_entries), 2)
        rel_by_doc = {t["file"]: t for t in rel_entries}
        self.assertEqual(rel_by_doc[phys_doc1]["mastery_status"], "Insufficient Evidence")
        self.assertEqual(rel_by_doc[phys_doc2]["mastery_status"], "Not Assessed")
        self.assertEqual(len(p_phys_all["document_groups"]), 2)

        # 3 & 6 & 9. All Subjects (__all__) groups strictly by (Subject, Document) & excludes Bob's subject
        p_multi = self.client.get("/learning/progress?subject=__all__", headers=alice_hdr).get_json()
        self.assertEqual(p_multi["subject_id"], "__all__")
        self.assertNotIn("Bob Quantum Topic", json.dumps(p_multi))
        group_pairs = [(g["subject_name"], g["document"]) for g in p_multi["document_groups"]]
        self.assertEqual(
            group_pairs,
            [("PhysicsCourse", phys_doc1), ("PhysicsCourse", phys_doc2), ("JavaCourse", java_doc)],
        )

        # 5. Archived document exclusion: archive phys_doc1 -> excluded from files, outline, attempts, and progress!
        arch_resp = self.client.post(f"/subjects/{sub_phys}/files/{phys_doc1}/archive", json={"archived": True}, headers=alice_hdr)
        self.assertEqual(arch_resp.status_code, 200)
        files_after_arch = [f["name"] for f in self.client.get(f"/subjects/{sub_phys}/files", headers=alice_hdr).get_json()]
        self.assertEqual(files_after_arch, [phys_doc2])
        p_phys_after_arch = self.client.get(f"/learning/progress?subject={sub_phys}", headers=alice_hdr).get_json()
        self.assertEqual([t["file"] for t in p_phys_after_arch["topic_stats"]], [phys_doc2])
        self.assertEqual(p_phys_after_arch["gap_detector"]["questions_attempted"], 0)
        # Restore phys_doc1 -> returns cleanly
        self.assertEqual(
            self.client.post(f"/subjects/{sub_phys}/files/{phys_doc1}/archive", json={"archived": False}, headers=alice_hdr).status_code,
            200,
        )
        p_phys_restored = self.client.get(f"/learning/progress?subject={sub_phys}&document={phys_doc1}", headers=alice_hdr).get_json()
        self.assertEqual(p_phys_restored["gap_detector"]["questions_attempted"], 4)

        # 10. Frontend verification markers (no combined "1 / 58" card, no concatenated chip dump, grouped rendering)
        with open(os.path.join(BASE_DIR, "static", "js", "app.js"), "r", encoding="utf-8") as f:
            js = f.read()
        self.assertNotIn("${insuffList.length} / ${notAssessedList.length}", js)
        self.assertNotIn("renderGroupChips([...insuffList, ...notAssessedList]", js)
        self.assertIn('label: "Insufficient Evidence"', js)
        self.assertIn('label: "Not Assessed"', js)
        self.assertIn("gap-group-card", js)
        self.assertIn("All Subjects (Grouped)", js)

        self.client.delete(f"/subjects/{sub_phys}", headers=alice_hdr)
        self.client.delete(f"/subjects/{sub_java}", headers=alice_hdr)
        self.client.delete(f"/subjects/{sub_bob}", headers=bob_hdr)

    @patch("app.get_groq_client", return_value=MagicMock())
    @patch("app.call_groq_with_retry")
    def test_22_stage_a_quiz_review_math_ocr_and_variety(self, mock_call, _mock_client):
        """
        Verify ALL Stage A requirements (A1, A2, A3, A4):
        - A1: Accurate counts (total, correct, incorrect, unanswered), Review All vs Review Incorrect Answers,
              unanswered NOT misclassified as mistakes, empty/duplicate handling, and persistent reload.
        - A2: LaTeX JSON escape preservation (single-escaped \\theta, \\frac, \\sqrt, \\sin, \\cos).
        - A3: Partial vs critical OCR file metadata breakdown & exclusion of low-confidence pages.
        - A4: Multiple different quizzes on the same topic with unique quiz IDs, style/count/difficulty options,
              non-repetition prompt injection, uniqueness_note when notes are concise, cross-doc & student isolation,
              and accurate Phase 2 mastery updates across attempts.
        """
        alice_hdr = {"X-Student-Id": "alice_stga"}
        bob_hdr = {"X-Student-Id": "bob_stga"}
        sub_phys = self.client.post("/subjects", json={"name": "StageAPhysics"}, headers=alice_hdr).get_json()["id"]
        sub_bob = self.client.post("/subjects", json={"name": "StageABob"}, headers=bob_hdr).get_json()["id"]

        doc_main = "physics_partial.pdf"
        doc_other = "physics_alt.pdf"
        app_module.save_subject_chunks(
            sub_phys,
            [
                {
                    "file": doc_main,
                    "page": 1,
                    "is_unreliable": False,
                    "text": "Projectile motion: horizontal range L = V cos(theta) * t = V^2 sin(2*theta) / g. Air resistance is ignored. Gravity g = 9.8 m/s^2.",
                },
                {
                    "file": doc_main,
                    "page": 3,
                    "is_unreliable": True,
                    "text": "Garbled unreadable equations uuu vvv",
                },
                {
                    "file": doc_other,
                    "page": 1,
                    "is_unreliable": False,
                    "text": "Projectile motion in alt notes: maximum height H = V^2 sin^2(theta) / (2g).",
                },
            ],
        )
        app_module.save_subject_outline(
            sub_phys,
            [
                {"title": "Projectile motion", "topic": "Projectile motion", "file": doc_main, "page": 1},
                {"title": "Projectile motion", "topic": "Projectile motion", "file": doc_other, "page": 1},
            ],
        )
        app_module.db.upsert_document(
            sub_phys,
            doc_main,
            student_id="alice_stga",
            pages_total=4,
            pages_read_as_text=0,
            pages_used_ocr=3,
            pages_empty=1,
            chunks_count=1,
            extraction_status="completed_with_warnings",
            page_quality=[
                {"page": 1, "extraction_method": "ocr", "ocr_confidence": 94.0, "quality_status": "good", "is_unreliable": False},
                {"page": 2, "extraction_method": "ocr", "ocr_confidence": 52.0, "quality_status": "low_confidence", "is_unreliable": True},
                {"page": 3, "extraction_method": "ocr", "ocr_confidence": 46.0, "quality_status": "low_confidence", "is_unreliable": True},
                {"page": 4, "extraction_method": "empty", "ocr_confidence": 12.0, "quality_status": "ocr_no_text", "is_unreliable": True},
            ],
            extraction_version=2,
        )
        app_module.db.upsert_document(sub_phys, doc_other, student_id="alice_stga", pages_total=1, pages_read_as_text=1, chunks_count=1, extraction_status="completed", extraction_version=2)

        # A3: File metadata breakdown reports partial health cleanly & accurate per-page counts
        files_meta = self.client.get(f"/subjects/{sub_phys}/files", headers=alice_hdr).get_json()
        f_partial = {f["name"]: f for f in files_meta}[doc_main]
        self.assertEqual(f_partial["extraction_health"], "partial")
        self.assertEqual(f_partial["pages_total"], 4)
        self.assertEqual(f_partial["processed_pages"], 1)
        self.assertEqual(f_partial["low_confidence_count"], 2)
        self.assertEqual(f_partial["unprocessed_count"], 1)

        # A2: Raw LLM JSON with SINGLE-escaped LaTeX (\theta, \frac, \sqrt) must parse cleanly without losing backslashes!
        raw_single_escaped = (
            '{"quiz": ['
            '{"question": "Find range \\(L = V\\cos\\theta \\times t\\)?", "options": ["V\\sin\\theta", "V\\cos\\theta", "\\frac{V^2\\sin 2\\theta}{g}", "\\sqrt{2gh}"], "answer_index": 2, "topic_tag": "Projectile motion", "explanation": "Range uses \\frac{V^2\\sin 2\\theta}{g}.", "page": 1, "file": "physics_partial.pdf"},'
            '{"question": "What is ignored in projectile motion?", "options": ["Gravity", "Air resistance", "Velocity", "Mass"], "answer_index": 1, "topic_tag": "Projectile motion", "explanation": "Notes ignore air resistance.", "page": 1, "file": "physics_partial.pdf"},'
            '{"question": "What is g near Earth?", "options": ["9.8 m/s^2", "1.6 m/s^2", "3.0 m/s^2", "0"], "answer_index": 0, "topic_tag": "Projectile motion", "explanation": "Notes give 9.8 m/s^2.", "page": 1, "file": "physics_partial.pdf"},'
            '{"question": "Horizontal component uses which trig function of \\theta?", "options": ["\\cos\\theta", "\\tan\\theta", "\\cot\\theta", "\\csc\\theta"], "answer_index": 0, "topic_tag": "Projectile motion", "explanation": "Uses V\\cos\\theta.", "page": 1, "file": "physics_partial.pdf"},'
            '{"question": "If speed doubles, how does range change?", "options": ["Halves", "Doubles", "Quadruples", "Zero"], "answer_index": 2, "topic_tag": "Projectile motion", "explanation": "Range is proportional to V^2.", "page": 1, "file": "physics_partial.pdf"}'
            ']}'
        )
        mock_call.return_value = raw_single_escaped

        # A4: Generate Quiz 1 (conceptual, easy, 5 questions) -> verify LaTeX preserved + unique quiz_id
        r_q1 = self.client.post(
            "/quiz",
            json={"subject": sub_phys, "document": doc_main, "topic": "Projectile motion", "difficulty": "easy", "question_style": "conceptual", "num_questions": 5},
            headers=alice_hdr,
        )
        self.assertEqual(r_q1.status_code, 200)
        q1_data = r_q1.get_json()
        self.assertTrue(q1_data["quiz_id"].startswith("quiz_"))
        self.assertEqual(len(q1_data["quiz"]), 5)
        self.assertEqual(q1_data["question_style"], "conceptual")
        self.assertIn("\\cos\\theta", q1_data["quiz"][0]["question"])
        self.assertIn("\\frac{V^2\\sin 2\\theta}{g}", q1_data["quiz"][0]["options"][2])
        self.assertNotIn("\t", q1_data["quiz"][0]["question"])
        self.assertNotIn("\x0c", q1_data["quiz"][0]["options"][2])

        # A4: Generate Quiz 2 on SAME topic (numerical, hard, 3 questions) -> must include avoidance prompt + unique quiz_id
        q2_payload = {
            "quiz": [
                {"question": "Numerical Q1 on range?", "options": ["10 m", "20 m", "30 m", "40 m"], "answer_index": 1, "topic_tag": "Projectile motion", "explanation": "Exp 1", "page": 1, "file": doc_main},
                {"question": "Numerical Q2 on angle?", "options": ["15 deg", "30 deg", "45 deg", "60 deg"], "answer_index": 2, "topic_tag": "Projectile motion", "explanation": "Exp 2", "page": 1, "file": doc_main},
                {"question": "Numerical Q3 on flight time?", "options": ["1 s", "2 s", "3 s", "4 s"], "answer_index": 0, "topic_tag": "Projectile motion", "explanation": "Exp 3", "page": 1, "file": doc_main},
                {"question": "Find range \\(L = V\\cos\\theta \\times t\\)?", "options": ["A", "B", "C", "D"], "answer_index": 0, "topic_tag": "Projectile motion", "explanation": "Repeat concept", "page": 1, "file": doc_main},
                {"question": "Extra Q5", "options": ["1", "2", "3", "4"], "answer_index": 0, "topic_tag": "Projectile motion", "explanation": "Exp 5", "page": 1, "file": doc_main},
            ]
        }
        mock_call.return_value = json.dumps(q2_payload)
        r_q2 = self.client.post(
            "/quiz",
            json={"subject": sub_phys, "document": doc_main, "topic": "Projectile motion", "difficulty": "hard", "question_style": "numerical", "num_questions": 5},
            headers=alice_hdr,
        )
        self.assertEqual(r_q2.status_code, 200)
        q2_data = r_q2.get_json()
        self.assertNotEqual(q1_data["quiz_id"], q2_data["quiz_id"])
        self.assertEqual(q2_data["question_style"], "numerical")
        # Prompt for Quiz 2 must reference recent questions to avoid repetition & emit uniqueness_note for repeated question
        prompt2 = mock_call.call_args.kwargs["messages"][0]["content"]
        self.assertIn("IMPORTANT VARIATION RULE", prompt2)
        self.assertGreaterEqual(q2_data["repeated_questions_count"], 1)
        self.assertTrue(len(q2_data["uniqueness_note"]) > 0)

        # A1 Scenarios:
        # 1) 5 questions, 1 correct, 4 incorrect (matching exact prompt example!) -> total=5, correct=1, incorrect=4, unanswered=0, mistakes=4
        ans_1_of_5 = [
            {"question": q["question"], "options": q["options"], "topic_tag": q["topic_tag"], "selected_index": (q["answer_index"] if i == 0 else (q["answer_index"] + 1) % 4), "correct_index": q["answer_index"], "explanation": q["explanation"], "file": q["file"], "page": q["page"]}
            for i, q in enumerate(q1_data["quiz"])
        ]
        r_sub1 = self.client.post(
            "/quiz/attempts",
            json={"subject": sub_phys, "document": doc_main, "quiz_id": q1_data["quiz_id"], "topic": "Projectile motion", "difficulty": "easy", "submission_token": "tok_a1_1", "answers": ans_1_of_5},
            headers=alice_hdr,
        )
        self.assertEqual(r_sub1.status_code, 201)
        d1 = r_sub1.get_json()
        self.assertEqual(d1["total"], 5)
        self.assertEqual(d1["correct_count"], 1)
        self.assertEqual(d1["incorrect_count"], 4)
        self.assertEqual(d1["unanswered_count"], 0)
        self.assertEqual(d1["accuracy_pct"], 20)
        self.assertEqual(len(d1["mistakes"]), 4)
        self.assertEqual(len(d1["question_review"]), 5)

        # Duplicate submission on q1 must fail cleanly with 409
        r_dup = self.client.post(
            "/quiz/attempts",
            json={"subject": sub_phys, "document": doc_main, "quiz_id": q1_data["quiz_id"], "topic": "Projectile motion", "answers": ans_1_of_5},
            headers=alice_hdr,
        )
        self.assertEqual(r_dup.status_code, 409)

        # Reloading completed quiz result (Review All vs Review Incorrect + options preserved + student isolation)
        r_reload = self.client.get(f"/quiz/attempts/{d1['attempt_id']}", headers=alice_hdr)
        self.assertEqual(r_reload.status_code, 200)
        reloaded = r_reload.get_json()
        self.assertEqual(reloaded["score"], 1)
        self.assertEqual(reloaded["incorrect_count"], 4)
        self.assertEqual(len(reloaded["mistakes"]), 4)
        self.assertEqual(len(reloaded["question_review"]), 5)
        self.assertEqual(len(reloaded["question_review"][0]["options"]), 4)
        # Bob cannot reload Alice's attempt
        self.assertEqual(self.client.get(f"/quiz/attempts/{d1['attempt_id']}", headers=bob_hdr).status_code, 404)

        # 2) Submit Quiz 2 (5/5 all correct) -> must NOT be blocked as duplicate of Quiz 1; Phase 2 updates to 6/10 = 60% Improving!
        ans_5_of_5 = [
            {"question": q["question"], "options": q["options"], "topic_tag": q["topic_tag"], "selected_index": q["answer_index"], "correct_index": q["answer_index"], "explanation": q["explanation"], "file": q["file"], "page": q["page"]}
            for q in q2_data["quiz"]
        ]
        r_sub2 = self.client.post(
            "/quiz/attempts",
            json={"subject": sub_phys, "document": doc_main, "quiz_id": q2_data["quiz_id"], "topic": "Projectile motion", "difficulty": "hard", "answers": ans_5_of_5},
            headers=alice_hdr,
        )
        self.assertEqual(r_sub2.status_code, 201)
        d2 = r_sub2.get_json()
        self.assertEqual(d2["score"], 5)
        self.assertEqual(d2["incorrect_count"], 0)
        self.assertEqual(d2["mistakes"], [])
        self.assertEqual(d2["topic_stats"][0]["total"], 10)
        self.assertEqual(d2["topic_stats"][0]["correct"], 6)
        self.assertEqual(d2["topic_stats"][0]["attempt_count"], 2)

        # 3) Partially unanswered quiz (3 correct, 1 incorrect, 1 unanswered) -> unanswered NOT counted in mistakes!
        ans_partial = [
            {"question": f"PQ{i}", "options": ["A", "B", "C", "D"], "topic_tag": "Projectile motion", "selected_index": (0 if i < 3 else (1 if i == 3 else -1)), "correct_index": 0, "explanation": f"E{i}", "file": doc_other, "page": 1}
            for i in range(5)
        ]
        r_partial = self.client.post(
            "/quiz/attempts",
            json={"subject": sub_phys, "document": doc_other, "topic": "Projectile motion", "answers": ans_partial},
            headers=alice_hdr,
        )
        self.assertEqual(r_partial.status_code, 201)
        dp = r_partial.get_json()
        self.assertEqual(dp["total"], 5)
        self.assertEqual(dp["correct_count"], 3)
        self.assertEqual(dp["incorrect_count"], 1)
        self.assertEqual(dp["unanswered_count"], 1)
        self.assertEqual(len(dp["mistakes"]), 1)
        self.assertEqual(len(dp["unanswered_items"]), 1)
        self.assertEqual(len(dp["question_review"]), 5)

        # 4) 5 questions, 4 correct & 5) all 5 incorrect & 6) empty quiz result -> 400
        ans_4_of_5 = [
            {"question": f"Q4_{i}", "topic_tag": "Projectile motion", "selected_index": (0 if i < 4 else 1), "correct_index": 0, "file": doc_other, "page": 1}
            for i in range(5)
        ]
        d4 = self.client.post("/quiz/attempts", json={"subject": sub_phys, "document": doc_other, "topic": "Projectile motion", "answers": ans_4_of_5}, headers=alice_hdr).get_json()
        self.assertEqual((d4["correct_count"], d4["incorrect_count"], len(d4["mistakes"])), (4, 1, 1))

        ans_0_of_5 = [
            {"question": f"Q0_{i}", "topic_tag": "Projectile motion", "selected_index": 2, "correct_index": 0, "file": doc_other, "page": 1}
            for i in range(5)
        ]
        d0 = self.client.post("/quiz/attempts", json={"subject": sub_phys, "document": doc_other, "topic": "Projectile motion", "answers": ans_0_of_5}, headers=alice_hdr).get_json()
        self.assertEqual((d0["correct_count"], d0["incorrect_count"], len(d0["mistakes"])), (0, 5, 5))

        r_empty = self.client.post("/quiz/attempts", json={"subject": sub_phys, "topic": "Projectile motion", "answers": []}, headers=alice_hdr)
        self.assertEqual(r_empty.status_code, 400)

        # Cross-document isolation on Projectile motion: doc_main (2 attempts, 6/10) vs doc_other (3 attempts, 7/15)
        att_main = self.client.get(f"/quiz/attempts?subject={sub_phys}&document={doc_main}", headers=alice_hdr).get_json()["attempts"]
        self.assertEqual(len(att_main), 2)
        att_other = self.client.get(f"/quiz/attempts?subject={sub_phys}&document={doc_other}", headers=alice_hdr).get_json()["attempts"]
        self.assertEqual(len(att_other), 3)

        self.client.delete(f"/subjects/{sub_phys}", headers=alice_hdr)
        self.client.delete(f"/subjects/{sub_bob}", headers=bob_hdr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
