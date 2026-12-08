"""
Phase 4.3.2 Verification Suite — Safe History Management & Transactional Data Deletion
for Quiz History and Study Planner History (Tests A through P).
"""

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import app as app_module
import db


def _node_eval(js_snippet: str) -> str:
    node_bin = shutil.which("node")
    if not node_bin:
        raise unittest.SkipTest("Node.js not available for frontend verification")
    proc = subprocess.run(
        [node_bin, "-e", js_snippet],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Node eval failed ({proc.returncode}):\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
    return proc.stdout


class TestPhase432HistoryDeletion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_phase4_3_2.db")
        app_module.DATA_DIR = cls.tmp_dir.name
        app_module.SUBJECTS_DIR = os.path.join(cls.tmp_dir.name, "subjects")
        app_module.METADATA_FILE = os.path.join(cls.tmp_dir.name, "metadata.json")
        os.makedirs(app_module.SUBJECTS_DIR, exist_ok=True)
        db.init_db(db.DB_PATH)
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
            existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for tbl in (
                "chat_messages", "conversations", "study_tasks", "study_plans",
                "question_attempts", "quiz_attempts", "quizzes",
                "flashcard_reviews", "flashcard_decks",
                "topics", "chunks", "documents", "topic_study_events",
                "subjects", "student_profiles", "students",
            ):
                if tbl in existing:
                    conn.execute(f"DELETE FROM {tbl}")
        if os.path.exists(app_module.METADATA_FILE):
            os.remove(app_module.METADATA_FILE)
        for fn in os.listdir(app_module.SUBJECTS_DIR):
            os.remove(os.path.join(app_module.SUBJECTS_DIR, fn))

        db.ensure_student("stu_a", "Student A")
        db.ensure_student("stu_b", "Student B")
        self.hdr_a = {"X-Student-Id": "stu_a"}
        self.hdr_b = {"X-Student-Id": "stu_b"}

        r_a = self.client.post("/subjects", json={"name": "Physics & Java"}, headers=self.hdr_a)
        self.assertEqual(r_a.status_code, 201)
        self.sub_a = r_a.get_json()["id"]

        r_a2 = self.client.post("/subjects", json={"name": "Operating Systems"}, headers=self.hdr_a)
        self.assertEqual(r_a2.status_code, 201)
        self.sub_a2 = r_a2.get_json()["id"]

        r_b = self.client.post("/subjects", json={"name": "Student B Subject"}, headers=self.hdr_b)
        self.assertEqual(r_b.status_code, 201)
        self.sub_b = r_b.get_json()["id"]

        self._seed_subject_notes(self.sub_a, "testnotes.pdf", "Newton's Laws", "stu_a")
        self._seed_subject_notes(self.sub_a, "JAVA_Module_1.pdf", "Inheritance", "stu_a")
        self._seed_subject_notes(self.sub_a2, "os_notes.pdf", "Process Scheduling", "stu_a")

        db.upsert_student_learning_profile(
            "stu_a",
            {
                "education_level": "Undergraduate",
                "course_or_class": "BTech CS",
                "preferred_explanation_style": "Step-by-step",
                "daily_study_hours": 3.0,
            },
        )

    def _seed_subject_notes(self, sub_id: str, filename: str, topic_title: str, student_id: str):
        db.upsert_document(
            sub_id,
            filename,
            pages_total=1,
            pages_read_as_text=1,
            pages_used_ocr=0,
            chunks_count=1,
            student_id=student_id,
            page_quality=[{
                "page": 1, "ocr_confidence": 99.0, "quality_status": "good",
                "is_unreliable": False, "extraction_method": "native_text", "reason": "",
            }],
            extraction_version=app_module.CURRENT_EXTRACTION_VERSION,
        )
        existing_chunks = app_module.get_subject_chunks(sub_id)
        existing_outline = app_module.get_subject_outline(sub_id)
        existing_chunks.append({
            "id": f"{sub_id}_{filename}_1",
            "file": filename,
            "page": 1,
            "ocr_confidence": 99.0,
            "is_unreliable": False,
            "extraction_method": "native_text",
            "text": f"{topic_title}: Core definitions and key examples for study.",
        })
        existing_outline.append({"title": topic_title, "topic": topic_title, "file": filename, "page": 1})
        app_module.save_subject_chunks(sub_id, existing_chunks)
        app_module.save_subject_outline(sub_id, existing_outline)

    def _submit_quiz_attempt(self, sub_id: str, doc: str, topic: str, correct_flags, headers=None, diff="medium"):
        answers = []
        for idx, is_corr in enumerate(correct_flags):
            answers.append({
                "question_id": f"{topic}_{idx}",
                "question": f"{topic} Question {idx + 1}?",
                "options": ["Option A", "Option B", "Option C", "Option D"],
                "selected_index": 0 if is_corr else 1,
                "correct_index": 0,
                "topic_tag": topic,
                "explanation": "Explained in notes.",
                "file": doc,
                "page": 1,
            })
        res = self.client.post(
            "/quiz/attempts",
            headers=headers or self.hdr_a,
            json={
                "subject": sub_id,
                "document": doc,
                "topic": topic,
                "difficulty": diff,
                "answers": answers,
            },
        )
        self.assertEqual(res.status_code, 201)
        return res.get_json()

    def _create_plan(self, sub_id: str, topic: str, status_complete_first: bool = False):
        draft = self.client.post(
            "/plan",
            headers=self.hdr_a,
            json={"subject": sub_id, "adaptive": True, "days": 2, "hours_per_day": 2},
        )
        self.assertEqual(draft.status_code, 200)
        d_json = draft.get_json()
        app_res = self.client.post(
            "/study-plan/approve",
            headers=self.hdr_a,
            json={"subject": sub_id, **d_json},
        )
        self.assertEqual(app_res.status_code, 201)
        plan = app_res.get_json()["plan"]
        if status_complete_first and plan["tasks"]:
            tid = plan["tasks"][0]["id"]
            self.client.post("/study-plan/task", headers=self.hdr_a, json={"task_id": tid, "status": "completed"})
        return plan

    # A. Delete one quiz attempt
    def test_a_delete_one_quiz_attempt(self):
        att1 = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, True, False])
        att2 = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, True, True])

        res = self.client.delete(f"/quiz/attempts/{att1['attempt_id']}", headers=self.hdr_a)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["deleted"])
        self.assertEqual(data["deleted_questions_count"], 3)
        self.assertEqual([a["id"] for a in data["attempts"]], [att2["attempt_id"]])

        # Deleted attempt cannot be fetched and child question_attempts are gone
        self.assertEqual(self.client.get(f"/quiz/attempts/{att1['attempt_id']}", headers=self.hdr_a).status_code, 404)
        with db.get_conn() as conn:
            rem_q = conn.execute("SELECT COUNT(*) FROM question_attempts WHERE attempt_id = ?", (att1["attempt_id"],)).fetchone()[0]
            self.assertEqual(rem_q, 0)

    # B. Delete all quiz attempts
    def test_b_clear_all_quiz_attempts_requires_confirmation(self):
        self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, False, True])
        self._submit_quiz_attempt(self.sub_a, "JAVA_Module_1.pdf", "Inheritance", [True, True, True])

        # Without confirm=true must reject with 400
        no_conf = self.client.post("/quiz/attempts/clear", headers=self.hdr_a, json={"subject": self.sub_a})
        self.assertEqual(no_conf.status_code, 400)
        self.assertEqual(len(db.get_quiz_attempts(self.sub_a, student_id="stu_a")), 2)

        ok_conf = self.client.post("/quiz/attempts/clear", headers=self.hdr_a, json={"subject": self.sub_a, "confirm": True})
        self.assertEqual(ok_conf.status_code, 200)
        body = ok_conf.get_json()
        self.assertTrue(body["deleted"])
        self.assertEqual(body["deleted_attempts"], 2)
        self.assertEqual(body["deleted_questions"], 6)
        self.assertEqual(body["attempts"], [])

    # C. Deleting an attempt recalculates topic mastery cleanly (and preserves Not Assessed vs Insufficient Evidence)
    def test_c_delete_attempt_recalculates_topic_mastery_and_distinction(self):
        # 1st attempt: 3/3 right -> Insufficient Evidence (only 1 attempt)
        # 2nd attempt: 0/3 right -> triggers low accuracy ("Needs Revision")
        att_good = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, True, True])
        att_bad = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [False, False, False])

        prog_before = self.client.get(f"/learning/progress?subject={self.sub_a}&document=testnotes.pdf", headers=self.hdr_a).get_json()
        nl_before = next(t for t in prog_before["topic_stats"] if t["topic"] == "Newton's Laws")
        self.assertEqual(nl_before["mastery_status"], "Needs Revision")
        self.assertEqual(nl_before["attempt_count"], 2)

        # Delete the failing attempt -> should recalculate back cleanly to "Insufficient Evidence" (1 attempt of 3/3)
        del1 = self.client.delete(f"/quiz/attempts/{att_bad['attempt_id']}?document=testnotes.pdf", headers=self.hdr_a).get_json()
        nl_mid = next(t for t in del1["topic_stats"] if t["topic"] == "Newton's Laws")
        self.assertEqual(nl_mid["mastery_status"], "Insufficient Evidence")
        self.assertEqual(nl_mid["attempt_count"], 1)
        self.assertEqual(nl_mid["accuracy_pct"], 100)

        # Delete the remaining attempt -> must revert cleanly to "Not Assessed" (not Insufficient Evidence!)
        del2 = self.client.delete(f"/quiz/attempts/{att_good['attempt_id']}?document=testnotes.pdf", headers=self.hdr_a).get_json()
        nl_after = next(t for t in del2["topic_stats"] if t["topic"] == "Newton's Laws")
        self.assertEqual(nl_after["mastery_status"], "Not Assessed")
        self.assertEqual(nl_after["total"], 0)
        self.assertEqual(del2["progress"]["summary_counts"]["assessed"], 0)

    # D. Remaining quiz evidence is preserved (other docs & other subjects untouched)
    def test_d_remaining_quiz_evidence_preserved_across_docs_and_subjects(self):
        att_phys = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [False, True, True])
        att_java = self._submit_quiz_attempt(self.sub_a, "JAVA_Module_1.pdf", "Inheritance", [True, True, True])
        att_os = self._submit_quiz_attempt(self.sub_a2, "os_notes.pdf", "Process Scheduling", [True, True, False])

        self.client.delete(f"/quiz/attempts/{att_phys['attempt_id']}", headers=self.hdr_a)
        rem_a = db.get_quiz_attempts(self.sub_a, student_id="stu_a")
        rem_a2 = db.get_quiz_attempts(self.sub_a2, student_id="stu_a")
        self.assertEqual([a["id"] for a in rem_a], [att_java["attempt_id"]])
        self.assertEqual([a["id"] for a in rem_a2], [att_os["attempt_id"]])

    # E & F. Deleting quiz history does NOT delete uploaded documents or learning profile
    def test_ef_deleting_quizzes_preserves_documents_and_learning_profile(self):
        self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, True, True])
        res = self.client.post("/quiz/attempts/clear", headers=self.hdr_a, json={"subject": self.sub_a, "confirm": True})
        self.assertEqual(res.status_code, 200)

        docs = db.get_documents(self.sub_a, student_id="stu_a")
        self.assertEqual({d["filename"] for d in docs}, {"testnotes.pdf", "JAVA_Module_1.pdf"})
        self.assertGreaterEqual(len(app_module.get_subject_chunks(self.sub_a)), 2)

        prof = db.get_student_learning_profile("stu_a")
        self.assertIsNotNone(prof)
        self.assertEqual(prof["preferred_explanation_style"], "Step-by-step")
        self.assertEqual(prof["daily_study_hours"], 3.0)

    # G. Delete one archived study plan
    def test_g_delete_archived_study_plan_keeps_active_plan(self):
        plan1 = self._create_plan(self.sub_a, "Newton's Laws", status_complete_first=True)
        plan2 = self._create_plan(self.sub_a, "Inheritance", status_complete_first=False)  # Archives plan1 cleanly!

        hist = self.client.get(f"/study-plan/history?subject={self.sub_a}", headers=self.hdr_a).get_json()
        statuses = {p["id"]: p["display_status"] for p in hist["plans"]}
        self.assertEqual(statuses[plan1["id"]], "archived")
        self.assertEqual(statuses[plan2["id"]], "active")

        del_res = self.client.delete(f"/study-plan/{plan1['id']}", headers=self.hdr_a)
        self.assertEqual(del_res.status_code, 200)
        body = del_res.get_json()
        self.assertTrue(body["deleted"])
        self.assertEqual([p["id"] for p in body["plans"]], [plan2["id"]])
        self.assertEqual(body["active_plan"]["id"], plan2["id"])

    # H. Delete all planner history (preserving active unless include_active=True)
    def test_h_clear_all_planner_history_modes(self):
        plan1 = self._create_plan(self.sub_a, "Newton's Laws")
        plan2 = self._create_plan(self.sub_a, "Inheritance")  # plan1 archived, plan2 active

        # Reject missing confirm
        self.assertEqual(
            self.client.post("/study-plan/history/clear", headers=self.hdr_a, json={"subject": self.sub_a}).status_code,
            400,
        )

        # Clear historical plans while preserving active plan
        r_hist_only = self.client.post(
            "/study-plan/history/clear",
            headers=self.hdr_a,
            json={"subject": self.sub_a, "confirm": True, "include_active": False},
        )
        self.assertEqual(r_hist_only.status_code, 200)
        d1 = r_hist_only.get_json()
        self.assertEqual(d1["deleted_plans"], 1)
        self.assertIsNotNone(d1["active_plan"])
        self.assertEqual([p["id"] for p in d1["plans"]], [plan2["id"]])

        # Explicitly clear ALL plans including active
        r_all = self.client.post(
            "/study-plan/history/clear",
            headers=self.hdr_a,
            json={"subject": self.sub_a, "confirm": True, "include_active": True},
        )
        self.assertEqual(r_all.status_code, 200)
        d2 = r_all.get_json()
        self.assertEqual(d2["deleted_plans"], 1)
        self.assertIsNone(d2["active_plan"])
        self.assertEqual(d2["plans"], [])

    # I & J. Deleting study plan history does NOT delete quiz attempts, mastery evidence, profile, docs, or flashcards
    def test_ij_deleting_study_plan_preserves_quiz_mastery_profile_docs_and_flashcards(self):
        att1 = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [False, False, True])
        att2 = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [False, True, True])
        plan = self._create_plan(self.sub_a, "Newton's Laws", status_complete_first=True)
        db.upsert_flashcards(
            self.sub_a,
            "Newton's Laws",
            [{"front": "F=ma", "back": "Second Law", "file": "testnotes.pdf", "page": 1}],
            student_id="stu_a",
            source_file="testnotes.pdf",
        )

        del_p = self.client.post(
            "/study-plan/history/clear",
            headers=self.hdr_a,
            json={"subject": self.sub_a, "confirm": True, "include_active": True},
        )
        self.assertEqual(del_p.status_code, 200)
        self.assertEqual(del_p.get_json()["deleted_plans"], 1)

        # Verify quiz attempts, mastery, profile, docs, flashcards all intact
        self.assertEqual(len(db.get_quiz_attempts(self.sub_a, student_id="stu_a")), 2)
        prog = self.client.get(f"/learning/progress?subject={self.sub_a}&document=testnotes.pdf", headers=self.hdr_a).get_json()
        nl = next(t for t in prog["topic_stats"] if t["topic"] == "Newton's Laws")
        self.assertEqual(nl["attempt_count"], 2)
        self.assertNotEqual(nl["mastery_status"], "Not Assessed")
        self.assertIsNotNone(db.get_student_learning_profile("stu_a"))
        self.assertEqual(len(db.get_documents(self.sub_a, student_id="stu_a")), 2)
        self.assertEqual(db.get_flashcards_for_subject(self.sub_a, student_id="stu_a")["total"], 1)

    # K. Active-plan deletion requires explicit confirmation (409 without confirm_active=true)
    def test_k_active_plan_deletion_requires_explicit_confirmation(self):
        plan = self._create_plan(self.sub_a, "Newton's Laws")
        no_conf = self.client.delete(f"/study-plan/{plan['id']}", headers=self.hdr_a)
        self.assertEqual(no_conf.status_code, 409)
        self.assertTrue(no_conf.get_json()["requires_active_confirmation"])
        self.assertIsNotNone(db.get_active_study_plan(self.sub_a, student_id="stu_a"))

        with_conf = self.client.delete(f"/study-plan/{plan['id']}", headers=self.hdr_a, json={"confirm_active": True})
        self.assertEqual(with_conf.status_code, 200)
        self.assertTrue(with_conf.get_json()["deleted"])
        self.assertIsNone(db.get_active_study_plan(self.sub_a, student_id="stu_a"))

    # L. Empty history displays cleanly (both API and frontend UI renderers)
    def test_l_empty_history_displays_cleanly_in_api_and_ui(self):
        q_res = self.client.get(f"/quiz/attempts?subject={self.sub_a}", headers=self.hdr_a).get_json()
        p_res = self.client.get(f"/study-plan/history?subject={self.sub_a}", headers=self.hdr_a).get_json()
        self.assertEqual(q_res["attempts"], [])
        self.assertEqual(p_res["plans"], [])

        out = _node_eval(
            """
            const fs = require('fs');
            const src = fs.readFileSync('static/js/app.js', 'utf8');
            const pStart = src.indexOf('function _planStatusBadgeHtml(');
            const pEnd = src.indexOf('function promptDiscardDraftPlan(');
            const qStart = src.indexOf('function _clearLastCompletedAttemptLocal(');
            const qEnd = src.indexOf('function promptDeleteQuizAttempt(');
            let histEl = { innerHTML: '' };
            let planEl = { innerHTML: '' };
            const document = {
              getElementById: (id) => id === 'quiz-history-stage' ? histEl : (id === 'plan-history-container' ? planEl : null),
            };
            const esc = (s) => String(s ?? '');
            const state = { plannerHistoryPlans: [], plannerHistorySummary: {}, draftPlan: null, quizHistoryAttempts: [], currentSubjectId: 's1' };
            const SynapseAPI = { getQuizAttempts: async () => ({ attempts: [], summary: { avg_accuracy_pct: 0, total_questions: 0 } }) };
            (async () => {
              eval(src.slice(pStart, pEnd) + '\\n' + src.slice(qStart, qEnd));
              renderPlanHistory();
              await loadQuizHistory('s1', '');
              console.log(JSON.stringify({ planHtml: planEl.innerHTML, quizHtml: histEl.innerHTML }));
            })();
            """
        )
        parsed = json.loads(out)
        self.assertIn("No study planner history yet", parsed["planHtml"])
        self.assertIn("disabled", parsed["planHtml"])
        self.assertIn("No quiz attempts recorded yet", parsed["quizHtml"])
        self.assertIn("disabled", parsed["quizHtml"])

    # M. Unauthorized users cannot delete another student's history (or spoof mismatched student_id)
    def test_m_unauthorized_student_cannot_delete_other_student_history(self):
        att_a = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, True, True], headers=self.hdr_a)
        plan_a = self._create_plan(self.sub_a, "Newton's Laws")

        # Student B trying to delete Student A's quiz attempt or study plan must receive 403
        self.assertEqual(self.client.delete(f"/quiz/attempts/{att_a['attempt_id']}", headers=self.hdr_b).status_code, 403)
        self.assertEqual(
            self.client.delete(f"/study-plan/{plan_a['id']}", headers=self.hdr_b, json={"confirm_active": True}).status_code,
            403,
        )
        # Student B trying to bulk clear Student A's subject must receive 404
        self.assertEqual(
            self.client.post("/quiz/attempts/clear", headers=self.hdr_b, json={"subject": self.sub_a, "confirm": True}).status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/study-plan/history/clear", headers=self.hdr_b, json={"subject": self.sub_a, "confirm": True, "include_active": True}).status_code,
            404,
        )
        # Conflicting X-Student-Id header vs body student_id must be rejected with 403
        self.assertEqual(
            self.client.post("/quiz/attempts/clear", headers=self.hdr_b, json={"student_id": "stu_a", "confirm": True}).status_code,
            403,
        )
        # Verify Student A's quiz attempt and plan remain untouched
        self.assertEqual(len(db.get_quiz_attempts(self.sub_a, student_id="stu_a")), 1)
        self.assertIsNotNone(db.get_active_study_plan(self.sub_a, student_id="stu_a"))

    # N. Repeated deletion requests handled cleanly without 500 or corruption
    def test_n_repeated_deletion_requests_handled_idempotently(self):
        att = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, True, True])
        plan = self._create_plan(self.sub_a, "Newton's Laws")

        self.assertEqual(self.client.delete(f"/quiz/attempts/{att['attempt_id']}", headers=self.hdr_a).status_code, 200)
        rep_q = self.client.delete(f"/quiz/attempts/{att['attempt_id']}", headers=self.hdr_a)
        self.assertEqual(rep_q.status_code, 404)
        self.assertTrue(rep_q.get_json().get("already_deleted"))

        self.assertEqual(self.client.delete(f"/study-plan/{plan['id']}", headers=self.hdr_a, json={"confirm_active": True}).status_code, 200)
        rep_p = self.client.delete(f"/study-plan/{plan['id']}", headers=self.hdr_a, json={"confirm_active": True})
        self.assertEqual(rep_p.status_code, 404)
        self.assertTrue(rep_p.get_json().get("already_deleted"))

    # O. Database transactions roll back atomically if deletion fails mid-transaction
    def test_o_transaction_rollback_preserves_integrity_on_failure(self):
        att = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, False, True])
        plan = self._create_plan(self.sub_a, "Newton's Laws")

        real_get_conn = db.get_conn

        class _FailingConnProxy:
            def __init__(self, conn, fail_pattern):
                self._conn = conn
                self._fail_pattern = fail_pattern

            def execute(self, sql, *args, **kwargs):
                if self._fail_pattern in sql:
                    raise sqlite3.OperationalError("Simulated disk error during delete")
                return self._conn.execute(sql, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._conn, name)

        from contextlib import contextmanager

        @contextmanager
        def failing_quiz_conn(db_path=None):
            with real_get_conn(db_path) as c:
                yield _FailingConnProxy(c, "DELETE FROM quiz_attempts")

        with patch.object(db, "get_conn", failing_quiz_conn):
            with self.assertRaises(sqlite3.OperationalError):
                db.delete_quiz_attempt(att["attempt_id"], "stu_a")

        # question_attempts must NOT be partially deleted because transaction rolled back
        with real_get_conn() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM question_attempts WHERE attempt_id = ?", (att["attempt_id"],)).fetchone()[0], 3)
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")

        @contextmanager
        def failing_plan_conn(db_path=None):
            with real_get_conn(db_path) as c:
                yield _FailingConnProxy(c, "DELETE FROM study_plans")

        with patch.object(db, "get_conn", failing_plan_conn):
            with self.assertRaises(sqlite3.OperationalError):
                db.delete_study_plan(plan["id"], "stu_a", confirm_active=True)

        # study_tasks must NOT be partially deleted because transaction rolled back
        with real_get_conn() as conn:
            self.assertGreater(conn.execute("SELECT COUNT(*) FROM study_tasks WHERE plan_id = ?", (plan["id"],)).fetchone()[0], 0)
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    # P. Existing Phase 1-4.3.1 end-to-end functionality remains intact
    def test_p_end_to_end_quiz_plan_and_no_cache_headers_intact(self):
        att = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, True, False])
        self.assertEqual(att["score"], 2)
        h_q = self.client.get(f"/quiz/attempts?subject={self.sub_a}", headers=self.hdr_a)
        self.assertEqual(h_q.status_code, 200)
        self.assertIn("no-store", h_q.headers.get("Cache-Control", ""))

        plan = self._create_plan(self.sub_a, "Newton's Laws", status_complete_first=True)
        h_p = self.client.get(f"/study-plan/history?subject={self.sub_a}", headers=self.hdr_a)
        self.assertEqual(h_p.status_code, 200)
        self.assertIn("no-store", h_p.headers.get("Cache-Control", ""))
        self.assertEqual(h_p.get_json()["summary"]["total_plans"], 1)

    # Q. Topic-Wise History strictly shows attempted topics while preserving Not Assessed syllabus mastery
    def test_q_topic_history_groups_excludes_unattempted_and_preserves_mastery(self):
        # Seed an identical topic name ("Inheritance") in a second doc of sub_a and in sub_a2
        self._seed_subject_notes(self.sub_a, "JAVA_Module_2.pdf", "Inheritance", "stu_a")
        self._seed_subject_notes(self.sub_a2, "os_notes.pdf", "Inheritance", "stu_a")

        # Scenario A: No quiz attempts -> history_groups is empty, while topic_stats & document_groups keep Not Assessed topics
        prog_empty = self.client.get(f"/learning/progress?subject={self.sub_a}", headers=self.hdr_a)
        self.assertEqual(prog_empty.status_code, 200)
        d_empty = prog_empty.get_json()
        self.assertEqual(d_empty["history_groups"], [])
        self.assertGreaterEqual(len(d_empty["topic_stats"]), 3)
        self.assertTrue(all(t["mastery_status"] == "Not Assessed" for t in d_empty["topic_stats"]))
        self.assertGreaterEqual(sum(g["not_assessed_count"] for g in d_empty["document_groups"]), 3)

        # Scenario B: One topic attempted -> ONLY that topic appears in history_groups
        att1 = self._submit_quiz_attempt(self.sub_a, "testnotes.pdf", "Newton's Laws", [True, True, False])
        prog_one = self.client.get(f"/learning/progress?subject={self.sub_a}", headers=self.hdr_a).get_json()
        self.assertEqual(len(prog_one["history_groups"]), 1)
        self.assertEqual(prog_one["history_groups"][0]["document"], "testnotes.pdf")
        self.assertEqual([t["topic"] for t in prog_one["history_groups"][0]["topics"]], ["Newton's Laws"])
        t_nl = prog_one["history_groups"][0]["topics"][0]
        self.assertEqual(t_nl["attempt_count"], 1)
        self.assertEqual(t_nl["latest_score"], "2/3")
        self.assertEqual(t_nl["accuracy_pct"], 67)
        # Unattempted topics ("Inheritance" in JAVA_Module_1.pdf / JAVA_Module_2.pdf) remain in Not Assessed topic_stats only
        self.assertTrue(any(t["topic"] == "Inheritance" and t["mastery_status"] == "Not Assessed" for t in prog_one["topic_stats"]))

        # Scenario C: Multiple topics + identical topic names across docs & subjects stay cleanly separated
        att2 = self._submit_quiz_attempt(self.sub_a, "JAVA_Module_1.pdf", "Inheritance", [True, False, True])
        att3 = self._submit_quiz_attempt(self.sub_a, "JAVA_Module_2.pdf", "Inheritance", [False, False, True])
        att4 = self._submit_quiz_attempt(self.sub_a2, "os_notes.pdf", "Inheritance", [True, True, True])

        prog_all = self.client.get("/learning/progress?subject=__all__", headers=self.hdr_a).get_json()
        hist_pairs = {
            (g["subject_id"], g["document"]): [(t["topic"], t["latest_score"], t["attempt_count"]) for t in g["topics"]]
            for g in prog_all["history_groups"]
        }
        self.assertEqual(hist_pairs[(self.sub_a, "testnotes.pdf")], [("Newton's Laws", "2/3", 1)])
        self.assertEqual(hist_pairs[(self.sub_a, "JAVA_Module_1.pdf")], [("Inheritance", "2/3", 1)])
        self.assertEqual(hist_pairs[(self.sub_a, "JAVA_Module_2.pdf")], [("Inheritance", "1/3", 1)])
        self.assertEqual(hist_pairs[(self.sub_a2, "os_notes.pdf")], [("Inheritance", "3/3", 1)])
        # Unattempted "Process Scheduling" in sub_a2 / os_notes.pdf must NOT appear in history_groups
        self.assertNotIn("Process Scheduling", [t["topic"] for g in prog_all["history_groups"] for t in g["topics"]])

        # Scenario E: Subject & document switching filters matching history strictly
        prog_doc1 = self.client.get(
            f"/learning/progress?subject={self.sub_a}&document=JAVA_Module_1.pdf",
            headers=self.hdr_a,
        ).get_json()
        self.assertEqual(len(prog_doc1["history_groups"]), 1)
        self.assertEqual(prog_doc1["history_groups"][0]["document"], "JAVA_Module_1.pdf")
        self.assertEqual(prog_doc1["history_groups"][0]["topics"][0]["latest_score"], "2/3")

        prog_sub2 = self.client.get(f"/learning/progress?subject={self.sub_a2}", headers=self.hdr_a).get_json()
        self.assertEqual(len(prog_sub2["history_groups"]), 1)
        self.assertEqual(prog_sub2["history_groups"][0]["subject_id"], self.sub_a2)
        self.assertEqual([t["topic"] for t in prog_sub2["history_groups"][0]["topics"]], ["Inheritance"])

        # Student B isolation: cannot see Student A's history_groups
        prog_b = self.client.get("/learning/progress?subject=__all__", headers=self.hdr_b).get_json()
        self.assertEqual(prog_b["history_groups"], [])

        # Scenario D: Delete one attempt -> topic with 0 remaining attempts disappears immediately; others remain
        del_one = self.client.delete(f"/quiz/attempts/{att1['attempt_id']}", headers=self.hdr_a)
        self.assertEqual(del_one.status_code, 200)
        prog_after_one = self.client.get(f"/learning/progress?subject={self.sub_a}", headers=self.hdr_a).get_json()
        docs_after_one = [g["document"] for g in prog_after_one["history_groups"]]
        self.assertNotIn("testnotes.pdf", docs_after_one)
        self.assertIn("JAVA_Module_1.pdf", docs_after_one)
        self.assertIn("JAVA_Module_2.pdf", docs_after_one)

        # Delete remaining attempts for sub_a -> clean empty history_groups while Not Assessed mastery remains
        self.assertEqual(self.client.delete(f"/quiz/attempts/{att2['attempt_id']}", headers=self.hdr_a).status_code, 200)
        self.assertEqual(self.client.delete(f"/quiz/attempts/{att3['attempt_id']}", headers=self.hdr_a).status_code, 200)
        self.assertEqual(self.client.delete(f"/quiz/attempts/{att4['attempt_id']}", headers=self.hdr_a).status_code, 200)
        prog_cleared = self.client.get("/learning/progress?subject=__all__", headers=self.hdr_a).get_json()
        self.assertEqual(prog_cleared["history_groups"], [])
        self.assertGreaterEqual(len(prog_cleared["topic_stats"]), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
