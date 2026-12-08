"""
Comprehensive Verification Suite for SYNAPSE AI Roadmap Features
================================================================
Covers Section 9 checklist:
- Upload edge cases: empty file, unsupported file type, long filename sanitization
- Adaptive Tutor explanation styles & 'Not covered' handling
- Diagnostic quiz + quiz attempt submission + Learning Gap Detector labels
- Study Plan: exam_date/daily_hours, draft approval, task completion, missed task rescheduling
- Spaced repetition flashcards (review_again sooner vs know_it later)
- Learning progress & transparent readiness metric
- Study Orchestrator guardrails (registered tools only, asks missing inputs, draft approval, failure honesty)
"""

import io
import json
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = "mock_groq_api_key_for_testing"

from app import (
    app,
    sanitize_upload_filename,
    save_subject_chunks,
    save_subject_outline,
    extract_chunks_from_txt,
    extract_outline_from_txt,
)
import db


class TestRoadmapFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init_db()
        cls.client = app.test_client()
        resp = cls.client.post("/subjects", json={"name": "Roadmap Test Subject"})
        cls.subject_id = resp.get_json()["id"]

        sample_path = os.path.join(BASE_DIR, "sample_notes.txt")
        with open(sample_path, "rb") as f:
            raw = f.read()
        chunks = extract_chunks_from_txt(raw, "sample_notes.txt")
        outline = extract_outline_from_txt(raw, "sample_notes.txt")
        for i, c in enumerate(chunks, 1):
            c["id"] = i
        save_subject_chunks(cls.subject_id, chunks)
        save_subject_outline(cls.subject_id, outline)

    @classmethod
    def tearDownClass(cls):
        cls.client.delete(f"/subjects/{cls.subject_id}")

    def test_01_upload_validation_and_long_filenames(self):
        long_name = ("very_long_lecture_notes_filename_" * 5) + ".txt"
        sanitized = sanitize_upload_filename(long_name)
        self.assertLessEqual(len(sanitized), 110)
        self.assertTrue(sanitized.endswith(".txt"))

        # Unsupported extension
        resp_bad = self.client.post(
            "/upload",
            data={"subject": self.subject_id, "files": (io.BytesIO(b"abc"), "malware.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp_bad.status_code, 400)
        self.assertIn("Unsupported", resp_bad.get_json().get("error", ""))

        # Empty file
        resp_empty = self.client.post(
            "/upload",
            data={"subject": self.subject_id, "files": (io.BytesIO(b""), "empty.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp_empty.status_code, 400)
        self.assertIn("empty", resp_empty.get_json().get("error", "").lower())

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_02_adaptive_tutor_styles(self, mock_call, mock_client):
        mock_client.return_value = MagicMock()
        mock_call.return_value = "1. Process starts in New state.\n2. Moves to Ready.\nSource: sample_notes.txt, Page 1"

        for style in ("beginner", "step_by_step", "detailed", "exam_oriented"):
            resp = self.client.post(
                "/ask",
                json={
                    "subject": self.subject_id,
                    "question": "What are process states?",
                    "explanation_style": style,
                },
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data.get("explanation_style"), style)
            self.assertFalse(data.get("not_found"))
            self.assertTrue(len(data.get("sources", [])) > 0)

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_03_diagnostic_attempts_and_learning_gaps(self, mock_call, mock_client):
        mock_client.return_value = MagicMock()
        fake_diag = {
            "quiz": [
                {
                    "question": "What are the 5 process states?",
                    "options": ["New, Ready, Running, Waiting, Terminated", "A", "B", "C"],
                    "answer_index": 0,
                    "topic_tag": "Process States",
                    "explanation": "Process States lists those 5 states.",
                    "page": 1,
                    "file": "sample_notes.txt",
                },
                {
                    "question": "What does PCB store?",
                    "options": ["State, PC, Registers", "Only files", "Only network", "None"],
                    "answer_index": 0,
                    "topic_tag": "Process Control Block (PCB)",
                    "explanation": "PCB tracks state, PC, and registers.",
                    "page": 1,
                    "file": "sample_notes.txt",
                },
                {
                    "question": "What are the two IPC models?",
                    "options": ["Shared Memory and Message Passing", "Only TCP", "Only Pipes", "None"],
                    "answer_index": 0,
                    "topic_tag": "Inter-Process Communication (IPC)",
                    "explanation": "Shared memory and message passing.",
                    "page": 1,
                    "file": "sample_notes.txt",
                },
            ]
        }
        mock_call.return_value = json.dumps(fake_diag)

        diag_resp = self.client.post("/diagnostic", json={"subject": self.subject_id})
        self.assertEqual(diag_resp.status_code, 200)
        diag_data = diag_resp.get_json()
        self.assertTrue(diag_data.get("is_diagnostic"))
        self.assertEqual(len(diag_data.get("quiz", [])), 3)

        # Submit attempt: 1 correct (Process States), 2 wrong (PCB, IPC)
        answers = [
            {**diag_data["quiz"][0], "selected_index": 0, "correct_index": 0},
            {**diag_data["quiz"][1], "selected_index": 2, "correct_index": 0},
            {**diag_data["quiz"][2], "selected_index": 1, "correct_index": 0},
        ]
        att_resp = self.client.post(
            "/quiz/attempts",
            json={
                "subject": self.subject_id,
                "quiz_id": diag_data.get("quiz_id"),
                "topic": "Diagnostic Assessment",
                "is_diagnostic": True,
                "answers": answers,
            },
        )
        self.assertEqual(att_resp.status_code, 201)
        att_data = att_resp.get_json()
        self.assertEqual(att_data["score"], 1)
        self.assertEqual(att_data["total"], 3)
        self.assertEqual(len(att_data["mistakes"]), 2)

        stats_map = {t["topic"]: t["status"] for t in att_data["topic_stats"]}
        self.assertEqual(stats_map.get("Process States"), "Strong")
        self.assertEqual(stats_map.get("Process Control Block (PCB)"), "Needs attention")

        # Verify GET /learning/progress
        prog_resp = self.client.get(f"/learning/progress?subject={self.subject_id}")
        self.assertEqual(prog_resp.status_code, 200)
        prog = prog_resp.get_json()
        self.assertIn("formula", prog["readiness"])
        self.assertIn("disclaimer", prog["readiness"])

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_04_study_plan_approve_miss_and_revise(self, mock_call, mock_client):
        mock_client.return_value = MagicMock()
        mock_call.return_value = json.dumps({
            "rows": [
                {"day": 1, "topic": "Process Control Block (PCB)", "subtopic": "Fields", "hours": 2, "active_recall_task": "Draw PCB", "recall_question": "List PCB fields."},
                {"day": 2, "topic": "Process States", "subtopic": "Lifecycle", "hours": 2, "active_recall_task": "Trace states", "recall_question": "Name 5 states."},
            ]
        })

        draft_resp = self.client.post("/plan", json={"subject": self.subject_id, "days": 2, "hours_per_day": 2})
        self.assertEqual(draft_resp.status_code, 200)
        draft = draft_resp.get_json()
        self.assertEqual(draft["status"], "draft")
        self.assertTrue(draft["requires_approval"])

        # Approve plan
        app_resp = self.client.post(
            "/study-plan/approve",
            json={
                "subject": self.subject_id,
                "plan": draft["plan"],
                "days": draft["days"],
                "hours_per_day": draft["hours_per_day"],
                "exam_date": draft["exam_date"],
            },
        )
        self.assertEqual(app_resp.status_code, 201)
        tasks = app_resp.get_json()["plan"]["tasks"]
        self.assertEqual(len(tasks), 2)

        # Complete day 1, miss day 2
        self.client.post("/study-plan/task", json={"task_id": tasks[0]["id"], "status": "completed"})
        self.client.post("/study-plan/task", json={"task_id": tasks[1]["id"], "status": "missed"})

        # Revise remaining tasks without losing completed task
        rev_resp = self.client.post("/study-plan/revise", json={"subject": self.subject_id})
        self.assertEqual(rev_resp.status_code, 200)
        rev = rev_resp.get_json()
        self.assertEqual(rev["completed_preserved"], 1)
        self.assertEqual(rev["missed_recovered"], 1)
        updated_tasks = rev["plan"]["tasks"]
        self.assertEqual(updated_tasks[0]["status"], "completed")
        self.assertEqual(updated_tasks[1]["status"], "pending")

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_05_spaced_repetition_flashcards(self, mock_call, mock_client):
        mock_client.return_value = MagicMock()
        mock_call.return_value = json.dumps({
            "flashcards": [
                {"front": "What is Paging?", "back": "Non-contiguous memory allocation into frames and pages."},
                {"front": "What is IPC?", "back": "Inter-Process Communication."},
            ]
        })
        fc_resp = self.client.post("/flashcards", json={"subject": self.subject_id, "topic": "Memory", "count": 2})
        self.assertEqual(fc_resp.status_code, 200)
        cards = fc_resp.get_json()["flashcards"]
        self.assertEqual(len(cards), 2)

        r1 = self.client.post("/flashcards/review", json={"card_id": cards[0]["id"], "outcome": "review_again"}).get_json()
        r2 = self.client.post("/flashcards/review", json={"card_id": cards[1]["id"], "outcome": "know_it"}).get_json()
        self.assertLess(r1["card"]["interval_days"], r2["card"]["interval_days"])

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_06_orchestrator_guardrails(self, mock_call, mock_client):
        mock_client.return_value = MagicMock()
        mock_call.return_value = json.dumps({
            "rows": [
                {"day": 1, "topic": "Process Control Block (PCB)", "subtopic": "Core", "hours": 2, "active_recall_task": "Review", "recall_question": "Q1"}
            ]
        })

        # 1. Missing exam_date & daily_hours -> must ask, NOT silently assume
        res_missing = self.client.post(
            "/orchestrator/run",
            json={"subject": self.subject_id, "goal": "Help me prepare for my OS exam"},
        )
        self.assertEqual(res_missing.status_code, 200)
        d_miss = res_missing.get_json()
        self.assertEqual(d_miss["status"], "needs_input")
        self.assertIn("exam_date", d_miss["missing_inputs"])
        self.assertIn("daily_hours", d_miss["missing_inputs"])

        # 2. Rejects unregistered tools
        res_unreg = self.client.post(
            "/orchestrator/run",
            json={
                "subject": self.subject_id,
                "goal": "Run bad tool",
                "requested_tools": [{"tool": "delete_everything_unregistered", "args": {}}],
            },
        )
        self.assertEqual(res_unreg.status_code, 400)
        d_unreg = res_unreg.get_json()
        self.assertEqual(d_unreg["status"], "failed")
        self.assertIn("unregistered", d_unreg["steps"][0]["error"].lower())

        # 3. With explicit exam constraints -> drafts plan awaiting approval
        res_ok = self.client.post(
            "/orchestrator/run",
            json={
                "subject": self.subject_id,
                "goal": "My exam is in 3 days and I can study 2 hours per day. Help me prepare.",
            },
        )
        self.assertEqual(res_ok.status_code, 200)
        d_ok = res_ok.get_json()
        self.assertEqual(d_ok["status"], "awaiting_approval")
        self.assertIn("draft_plan", d_ok["artifacts"])

    def test_07_safe_server_defaults(self):
        self.assertFalse(app.debug)


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING SYNAPSE AI ROADMAP VERIFICATION SUITE")
    print("=" * 60)
    unittest.main(verbosity=2)
