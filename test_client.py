"""
Automated Test Suite for Subject Notes Assistant
================================================
Tests all REST endpoints and logic using Flask's built-in test client:
1. GET /health
2. GET /subjects, POST /subjects, DELETE /subjects/<id>
3. POST /upload (multipart file upload and chunking)
4. GET /subjects/<id>/files
5. POST /ask (retrieval & source passage generation)
6. POST /quiz (topic & difficulty handling)
7. POST /plan (auto-batching for >7 days)
8. POST /flashcards (flashcard schema validation)
9. DELETE /subjects/<id>/files/<filename>
10. POST /reset/<subject_id>
"""

import io
import json
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Add current directory to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Set mock API key if not present for test runs
if not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = "mock_groq_api_key_for_testing"

from app import app, SUBJECTS_DIR, METADATA_FILE, get_subject_chunks


class TestSubjectNotesAssistant(unittest.TestCase):
    TEST_SUBJECT_ID = "os-unit-test-subject"

    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        from app import (
            extract_chunks_from_txt, extract_outline_from_txt,
            save_subject_chunks, save_subject_outline, clear_in_memory_index,
        )
        cls._client_cls = app.test_client()
        resp = cls._client_cls.post("/subjects", json={"name": "OS Unit Test Subject"})
        cls.TEST_SUBJECT_ID = resp.get_json()["id"]

        sample_path = os.path.join(BASE_DIR, "sample_notes.txt")
        with open(sample_path, "rb") as f:
            raw_bytes = f.read()
        chunks = extract_chunks_from_txt(raw_bytes, "sample_notes.txt")
        outline = extract_outline_from_txt(raw_bytes, "sample_notes.txt")
        for idx, c in enumerate(chunks, 1):
            c["id"] = idx
        save_subject_chunks(cls.TEST_SUBJECT_ID, chunks)
        save_subject_outline(cls.TEST_SUBJECT_ID, outline)
        clear_in_memory_index(cls.TEST_SUBJECT_ID)

    @classmethod
    def tearDownClass(cls):
        cls._client_cls.delete(f"/subjects/{cls.TEST_SUBJECT_ID}")

    def setUp(self):
        self.client = app.test_client()
        self.test_subject_name = "Test Unit Subject"

    def test_01_health_check(self):
        """Test GET /health returns 200 with status ok."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        print("✓ GET /health: OK")

    def test_02_subject_management(self):
        """Test GET /subjects, POST /subjects, PUT /subjects/<id>, and DELETE /subjects/<id>."""
        # 1. List subjects
        resp = self.client.get("/subjects")
        self.assertEqual(resp.status_code, 200)
        subjects = resp.get_json()
        self.assertIsInstance(subjects, list)

        # 2. Create new subject
        resp = self.client.post("/subjects", json={"name": self.test_subject_name})
        self.assertEqual(resp.status_code, 201)
        created = resp.get_json()
        self.assertEqual(created.get("name"), self.test_subject_name)
        subject_id = created.get("id")
        self.assertTrue(bool(subject_id))
        print(f"✓ POST /subjects: Created '{subject_id}'")

        # 3. Rename subject (PUT /subjects/<id>)
        rename_resp = self.client.put(f"/subjects/{subject_id}", json={"name": "Renamed Unit Subject"})
        self.assertEqual(rename_resp.status_code, 200)
        rename_data = rename_resp.get_json()
        self.assertEqual(rename_data.get("status"), "updated")
        self.assertEqual(rename_data.get("name"), "Renamed Unit Subject")
        print(f"✓ PUT /subjects/<id>: Renamed subject to '{rename_data.get('name')}'")

        # 4. Attempt to delete non-existent subject (404)
        del_non_exist = self.client.delete("/subjects/non-existent-subject-id-999")
        self.assertEqual(del_non_exist.status_code, 404)
        self.assertIn("not found", del_non_exist.get_json().get("error", "").lower())
        print("✓ DELETE /subjects/<id> non-existent: Returned 404")

        # 5. Delete subject when multiple subjects exist (200)
        del_resp = self.client.delete(f"/subjects/{subject_id}")
        self.assertEqual(del_resp.status_code, 200)
        del_data = del_resp.get_json()
        self.assertEqual(del_data.get("status"), "deleted")
        print(f"✓ DELETE /subjects/<id>: Successfully deleted '{subject_id}'")

        # 6. Verify refusing to delete last remaining subject (400)
        remaining = self.client.get("/subjects").get_json()
        if len(remaining) == 1:
            sole_id = remaining[0]["id"]
            refuse_resp = self.client.delete(f"/subjects/{sole_id}")
            self.assertEqual(refuse_resp.status_code, 400)
            self.assertIn("at least one subject", refuse_resp.get_json().get("error", "").lower())
            print(f"✓ DELETE /subjects/<id> on sole subject: Refused with 400 ('{refuse_resp.get_json().get('error')}')")

    def test_03_upload_and_files(self):
        """Test POST /upload and GET /subjects/<id>/files."""
        # Create a dedicated test subject
        resp = self.client.post("/subjects", json={"name": "Upload Test Subject"})
        sub_id = resp.get_json()["id"]

        sample_file_path = os.path.join(BASE_DIR, "sample_notes.txt")
        with open(sample_file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Upload file to test subject
        data = {
            "subject": sub_id,
            "reset": "true",
            "files": (io.BytesIO(content.encode("utf-8")), "os_notes.txt")
        }
        resp = self.client.post("/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 200)
        upload_res = resp.get_json()
        self.assertEqual(upload_res.get("subject_id"), sub_id)
        self.assertGreater(upload_res.get("new_chunks_added", 0), 0)
        print(f"✓ POST /upload: Uploaded {upload_res.get('new_chunks_added')} chunks to {sub_id}")

        # Inspect files
        resp = self.client.get(f"/subjects/{sub_id}/files")
        self.assertEqual(resp.status_code, 200)
        files_data = resp.get_json()
        self.assertEqual(len(files_data), 1)
        self.assertEqual(files_data[0]["name"], "os_notes.txt")
        print("✓ GET /subjects/<id>/files: File verified")

        # Test outline endpoint
        resp_outline = self.client.get(f"/subjects/{sub_id}/outline")
        self.assertEqual(resp_outline.status_code, 200)
        outline_data = resp_outline.get_json()
        self.assertIn("outline", outline_data)
        self.assertGreater(len(outline_data["outline"]), 0)
        print(f"✓ GET /subjects/<id>/outline: Verified {len(outline_data['outline'])} extracted topics")

        # Test deleting a file
        del_resp = self.client.delete(f"/subjects/{sub_id}/files/os_notes.txt")
        self.assertEqual(del_resp.status_code, 200)
        self.assertEqual(del_resp.get_json().get("remaining_chunks"), 0)
        print("✓ DELETE /subjects/<id>/files/<filename>: File and chunks removed")

        # Clean up test subject
        self.client.delete(f"/subjects/{sub_id}")

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_04_ask_features(self, mock_groq_call, mock_get_client):
        """Test POST /ask with passages, greetings interception, not-covered rule, and broad outlines."""
        mock_get_client.return_value = MagicMock()

        # 1. Test greeting / small talk (no notes search, no LLM call)
        mock_groq_call.reset_mock()
        resp_greet = self.client.post("/ask", json={"question": "hello", "subject": self.TEST_SUBJECT_ID})
        self.assertEqual(resp_greet.status_code, 200)
        greet_data = resp_greet.get_json()
        self.assertIn("Hi! Ask me anything", greet_data.get("answer", ""))
        self.assertEqual(greet_data.get("sources"), [])
        self.assertEqual(mock_groq_call.call_count, 0)
        print("✓ POST /ask (Greeting): Answered directly with 0 LLM calls")

        # 2. Test thanks (no notes search, no LLM call)
        resp_thanks = self.client.post("/ask", json={"question": "thanks!", "subject": self.TEST_SUBJECT_ID})
        self.assertEqual(resp_thanks.status_code, 200)
        self.assertEqual(resp_thanks.get_json().get("sources"), [])
        self.assertEqual(mock_groq_call.call_count, 0)
        print("✓ POST /ask (Thanks): Answered directly with 0 LLM calls")

        # 3. Test focused question with sources
        mock_groq_call.return_value = (
            "A Process Control Block (PCB) contains process state, program counter, and CPU registers.\n\n"
            "Sources: sample_notes.txt, Page 1"
        )
        resp_q = self.client.post("/ask", json={
            "question": "What is a PCB?",
            "subject": self.TEST_SUBJECT_ID
        })
        self.assertEqual(resp_q.status_code, 200)
        data = resp_q.get_json()
        self.assertIn("answer", data)
        self.assertGreater(len(data.get("sources", [])), 0)
        self.assertIn("passage", data["sources"][0])
        print("✓ POST /ask (Focused Q): Answer and passage preview verified")

        # 4. Test 'Not covered in the notes.' returns empty sources list
        mock_groq_call.return_value = "Not covered in the notes."
        resp_not_covered = self.client.post("/ask", json={
            "question": "What is quantum entanglement?",
            "subject": self.TEST_SUBJECT_ID
        })
        self.assertEqual(resp_not_covered.status_code, 200)
        nc_data = resp_not_covered.get_json()
        self.assertEqual(nc_data.get("answer"), "Not covered in the notes.")
        self.assertEqual(nc_data.get("sources"), [])
        print("✓ POST /ask (Not covered): Returned empty sources list []")

        # 5. Test broad overview question (sends outline and chunks under 4000 chars)
        mock_groq_call.reset_mock()
        mock_groq_call.return_value = "Here is an overview of each topic: Topic 1 (Page 1), Topic 2 (Page 1)."
        resp_broad = self.client.post("/ask", json={
            "question": "Summarise all topics one by one",
            "subject": self.TEST_SUBJECT_ID
        })
        self.assertEqual(resp_broad.status_code, 200)
        self.assertEqual(mock_groq_call.call_count, 1)
        # Check context passed to LLM
        call_args = mock_groq_call.call_args[1]
        user_content = call_args["messages"][1]["content"]
        self.assertIn("Topic Outline from Notes", user_content)
        self.assertLessEqual(len(user_content), 4200)
        print("✓ POST /ask (Broad question): Injected topic outline and capped context")

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_05_quiz_generation(self, mock_groq_call, mock_get_client):
        """Test POST /quiz returns 5 questions with options and explanation."""
        mock_get_client.return_value = MagicMock()
        fake_quiz = [
            {
                "question": "What does PCB stand for?",
                "options": ["Process Control Block", "Personal Computer Board", "Primary Cache Buffer", "Program Control Base"],
                "answer_index": 0,
                "explanation": "PCB stands for Process Control Block as stated in the notes."
            }
        ] * 5
        mock_groq_call.return_value = json.dumps(fake_quiz)

        resp = self.client.post("/quiz", json={
            "topic": "Processes",
            "difficulty": "medium",
            "subject": self.TEST_SUBJECT_ID
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(len(data.get("quiz", [])), 5)
        self.assertEqual(data.get("difficulty"), "medium")
        print("✓ POST /quiz: 5 MCQs generated and validated")

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_06_plan_batching(self, mock_groq_call, mock_get_client):
        """Test POST /plan auto-splits plans >7 days into batches of <=7 days."""
        mock_get_client.return_value = MagicMock()
        fake_rows_batch1 = [
            {"day": d, "topic": "OS", "subtopic": f"Part {d}", "hours": 2, "active_recall_task": "Review notes"}
            for d in range(1, 8)
        ]
        fake_rows_batch2 = [
            {"day": d, "topic": "OS", "subtopic": f"Part {d}", "hours": 2, "active_recall_task": "Review notes"}
            for d in range(8, 11)
        ]
        mock_groq_call.side_effect = [json.dumps(fake_rows_batch1), json.dumps(fake_rows_batch2)]

        resp = self.client.post("/plan", json={
            "days": 10,
            "hours_per_day": 2,
            "subject": self.TEST_SUBJECT_ID
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("days"), 10)
        self.assertEqual(len(data.get("plan", [])), 10)
        self.assertEqual(mock_groq_call.call_count, 2)
        print(f"✓ POST /plan: Batched 10 days into {mock_groq_call.call_count} LLM calls successfully")

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_07_flashcards(self, mock_groq_call, mock_get_client):
        """Test POST /flashcards returns front/back concept cards."""
        mock_get_client.return_value = MagicMock()
        fake_cards = [
            {"front": "What is a Process?", "back": "A program in execution."},
            {"front": "What is a Thread?", "back": "A basic unit of CPU utilization."}
        ]
        mock_groq_call.return_value = json.dumps(fake_cards)

        resp = self.client.post("/flashcards", json={
            "subject": self.TEST_SUBJECT_ID,
            "topic": "Processes",
            "count": 2
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        cards = data.get("flashcards", [])
        self.assertEqual(len(cards), 2)
        self.assertIn("front", cards[0])
        self.assertIn("back", cards[0])
        print("✓ POST /flashcards: Flashcards generated and formatted")

    def test_08_reset_subject(self):
        """Test POST /reset/<subject_id> clears chunks."""
        # Create temp subject
        resp = self.client.post("/subjects", json={"name": "Subject To Reset"})
        sub_id = resp.get_json()["id"]

        # Call reset
        resp = self.client.post(f"/reset/{sub_id}")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "cleared")
        self.assertEqual(data.get("total_chunks"), 0)
        print(f"✓ POST /reset/<id>: Cleared subject '{sub_id}'")

        # Cleanup
        self.client.delete(f"/subjects/{sub_id}")

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_09_quiz_revision_and_plan_recall(self, mock_groq_call, mock_get_client):
        """Test quiz returns page/file for revision and plan returns recall questions."""
        mock_get_client.return_value = MagicMock()
        fake_quiz = [
            {
                "question": "What is virtual memory?",
                "options": ["RAM extension onto disk", "CPU cache", "ROM", "GPU memory"],
                "answer_index": 0,
                "explanation": "Virtual memory uses disk storage as an extension of RAM.",
                "page": 1,
                "file": "sample_notes.txt"
            }
        ] * 5
        mock_groq_call.return_value = json.dumps(fake_quiz)

        resp = self.client.post("/quiz", json={"topic": "Memory", "difficulty": "easy", "subject": self.TEST_SUBJECT_ID})
        self.assertEqual(resp.status_code, 200)
        q_data = resp.get_json()["quiz"]
        self.assertEqual(len(q_data), 5)
        self.assertIn("page", q_data[0])
        self.assertIn("file", q_data[0])
        print("✓ POST /quiz: Revision links (page & file) verified")

        fake_plan = [
            {
                "day": 1,
                "topic": "Process Management",
                "subtopic": "PCB and States",
                "hours": 2,
                "active_recall_task": "Draw process state transition diagram",
                "recall_question": "What are the 5 states of a process in an OS?"
            }
        ]
        mock_groq_call.return_value = json.dumps(fake_plan)
        resp_plan = self.client.post("/plan", json={"days": 1, "hours_per_day": 2, "subject": self.TEST_SUBJECT_ID})
        self.assertEqual(resp_plan.status_code, 200)
        p_data = resp_plan.get_json()["plan"]
        self.assertIn("recall_question", p_data[0])
        self.assertTrue(len(p_data[0]["recall_question"]) > 5)
        print("✓ POST /plan: Daily recall question verified")

        # Verify last_studied updated
        subjects_resp = self.client.get("/subjects")
        subjects = subjects_resp.get_json()
        my_sub = next((s for s in subjects if s["id"] == self.TEST_SUBJECT_ID), None)
        self.assertIsNotNone(my_sub)
        self.assertIn("last_studied", my_sub)
        print("✓ Last Studied timestamp verified on subject")

    def test_10_api_key_error_handling(self):
        """Test missing API key triggers 401 with instructions."""
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=True):
            resp = self.client.post("/ask", json={"question": "What is an OS process?", "subject": self.TEST_SUBJECT_ID})
            self.assertEqual(resp.status_code, 401)
            err_msg = resp.get_json().get("error", "")
            self.assertIn("README Step 3", err_msg)
            print(f"✓ Missing API key test: Returned 401 ('{err_msg}')")

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_11_followup_chat_handling(self, mock_groq_call, mock_get_client):
        """Test follow-up chat navigation: next, continue, more, previous, repeat, go on."""
        mock_get_client.return_value = MagicMock()
        mock_groq_call.return_value = "This topic covers essential operating system fundamentals and lifecycles."

        # 1. 'next' with no previous index starts at topic 0
        resp1 = self.client.post("/ask", json={"question": "next", "subject": self.TEST_SUBJECT_ID})
        self.assertEqual(resp1.status_code, 200)
        d1 = resp1.get_json()
        self.assertEqual(d1.get("last_topic_index"), 0)
        self.assertGreater(len(d1.get("sources", [])), 0)
        self.assertIn("passage", d1["sources"][0])
        print("✓ Follow-up 'next': Started from topic 0 with source passage")

        # 2. 'continue' advances to topic 1
        resp2 = self.client.post("/ask", json={"question": "continue", "subject": self.TEST_SUBJECT_ID, "last_topic_index": 0})
        self.assertEqual(resp2.status_code, 200)
        d2 = resp2.get_json()
        self.assertEqual(d2.get("last_topic_index"), 1)
        print("✓ Follow-up 'continue': Advanced to topic 1")

        # 3. 'more' and 'go on' advance
        resp3 = self.client.post("/ask", json={"question": "go on", "subject": self.TEST_SUBJECT_ID, "last_topic_index": 1})
        self.assertEqual(resp3.status_code, 200)
        d3 = resp3.get_json()
        self.assertEqual(d3.get("last_topic_index"), 2)
        print("✓ Follow-up 'go on': Advanced to topic 2")

        # 4. 'repeat' stays on current topic
        resp4 = self.client.post("/ask", json={"question": "repeat", "subject": self.TEST_SUBJECT_ID, "last_topic_index": 2})
        self.assertEqual(resp4.status_code, 200)
        d4 = resp4.get_json()
        self.assertEqual(d4.get("last_topic_index"), 2)
        print("✓ Follow-up 'repeat': Remained on topic 2")

        # 5. 'previous' steps back
        resp5 = self.client.post("/ask", json={"question": "previous", "subject": self.TEST_SUBJECT_ID, "last_topic_index": 2})
        self.assertEqual(resp5.status_code, 200)
        d5 = resp5.get_json()
        self.assertEqual(d5.get("last_topic_index"), 1)
        print("✓ Follow-up 'previous': Stepped back to topic 1")

        # 6. 'previous' when already at first topic (0) says so in one line and starts from topic 0
        resp6 = self.client.post("/ask", json={"question": "previous", "subject": self.TEST_SUBJECT_ID, "last_topic_index": 0})
        self.assertEqual(resp6.status_code, 200)
        d6 = resp6.get_json()
        self.assertEqual(d6.get("last_topic_index"), 0)
        self.assertIn("no previous topic", d6.get("answer", "").lower())
        print("✓ Follow-up 'previous' at start: Returned 1-line notice and started from first topic")

        # 7. End of outline handling
        resp_end = self.client.post("/ask", json={"question": "next", "subject": self.TEST_SUBJECT_ID, "last_topic_index": 999})
        self.assertEqual(resp_end.status_code, 200)
        d_end = resp_end.get_json()
        self.assertIn("You've reached the end of the notes", d_end.get("answer", ""))
        self.assertNotIn("Not covered in the notes", d_end.get("answer", ""))
        self.assertEqual(d_end.get("sources"), [])
        print("✓ Follow-up at end of notes: Returned end-of-notes prompt without 'Not covered'")

    def test_12_ocr_and_junk_filtering(self):
        """Test OCR configuration, junk line skipping, progress endpoint, and upload summary."""
        from app import is_junk_line, clean_page_lines, set_upload_progress, get_upload_progress, clear_upload_progress

        # 1. Test junk line filtering
        self.assertTrue(is_junk_line("Scanned by CamScanner", "doc.pdf"))
        self.assertTrue(is_junk_line("Scanned with CamScanner", "doc.pdf"))
        self.assertTrue(is_junk_line("Page 1 of 40", "doc.pdf"))
        self.assertTrue(is_junk_line("40", "doc.pdf"))
        self.assertTrue(is_junk_line("doc.pdf", "doc.pdf"))
        self.assertFalse(is_junk_line("1. Introduction to Stacks", "doc.pdf"))
        self.assertFalse(is_junk_line("STACKS AND QUEUES", "doc.pdf"))

        sample_raw = "Scanned by CamScanner\n1\nSTACKS\nA stack is a LIFO structure.\nPage 1 of 2\n"
        cleaned = clean_page_lines(sample_raw, "notes.pdf")
        self.assertNotIn("CamScanner", cleaned)
        self.assertNotIn("Page 1 of 2", cleaned)
        self.assertIn("STACKS", cleaned)
        print("✓ Junk line filtering: Verified skipping CamScanner, page numbers and filenames")

        # 2. Test progress endpoint
        test_uid = "test-upl-progress-1"
        set_upload_progress(test_uid, page=3, total=40, message="Reading page 3 of 40...", status="reading")
        prog_resp = self.client.get(f"/upload/progress/{test_uid}")
        self.assertEqual(prog_resp.status_code, 200)
        prog_data = prog_resp.get_json()
        self.assertEqual(prog_data.get("page"), 3)
        self.assertEqual(prog_data.get("total"), 40)
        self.assertEqual(prog_data.get("message"), "Reading page 3 of 40...")
        clear_upload_progress(test_uid)
        print("✓ Upload progress endpoint: Verified GET /upload/progress/<id>")

        # 3. Test missing Tesseract tool message on scanned PDF when Tesseract is absent
        with patch("app.is_tesseract_available", return_value=False):
            # Create a 1-page mock PDF with < 30 chars (scanned)
            import pymupdf
            doc = pymupdf.open()
            page = doc.new_page()
            # empty page text -> triggers OCR
            pdf_bytes = doc.tobytes()
            doc.close()

            resp = self.client.post(
                "/upload",
                data={
                    "subject": self.TEST_SUBJECT_ID,
                    "files": (io.BytesIO(pdf_bytes), "scanned_doc.pdf")
                },
                content_type="multipart/form-data"
            )
            self.assertEqual(resp.status_code, 400)
            err_msg = resp.get_json().get("error", "")
            self.assertEqual(err_msg, "OCR tool not found. Install Tesseract (see README), or upload a text-based PDF.")
            print("✓ Missing Tesseract handling: Verified exact error message")

        # 4. Test upload summary fields on TXT upload using an isolated temp subject
        temp_sub_resp = self.client.post("/subjects", json={"name": "Upload Summary Temp Subject"})
        temp_sub_id = temp_sub_resp.get_json()["id"]
        try:
            txt_content = "1. First Section\nContent here.\n2. Second Section\nMore details."
            up_resp = self.client.post(
                "/upload",
                data={
                    "subject": temp_sub_id,
                    "files": (io.BytesIO(txt_content.encode("utf-8")), "summary_test.txt")
                },
                content_type="multipart/form-data"
            )
            self.assertEqual(up_resp.status_code, 200)
            up_json = up_resp.get_json()
            self.assertIn("pages_read_as_text", up_json)
            self.assertIn("pages_used_ocr", up_json)
            self.assertIn("pages_empty", up_json)
            self.assertEqual(up_json["pages_read_as_text"], 1)
            self.assertEqual(up_json["pages_used_ocr"], 0)
            print("✓ Upload summary: Verified pages_read_as_text, pages_used_ocr, pages_empty")
        finally:
            self.client.delete(f"/subjects/{temp_sub_id}")


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING AUTOMATED TEST SUITE (FLASK TEST CLIENT)")
    print("=" * 60)
    unittest.main(verbosity=1)
