"""
Master Development Prompt Integration Tests for SYNAPSE AI
==========================================================
Verifies all new capabilities added across Phases 1-6:
- Student isolation & duplicate file upload prevention
- Official Syllabus-to-Readiness Engine (upload, edit/add/delete, note mapping, mastery rules)
- Previous Question Paper Intelligence (extraction, year/page metadata, manual review, frequency, AI practice)
- 5-mode AI Tutor (learn, understand, practise, exam_mode, evaluate)
- Exam Answer Evaluator with configurable rubric & non-official disclaimer
- PWA endpoints (/manifest.json, /sw.js, icon.svg) & responsive CSS rules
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

import app as app_module
from app import app
import db


class TestMasterRoadmap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init_db()
        cls.client = app.test_client()
        resp = cls.client.post("/subjects", json={"name": "Master Roadmap OS"})
        cls.subject_id = resp.get_json()["id"]

    @classmethod
    def tearDownClass(cls):
        cls.client.delete(f"/subjects/{cls.subject_id}")

    def test_01_duplicate_upload_guard_and_student_isolation(self):
        # 1. Upload a note file
        content = b"1. CPU Scheduling\nRound Robin uses a fixed time quantum.\n"
        r1 = self.client.post(
            "/upload",
            data={"subject": self.subject_id, "files": (io.BytesIO(content), "sched_notes.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r1.status_code, 200)

        # 2. Uploading identical content again must be blocked as duplicate
        r_dup = self.client.post(
            "/upload",
            data={"subject": self.subject_id, "files": (io.BytesIO(content), "sched_notes_copy.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r_dup.status_code, 400)
        self.assertIn("duplicate", r_dup.get_json().get("error", "").lower())

        # 3. Student isolation: student 'bob' cannot see or delete local-student's subject
        bob_create = self.client.post("/subjects", json={"name": "Bob Private Subject"}, headers={"X-Student-Id": "bob"})
        self.assertEqual(bob_create.status_code, 201)
        bob_sub_id = bob_create.get_json()["id"]

        alice_list = self.client.get("/subjects", headers={"X-Student-Id": "local-student"}).get_json()
        self.assertFalse(any(s["id"] == bob_sub_id for s in alice_list))

        # Bob cannot delete local-student's subject
        del_cross = self.client.delete(f"/subjects/{self.subject_id}", headers={"X-Student-Id": "bob"})
        self.assertEqual(del_cross.status_code, 404)

        # Cleanup Bob's temporary subject cleanly (test_master_roadmap cleanup)
        bob_list = self.client.get("/subjects", headers={"X-Student-Id": "bob"}).get_json()
        if bob_list:
            meta = [s for s in app_module.read_metadata() if s.get("id") != bob_sub_id]
            app_module.write_metadata(meta)
            p_sub = os.path.join(app_module.SUBJECTS_DIR, f"{bob_sub_id}.json")
            if os.path.exists(p_sub):
                os.remove(p_sub)
            db.delete_subject_records(bob_sub_id)

    def test_02_official_syllabus_engine_and_mapping(self):
        syl_text = (
            "Module 1: Processor Management\n"
            "CPU Scheduling: Round Robin, SJF, FCFS\n"
            "Deadlocks: Coffman Conditions, Banker's Algorithm\n"
        )
        resp = self.client.post("/syllabus/upload", json={"subject": self.subject_id, "syllabus_text": syl_text})
        self.assertEqual(resp.status_code, 201)
        data = resp.get_json()
        self.assertTrue(data["has_official_syllabus"])
        self.assertGreaterEqual(data["topics_total"], 2)

        # Verify CPU Scheduling has supporting notes while Deadlocks does not
        topics = [t for m in data["modules"] for t in m["topics"]]
        cpu_t = next((t for t in topics if "CPU Scheduling" in t["title"]), None)
        deadlock_t = next((t for t in topics if "Deadlock" in t["title"]), None)
        self.assertIsNotNone(cpu_t)
        self.assertIsNotNone(deadlock_t)
        self.assertTrue(cpu_t["has_notes"])
        self.assertFalse(deadlock_t["has_notes"])
        # Uploading notes must NEVER mark a topic Strong without quiz evidence
        self.assertEqual(cpu_t["status"], "Not assessed")

        # Edit topic
        upd = self.client.put(
            f"/syllabus/topics/{deadlock_t['id']}",
            json={"subject": self.subject_id, "title": "Deadlock Handling", "subtopics": ["Prevention", "Avoidance"]},
        )
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(upd.get_json()["topic"]["title"], "Deadlock Handling")

        # Add & delete topic
        mod_id = data["modules"][0]["id"]
        added = self.client.post(
            "/syllabus/topics",
            json={"subject": self.subject_id, "module_id": mod_id, "title": "Extra Topic"},
        )
        self.assertEqual(added.status_code, 201)
        extra_id = added.get_json()["topic"]["id"]
        deleted = self.client.delete(f"/syllabus/topics/{extra_id}?subject={self.subject_id}")
        self.assertEqual(deleted.status_code, 200)

    def test_03_question_paper_intelligence(self):
        paper_txt = (
            "1. Explain Round Robin CPU scheduling with a Gantt chart example. [8 Marks]\n"
            "2. Discuss photosynthesis and chlorophyll absorption spectra in plants. [10 Marks]\n"
        ).encode("utf-8")

        up = self.client.post(
            "/papers/upload",
            data={
                "subject": self.subject_id,
                "exam_year": "2024",
                "session_label": "Dec/Jan",
                "file": (io.BytesIO(paper_txt), "os_2024.txt"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(up.status_code, 201)
        d = up.get_json()
        self.assertEqual(d["paper"]["questions_count"], 2)
        # Question 2 (photosynthesis) should be flagged for manual review
        self.assertGreaterEqual(d["manual_review_count"], 1)

        intel = self.client.get(f"/papers?subject={self.subject_id}").get_json()
        self.assertEqual(len(intel["papers"]), 1)
        self.assertTrue(len(intel["topic_frequencies"]) >= 1)
        self.assertIn("2024", intel["topic_frequencies"][0]["years"])

        # Manually assign the uncategorized question
        manual_q = next((q for q in intel["questions"] if q["needs_manual_review"]), None)
        self.assertIsNotNone(manual_q)
        patch_q = self.client.put(
            f"/papers/questions/{manual_q['id']}",
            json={"subject": self.subject_id, "topic_label": "Out-of-Syllabus Topic"},
        )
        self.assertEqual(patch_q.status_code, 200)
        self.assertEqual(patch_q.get_json()["question"]["needs_manual_review"], 0)

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_04_five_tutor_modes_and_answer_evaluator(self, mock_call, mock_client):
        mock_client.return_value = MagicMock()
        mock_call.return_value = "Round Robin assigns a fixed time quantum. Source: sched_notes.txt, Page 1"

        for mode_name in ("learn", "understand", "practise", "exam_mode"):
            resp = self.client.post(
                "/ask",
                json={"subject": self.subject_id, "question": "Explain Round Robin", "explanation_style": mode_name},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.get_json()["explanation_style"], mode_name)

        # Practise evaluation turn
        resp_prac = self.client.post(
            "/ask",
            json={
                "subject": self.subject_id,
                "question": "It uses a fixed time quantum.",
                "explanation_style": "practise",
                "practice_question": "What scheduling mechanism does Round Robin use?",
            },
        )
        self.assertEqual(resp_prac.status_code, 200)

        # Exam Answer Evaluator
        mock_call.return_value = json.dumps({
            "strengths": ["Correctly identified fixed time quantum"],
            "missing_points": ["Did not mention FIFO queue order"],
            "incorrect_statements": [],
            "suggested_improvements": ["Add a short Gantt chart example"],
            "criteria_breakdown": {"conceptual_correctness": {"score": 8, "comment": "Accurate"}},
            "indicative_score": 7.5,
            "max_score": 10.0,
        })
        ev_resp = self.client.post(
            "/evaluate",
            json={
                "subject": self.subject_id,
                "question_text": "Explain Round Robin scheduling.",
                "student_answer": "Round Robin gives each process a fixed time slice in cyclic order.",
                "topic_label": "CPU Scheduling",
                "max_score": 10,
            },
        )
        self.assertEqual(ev_resp.status_code, 200)
        ev = ev_resp.get_json()
        self.assertEqual(ev["indicative_score"], 7.5)
        self.assertIn("not official", ev["disclaimer"].lower())

        hist = self.client.get(f"/evaluate/history?subject={self.subject_id}").get_json()
        self.assertEqual(len(hist["evaluations"]), 1)

    def test_05_pwa_and_responsive_assets(self):
        m = self.client.get("/manifest.json")
        self.assertEqual(m.status_code, 200)
        self.assertEqual(m.get_json()["short_name"], "SYNAPSE AI")

        sw = self.client.get("/sw.js")
        self.assertEqual(sw.status_code, 200)

        css_path = os.path.join(BASE_DIR, "static", "css", "styles.css")
        with open(css_path, "r", encoding="utf-8") as f:
            css = f.read()
        self.assertIn("@media (max-width: 768px)", css)
        self.assertIn(".mobile-nav", css)

    def test_06_topic_cleanup_header_stripping_and_stem_retrieval(self):
        pages = [
            "OOP with JAVA - BCS306A   Page 1\nModule 1 Notes\nAssembler:\nTranslates assembly language.",
            "OOP with JAVA - BCS306A   Page 2\nCompiler:\nTranslates high-level language.\nOutput:\nThis is y: 2",
            "OOP with JAVA - BCS306A   Page 3\nChapter 2\nInterpreter:\nExecutes line by line.\nConsider this if statement:\nSyntax",
        ]
        stripped = app_module.strip_repeated_headers_footers(pages)
        for sp in stripped:
            self.assertNotIn("BCS306A", sp)

        # Document title, bare Chapter marker, captions, and numeric output must not become topics
        headings = []
        for idx, sp in enumerate(stripped, 1):
            cleaned = app_module.clean_page_lines(sp, "JAVA_Module_1.pdf")
            headings.extend(app_module.extract_headings_from_text(cleaned, "JAVA_Module_1.pdf", idx))
        titles = [h["title"] for h in headings]
        for unwanted in ("Module 1 Notes", "Chapter 2", "Output", "Syntax", "This is y: 2"):
            self.assertNotIn(unwanted, titles)
        for expected in ("Assembler", "Compiler", "Interpreter"):
            self.assertIn(expected, titles)

        # Stemming + stub-penalty regression check
        test_chunks = [
            {"file": "JAVA_Module_1.pdf", "page": 11, "text": "OOP Page 11"},
            {"file": "JAVA_Module_1.pdf", "page": 1, "text": "Assembler translates assembly code. Compiler translates high level program."},
            {"file": "JAVA_Module_1.pdf", "page": 2, "text": "Interpreter translates one statement at a time and executes it."},
        ]
        top, score = app_module.retrieve_top_chunks("Explain assemblers, compilers and interpreters.", test_chunks, top_k=6)
        self.assertGreater(score, 0.0)
        retrieved_pages = {c["page"] for c in top}
        self.assertIn(1, retrieved_pages)
        self.assertIn(2, retrieved_pages)
        self.assertNotIn(11, retrieved_pages)

        no_hit, zero_score = app_module.retrieve_top_chunks("Quantum Entanglement Teleportation", test_chunks, top_k=6)
        self.assertEqual(no_hit, [])
        self.assertEqual(zero_score, 0.0)

    @patch("app.call_groq_with_retry")
    @patch("app.get_groq_client", return_value=MagicMock())
    def test_07_broad_learn_batching_no_dup_heading_and_out_of_scope(self, _mock_client, mock_call):
        # Create a 10-topic subject to trigger batched Learn-mode delivery
        large_outline = [
            {"title": f"Java Topic {i}", "topic": f"Java Topic {i}", "file": "JAVA_Module_1.pdf", "page": i}
            for i in range(1, 11)
        ]
        large_chunks = [
            {"file": "JAVA_Module_1.pdf", "page": i, "text": f"Java Topic {i}: " + ("Detailed definition and example code. " * 15)}
            for i in range(1, 11)
        ]
        app_module.save_subject_chunks(self.subject_id, large_chunks)
        app_module.save_subject_outline(self.subject_id, large_outline)

        mock_call.return_value = "### Topic 1: Java Topic 1 (Page 1)\nJava Topic 1 covers basic definitions and examples.\n\n💡 Study tip: Review page 1."
        resp = self.client.post(
            "/ask",
            json={
                "subject": self.subject_id,
                "question": "Explain each and every topic.",
                "mode": "direct",
                "explanation_style": "learn",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        # Batch covers indices 0..3 -> last_topic_index == 3
        self.assertEqual(data["last_topic_index"], 3)
        # Ensure heading wasn't duplicated by prefixing header_str on top of LLM heading
        self.assertEqual(data["answer"].count("### Topic 1: Java Topic 1"), 1)

        # Out-of-scope meta question must NOT be hijacked by broad "topic" detection
        oos_resp = self.client.post(
            "/ask",
            json={
                "subject": self.subject_id,
                "question": "Give an example of a topic that is not covered in these notes.",
                "explanation_style": "learn",
            },
        )
        self.assertEqual(oos_resp.status_code, 200)
        oos = oos_resp.get_json()
        self.assertIn("NOT covered", oos["answer"])
        self.assertEqual(oos["sources"], [])

        # Verify Markdown table & code-block renderer present in frontend JS
        js_path = os.path.join(BASE_DIR, "static", "js", "app.js")
        with open(js_path, "r", encoding="utf-8") as f:
            js = f.read()
        self.assertIn("md-table-wrap", js)
        self.assertIn("isTableSeparator", js)
        self.assertIn("parseListBlock", js)
        self.assertIn("findTableSepIdx", js)

    @patch("app.call_groq_with_retry")
    @patch("app.get_groq_client", return_value=MagicMock())
    def test_08_practise_turn2_wrong_attempt_multi_clause_and_cache_bust(self, _mock_client, mock_call):
        # Multi-topic chunks: OOP (page 6), Type Conversion (page 22), JDK (page 3)
        multi_chunks = [
            {"file": "JAVA_Module_1.pdf", "page": 1, "text": "Module 1 TOC: Three OOP Principles, Type Conversion and Casting."},
            {"file": "JAVA_Module_1.pdf", "page": 3, "text": "Java Development Kit (JDK) equals JRE plus development/debugging tools."},
            {"file": "JAVA_Module_1.pdf", "page": 6, "text": "Encapsulation binds code and data. Polymorphism allows one interface multiple methods."},
            {"file": "JAVA_Module_1.pdf", "page": 22, "text": "Type Conversion and Casting: explicit cast converts incompatible types."},
        ]
        app_module.save_subject_chunks(self.subject_id, multi_chunks)

        # 1. Multi-clause query must pull BOTH polymorphism (p.6) and type conversion (p.22)
        clause_hits, sim = app_module._retrieve_multi_clause_chunks(
            "Explain polymorphism and type conversion.", multi_chunks, top_k=6
        )
        self.assertGreater(sim, 0.0)
        hit_pages = {c["page"] for c in clause_hits}
        self.assertIn(6, hit_pages)
        self.assertIn(22, hit_pages)

        # 2. Practise turn-2 with wrong student answer must anchor on practice_question in ONE Groq call
        mock_call.reset_mock()
        mock_call.return_value = "Not quite — JDK is for Java (JRE + dev tools), not C++. Next question: What does JRE contain?"
        resp = self.client.post(
            "/ask",
            json={
                "subject": self.subject_id,
                "question": "I am not sure, maybe it compiles C++ code?",
                "mode": "direct",
                "explanation_style": "practise",
                "practice_question": "What is the role of the JDK?",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertFalse(data["not_found"])
        self.assertEqual(mock_call.call_count, 1)
        self.assertTrue(any(s["page"] == 3 for s in data["sources"]))

        # 3. Cache-busted assets in index.html
        idx_path = os.path.join(BASE_DIR, "templates", "index.html")
        with open(idx_path, "r", encoding="utf-8") as f:
            idx_html = f.read()
        self.assertRegex(idx_html, r"js/app\.js'\)\s*\}\}\?v=\d+")
        self.assertRegex(idx_html, r"css/styles\.css'\)\s*\}\}\?v=\d+")


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING MASTER ROADMAP INTEGRATION TESTS")
    print("=" * 60)
    unittest.main(verbosity=2)
