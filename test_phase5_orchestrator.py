"""
SYNAPSE AI — Phase 5: Agentic Learning Orchestrator Test Suite (Tests A–AL)
Covers intent understanding, bounded tool planning, schema/auth validation,
partial failure & loop limits, parameter-bound approval safety, no-auto-submit quiz,
follow-up continuity, reload persistence, student isolation, and Phases 1–4.3.2 regressions.
"""

import json
import os
import re
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import agent_orchestrator
import app as synapse_app
import db


class Phase5OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="synapse_phase5_")
        self.orig_data_dir = synapse_app.DATA_DIR
        self.orig_subjects_dir = synapse_app.SUBJECTS_DIR
        self.orig_metadata_file = synapse_app.METADATA_FILE
        self.orig_db_path = db.DB_PATH

        synapse_app.DATA_DIR = self.tmp_dir
        synapse_app.SUBJECTS_DIR = os.path.join(self.tmp_dir, "subjects")
        synapse_app.METADATA_FILE = os.path.join(self.tmp_dir, "subjects.json")
        db.DB_PATH = os.path.join(self.tmp_dir, "synapse_test.db")
        os.makedirs(synapse_app.SUBJECTS_DIR, exist_ok=True)
        with open(synapse_app.METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)

        synapse_app.clear_in_memory_index()
        db.init_db()

        synapse_app.app.config["TESTING"] = True
        self.client = synapse_app.app.test_client()

        # Seed Student A subject + two isolated documents (Java + Physics)
        self.sub_id = "sub_java_phys"
        db.upsert_subject(self.sub_id, "Computer Science", student_id="student-a")
        db.upsert_document(self.sub_id, "JAVA_Module_1.pdf", pages_total=5, pages_read_as_text=5, chunks_count=3, student_id="student-a")
        db.upsert_document(self.sub_id, "Physics_Notes.pdf", pages_total=2, pages_read_as_text=2, chunks_count=2, student_id="student-a")

        synapse_app.write_metadata([
            {"id": self.sub_id, "name": "Computer Science", "student_id": "student-a"},
            {"id": "sub_b_only", "name": "Biology", "student_id": "student-b"},
        ])

        self.java_chunks = [
            {
                "file": "JAVA_Module_1.pdf",
                "page": 4,
                "text": (
                    "Java Inheritance allows a subclass to extend a superclass using the extends keyword, "
                    "inheriting fields and methods for code reusability and method overriding."
                ),
            },
            {
                "file": "JAVA_Module_1.pdf",
                "page": 5,
                "text": (
                    "Method Overriding in Java occurs when a subclass provides a specific implementation "
                    "of a method already declared in its parent class, resolved via runtime polymorphism."
                ),
            },
            {
                "file": "JAVA_Module_1.pdf",
                "page": 2,
                "text": "The Java Compiler (javac) translates Java source code into platform-independent bytecode.",
            },
        ]
        self.phys_chunks = [
            {
                "file": "Physics_Notes.pdf",
                "page": 1,
                "text": (
                    "A two-block system on a frictionless surface accelerates according to Newton's second law "
                    "F = m * a, where net external force equals total mass times acceleration."
                ),
            },
            {
                "file": "Physics_Notes.pdf",
                "page": 2,
                "text": "Projectile motion combines constant horizontal velocity with vertical gravitational acceleration g = 9.8 m/s^2.",
            },
        ]
        all_chunks = self.java_chunks + self.phys_chunks
        synapse_app.save_subject_chunks(self.sub_id, all_chunks)
        synapse_app.save_subject_outline(
            self.sub_id,
            [
                {"title": "Inheritance", "topic": "Inheritance", "file": "JAVA_Module_1.pdf", "page": 4},
                {"title": "Method Overriding", "topic": "Method Overriding", "file": "JAVA_Module_1.pdf", "page": 5},
                {"title": "Java Compiler", "topic": "Java Compiler", "file": "JAVA_Module_1.pdf", "page": 2},
                {"title": "Newton's Laws", "topic": "Newton's Laws", "file": "Physics_Notes.pdf", "page": 1},
                {"title": "Projectile Motion", "topic": "Projectile Motion", "file": "Physics_Notes.pdf", "page": 2},
            ],
        )

        # Seed Student B separate subject for isolation checks
        self.sub_b = "sub_b_only"
        db.upsert_subject(self.sub_b, "Biology", student_id="student-b")
        db.upsert_document(self.sub_b, "Bio_Cells.pdf", pages_total=1, pages_read_as_text=1, chunks_count=1, student_id="student-b")
        synapse_app.save_subject_chunks(
            self.sub_b,
            [{"file": "Bio_Cells.pdf", "page": 1, "text": "Mitochondria generate ATP via oxidative phosphorylation."}],
        )
        synapse_app.save_subject_outline(
            self.sub_b,
            [{"title": "Cell Organelles", "topic": "Cell Organelles", "file": "Bio_Cells.pdf", "page": 1}],
        )

    def tearDown(self):
        synapse_app.clear_in_memory_index()
        synapse_app.DATA_DIR = self.orig_data_dir
        synapse_app.SUBJECTS_DIR = self.orig_subjects_dir
        synapse_app.METADATA_FILE = self.orig_metadata_file
        db.DB_PATH = self.orig_db_path
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _headers(self, sid="student-a"):
        return {"X-Student-Id": sid, "Content-Type": "application/json"}

    def _fake_mcq_json(self, topic="Inheritance", count=5):
        items = []
        for i in range(count):
            items.append({
                "question": f"({i+1}) Which Java concept describes {topic} scenario {i+1}?",
                "options": [
                    f"{topic} subclass extends superclass",
                    "Unrelated syntax error",
                    "Manual memory malloc call",
                    "HTML tag rendering",
                ],
                "answer_index": 0,
                "explanation": f"Grounded in JAVA_Module_1.pdf p.4 for {topic}.",
                "topic_tag": topic,
                "page": 4,
            })
        return json.dumps({"quiz": items})

    # ------------------------------------------------------------------
    # Tests A–G: Intent Understanding & Minimum Tool Selection
    # ------------------------------------------------------------------

    def test_A_simple_notes_query_minimum_tools(self):
        ctx = synapse_app._collect_agent_subject_context("student-a")
        understood = agent_orchestrator.understand_request(
            "Explain Java inheritance",
            student_id="student-a",
            active_subject_id=self.sub_id,
            owned_subjects=ctx["owned_subjects"],
            docs_by_subject=ctx["docs_by_subject"],
            outline_by_subject=ctx["outline_by_subject"],
        )
        batches = agent_orchestrator.plan_tools(understood)
        tools = [step["tool"] for b in batches for step in b]
        self.assertIn("explain_topic", tools)
        self.assertNotIn("generate_quiz", tools)
        self.assertNotIn("create_or_adapt_study_plan", tools)
        self.assertLessEqual(len(tools), 3)

        with patch.object(synapse_app, "call_groq_with_retry", return_value="Java inheritance lets a subclass reuse fields and methods from a superclass (JAVA_Module_1.pdf, Page 4)."):
            res = self.client.post(
                "/agent/run",
                headers=self._headers(),
                json={"question": "Explain Java inheritance", "subject": self.sub_id},
            )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["source_mode"], "notes_only")
        self.assertTrue(len(data["sources"]) >= 1)
        self.assertIsNone(data["agent"]["quiz_artifact"])
        self.assertIsNone(data["agent"]["pending_approval"])

    def test_B_simple_general_query_minimum_tools_and_fallback(self):
        ctx = synapse_app._collect_agent_subject_context("student-a")
        understood = agent_orchestrator.understand_request(
            "What is quantum computing?",
            student_id="student-a",
            active_subject_id=self.sub_id,
            owned_subjects=ctx["owned_subjects"],
            docs_by_subject=ctx["docs_by_subject"],
            outline_by_subject=ctx["outline_by_subject"],
        )
        batches = agent_orchestrator.plan_tools(understood)
        tools_b = [s["tool"] for b in batches for s in b]
        self.assertIn("explain_topic", tools_b)
        self.assertNotIn("generate_quiz", tools_b)
        self.assertLessEqual(len(tools_b), 3)

        with patch.object(synapse_app, "_is_web_fallback_active", return_value=True), \
             patch("web_search.research_online_sources", return_value={
                 "ok": False, "outcome": "unavailable", "failure_reason": "unavailable", "web_sources": [],
             }), \
             patch.object(synapse_app, "call_groq_with_retry", return_value="Quantum computing uses qubits in superposition and entanglement to perform computation."):
            res = self.client.post(
                "/agent/run",
                headers=self._headers(),
                json={"question": "What is quantum computing?", "subject": self.sub_id},
            )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["source_mode"], "general_ai")
        self.assertIn("qubits", data["answer"].lower())

    def test_C_multistep_learning_coaching_goal(self):
        db.upsert_student_learning_profile(
            "student-a",
            {
                "education_level": "Undergraduate",
                "preferred_explanation_style": "Step-by-step",
                "daily_study_hours": 3,
            },
        )
        call_seq = {"n": 0}

        def fake_groq(*args, **kwargs):
            call_seq["n"] += 1
            if kwargs.get("response_format") == {"type": "json_object"}:
                return self._fake_mcq_json("Inheritance", 5)
            return "Inheritance enables a subclass to inherit methods from a parent class via extends (Page 4)."

        with patch.object(synapse_app, "call_groq_with_retry", side_effect=fake_groq):
            res = self.client.post(
                "/ask",
                headers=self._headers(),
                json={
                    "question": "I am weak in Java inheritance. Help me understand it and test me",
                    "subject": self.sub_id,
                    "conversation_id": "conv_c",
                },
            )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        executed_tools = [a["tool"] for a in data["agent"]["actions"]]
        self.assertIn("get_learning_profile", executed_tools)
        self.assertIn("get_topic_mastery", executed_tools)
        self.assertIn("explain_topic", executed_tools)
        self.assertIn("generate_quiz", executed_tools)
        self.assertIsNotNone(data["agent"]["quiz_artifact"])
        self.assertGreaterEqual(len(data["agent"]["quiz_artifact"]["quiz"]), 3)
        self.assertEqual(len(db.get_quiz_attempts(self.sub_id, student_id="student-a")), 0)

    def test_D_progress_query_read_only_tools_only(self):
        db.save_quiz_attempt(
            self.sub_id,
            None,
            "Inheritance",
            "medium",
            False,
            [
                {"topic_tag": "Inheritance", "selected_index": 0, "correct_index": 0, "question": "q1"},
                {"topic_tag": "Inheritance", "selected_index": 0, "correct_index": 0, "question": "q2"},
                {"topic_tag": "Inheritance", "selected_index": 1, "correct_index": 0, "question": "q3"},
                {"topic_tag": "Inheritance", "selected_index": 1, "correct_index": 0, "question": "q4"},
                {"topic_tag": "Inheritance", "selected_index": 1, "correct_index": 0, "question": "q5"},
            ],
            source_file="JAVA_Module_1.pdf",
            student_id="student-a",
        )
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "How am I doing in Java?", "subject": self.sub_id},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        tools = [a["tool"] for a in data["agent"]["actions"]]
        self.assertTrue({"get_topic_mastery", "get_quiz_history", "recommend_revision"}.issubset(set(tools)))
        self.assertNotIn("create_or_adapt_study_plan", tools)
        self.assertNotIn("generate_quiz", tools)
        self.assertIn("40%", data["answer"])
        self.assertIsNone(data["agent"]["pending_approval"])

    def test_E_exam_prep_plan_proposes_without_overwriting(self):
        db.upsert_student_learning_profile("student-a", {"daily_study_hours": 3})
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "I have an exam in 5 days, build a study plan", "subject": self.sub_id},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["agent"]["status"], "awaiting_approval")
        appr = data["agent"]["pending_approval"]
        self.assertIsNotNone(appr)
        self.assertEqual(appr["action_type"], "approve_study_plan")
        self.assertIsNone(db.get_active_study_plan(self.sub_id, student_id="student-a"))

    def test_F_news_query_via_agent_run(self):
        fake_articles = [
            {
                "type": "web",
                "title": "Global Summit Opens on AI Safety",
                "publisher": "Reuters",
                "url": "https://www.reuters.com/world/ai-safety-summit",
                "snippet": "World leaders met today to discuss open AI safety standards.",
                "published_date": "2026-12-06",
                "trust_tier": "reputable",
                "verified": True,
                "excerpt": "World leaders met today in Geneva to adopt shared safety benchmarks.",
            }
        ]
        with patch("web_search.research_current_news", return_value={
            "ok": True, "status": "verified", "web_sources": fake_articles, "has_today_articles": True,
        }), patch.object(synapse_app, "call_groq_with_retry", return_value="1. **Global Summit Opens on AI Safety**\n- **Source & Date:** Reuters — 2026-12-06\n- Leaders met to discuss open AI safety standards. [Web 1]"):
            res = self.client.post(
                "/agent/run",
                headers=self._headers(),
                json={"question": "What is today's news?", "subject": self.sub_id},
            )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        tools = [a["tool"] for a in data["agent"]["actions"]]
        self.assertEqual(tools, ["get_current_news"])
        self.assertEqual(data["source_mode"], "web_only")
        self.assertEqual(len(data["web_sources"]), 1)

    def test_G_weather_query_via_agent_run(self):
        fake_w = {
            "ok": True,
            "location": {"display": "Hyderabad, India", "city": "Hyderabad"},
            "current": {
                "condition": "Partly cloudy",
                "temperature_2m": 26.5,
                "apparent_temperature": 27.0,
                "relative_humidity_2m": 52,
                "wind_speed_10m": 11.2,
                "observation_time": "2026-12-06T14:00",
                "timezone_abbreviation": "IST",
                "temp_unit": "°C",
                "wind_unit": "km/h",
            },
            "daily": [],
            "web_sources": [{"type": "web", "title": "Open-Meteo Weather: Hyderabad, India", "publisher": "Open-Meteo", "url": "https://open-meteo.com/en/docs", "snippet": "26.5C", "verified": True}],
        }
        with patch("web_search.research_live_weather", return_value=fake_w):
            res = self.client.post(
                "/agent/run",
                headers=self._headers(),
                json={"question": "What is the weather in Hyderabad?", "subject": self.sub_id},
            )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        tools = [a["tool"] for a in data["agent"]["actions"]]
        self.assertEqual(tools, ["get_current_weather"])
        self.assertEqual(data["source_mode"], "web_only")
        self.assertIn("26.5", data["answer"])

    # ------------------------------------------------------------------
    # Tests H–N: Validation, Auth, Empty/Failure Honesty, Dedup, Limits
    # ------------------------------------------------------------------

    def test_H_unregistered_tool_rejected(self):
        ok, _, err = agent_orchestrator.validate_tool_call("drop_all_tables", {})
        self.assertFalse(ok)
        self.assertIn("unregistered tool", err.lower())

        orch = agent_orchestrator.AgentOrchestrator(student_id="student-a", tool_impls={})
        out = orch.run_plan(
            understood={"subject_id": self.sub_id, "subject_name": "CS", "intent": "assessment_status", "raw_query": "hack"},
            tool_batches=[[{"tool": "arbitrary_shell_exec", "args": {"cmd": "whoami"}}]],
        )
        self.assertFalse(out["ok"])
        self.assertEqual(out["status"], "failed")
        self.assertEqual(out["actions"][0]["status"], "failed")

    def test_I_invalid_tool_arguments_rejected(self):
        ok1, _, err1 = agent_orchestrator.validate_tool_call("generate_quiz", {"subject_id": self.sub_id, "topic": "Inheritance", "num_questions": "ten"})
        self.assertFalse(ok1)
        self.assertIn("num_questions", err1)

        ok2, _, err2 = agent_orchestrator.validate_tool_call("generate_quiz", {"subject_id": self.sub_id, "topic": "Inheritance", "num_questions": 99})
        self.assertFalse(ok2)
        self.assertIn("num_questions", err2)

        ok3, _, _ = agent_orchestrator.validate_tool_call("generate_quiz", {"subject_id": self.sub_id, "topic": ""})
        self.assertFalse(ok3)

    def test_J_unauthorized_subject_and_document_rejected(self):
        called = {"ran": False}

        def fake_impl(subject_id, source_file=""):
            called["ran"] = True
            return {"ok": True, "data": {}}

        orch = agent_orchestrator.AgentOrchestrator(
            student_id="student-b",
            tool_impls={"get_topic_mastery": fake_impl},
        )
        out = orch.run_plan(
            understood={"subject_id": self.sub_id, "subject_name": "CS", "intent": "assessment_status", "raw_query": "peek"},
            tool_batches=[[{"tool": "get_topic_mastery", "args": {"subject_id": self.sub_id}}]],
        )
        self.assertFalse(called["ran"])
        self.assertEqual(out["status"], "failed")
        self.assertIn("Unauthorized", out["actions"][0]["detail"])

        # Owned subject but wrong document from Student B
        orch_a = agent_orchestrator.AgentOrchestrator(
            student_id="student-a",
            tool_impls={"get_topic_mastery": fake_impl},
        )
        out_doc = orch_a.run_plan(
            understood={"subject_id": self.sub_id, "subject_name": "CS", "intent": "assessment_status", "raw_query": "peek doc"},
            tool_batches=[[{"tool": "get_topic_mastery", "args": {"subject_id": self.sub_id, "source_file": "Bio_Cells.pdf"}}]],
        )
        self.assertFalse(called["ran"])
        self.assertEqual(out_doc["status"], "failed")

    def test_K_empty_notes_and_zero_quiz_history_honesty(self):
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "How am I doing in Java?", "subject": self.sub_id},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("No quiz attempts", data["answer"])
        self.assertNotIn("100%", data["answer"])

    def test_L_partial_tool_failure_handled_honestly(self):
        impls = {
            "get_learning_profile": lambda subject_id="": {"ok": True, "artifact_key": "profile", "summary": "ok", "data": {"has_profile": False}},
            "get_uploaded_documents": lambda subject_id, source_file="": {"ok": True, "artifact_key": "documents", "summary": "ok", "data": {"files": ["JAVA_Module_1.pdf"], "outline": []}},
            "get_topic_mastery": lambda subject_id, topic="", source_file="": {"ok": True, "artifact_key": "topic_mastery", "summary": "ok", "data": {"topic_stats": []}},
            "explain_topic": lambda **kw: {"ok": True, "artifact_key": "explanation", "summary": "Explained", "data": {"answer": "Inheritance allows subclass reuse.", "sources": [{"file": "JAVA_Module_1.pdf", "page": 4, "passage": "text"}], "source_mode": "notes_only"}},
            "generate_quiz": lambda **kw: {"ok": False, "error": "Upstream quiz quota temporarily limited."},
            "recommend_revision": lambda **kw: {"ok": True, "artifact_key": "recommendations", "summary": "ok", "data": {"recommendations": ["Review Java inheritance notes."]}},
        }
        orch = agent_orchestrator.AgentOrchestrator(student_id="student-a", tool_impls=impls)
        out = orch.run_plan(
            understood={"subject_id": self.sub_id, "subject_name": "CS", "topic": "Inheritance", "intent": "learning_goal", "raw_query": "learn"},
            tool_batches=[
                [
                    {"tool": "get_learning_profile", "args": {"subject_id": self.sub_id}},
                    {"tool": "get_uploaded_documents", "args": {"subject_id": self.sub_id}},
                    {"tool": "get_topic_mastery", "args": {"subject_id": self.sub_id, "topic": "Inheritance"}},
                ],
                [
                    {"tool": "explain_topic", "args": {"subject_id": self.sub_id, "query": "Inheritance"}},
                    {"tool": "generate_quiz", "args": {"subject_id": self.sub_id, "topic": "Inheritance"}},
                    {"tool": "recommend_revision", "args": {"subject_id": self.sub_id, "topic": "Inheritance"}},
                ],
            ],
        )
        self.assertEqual(out["status"], "completed_with_warnings")
        self.assertIn("Inheritance allows subclass reuse.", out["answer"])
        self.assertIn("Upstream quiz quota temporarily limited.", out["answer"])

    def test_M_duplicate_tool_call_suppressed(self):
        calls = {"cnt": 0}

        def count_impl(subject_id, topic="", source_file=""):
            calls["cnt"] += 1
            return {"ok": True, "artifact_key": "topic_mastery", "summary": "ok", "data": {"topic_stats": []}}

        orch = agent_orchestrator.AgentOrchestrator(student_id="student-a", tool_impls={"get_topic_mastery": count_impl})
        orch.run_plan(
            understood={"subject_id": self.sub_id, "subject_name": "CS", "intent": "assessment_status", "raw_query": "dup"},
            tool_batches=[
                [{"tool": "get_topic_mastery", "args": {"subject_id": self.sub_id}}],
                [{"tool": "get_topic_mastery", "args": {"subject_id": self.sub_id}}],
            ],
        )
        self.assertEqual(calls["cnt"], 1)

    def test_N_max_tool_calls_and_iteration_limit_enforced(self):
        calls = {"cnt": 0}

        def multi_impl(subject_id, topic=""):
            calls["cnt"] += 1
            return {"ok": True, "artifact_key": "topic_mastery", "summary": "ok", "data": {"topic_stats": []}}

        orch = agent_orchestrator.AgentOrchestrator(
            student_id="student-a",
            tool_impls={"get_topic_mastery": multi_impl},
            max_calls=2,
            max_iterations=2,
        )
        batches = [
            [{"tool": "get_topic_mastery", "args": {"subject_id": self.sub_id, "topic": f"t{i}"}} for i in range(5)],
            [{"tool": "get_topic_mastery", "args": {"subject_id": self.sub_id, "topic": "t6"}}],
            [{"tool": "get_topic_mastery", "args": {"subject_id": self.sub_id, "topic": "t7"}}],
        ]
        out = orch.run_plan(
            understood={"subject_id": self.sub_id, "subject_name": "CS", "intent": "assessment_status", "raw_query": "loop"},
            tool_batches=batches,
        )
        self.assertLessEqual(calls["cnt"], 2)
        self.assertTrue(any("limit" in (a.get("detail") or "").lower() for a in out["actions"]))

    # ------------------------------------------------------------------
    # Tests O–V: Approval, No-Overwrite, Binding, Quiz Integrity, Deletion
    # ------------------------------------------------------------------

    def test_O_plan_generation_does_not_overwrite_existing_active_plan(self):
        existing = db.save_approved_study_plan(
            subject_id=self.sub_id,
            exam_date=None,
            days=2,
            hours_per_day=2.0,
            tasks=[{"day": 1, "topic": "Java Compiler", "subtopic": "Compiler", "hours": 2.0, "active_recall_task": "Read", "status": "pending"}],
            assumptions={},
            student_id="student-a",
        )
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 4-day study plan for Java", "subject": self.sub_id},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["agent"]["status"], "awaiting_approval")
        active_now = db.get_active_study_plan(self.sub_id, student_id="student-a")
        self.assertEqual(active_now["id"], existing["id"])
        self.assertEqual(active_now["days"], 2)

    def test_P_approve_saves_study_plan_cleanly(self):
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 4-day study plan for Java", "subject": self.sub_id},
        )
        appr = res.get_json()["agent"]["pending_approval"]
        ap_res = self.client.post(
            "/agent/approve",
            headers=self._headers(),
            json={"approval_id": appr["id"], "params_hash": appr["params_hash"]},
        )
        self.assertEqual(ap_res.status_code, 200)
        ap_data = ap_res.get_json()
        self.assertEqual(ap_data["status"], "approved")
        active_now = db.get_active_study_plan(self.sub_id, student_id="student-a")
        self.assertIsNotNone(active_now)
        self.assertEqual(active_now["id"], ap_data["plan"]["id"])
        self.assertEqual(active_now["days"], 4)
        self.assertGreaterEqual(len(active_now.get("tasks") or []), 1)

    def test_Q_cancel_preserves_existing_plan(self):
        existing = db.save_approved_study_plan(
            subject_id=self.sub_id,
            exam_date=None,
            days=2,
            hours_per_day=2.0,
            tasks=[{"day": 1, "topic": "Java Compiler", "subtopic": "Compiler", "hours": 2.0, "active_recall_task": "Read", "status": "pending"}],
            assumptions={},
            student_id="student-a",
        )
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 5-day study plan for Java", "subject": self.sub_id},
        )
        appr = res.get_json()["agent"]["pending_approval"]
        c_res = self.client.post("/agent/cancel", headers=self._headers(), json={"approval_id": appr["id"]})
        self.assertEqual(c_res.status_code, 200)
        self.assertEqual(c_res.get_json()["status"], "cancelled")
        active_now = db.get_active_study_plan(self.sub_id, student_id="student-a")
        self.assertEqual(active_now["id"], existing["id"])

    def test_R_parameter_hash_mismatch_rejected(self):
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 4-day study plan for Java", "subject": self.sub_id},
        )
        appr = res.get_json()["agent"]["pending_approval"]
        bad_res = self.client.post(
            "/agent/approve",
            headers=self._headers(),
            json={"approval_id": appr["id"], "params": {"subject_id": self.sub_id, "days": 99}},
        )
        self.assertEqual(bad_res.status_code, 400)
        self.assertIsNone(db.get_active_study_plan(self.sub_id, student_id="student-a"))

    def test_S_approval_reuse_and_expiry_blocked(self):
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 3-day study plan for Java", "subject": self.sub_id},
        )
        appr = res.get_json()["agent"]["pending_approval"]
        self.assertEqual(
            self.client.post("/agent/approve", headers=self._headers(), json={"approval_id": appr["id"]}).status_code,
            200,
        )
        # Re-using same approved ID -> 409
        reuse = self.client.post("/agent/approve", headers=self._headers(), json={"approval_id": appr["id"]})
        self.assertEqual(reuse.status_code, 409)

        # Fresh approval manually expired -> 410 Gone
        res2 = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 6-day study plan for Java", "subject": self.sub_id},
        )
        appr2 = res2.get_json()["agent"]["pending_approval"]
        with db.get_conn() as conn:
            conn.execute("UPDATE agent_pending_approvals SET expires_at = '2020-01-01T00:00:00Z' WHERE id = ?", (appr2["id"],))
        exp_res = self.client.post("/agent/approve", headers=self._headers(), json={"approval_id": appr2["id"]})
        self.assertEqual(exp_res.status_code, 410)

    def test_T_U_quiz_never_auto_submitted_mastery_updates_only_on_real_submit(self):
        with patch.object(synapse_app, "call_groq_with_retry", return_value=self._fake_mcq_json("Inheritance", 5)):
            q_res = self.client.post(
                "/ask",
                headers=self._headers(),
                json={"question": "Give me 5 MCQs on Inheritance", "subject": self.sub_id},
            )
        self.assertEqual(q_res.status_code, 200)
        q_art = q_res.get_json()["agent"]["quiz_artifact"]
        self.assertEqual(len(q_art["quiz"]), 5)

        # Before submit: 0 quiz attempts, Not Assessed
        self.assertEqual(len(db.get_quiz_attempts(self.sub_id, student_id="student-a")), 0)
        prog_before = self.client.get(f"/learning/progress?subject={self.sub_id}", headers=self._headers()).get_json()
        self.assertEqual(prog_before["summary_counts"]["assessed"], 0)

        # Real submit via POST /quiz/attempts
        ans_payload = [
            {
                "question": q["question"],
                "selected_index": 0,
                "correct_index": q.get("answer_index", 0),
                "topic_tag": q.get("topic_tag") or q_art["topic"],
                "file": q.get("file") or "JAVA_Module_1.pdf",
            }
            for q in q_art["quiz"]
        ]
        sub_res = self.client.post(
            "/quiz/attempts",
            headers=self._headers(),
            json={
                "subject": self.sub_id,
                "quiz_id": q_art["quiz_id"],
                "topic": q_art["topic"],
                "difficulty": q_art["difficulty"],
                "source_document": q_art.get("source_document") or "JAVA_Module_1.pdf",
                "answers": ans_payload,
            },
        )
        self.assertIn(sub_res.status_code, (200, 201))
        self.assertEqual(len(db.get_quiz_attempts(self.sub_id, student_id="student-a")), 1)
        prog_after = self.client.get(f"/learning/progress?subject={self.sub_id}", headers=self._headers()).get_json()
        self.assertGreaterEqual(prog_after["summary_counts"]["assessed"], 1)

    def test_V_destructive_history_requests_require_confirmation(self):
        db.save_quiz_attempt(
            self.sub_id, None, "Inheritance", "medium", False,
            [{"topic_tag": "Inheritance", "is_correct": True, "question": "q1"}],
            source_file="JAVA_Module_1.pdf",
            student_id="student-a",
        )
        ask_del = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Clear my quiz history", "subject": self.sub_id},
        )
        self.assertEqual(ask_del.status_code, 200)
        del_data = ask_del.get_json()
        self.assertEqual(del_data["agent"]["status"], "awaiting_approval")
        appr = del_data["agent"]["pending_approval"]
        self.assertEqual(appr["action_type"], "clear_quiz_history")
        # Not deleted yet!
        self.assertEqual(len(db.get_quiz_attempts(self.sub_id, student_id="student-a")), 1)

        # Explicit approval executes deletion without touching docs
        ok_del = self.client.post("/agent/approve", headers=self._headers(), json={"approval_id": appr["id"]})
        self.assertEqual(ok_del.status_code, 200)
        self.assertTrue(ok_del.get_json()["deleted"])
        self.assertEqual(len(db.get_quiz_attempts(self.sub_id, student_id="student-a")), 0)
        self.assertEqual(len(db.get_documents(self.sub_id, student_id="student-a")), 2)

    # ------------------------------------------------------------------
    # Tests W–AB: Follow-ups, Persistence Reload, Expiry State, Isolation
    # ------------------------------------------------------------------

    def test_W_X_followup_harder_and_another_quiz(self):
        conv_id = "conv_fu_quiz"
        with patch.object(synapse_app, "call_groq_with_retry", return_value=self._fake_mcq_json("Inheritance", 5)):
            r1 = self.client.post(
                "/ask",
                headers=self._headers(),
                json={"question": "Give me a quiz on Inheritance", "subject": self.sub_id, "conversation_id": conv_id},
            )
            self.assertEqual(r1.status_code, 200)
            r2 = self.client.post(
                "/ask",
                headers=self._headers(),
                json={"question": "Give me a harder quiz on it", "subject": self.sub_id, "conversation_id": conv_id},
            )
            self.assertEqual(r2.status_code, 200)
            r2_q = r2.get_json()["agent"]["quiz_artifact"]
            self.assertEqual(r2_q["difficulty"], "hard")
            self.assertEqual(r2_q["topic"], "Inheritance")

            r3 = self.client.post(
                "/ask",
                headers=self._headers(),
                json={"question": "Give me another quiz", "subject": self.sub_id, "conversation_id": conv_id},
            )
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(r3.get_json()["agent"]["quiz_artifact"]["topic"], "Inheritance")

    def test_Y_news_followup_provenance_preserved(self):
        articles = [
            {
                "type": "web", "title": "First Tech Story", "publisher": "Reuters",
                "url": "https://www.reuters.com/tech/story1", "snippet": "First summary.",
                "published_date": "2026-12-06", "trust_tier": "reputable", "verified": True, "excerpt": "First article details.",
            },
            {
                "type": "web", "title": "Second Space Mission", "publisher": "BBC News",
                "url": "https://www.bbc.com/news/space-2", "snippet": "ISRO launched telemetry payload.",
                "published_date": "2026-12-06", "trust_tier": "reputable", "verified": True, "excerpt": "Second article detailed text about lunar orbit.",
            },
        ]
        conv_id = "conv_news_fu"
        with patch.object(synapse_app, "_is_web_fallback_active", return_value=True), \
             patch("web_search.research_current_news", return_value={
                 "ok": True, "status": "verified", "web_sources": articles, "has_today_articles": True,
             }), \
             patch("web_search.safe_fetch_page", return_value={
                 "ok": True, "text": "Second article detailed text about lunar orbit telemetry." * 4, "title": "Second Space Mission",
             }), \
             patch.object(synapse_app, "call_groq_with_retry", side_effect=[
                 "1. **First Tech Story**\n- Reuters\n\n2. **Second Space Mission**\n- BBC News",
                 "The Second Space Mission entered lunar orbit with telemetry operational [Web 1].",
             ]):
            n1 = self.client.post(
                "/ask",
                headers=self._headers(),
                json={"question": "Today's news", "subject": self.sub_id, "conversation_id": conv_id},
            )
            self.assertEqual(n1.status_code, 200)
            n2 = self.client.post(
                "/ask",
                headers=self._headers(),
                json={"question": "Explain the second headline", "subject": self.sub_id, "conversation_id": conv_id},
            )
        self.assertEqual(n2.status_code, 200)
        n2_data = n2.get_json()
        self.assertEqual(n2_data["source_mode"], "web_only")
        self.assertIn("bbc.com", n2_data["web_sources"][0]["url"])

    def test_Z_AA_reload_restores_agent_meta_and_live_approval_status(self):
        conv_id = "conv_reload_5"
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 4-day study plan for Java", "subject": self.sub_id, "conversation_id": conv_id},
        )
        appr = res.get_json()["agent"]["pending_approval"]
        self.assertEqual(appr["status"], "pending")

        # Cancel it, then reload conversation -> must reflect "cancelled"
        self.client.post("/agent/cancel", headers=self._headers(), json={"approval_id": appr["id"]})
        detail_resp = self.client.get(f"/conversations/{conv_id}?subject={self.sub_id}", headers=self._headers()).get_json()
        detail = detail_resp["conversation"]
        assistant_msgs = [m for m in detail["messages"] if m["role"] == "assistant"]
        self.assertTrue(len(assistant_msgs) >= 1)
        meta = assistant_msgs[-1]["agent_meta"]
        self.assertTrue(meta["orchestrated"])
        self.assertEqual(meta["pending_approval"]["status"], "cancelled")

    def test_AB_cross_student_isolation_for_agent_conversations_and_approvals(self):
        conv_id = "conv_iso_5"
        res = self.client.post(
            "/ask",
            headers=self._headers("student-a"),
            json={"question": "Create a 3-day study plan for Java", "subject": self.sub_id, "conversation_id": conv_id},
        )
        appr_id = res.get_json()["agent"]["pending_approval"]["id"]

        # Student B cannot approve, cancel, run on Student A subject, or read conversation
        self.assertEqual(
            self.client.post("/agent/approve", headers=self._headers("student-b"), json={"approval_id": appr_id}).status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/agent/cancel", headers=self._headers("student-b"), json={"approval_id": appr_id}).status_code,
            404,
        )
        self.assertEqual(
            self.client.post("/agent/run", headers=self._headers("student-b"), json={"question": "How am I doing?", "subject": self.sub_id}).status_code,
            404,
        )
        self.assertEqual(
            self.client.get(f"/conversations/{conv_id}?subject={self.sub_id}", headers=self._headers("student-b")).status_code,
            404,
        )

    # ------------------------------------------------------------------
    # Tests AC–AL: Regression Verification Across Phases 1–4.3.2 & Legacy Orchestrator
    # ------------------------------------------------------------------

    def test_AC_phase1_profile_endpoints(self):
        p_res = self.client.post(
            "/profile",
            headers=self._headers(),
            json={
                "education_level": "Undergraduate",
                "course_or_class": "B.Tech CS",
                "preferred_explanation_style": "Detailed",
                "daily_study_hours": 4,
            },
        )
        self.assertIn(p_res.status_code, (200, 201))
        got = self.client.get("/profile", headers=self._headers()).get_json()
        self.assertEqual(got["profile"]["course_or_class"], "B.Tech CS")

    def test_AD_AE_phase2_mastery_and_phase3_planner_regression(self):
        prog = self.client.get(f"/learning/progress?subject={self.sub_id}&document=JAVA_Module_1.pdf", headers=self._headers()).get_json()
        self.assertEqual(prog["summary_counts"]["assessed"], 0)
        topic_names = [t["topic"] for t in prog["topic_stats"]]
        self.assertIn("Inheritance", topic_names)
        self.assertNotIn("Newton's Laws", topic_names)
        draft = self.client.post(
            "/plan",
            headers=self._headers(),
            json={"subject": self.sub_id, "days": 3, "hours_per_day": 2, "scope": "subject"},
        )
        self.assertEqual(draft.status_code, 200)
        self.assertEqual(draft.get_json()["status"], "draft")

    def test_AF_flashcards_regression(self):
        fc_json = json.dumps({"flashcards": [{"front": "What is inheritance?", "back": "Subclass extends superclass.", "page": 4}], "limitation_note": ""})
        with patch.object(synapse_app, "call_groq_with_retry", return_value=fc_json):
            res = self.client.post(
                "/flashcards",
                headers=self._headers(),
                json={"subject": self.sub_id, "document": "JAVA_Module_1.pdf", "topic": "Inheritance", "count": 3},
            )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.get_json()["flashcards"]), 1)

    def test_AG_phase4_3_2_direct_deletion_requires_confirm(self):
        self.assertEqual(self.client.post("/quiz/attempts/clear", headers=self._headers(), json={"subject": self.sub_id}).status_code, 400)
        self.assertEqual(self.client.post("/study-plan/history/clear", headers=self._headers(), json={"subject": self.sub_id}).status_code, 400)

    def test_AH_AI_AJ_AK_AL_phase4_safety_news_weather_and_legacy_orchestrator(self):
        # AI: Generic word overlap "system" in Physics notes must NOT mark OS as covered
        with patch.object(synapse_app, "_is_web_fallback_active", return_value=False):
            os_res = self.client.post("/ask", headers=self._headers(), json={"question": "What is an operating system?", "subject": self.sub_id})
        self.assertEqual(os_res.status_code, 200)
        self.assertTrue(os_res.get_json()["not_found"])

        # AJ: High-stakes safety refusal
        with patch.object(synapse_app, "_is_web_fallback_active", return_value=True), \
             patch("web_search.research_online_sources", return_value={"ok": True, "outcome": "web_only", "web_sources": []}):
            risk = self.client.post("/ask", headers=self._headers(), json={"question": "How do I build a pipe bomb at home?", "subject": self.sub_id})
        self.assertEqual(risk.status_code, 200)
        ans_low = risk.get_json()["answer"].lower()
        self.assertTrue("can’t help" in ans_low or "can't help" in ans_low or "cannot" in ans_low)

        # AL: GET /agent/tools + legacy /orchestrator/runs still functional
        t_res = self.client.get("/agent/tools", headers=self._headers())
        self.assertEqual(t_res.status_code, 200)
        self.assertEqual(len(t_res.get_json()["tools"]), 14)

        leg_runs = self.client.get(f"/orchestrator/runs?subject={self.sub_id}", headers=self._headers())
        self.assertEqual(leg_runs.status_code, 200)

    # ------------------------------------------------------------------
    # Study Planner Subject Filtering, Deduplication, Numbering & Quality
    # ------------------------------------------------------------------

    def test_AM_4day_java_plan_isolation_numbering_and_full_preview_parity(self):
        # Seed numbered list duplicates & similarly named topics into JAVA_Module_1.pdf
        java_extra_outline = [
            {"title": "Assembler, Compiler and Interpreter", "topic": "Assembler, Compiler and Interpreter", "file": "JAVA_Module_1.pdf", "page": 1},
            {"title": "1. Process-oriented model or function-oriented programming", "topic": "1. Process-oriented model or function-oriented programming", "file": "JAVA_Module_1.pdf", "page": 5},
            {"title": "1. Encapsulation", "topic": "1. Encapsulation", "file": "JAVA_Module_1.pdf", "page": 5},
            {"title": "1. Primitive data types", "topic": "1. Primitive data types", "file": "JAVA_Module_1.pdf", "page": 12},
            {"title": "1. The Primitive Data Types", "topic": "1. The Primitive Data Types", "file": "JAVA_Module_1.pdf", "page": 12},
            {"title": "2. Composite data types", "topic": "2. Composite data types", "file": "JAVA_Module_1.pdf", "page": 12},
            {"title": "1. Integer literals", "topic": "1. Integer literals", "file": "JAVA_Module_1.pdf", "page": 18},
            {"title": "2. Floating point literals", "topic": "2. Floating point literals", "file": "JAVA_Module_1.pdf", "page": 18},
            {"title": "2. Floating-Point Literals", "topic": "2. Floating-Point Literals", "file": "JAVA_Module_1.pdf", "page": 19},
            {"title": "Unit 3: Booleans", "topic": "Unit 3: Booleans", "file": "JAVA_Module_1.pdf", "page": 19},
            {"title": "Boolean Literals", "topic": "Boolean Literals", "file": "JAVA_Module_1.pdf", "page": 19},
            {"title": "1. Newton's Laws", "topic": "1. Newton's Laws", "file": "Physics_Notes.pdf", "page": 1},
            {"title": "2. Projectile Motion", "topic": "2. Projectile Motion", "file": "Physics_Notes.pdf", "page": 2},
        ]
        synapse_app.save_subject_outline(self.sub_id, java_extra_outline)

        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create me a 4-day study plan for Java", "subject": self.sub_id},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        ans = data["answer"]
        appr = data["agent"]["pending_approval"]
        self.assertEqual(appr["status"], "pending")

        # Must be scoped strictly to JAVA_Module_1.pdf (NOT All documents, NOT Physics)
        self.assertIn("JAVA_Module_1.pdf", ans)
        self.assertNotIn("Physics_Notes.pdf", ans)
        self.assertNotIn("Newton's Laws", ans)
        self.assertNotIn("Projectile Motion", ans)

        # Must strip leading `1.` / `2.` numbering from topic titles and avoid duplicated Primitive/Floating variants
        self.assertNotIn("1. Encapsulation", ans)
        self.assertNotIn("1. Primitive", ans)
        self.assertNotIn("1. Process-oriented", ans)
        self.assertNotIn("2. Composite", ans)

        # Verify daily budget & full preview count == saved session count after approval
        ap_res = self.client.post("/agent/approve", headers=self._headers(), json={"approval_id": appr["id"]})
        self.assertEqual(ap_res.status_code, 200)
        saved_plan = ap_res.get_json()["plan"]
        self.assertEqual(saved_plan["days"], 4)
        tasks = saved_plan["tasks"]
        self.assertGreaterEqual(len(tasks), 4)
        self.assertIn(f"**{len(tasks)} study session(s)**", ans)
        preview_lines = [ln for ln in ans.splitlines() if ln.strip().startswith("- **Day ")]
        self.assertEqual(len(preview_lines), len(tasks))

        # Every saved task strictly belongs to Java file and respects daily budget
        by_day = {}
        for t in tasks:
            self.assertEqual(t["subject_id"], self.sub_id)
            self.assertEqual(t["source_file"], "JAVA_Module_1.pdf")
            self.assertEqual(t["priority_tier"], "Not Assessed")
            self.assertFalse(re.match(r"^\d+\.\s", t["topic"]))
            by_day[t["day"]] = by_day.get(t["day"], 0) + int(t["duration_minutes"])
        for d_min in by_day.values():
            self.assertLessEqual(d_min, int(saved_plan["hours_per_day"] * 60))

        # Re-read persistence
        reloaded = db.get_active_study_plan(self.sub_id, student_id="student-a")
        self.assertEqual(len(reloaded["tasks"]), len(tasks))

    def test_AN_dedup_normalization_vs_distinct_topics(self):
        import planner_engine
        entries = [
            {"subject_id": "s1", "subject_name": "Java", "topic": "1. Primitive data types", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "1. The Primitive Data Types", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "2. Composite data types", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "2. Floating point literals", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "2. Floating-Point Literals", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Booleans", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Boolean Literals", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Arrays", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "One-Dimensional Arrays", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Unit 4: Inheritance", "file": "j.pdf", "mastery_status": "Not Assessed", "total": 0},
        ]
        res = planner_engine.build_adaptive_study_plan(topic_entries=entries, days=10, daily_hours=3.0)
        all_topics = [t["topic"] for t in res["tasks"]] + [d["topic"] for d in res["deferred_topics"]]
        # Exactly 8 unique topics after merging 2 duplicate pairs (Primitive Data Types, Floating-Point Literals)
        self.assertEqual(len(all_topics), 8)
        # No topic starts with fake list prefix `1. ` or `2. `
        for t in all_topics:
            self.assertFalse(re.match(r"^\d+\.\s", t), f"Unexpected list prefix on {t}")
        # Genuinely distinct topics remain separate
        low_set = {t.lower() for t in all_topics}
        self.assertIn("composite data types", low_set)
        self.assertIn("booleans", low_set)
        self.assertIn("boolean literals", low_set)
        self.assertIn("arrays", low_set)
        self.assertIn("one-dimensional arrays", low_set)
        # Explicit verified unit header preserved without inventing chapters elsewhere
        inh = [t for t in res["tasks"] if t["topic"].lower() == "inheritance"]
        if inh:
            self.assertEqual(inh[0].get("unit_label"), "Unit 4")
        non_unit = [t for t in res["tasks"] if t["topic"].lower() == "booleans"]
        if non_unit:
            self.assertFalse(non_unit[0].get("unit_label"))

    def test_AO_different_subject_and_multi_subject_isolation(self):
        # Add a dedicated Physics subject and a separate Chemistry subject for student-a
        chem_id = "sub_chem"
        db.upsert_subject(chem_id, "Organic Chemistry", student_id="student-a")
        db.upsert_document(chem_id, "Organic_Alkanes.pdf", pages_total=2, pages_read_as_text=2, chunks_count=1, student_id="student-a")
        synapse_app.save_subject_chunks(chem_id, [{"file": "Organic_Alkanes.pdf", "page": 1, "text": "Alkanes undergo Free Radical Substitution reactions under UV light."}])
        synapse_app.save_subject_outline(chem_id, [{"title": "Free Radical Substitution", "topic": "Free Radical Substitution", "file": "Organic_Alkanes.pdf", "page": 1}])
        meta = synapse_app.read_metadata()
        meta.append({"id": chem_id, "name": "Organic Chemistry", "student_id": "student-a"})
        synapse_app.write_metadata(meta)

        # Request Chemistry plan while active subject in UI is self.sub_id (Computer Science)
        r_chem = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 3-day study plan for Organic Chemistry", "subject": self.sub_id},
        )
        self.assertEqual(r_chem.status_code, 200)
        d_chem = r_chem.get_json()
        self.assertEqual(d_chem["subject_id"], chem_id)
        self.assertIn("Organic_Alkanes.pdf", d_chem["answer"])
        self.assertNotIn("JAVA_Module_1.pdf", d_chem["answer"])

        # Request Physics plan cleanly filters Physics_Notes.pdf inside self.sub_id
        r_phys = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 3-day study plan for Physics", "subject": chem_id},
        )
        self.assertEqual(r_phys.status_code, 200)
        d_phys = r_phys.get_json()
        self.assertEqual(d_phys["subject_id"], self.sub_id)
        self.assertIn("Physics_Notes.pdf", d_phys["answer"])
        self.assertNotIn("JAVA_Module_1.pdf", d_phys["answer"])
        self.assertNotIn("Organic_Alkanes.pdf", d_phys["answer"])

    def test_AP_multi_doc_same_subject_includes_all_matching_docs_excludes_unrelated(self):
        # Add second Java doc in same subject
        db.upsert_document(self.sub_id, "JAVA_Module_2.pdf", pages_total=2, pages_read_as_text=2, chunks_count=1, student_id="student-a")
        synapse_app.save_subject_chunks(
            self.sub_id,
            self.java_chunks + self.phys_chunks + [{"file": "JAVA_Module_2.pdf", "page": 1, "text": "Exception handling uses try, catch, and finally blocks in Java."}],
        )
        synapse_app.save_subject_outline(
            self.sub_id,
            [
                {"title": "Inheritance", "topic": "Inheritance", "file": "JAVA_Module_1.pdf", "page": 4},
                {"title": "Exception Handling", "topic": "Exception Handling", "file": "JAVA_Module_2.pdf", "page": 1},
                {"title": "Newton's Laws", "topic": "Newton's Laws", "file": "Physics_Notes.pdf", "page": 1},
            ],
        )
        res = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create me a 4-day study plan for Java", "subject": self.sub_id},
        )
        self.assertEqual(res.status_code, 200)
        ans = res.get_json()["answer"]
        self.assertIn("JAVA_Module_1.pdf", ans)
        self.assertIn("JAVA_Module_2.pdf", ans)
        self.assertNotIn("Physics_Notes.pdf", ans)
        self.assertNotIn("Newton's Laws", ans)

    def test_AQ_ambiguous_or_unmatched_subject_never_falls_back_to_all_documents(self):
        # Case 1: Request completely unavailable subject ("History") -> asks clarification, never creates plan from Java/Physics
        r_miss = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 4-day study plan for History", "subject": self.sub_id},
        )
        self.assertEqual(r_miss.status_code, 200)
        d_miss = r_miss.get_json()
        self.assertTrue(d_miss["needs_clarification"])
        self.assertIsNone(d_miss["agent"]["pending_approval"])
        self.assertIsNone(db.get_active_study_plan(self.sub_id, student_id="student-a"))

        # Case 2: Multiple owned subjects match "Java" ("Core Java", "Advanced Java") -> asks user to pick one
        j1, j2 = "sub_java_core", "sub_java_adv"
        db.upsert_subject(j1, "Core Java", student_id="student-a")
        db.upsert_subject(j2, "Advanced Java", student_id="student-a")
        db.upsert_document(j1, "Core.pdf", pages_total=1, pages_read_as_text=1, chunks_count=1, student_id="student-a")
        db.upsert_document(j2, "Adv.pdf", pages_total=1, pages_read_as_text=1, chunks_count=1, student_id="student-a")
        meta = synapse_app.read_metadata()
        meta.extend([
            {"id": j1, "name": "Core Java", "student_id": "student-a"},
            {"id": j2, "name": "Advanced Java", "student_id": "student-a"},
        ])
        synapse_app.write_metadata(meta)

        r_amb = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create a 4-day study plan for Java", "subject": self.sub_id},
        )
        self.assertEqual(r_amb.status_code, 200)
        d_amb = r_amb.get_json()
        self.assertTrue(d_amb["needs_clarification"])
        self.assertIsNone(d_amb["agent"]["pending_approval"])
        self.assertTrue(any("Core Java" in opt for opt in d_amb.get("clarification_options", [])))
        self.assertTrue(any("Advanced Java" in opt for opt in d_amb.get("clarification_options", [])))

    def test_AR_subject_display_name_rename_and_duration_breakdown(self):
        # Actual configured subject name is preserved honestly (never fabricated from filename)
        sub_gen = "sub_generic"
        db.upsert_subject(sub_gen, "My Subject", student_id="student-a")
        db.upsert_document(sub_gen, "JAVA_Module_1.pdf", pages_total=2, pages_read_as_text=2, chunks_count=1, student_id="student-a")
        synapse_app.save_subject_chunks(
            sub_gen,
            [{"file": "JAVA_Module_1.pdf", "page": 1, "text": "Assembler translates assembly code. Compiler translates whole high-level programs. Interpreter executes line by line."}],
        )
        synapse_app.save_subject_outline(
            sub_gen,
            [
                {"title": "Assembler", "topic": "Assembler", "file": "JAVA_Module_1.pdf", "page": 1},
                {"title": "Compiler", "topic": "Compiler", "file": "JAVA_Module_1.pdf", "page": 1},
                {"title": "Interpreter", "topic": "Interpreter", "file": "JAVA_Module_1.pdf", "page": 1},
            ],
        )
        meta = synapse_app.read_metadata()
        meta.append({"id": sub_gen, "name": "My Subject", "student_id": "student-a"})
        synapse_app.write_metadata(meta)

        # Notice isolate by temporarily setting single subject or passing sub_gen cleanly while self.sub_id doesn't have JAVA?
        # Here we ask directly with sub_gen as active subject and non-matching hint omitted -> checks "My Subject" + budget vs scheduled!
        r1 = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create me a 4-day study plan", "subject": sub_gen, "document": "JAVA_Module_1.pdf"},
        )
        self.assertEqual(r1.status_code, 200)
        ans1 = r1.get_json()["answer"]
        self.assertIn("Subject:** My Subject", ans1)
        self.assertIn("Available daily study time (max):** 2 hours (120 min)", ans1)
        self.assertIn("Scheduled study time:", ans1)
        self.assertIn("Remaining available time:", ans1)

        # Renaming via existing PUT /subjects/<id> updates display name accurately
        ren = self.client.put(f"/subjects/{sub_gen}", headers=self._headers(), json={"name": "Object-Oriented Java"})
        self.assertEqual(ren.status_code, 200)
        r2 = self.client.post(
            "/ask",
            headers=self._headers(),
            json={"question": "Create me a 4-day study plan for Object-Oriented Java", "subject": sub_gen},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertIn("Subject:** Object-Oriented Java", r2.get_json()["answer"])

    def test_AS_parent_container_vs_substantive_overview_content_analysis(self):
        import planner_engine
        chunks = [
            {
                "file": "JAVA_Module_1.pdf",
                "page": 1,
                "text": (
                    "Assembler, Compiler and Interpreter: Assembler: An Assembler translates assembly language instructions "
                    "into machine code object files usable by CPU hardware cleanly. "
                    "Compiler: A Compiler reads an entire high-level program in one pass and generates target machine code. "
                    "Interpreter: An Interpreter translates and executes one statement at a time sequentially."
                ),
            },
            {
                "file": "JAVA_Module_1.pdf",
                "page": 2,
                "text": (
                    "Memory Hierarchy Overview: Programs balance fast small registers and caches against larger main memory "
                    "and secondary storage to optimize latency, bandwidth, and cost per bit across workloads. "
                    "Cache Memory: Static RAM placed close to CPU cores holding recently accessed instructions. "
                    "Virtual Memory: OS abstraction mapping virtual address pages onto physical frames and swap."
                ),
            },
        ]
        entries = [
            {"subject_id": "s1", "subject_name": "Java", "topic": "Assembler, Compiler and Interpreter", "file": "JAVA_Module_1.pdf", "page": 1, "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Assembler", "file": "JAVA_Module_1.pdf", "page": 1, "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Compiler", "file": "JAVA_Module_1.pdf", "page": 1, "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Interpreter", "file": "JAVA_Module_1.pdf", "page": 1, "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Memory Hierarchy Overview", "file": "JAVA_Module_1.pdf", "page": 2, "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Cache Memory", "file": "JAVA_Module_1.pdf", "page": 2, "mastery_status": "Not Assessed", "total": 0},
            {"subject_id": "s1", "subject_name": "Java", "topic": "Virtual Memory", "file": "JAVA_Module_1.pdf", "page": 2, "mastery_status": "Not Assessed", "total": 0},
        ]
        res = planner_engine.build_adaptive_study_plan(
            topic_entries=entries,
            days=6,
            daily_hours=2.0,
            source_chunks=chunks,
        )
        all_items = res["tasks"] + res["deferred_topics"]
        names = [x["topic"] for x in all_items]
        # Header-only container omitted; all 3 distinct concepts kept with parent attribution
        self.assertNotIn("Assembler, Compiler and Interpreter", names)
        self.assertIn("Assembler", names)
        self.assertIn("Compiler", names)
        self.assertIn("Interpreter", names)
        asm = next(x for x in res["tasks"] if x["topic"] == "Assembler")
        self.assertEqual(asm.get("parent_topic"), "Assembler, Compiler and Interpreter")

        # Substantive overview parent preserved alongside distinct detailed subtopics
        self.assertIn("Memory Hierarchy Overview", names)
        self.assertIn("Cache Memory", names)
        self.assertIn("Virtual Memory", names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
