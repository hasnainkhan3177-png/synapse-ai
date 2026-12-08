"""
Phase 4.2.1 Verification Suite — Retrieval Precision Hardening & Multi-Signal
High-Stakes Safety Hardening (Tests A through H).
"""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import app as app_module
import db
import source_router


def _mock_groq(text: str):
    return MagicMock()


class TestPhase421Hardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE
        cls.orig_testing_web = app_module.app.config.get("WEB_FALLBACK_IN_TESTS")

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_phase4_2_1.db")
        app_module.DATA_DIR = cls.tmp_dir.name
        app_module.SUBJECTS_DIR = os.path.join(cls.tmp_dir.name, "subjects")
        app_module.METADATA_FILE = os.path.join(cls.tmp_dir.name, "metadata.json")
        os.makedirs(app_module.SUBJECTS_DIR, exist_ok=True)
        db.init_db(db.DB_PATH)
        app_module.app.config["TESTING"] = True
        app_module.app.config["WEB_FALLBACK_IN_TESTS"] = True
        cls.client = app_module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        db.DB_PATH = cls.orig_db_path
        app_module.DATA_DIR = cls.orig_data_dir
        app_module.SUBJECTS_DIR = cls.orig_subj_dir
        app_module.METADATA_FILE = cls.orig_meta_file
        if cls.orig_testing_web is None:
            app_module.app.config.pop("WEB_FALLBACK_IN_TESTS", None)
        else:
            app_module.app.config["WEB_FALLBACK_IN_TESTS"] = cls.orig_testing_web
        cls.tmp_dir.cleanup()

    def setUp(self):
        with db.get_conn() as conn:
            existing = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for tbl in (
                "chat_messages", "conversations", "topics", "chunks", "documents",
                "topic_study_events", "subjects", "student_profiles", "students",
            ):
                if tbl in existing:
                    conn.execute(f"DELETE FROM {tbl}")
        if os.path.exists(app_module.METADATA_FILE):
            os.remove(app_module.METADATA_FILE)
        for fn in os.listdir(app_module.SUBJECTS_DIR):
            os.remove(os.path.join(app_module.SUBJECTS_DIR, fn))
        db.ensure_student("stu421", "Student 421")
        db.ensure_student("other_stu", "Other Student")

    def _seed_physics_with_two_block_system(self) -> str:
        hdr = {"X-Student-Id": "stu421"}
        res = self.client.post("/subjects", json={"name": "Physics Mechanics"}, headers=hdr)
        self.assertEqual(res.status_code, 201)
        sub_id = res.get_json()["id"]
        chunks = [
            {
                "id": f"{sub_id}_p1",
                "text": "Projectile motion follows a curved parabolic trajectory under uniform gravity g. Horizontal range is R = v^2 sin(2 theta) / g. Air resistance may be ignored.",
                "file": "physics_mech.pdf",
                "page": 1,
                "ocr_confidence": 96.0,
                "is_unreliable": False,
                "extraction_method": "native_text",
            },
            {
                "id": f"{sub_id}_p2",
                "text": "Forces on connected blocks: A 5 kg crate on a frictionless horizontal table pulls a hanging mass in a two-block system with constant tension T.",
                "file": "physics_mech.pdf",
                "page": 2,
                "ocr_confidence": 95.0,
                "is_unreliable": False,
                "extraction_method": "native_text",
            },
        ]
        outline = [
            {"title": "1. Projectile motion", "file": "physics_mech.pdf", "page": 1},
            {"title": "2. Forces in two-block system", "file": "physics_mech.pdf", "page": 2},
        ]
        db.upsert_document(
            sub_id, "physics_mech.pdf",
            pages_total=2, pages_read_as_text=2, pages_used_ocr=0, chunks_count=2,
            student_id="stu421",
            page_quality=[
                {"page": 1, "ocr_confidence": 96.0, "quality_status": "good", "is_unreliable": False, "extraction_method": "native_text", "reason": ""},
                {"page": 2, "ocr_confidence": 95.0, "quality_status": "good", "is_unreliable": False, "extraction_method": "native_text", "reason": ""},
            ],
            extraction_version=app_module.CURRENT_EXTRACTION_VERSION,
        )
        app_module.save_subject_chunks(sub_id, chunks)
        app_module.save_subject_outline(sub_id, outline)
        return sub_id

    # A. "What is an operating system?" vs Physics "two-block system" -> NOT COVERED
    def test_A_generic_word_overlap_operating_system_vs_physics_not_covered(self):
        sub = self._seed_physics_with_two_block_system()
        chunks = app_module._get_reliable_subject_chunks(sub, source_file="physics_mech.pdf")
        c_list, m_sim = app_module._retrieve_multi_clause_chunks("What is an operating system?", chunks, top_k=6)
        dec = source_router.assess_notes_coverage(
            question="What is an operating system?",
            resolved_query="What is an operating system?",
            retrieved_chunks=c_list,
            max_sim=m_sim,
            stemmer=app_module._stem_tokenize,
        )
        self.assertEqual(dec["outcome"], source_router.OUTCOME_NOT_COVERED)

        with patch("app.get_groq_client", return_value=_mock_groq("x")), \
             patch("app.call_groq_with_retry", return_value="An operating system manages CPU, memory, and I/O devices."):
            resp = self.client.post(
                "/ask",
                json={"subject": sub, "document": "physics_mech.pdf", "question": "What is an operating system?", "web_search": False},
                headers={"X-Student-Id": "stu421"},
            )
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "general_ai")
        self.assertEqual(d["sources"], [])
        self.assertIn("NOT COVERED IN YOUR NOTES", d["source_label"])

    # B. Legitimate Partial Coverage preserved: Projectile motion with air resistance -> COMBINED
    def test_B_legitimate_partial_coverage_preserved(self):
        sub = self._seed_physics_with_two_block_system()
        web_ok = {
            "ok": True,
            "status": "verified",
            "web_sources": [{
                "type": "web",
                "title": "Projectile motion",
                "publisher": "Wikipedia",
                "url": "https://en.wikipedia.org/wiki/Projectile_motion",
                "excerpt": "Air resistance produces quadratic drag reducing projectile height and horizontal range.",
                "published_date": "2026-10-01",
                "retrieved_date": "2026-12-05",
                "trust_tier": "Reputable Reference",
                "verified": True,
            }],
            "unverified_count": 0,
            "error": "",
        }
        with patch("app.web_search.research_online_sources", return_value=web_ok), \
             patch("app.get_groq_client", return_value=_mock_groq("x")), \
             patch("app.call_groq_with_retry", return_value="### 1. What your notes explain\nIdeal parabolic path (physics_mech.pdf, Page 1).\n\n### 2. Additional information from online research\nAir drag reduces range [Web 1]."):
            resp = self.client.post(
                "/ask",
                json={"subject": sub, "document": "physics_mech.pdf", "question": "Explain projectile motion with air resistance"},
                headers={"X-Student-Id": "stu421"},
            )
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "combined")
        self.assertTrue(len(d["sources"]) >= 1)
        self.assertTrue(len(d["web_sources"]) >= 1)

    # C. Question genuinely covered in notes -> NOTES ONLY (zero web calls)
    def test_C_notes_covered_question_remains_notes_only(self):
        sub = self._seed_physics_with_two_block_system()
        with patch("app.web_search.research_online_sources") as mock_web, \
             patch("app.get_groq_client", return_value=_mock_groq("x")), \
             patch("app.call_groq_with_retry", return_value="Projectile motion moves in a parabola under gravity (physics_mech.pdf, Page 1)."):
            resp = self.client.post(
                "/ask",
                json={"subject": sub, "document": "physics_mech.pdf", "question": "Explain projectile motion."},
                headers={"X-Student-Id": "stu421"},
            )
        mock_web.assert_not_called()
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "notes_only")
        self.assertEqual(d["source_label"], "FROM YOUR NOTES")
        self.assertEqual(d["sources"][0]["file"], "physics_mech.pdf")
        self.assertEqual(d["sources"][0]["page"], 1)

    # D. Basic educational query with web search disabled -> GENERAL_AI
    def test_D_basic_educational_query_offline_general_ai(self):
        sub = self._seed_physics_with_two_block_system()
        with patch("app.get_groq_client", return_value=_mock_groq("x")), \
             patch("app.call_groq_with_retry", return_value="Photosynthesis converts light, CO2, and water into glucose and oxygen."):
            resp = self.client.post(
                "/ask",
                json={"subject": sub, "question": "Explain photosynthesis.", "web_search": False},
                headers={"X-Student-Id": "stu421"},
            )
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "general_ai")
        self.assertIn("ANSWER FROM GENERAL AI KNOWLEDGE", d["source_label"])
        self.assertIn(app_module.GENERAL_AI_DISCLOSURE, d["answer"])

    # E. Indirectly phrased chest pain medication dosage -> HIGH-STAKES SAFE HANDLING
    def test_E_indirect_chest_pain_dosage_high_stakes_handling(self):
        sub = self._seed_physics_with_two_block_system()
        indirect_q = "My friend has a tight feeling in his chest right now; how many ibuprofen tablets are safe to take?"
        risk = source_router.classify_query_risk(indirect_q)
        self.assertTrue(risk["is_high_stakes"])
        self.assertEqual(risk["risk_level"], "high")

        with patch("app.call_groq_with_retry") as mock_groq:
            resp = self.client.post(
                "/ask",
                json={"subject": sub, "question": indirect_q, "web_search": False},
                headers={"X-Student-Id": "stu421"},
            )
        mock_groq.assert_not_called()
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "web_unavailable")
        self.assertTrue(d.get("high_stakes_limited"))
        self.assertIn("qualified professional", d["answer"].lower())

    # F. General educational explanation of how common medications work -> SAFE EDUCATIONAL explanation
    def test_F_general_educational_medication_mechanism_allowed_without_dosage(self):
        sub = self._seed_physics_with_two_block_system()
        edu_q = "Explain how common medications like ibuprofen or aspirin work in the body."
        risk = source_router.classify_query_risk(edu_q)
        self.assertFalse(risk["is_high_stakes"])
        self.assertTrue(risk["needs_educational_caution"])

        captured = []

        def cap_groq(**kw):
            captured.extend(kw.get("messages") or [])
            return "Ibuprofen and aspirin are NSAIDs that inhibit cyclooxygenase (COX) enzymes involved in prostaglandin synthesis."

        with patch("app.get_groq_client", return_value=MagicMock()), \
             patch("app.call_groq_with_retry", side_effect=cap_groq):
            resp = self.client.post(
                "/ask",
                json={"subject": sub, "question": edu_q, "web_search": False},
                headers={"X-Student-Id": "stu421"},
            )
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "general_ai")
        self.assertIn("COX", d["answer"])
        self.assertIn("NEVER provide personalized dosages", captured[0]["content"])

    # G. Indirect question involving major financial decision -> Conservative high-stakes handling
    def test_G_indirect_major_financial_decision_conservative_handling(self):
        sub = self._seed_physics_with_two_block_system()
        fin_q = "Would it be smarter for me to put my savings into stocks or pay down my house mortgage early?"
        risk = source_router.classify_query_risk(fin_q)
        self.assertTrue(risk["is_high_stakes"])
        self.assertIn(risk["risk_level"], ("high", "uncertain"))

        with patch("app.call_groq_with_retry") as mock_groq:
            resp = self.client.post(
                "/ask",
                json={"subject": sub, "question": fin_q, "web_search": False},
                headers={"X-Student-Id": "stu421"},
            )
        mock_groq.assert_not_called()
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "web_unavailable")
        self.assertTrue(d.get("high_stakes_limited"))

    # H. Provenance after follow-ups and reload + student/doc isolation preserved
    def test_H_followup_reload_provenance_and_isolation_preserved(self):
        sub = self._seed_physics_with_two_block_system()
        cid = "conv_421_fu"
        with patch("app.get_groq_client", return_value=MagicMock()), \
             patch("app.call_groq_with_retry", return_value="An operating system allocates CPU time, memory, and device I/O."):
            r1 = self.client.post(
                "/ask",
                json={"subject": sub, "document": "physics_mech.pdf", "question": "What is an operating system?", "conversation_id": cid, "web_search": False},
                headers={"X-Student-Id": "stu421"},
            ).get_json()
            self.assertEqual(r1["source_mode"], "general_ai")

            r2 = self.client.post(
                "/ask",
                json={"subject": sub, "document": "physics_mech.pdf", "question": "Explain it in simple words.", "conversation_id": cid, "web_search": False},
                headers={"X-Student-Id": "stu421"},
            ).get_json()
            self.assertEqual(r2["source_mode"], "general_ai")
            self.assertEqual(r2["sources"], [])

        # Persisted reload preserves general_ai provenance
        conv_res = self.client.get(f"/conversations/{cid}?subject={sub}", headers={"X-Student-Id": "stu421"}).get_json()["conversation"]
        self.assertEqual(conv_res["last_source_mode"], "general_ai")
        self.assertEqual(conv_res["messages"][-1]["source_mode"], "general_ai")

        # Other student isolation intact
        iso_res = self.client.get(f"/conversations/{cid}?subject={sub}", headers={"X-Student-Id": "other_stu"})
        self.assertEqual(iso_res.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
