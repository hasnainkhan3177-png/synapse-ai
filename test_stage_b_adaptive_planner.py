"""
Stage B Automated Verification Suite — Phase 3 Adaptive Study Planner
Covers all 28 functional, pedagogical, security, isolation, and edge-case tests.
"""

import datetime
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import app as app_module
import db
import planner_engine


class TestStageBAdaptivePlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_stage_b.db")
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
        # Reset tables & metadata cleanly per test
        with db.get_conn() as conn:
            for tbl in (
                "study_tasks",
                "study_plans",
                "question_attempts",
                "quiz_attempts",
                "quizzes",
                "flashcard_reviews",
                "flashcard_decks",
                "topics",
                "chunks",
                "documents",
                "student_learning_profiles",
                "topic_study_events",
                "subjects",
                "students",
            ):
                conn.execute(f"DELETE FROM {tbl}")
        if os.path.exists(app_module.METADATA_FILE):
            os.remove(app_module.METADATA_FILE)
        for fn in os.listdir(app_module.SUBJECTS_DIR):
            os.remove(os.path.join(app_module.SUBJECTS_DIR, fn))
        db.ensure_student("student-a", "Student A")
        db.ensure_student("student-b", "Student B")

    def _seed_subject(
        self,
        student_id: str,
        name: str,
        doc_name: str,
        topics: list,
    ) -> str:
        headers = {"X-Student-Id": student_id}
        res = self.client.post("/subjects", json={"name": name}, headers=headers)
        self.assertEqual(res.status_code, 201)
        sub_id = res.get_json()["id"]

        chunks = [
            {
                "id": f"{sub_id}_ch_{i}",
                "text": f"{t}\nDetailed academic notes covering principles, formulas, and worked examples for {t}.",
                "file": doc_name,
                "page": i + 1,
            }
            for i, t in enumerate(topics)
        ]
        outline = [{"title": t, "file": doc_name, "page": i + 1} for i, t in enumerate(topics)]
        app_module.save_subject_chunks(sub_id, chunks)
        app_module.save_subject_outline(sub_id, outline)
        db.upsert_document(
            sub_id,
            doc_name,
            pages_total=max(1, len(topics)),
            pages_read_as_text=max(1, len(topics)),
            chunks_count=len(chunks),
            student_id=student_id,
            page_quality=[{"page": i + 1, "confidence": 0.95, "reliable": True} for i in range(max(1, len(topics)))],
            extraction_version=app_module.CURRENT_EXTRACTION_VERSION,
        )
        return sub_id

    def _submit_quiz_evidence(
        self,
        student_id: str,
        subject_id: str,
        doc_name: str,
        topic: str,
        correct_flags: list,
    ):
        headers = {"X-Student-Id": student_id}
        answers = []
        for i, is_corr in enumerate(correct_flags):
            answers.append({
                "question": f"Q{i+1} on {topic} ({len(correct_flags)})",
                "options": ["Option A", "Option B", "Option C", "Option D"],
                "selected_index": 0 if is_corr else 1,
                "correct_index": 0,
                "topic_tag": topic,
                "explanation": "Explanation",
                "file": doc_name,
                "page": 1,
            })
        res = self.client.post(
            "/quiz/attempts",
            json={
                "subject": subject_id,
                "document": doc_name,
                "topic": topic,
                "difficulty": "medium",
                "answers": answers,
            },
            headers=headers,
        )
        self.assertIn(res.status_code, (200, 201))
        return res.get_json()

    # 1..5 Core profile, honesty & prioritization
    def test_01_valid_adaptive_plan_uses_profile_hours_and_exam_date(self):
        sub_id = self._seed_subject("student-a", "Physics", "physics.pdf", ["Newton's Laws", "Projectile Motion"])
        exam_iso = (datetime.date.today() + datetime.timedelta(days=5)).isoformat()
        self.client.post(
            "/profile",
            json={
                "education_level": "Undergraduate",
                "course_or_class": "B.Tech",
                "subjects_of_interest": ["Physics"],
                "learning_goal": "Master mechanics",
                "preferred_explanation_style": "Simple",
                "daily_study_hours": 1.5,
                "upcoming_exam_dates": [{"label": "Physics Midterm", "date": exam_iso}],
            },
            headers={"X-Student-Id": "student-a"},
        )
        resp = self.client.post("/plan", json={"subject": sub_id, "adaptive": True}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(resp.status_code, 200)
        d = resp.get_json()
        self.assertEqual(d["hours_per_day"], 1.5)
        self.assertEqual(d["exam_date"], exam_iso)
        self.assertEqual(d["assumptions"]["exam_date_source"], "explicit")

    def test_02_no_fake_exam_date_invented_when_profile_and_request_omit_it(self):
        sub_id = self._seed_subject("student-a", "Physics", "physics.pdf", ["Kinematics", "Friction"])
        resp = self.client.post(
            "/plan",
            json={"subject": sub_id, "adaptive": True, "days": 5, "hours_per_day": 2},
            headers={"X-Student-Id": "student-a"},
        )
        self.assertEqual(resp.status_code, 200)
        d = resp.get_json()
        self.assertEqual(d["exam_date"], "")
        self.assertEqual(d["assumptions"]["exam_date_source"], "none_provided")

    def test_03_starter_plan_honesty_when_no_quiz_history_exists(self):
        sub_id = self._seed_subject("student-a", "Biology", "bio.pdf", ["Cell Division", "Osmosis", "Genetics"])
        resp = self.client.post(
            "/plan",
            json={"subject": sub_id, "adaptive": True, "days": 5, "hours_per_day": 2},
            headers={"X-Student-Id": "student-a"},
        )
        self.assertEqual(resp.status_code, 200)
        d = resp.get_json()
        self.assertTrue(d["is_starter_plan"])
        self.assertIn("no quiz attempts recorded", d["assumptions"]["starter_notice"].lower())

    def test_04_weak_and_insufficient_evidence_scheduled_before_improving_and_strong(self):
        sub_id = self._seed_subject(
            "student-a",
            "Physics",
            "notes.pdf",
            ["Optics", "Thermodynamics", "Momentum", "Electromagnetism"],
        )
        # Thermodynamics -> Needs Revision (weak: 0/3)
        self._submit_quiz_evidence("student-a", sub_id, "notes.pdf", "Thermodynamics", [False, False, False])
        # Electromagnetism -> Insufficient Evidence (1/1 across 1 attempt)
        self._submit_quiz_evidence("student-a", sub_id, "notes.pdf", "Electromagnetism", [True])
        # Momentum -> Improving (2/3 across 1 attempt -> not mastered yet)
        self._submit_quiz_evidence("student-a", sub_id, "notes.pdf", "Momentum", [True, True, False])
        # Optics -> Strong (4/4 across 2 attempts)
        self._submit_quiz_evidence("student-a", sub_id, "notes.pdf", "Optics", [True, True])
        self._submit_quiz_evidence("student-a", sub_id, "notes.pdf", "Optics", [True, True])

        resp = self.client.post(
            "/plan",
            json={"subject": sub_id, "adaptive": True, "days": 4, "hours_per_day": 2},
            headers={"X-Student-Id": "student-a"},
        )
        d = resp.get_json()
        day1_topics = [t for t in d["plan"] if t["day"] == 1]
        self.assertTrue(len(day1_topics) >= 1)
        self.assertEqual(day1_topics[0]["topic"], "Thermodynamics")
        self.assertEqual(day1_topics[0]["priority"], 1)
        self.assertEqual(day1_topics[0]["priority_tier"], "Needs Revision")

    def test_05_not_assessed_topics_not_labeled_weak_and_scheduled_gradually(self):
        many_topics = [f"Topic {i}" for i in range(1, 21)]
        sub_id = self._seed_subject("student-a", "Chemistry", "chem.pdf", many_topics)
        resp = self.client.post(
            "/plan",
            json={"subject": sub_id, "adaptive": True, "days": 5, "hours_per_day": 2},
            headers={"X-Student-Id": "student-a"},
        )
        d = resp.get_json()
        day1_tasks = [t for t in d["plan"] if t["day"] == 1]
        self.assertLessEqual(len(day1_tasks), 2)
        self.assertLess(len(d["plan"]), 20)
        self.assertTrue(len(d["deferred_topics"]) > 0)
        for task in d["plan"]:
            self.assertNotEqual(task["priority_tier"], "Needs Revision")
            self.assertNotIn("weak area", task["priority_reason"].lower())

    # 6..10 Multi-subject, single-subject, budget caps, archival/delete
    def test_06_multi_subject_plan_draws_from_multiple_subjects(self):
        sub_phys = self._seed_subject("student-a", "Physics", "phys.pdf", ["Newton's Second Law"])
        sub_java = self._seed_subject("student-a", "Java", "java.pdf", ["Object Oriented Programming"])
        self._submit_quiz_evidence("student-a", sub_phys, "phys.pdf", "Newton's Second Law", [False, False, False])

        resp = self.client.post(
            "/plan",
            json={"subject": sub_phys, "scope": "all", "adaptive": True, "days": 3, "hours_per_day": 2},
            headers={"X-Student-Id": "student-a"},
        )
        self.assertEqual(resp.status_code, 200)
        d = resp.get_json()
        sched_subs = {t["subject_id"] for t in d["plan"]}
        self.assertIn(sub_phys, sched_subs)
        self.assertIn(sub_java, sched_subs)

    def test_07_subject_scoped_plan_excludes_unrelated_subjects(self):
        sub_phys = self._seed_subject("student-a", "Physics", "phys.pdf", ["Newton's Second Law"])
        sub_java = self._seed_subject("student-a", "Java", "java.pdf", ["Polymorphism"])
        resp = self.client.post(
            "/plan",
            json={"subject": sub_phys, "scope": "subject", "adaptive": True, "days": 3, "hours_per_day": 2},
            headers={"X-Student-Id": "student-a"},
        )
        d = resp.get_json()
        self.assertTrue(all(t["subject_id"] == sub_phys for t in d["plan"]))
        self.assertFalse(any(t["subject_id"] == sub_java for t in d["plan"]))

    def test_08_daily_budget_never_exceeded(self):
        topics = [
            "Arrays and Lists",
            "Linked Lists",
            "Stacks and Queues",
            "Binary Trees",
            "Binary Search Trees",
            "Heaps and Priority Queues",
            "Hash Tables",
            "Graph Traversals",
            "Dynamic Programming",
        ]
        sub_id = self._seed_subject("student-a", "DSA", "dsa.pdf", topics)
        for hours in (1.0, 1.5, 2.0, 3.0):
            resp = self.client.post(
                "/plan",
                json={"subject": sub_id, "adaptive": True, "days": 7, "hours_per_day": hours},
                headers={"X-Student-Id": "student-a"},
            )
            self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
            d = resp.get_json()
            cap = int(round(hours * 60))
            by_day = {}
            for t in d["plan"]:
                by_day[t["scheduled_date"]] = by_day.get(t["scheduled_date"], 0) + t["duration_minutes"]
            for dt, mins in by_day.items():
                self.assertLessEqual(mins, cap, f"Day {dt} exceeded {cap}m budget with {mins}m")

    def test_09_small_budget_tight_time_defers_excess_topics_honestly(self):
        sub_id = self._seed_subject("student-a", "Math", "calc.pdf", [f"Calc {i}" for i in range(1, 12)])
        resp = self.client.post(
            "/plan",
            json={"subject": sub_id, "adaptive": True, "days": 2, "hours_per_day": 1},
            headers={"X-Student-Id": "student-a"},
        )
        d = resp.get_json()
        self.assertTrue(len(d["deferred_topics"]) >= 7)
        self.assertIn("deferred", d["assumptions"]["budget_warning"].lower())

    def test_10_archived_and_deleted_documents_excluded_and_pending_tasks_cleaned(self):
        sub_id = self._seed_subject("student-a", "Physics", "active.pdf", ["Vector Addition"])
        # Add second document
        chunks = app_module.get_subject_chunks(sub_id) + [
            {"id": "extra_1", "text": "Old Archived Notes on Fluid Statics", "file": "archived.pdf", "page": 1}
        ]
        outline = app_module.get_subject_outline(sub_id) + [{"title": "Fluid Statics", "file": "archived.pdf", "page": 1}]
        app_module.save_subject_chunks(sub_id, chunks)
        app_module.save_subject_outline(sub_id, outline)
        db.upsert_document(
            sub_id,
            "archived.pdf",
            pages_total=1,
            pages_read_as_text=1,
            chunks_count=1,
            student_id="student-a",
            page_quality=[{"page": 1, "confidence": 0.95, "reliable": True}],
            extraction_version=app_module.CURRENT_EXTRACTION_VERSION,
        )

        # Generate and approve plan before archiving
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 3, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"})

        # Mark any archived.pdf task absent? Now archive archived.pdf
        arch_resp = self.client.post(f"/subjects/{sub_id}/files/archived.pdf/archive", json={"archived": True}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(arch_resp.status_code, 200)

        active = self.client.get(f"/study-plan?subject={sub_id}", headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        self.assertFalse(any(t["source_file"] == "archived.pdf" and t["status"] == "pending" for t in active["tasks"]))

        # New draft excludes Fluid Statics
        draft2 = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 3, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        self.assertFalse(any(t["topic"] == "Fluid Statics" for t in draft2["plan"]))

    # 11..13 Activity rules, explanation style, exam urgency
    def test_11_activity_types_restricted_to_synapse_tools(self):
        sub_id = self._seed_subject("student-a", "OS", "os.pdf", ["Deadlocks", "Paging", "Threads"])
        self._submit_quiz_evidence("student-a", sub_id, "os.pdf", "Deadlocks", [False, False, False])
        d = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 5, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        for t in d["plan"]:
            self.assertIn(t["activity_type"], planner_engine.ALLOWED_ACTIVITIES)
            joined = f"{t['activity_type']} {t['active_recall_task']}".lower()
            self.assertNotIn("pomodoro", joined)
            self.assertNotIn("streak", joined)

    def test_12_learning_profile_style_reflected_without_hallucinating_topics(self):
        real_topics = ["Bernoulli Principle", "Venturi Meter"]
        sub_id = self._seed_subject("student-a", "Fluids", "fluids.pdf", real_topics)
        self._submit_quiz_evidence("student-a", sub_id, "fluids.pdf", "Bernoulli Principle", [False, False, False])
        self.client.post(
            "/profile",
            json={
                "education_level": "Undergraduate",
                "preferred_explanation_style": "Examples-first",
                "daily_study_hours": 2,
            },
            headers={"X-Student-Id": "student-a"},
        )
        d = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 3}, headers={"X-Student-Id": "student-a"}).get_json()
        self.assertEqual(d["assumptions"]["preferred_explanation_style"], "Examples-first")
        for t in d["plan"]:
            self.assertIn(t["topic"], real_topics)
        tutor_tasks = [t for t in d["plan"] if t["activity_type"] == "tutor"]
        self.assertTrue(any("examples-first" in t["active_recall_task"].lower() for t in tutor_tasks))

    def test_13_exam_urgency_boosts_priority_and_mentions_exam_countdown(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Rotational Motion", "Gravitation"])
        self._submit_quiz_evidence("student-a", sub_id, "p.pdf", "Rotational Motion", [False, False])
        near_exam = (datetime.date.today() + datetime.timedelta(days=4)).isoformat()
        d = self.client.post(
            "/plan",
            json={"subject": sub_id, "adaptive": True, "days": 4, "hours_per_day": 2, "exam_date": near_exam},
            headers={"X-Student-Id": "student-a"},
        ).get_json()
        self.assertTrue(any("exam approaching" in t["priority_reason"].lower() for t in d["plan"]))

    # 14..18 Complete, skip, edit, reschedule, gentle missed recovery
    def test_14_complete_task_persists_across_reload_and_records_topic_study(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Projectile Motion", "Relative Motion"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 3, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        tid = plan["tasks"][0]["id"]
        res = self.client.post("/study-plan/task", json={"task_id": tid, "status": "completed"}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(res.status_code, 200)
        reloaded = self.client.get(f"/study-plan?subject={sub_id}", headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        self.assertEqual(reloaded["tasks"][0]["status"], "completed")

    def test_15_skip_task_persists_with_skipped_status_and_timestamp(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Projectile Motion"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 2, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        tid = plan["tasks"][0]["id"]
        upd = self.client.post("/study-plan/task", json={"task_id": tid, "status": "skipped"}, headers={"X-Student-Id": "student-a"}).get_json()["task"]
        self.assertEqual(upd["status"], "skipped")
        self.assertTrue(bool(upd["skipped_at"]))

    def test_16_edit_task_duration_and_date_sets_manually_edited_flag(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Newton's Laws"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 2, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        tid = plan["tasks"][0]["id"]
        new_date = (datetime.date.today() + datetime.timedelta(days=3)).isoformat()
        upd = self.client.post(
            "/study-plan/task",
            json={"task_id": tid, "topic": "Custom Newton Review", "duration_minutes": 45, "scheduled_date": new_date},
            headers={"X-Student-Id": "student-a"},
        ).get_json()["task"]
        self.assertEqual(upd["manually_edited"], 1)
        self.assertEqual(upd["duration_minutes"], 45)
        self.assertEqual(upd["scheduled_date"], new_date)

    def test_17_individual_task_reschedule_endpoint_preserves_manual_edit(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Work Energy Power"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 2, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        tid = plan["tasks"][0]["id"]
        target = (datetime.date.today() + datetime.timedelta(days=4)).isoformat()
        res = self.client.post(
            "/study-plan/task/reschedule",
            json={"task_id": tid, "scheduled_date": target},
            headers={"X-Student-Id": "student-a"},
        )
        self.assertEqual(res.status_code, 200)
        t = res.get_json()["task"]
        self.assertEqual(t["status"], "rescheduled")
        self.assertEqual(t["scheduled_date"], target)
        self.assertEqual(t["manually_edited"], 1)

    def test_18_missed_tasks_spread_gently_without_overloading_tomorrow(self):
        sub_id = self._seed_subject("student-a", "DSA", "dsa.pdf", ["Arrays", "Trees", "Graphs", "DP", "Hashing"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 4, "hours_per_day": 1.0}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        # Mark first 3 tasks as missed
        for t in plan["tasks"][:3]:
            self.client.post("/study-plan/task", json={"task_id": t["id"], "status": "missed"}, headers={"X-Student-Id": "student-a"})
        rev = self.client.post("/study-plan/revise", json={"subject": sub_id}, headers={"X-Student-Id": "student-a"}).get_json()
        self.assertEqual(rev["missed_recovered"], 3)
        by_day = {}
        for t in rev["plan"]["tasks"]:
            by_day[t["scheduled_date"]] = by_day.get(t["scheduled_date"], 0) + t["duration_minutes"]
        # Hard cap = 60 min/day -> tomorrow must NOT exceed 60 min!
        tomorrow = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
        self.assertLessEqual(by_day.get(tomorrow, 0), 60)

    # 19..24 Adaptation triggers, protection of completed/edited/today, anti-duplication, non-auto-complete
    def test_19_quiz_submission_flags_plan_adaptation_without_overwriting_today(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Friction", "Circular Motion"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 3, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        before_plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        today_iso = datetime.date.today().isoformat()
        today_ids_before = [t["id"] for t in before_plan["tasks"] if t["scheduled_date"] == today_iso]

        sub_res = self._submit_quiz_evidence("student-a", sub_id, "p.pdf", "Circular Motion", [False, False, False])
        self.assertTrue(sub_res["plan_adaptation_recommended"])

        after_plan = self.client.get(f"/study-plan?subject={sub_id}", headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        self.assertTrue(after_plan["adaptation_needed"])
        today_ids_after = [t["id"] for t in after_plan["tasks"] if t["scheduled_date"] == today_iso]
        self.assertEqual(today_ids_before, today_ids_after)

    def test_20_profile_daily_hours_change_flags_adaptation_safely(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Wave Motion", "Sound"])
        self.client.post(
            "/profile",
            json={"education_level": "School", "daily_study_hours": 2.0},
            headers={"X-Student-Id": "student-a"},
        )
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 3}, headers={"X-Student-Id": "student-a"}).get_json()
        self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"})

        upd = self.client.put(
            "/profile",
            json={"daily_study_hours": 1.0},
            headers={"X-Student-Id": "student-a"},
        ).get_json()
        self.assertTrue(upd["plan_adaptation_recommended"])
        plan = self.client.get(f"/study-plan?subject={sub_id}", headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        self.assertTrue(plan["adaptation_needed"])

    def test_21_regenerate_future_preserves_completed_and_manually_edited_tasks(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Kinematics", "Vectors", "Laws", "Work"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 5, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        comp_id = plan["tasks"][0]["id"]
        edit_id = plan["tasks"][-1]["id"]
        future_edit_date = (datetime.date.today() + datetime.timedelta(days=2)).isoformat()

        self.client.post("/study-plan/task", json={"task_id": comp_id, "status": "completed"}, headers={"X-Student-Id": "student-a"})
        self.client.post(
            "/study-plan/task",
            json={"task_id": edit_id, "topic": "Pinned Student Choice", "duration_minutes": 40, "scheduled_date": future_edit_date},
            headers={"X-Student-Id": "student-a"},
        )

        # Fail Work in quiz then regenerate future
        self._submit_quiz_evidence("student-a", sub_id, "p.pdf", "Work", [False, False, False])
        adapt = self.client.post("/study-plan/regenerate-future", json={"subject": sub_id}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(adapt.status_code, 200)
        tasks = adapt.get_json()["plan"]["tasks"]
        by_id = {t["id"]: t for t in tasks}
        self.assertIn(comp_id, by_id)
        self.assertEqual(by_id[comp_id]["status"], "completed")
        self.assertIn(edit_id, by_id)
        self.assertEqual(by_id[edit_id]["topic"], "Pinned Student Choice")
        self.assertEqual(by_id[edit_id]["manually_edited"], 1)

    def test_22_regenerate_future_prevents_duplicate_tasks(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Gravity", "Orbits", "Kepler"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 4, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"})

        for _ in range(3):
            res = self.client.post("/study-plan/regenerate-future", json={"subject": sub_id}, headers={"X-Student-Id": "student-a"})
            self.assertEqual(res.status_code, 200)
            tasks = res.get_json()["plan"]["tasks"]
            sigs = [(t["scheduled_date"], t["subject_id"], t["topic"].lower(), t["activity_type"]) for t in tasks]
            self.assertEqual(len(sigs), len(set(sigs)))

    @patch("app.get_groq_client")
    @patch("app.call_groq_with_retry")
    def test_23_launching_study_activity_never_auto_completes_task(self, mock_call, mock_client):
        mock_client.return_value = None
        mock_call.return_value = "Explanation of Projectile Motion"
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Projectile Motion"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 2, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        tid = plan["tasks"][0]["id"]

        # Simulate student clicking Start -> asking AI Tutor
        self.client.post("/ask", json={"subject": sub_id, "document": "p.pdf", "question": "Explain Projectile Motion"}, headers={"X-Student-Id": "student-a"})
        after = self.client.get(f"/study-plan?subject={sub_id}", headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        self.assertEqual(after["tasks"][0]["status"], "pending")

    def test_24_today_and_weekly_summary_metrics_accurate(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Vectors", "Kinematics"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 3, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        self.client.post("/study-plan/task", json={"task_id": plan["tasks"][0]["id"], "status": "completed"}, headers={"X-Student-Id": "student-a"})
        reloaded = self.client.get(f"/study-plan?subject={sub_id}", headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        self.assertEqual(reloaded["summary_counts"]["completed"], 1)
        self.assertGreaterEqual(reloaded["today_summary"]["available_minutes"], 60)

    # 25..28 Validation, empty notes, isolation, single source of truth
    def test_25_invalid_task_and_date_inputs_rejected_with_400(self):
        sub_id = self._seed_subject("student-a", "Physics", "p.pdf", ["Forces"])
        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 2, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan = self.client.post("/study-plan/approve", json={"subject": sub_id, **draft}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        tid = plan["tasks"][0]["id"]

        r1 = self.client.post("/study-plan/task", json={"task_id": tid, "status": "invalid_state"}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(r1.status_code, 400)
        r2 = self.client.post("/study-plan/task", json={"task_id": tid, "hours": 99}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(r2.status_code, 400)
        r3 = self.client.post("/study-plan/task", json={"task_id": tid, "scheduled_date": "not-a-date"}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(r3.status_code, 400)
        r4 = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "exam_date": "2020-01-01"}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(r4.status_code, 400)

    def test_26_empty_subject_without_notes_returns_honest_400(self):
        res = self.client.post("/subjects", json={"name": "Empty Subj"}, headers={"X-Student-Id": "student-a"})
        sub_id = res.get_json()["id"]
        resp = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 3, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("upload notes", resp.get_json()["error"].lower())

    def test_27_cross_student_isolation_on_all_planner_routes(self):
        sub_a = self._seed_subject("student-a", "Physics", "p.pdf", ["Newton's Laws"])
        draft_a = self.client.post("/plan", json={"subject": sub_a, "adaptive": True, "days": 2, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        plan_a = self.client.post("/study-plan/approve", json={"subject": sub_a, **draft_a}, headers={"X-Student-Id": "student-a"}).get_json()["plan"]
        tid_a = plan_a["tasks"][0]["id"]

        b_hdr = {"X-Student-Id": "student-b"}
        self.assertEqual(self.client.get(f"/study-plan?subject={sub_a}", headers=b_hdr).status_code, 404)
        self.assertEqual(self.client.post("/plan", json={"subject": sub_a, "adaptive": True}, headers=b_hdr).status_code, 404)
        self.assertEqual(self.client.post("/study-plan/approve", json={"subject": sub_a, **draft_a}, headers=b_hdr).status_code, 404)
        self.assertEqual(self.client.post("/study-plan/task", json={"task_id": tid_a, "status": "completed"}, headers=b_hdr).status_code, 404)
        self.assertEqual(self.client.post("/study-plan/task/reschedule", json={"task_id": tid_a, "shift_days": 1}, headers=b_hdr).status_code, 404)
        self.assertEqual(self.client.post("/study-plan/revise", json={"subject": sub_a}, headers=b_hdr).status_code, 404)
        self.assertEqual(self.client.post("/study-plan/regenerate-future", json={"subject": sub_a}, headers=b_hdr).status_code, 404)

    def test_28_planner_uses_phase2_single_source_of_truth_mastery(self):
        sub_id = self._seed_subject("student-a", "Java", "java.pdf", ["JVM", "Inheritance", "Generics"])
        # JVM: 1/3 -> Needs Revision
        self._submit_quiz_evidence("student-a", sub_id, "java.pdf", "JVM", [True, False, False])
        # Inheritance: 1/1 -> Insufficient Evidence
        self._submit_quiz_evidence("student-a", sub_id, "java.pdf", "Inheritance", [True])

        prog = self.client.get(f"/learning/progress?subject={sub_id}", headers={"X-Student-Id": "student-a"}).get_json()
        phase2_map = {t["topic"]: t["mastery_status"] for t in prog["topic_stats"]}

        draft = self.client.post("/plan", json={"subject": sub_id, "adaptive": True, "days": 4, "hours_per_day": 2}, headers={"X-Student-Id": "student-a"}).get_json()
        for t in draft["plan"]:
            self.assertEqual(t["priority_tier"], phase2_map[t["topic"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
