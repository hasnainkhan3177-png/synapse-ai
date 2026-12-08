"""
Phase 4.3.1 Verification Suite — Continuous News Numbering, Source Provenance
Isolation, Structured Entity & Legislative Follow-Up Context, Dedicated Live
Weather Routing (Open-Meteo), and Regression Guards (Tests A through Q).
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import app as app_module
import db
import source_router
import web_search


def _fake_http_resp(status_code: int, payload_obj):
    raw_bytes = json.dumps(payload_obj).encode("utf-8")
    return SimpleNamespace(
        status_code=status_code,
        content=raw_bytes,
        text=raw_bytes.decode("utf-8"),
        headers={"Content-Type": "application/json"},
        json=lambda: payload_obj,
    )


def _node_eval(js_snippet: str) -> str:
    node_bin = shutil.which("node")
    if not node_bin:
        raise unittest.SkipTest("Node.js not available for JS parser check")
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


class TestPhase431Fixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE
        cls.orig_testing_web = app_module.app.config.get("WEB_FALLBACK_IN_TESTS")

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_phase4_3_1.db")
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
        db.ensure_student("stu431", "Phase 4.3.1 Student")
        self.hdr = {"X-Student-Id": "stu431"}
        res = self.client.post("/subjects", json={"name": "General Studies & Physics"}, headers=self.hdr)
        self.assertEqual(res.status_code, 201)
        self.sub_id = res.get_json()["id"]

    def _seed_physics_notes(self):
        chunks = [{
            "id": f"{self.sub_id}_p1",
            "file": "testnotes.pdf",
            "page": 1,
            "ocr_confidence": 99.0,
            "is_unreliable": False,
            "extraction_method": "native_text",
            "text": (
                "Newton's Second Law states F = ma. A two-block system connected by an inextensible string "
                "experiences equal acceleration magnitude under tension T and external net force."
            ),
        }]
        outline = [{"title": "1. Newton's Laws", "topic": "Newton's Laws", "page": 1, "file": "testnotes.pdf"}]
        db.upsert_document(
            self.sub_id,
            "testnotes.pdf",
            pages_total=1,
            pages_read_as_text=1,
            pages_used_ocr=0,
            chunks_count=1,
            student_id="stu431",
            page_quality=[{"page": 1, "ocr_confidence": 99.0, "quality_status": "good", "is_unreliable": False, "extraction_method": "native_text", "reason": ""}],
            extraction_version=app_module.CURRENT_EXTRACTION_VERSION,
        )
        app_module.save_subject_chunks(self.sub_id, chunks)
        app_module.save_subject_outline(self.sub_id, outline)

    # Test A: Continuous ordered list numbering in formatMarkdownLite (1, 2, 3, 4 — never resetting to 1.)
    def test_a_continuous_news_headline_numbering_in_markdown_renderer(self):
        out = _node_eval(
            """
            const fs = require('fs');
            const src = fs.readFileSync('static/js/app.js', 'utf8');
            const start = src.indexOf('function formatInlineMd(');
            const mdStart = src.indexOf('function formatMarkdownLite(');
            const end = src.indexOf('\\nfunction ', mdStart + 30);
            const helpers = `
              function esc(s) {
                return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
              }
              const katex = null;
              function renderFormulaToHtml() { return null; }
              function normalizeBareLatexOutsideCode(s) { return s; }
              function extractMathTokens(t) { return { text: t, mathBlockTokens: [], mathInlineTokens: [] }; }
              function restoreInlineTokens(h) { return h; }
            `;
            eval(helpers + src.slice(start, end) + `
            const md = [
              '### CURRENT NEWS — 2026-12-05',
              '',
              '1. **Headline Alpha**',
              '- Publisher: The Hindu',
              '- Published: 2026-12-05 08:00 IST',
              'Summary of Alpha [Web 1].',
              '',
              '2. **Headline Beta**',
              '   - Publisher: BBC News',
              '   - Published: 2026-12-05 09:30 IST',
              '   Summary of Beta [Web 2].',
              '',
              '3. **Headline Gamma**',
              '- Publisher: Reuters',
              '- Published: 2026-12-05 10:15 IST',
              '',
              '4. **Headline Delta**',
              '   - Publisher: Indian Express',
            ].join(String.fromCharCode(10));
            const html = formatMarkdownLite(md);
            const olCount = (html.match(/<ol class="md-list"/g) || []).length;
            const topLiCount = (html.match(/<li><strong>Headline /g) || []).length;
            console.log(JSON.stringify({ olCount, topLiCount, html }));
            `);
            """
        )
        parsed = json.loads(out)
        self.assertEqual(parsed["olCount"], 1, f"Expected ONE continuous <ol>, got HTML:\n{parsed['html']}")
        self.assertEqual(parsed["topLiCount"], 4)

    # Test B: Ordinal follow-up resolves "Explain the second headline" cleanly to article #2 only
    def test_b_news_ordinal_followup_targets_exact_second_headline(self):
        fake_news = [
            {
                "type": "web",
                "title": "First Headline About Economy",
                "publisher": "The Hindu",
                "url": "https://www.thehindu.com/news/first",
                "snippet": "First article economic summary.",
                "excerpt": "First full verified economy article report from Mumbai today.",
                "published_date": "2026-12-05",
                "published_datetime": "2026-12-05 08:00 IST",
                "freshness": "today",
                "extraction_status": "verified_article",
                "trust_tier": "High-trust newsroom",
                "verified": True,
            },
            {
                "type": "web",
                "title": "Second Headline About Space Launch",
                "publisher": "BBC News",
                "url": "https://www.bbc.com/news/second",
                "snippet": "Second article ISRO mission update.",
                "excerpt": "Detailed ISRO orbital rocket test report verified directly from BBC article.",
                "published_date": "2026-12-05",
                "published_datetime": "2026-12-05 09:00 IST",
                "freshness": "today",
                "extraction_status": "verified_article",
                "trust_tier": "High-trust newsroom",
                "verified": True,
            },
        ]
        with patch.object(web_search, "research_current_news", return_value={"ok": True, "status": "verified", "web_sources": fake_news, "has_today_articles": True}), \
             patch.object(app_module, "get_groq_client", return_value=object()), \
             patch.object(app_module, "call_groq_with_retry", side_effect=[
                 "### CURRENT NEWS — 2026-12-05\n\n1. **First Headline About Economy** [Web 1]\n\n2. **Second Headline About Space Launch** [Web 2]",
                 "The second headline reports an ISRO orbital rocket mission milestone [Web 1].",
             ]):
            r1 = self.client.post("/ask", headers=self.hdr, json={"question": "Today's news", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_b"})
            self.assertEqual(r1.status_code, 200)
            r2 = self.client.post("/ask", headers=self.hdr, json={"question": "Explain the second headline", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_b"})
            self.assertEqual(r2.status_code, 200)
            d2 = r2.get_json()
            self.assertEqual(len(d2["web_sources"]), 1)
            self.assertEqual(d2["web_sources"][0]["title"], "Second Headline About Space Launch")
            self.assertEqual(d2["web_sources"][0]["url"], "https://www.bbc.com/news/second")
            self.assertEqual(d2["sources"], [])

    # Test C: News response source provenance never leaks earlier Wikipedia/unrelated web sources
    def test_c_news_source_provenance_never_leaks_prior_wikipedia_sources(self):
        wiki_res = {
            "ok": True,
            "status": "verified",
            "web_sources": [{
                "type": "web",
                "title": "Retrieval-augmented generation",
                "publisher": "Wikipedia",
                "url": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
                "snippet": "RAG retrieves documents before generation.",
                "excerpt": "Retrieval-augmented generation is an AI framework using vector databases.",
                "published_date": "",
                "trust_tier": "Encyclopedic",
                "verified": True,
            }],
        }
        news_res = {
            "ok": True,
            "status": "verified",
            "has_today_articles": True,
            "web_sources": [{
                "type": "web",
                "title": "Parliament Winter Session Update",
                "publisher": "The Hindu",
                "url": "https://www.thehindu.com/news/national/winter-session",
                "snippet": "Parliament held key discussions today.",
                "excerpt": "Detailed parliamentary session report from The Hindu.",
                "published_date": "2026-12-05",
                "published_datetime": "2026-12-05 10:00 IST",
                "freshness": "today",
                "extraction_status": "verified_article",
                "trust_tier": "High-trust newsroom",
                "verified": True,
            }],
        }
        with patch.object(web_search, "research_online_sources", return_value=wiki_res), \
             patch.object(web_search, "research_current_news", return_value=news_res), \
             patch.object(app_module, "get_groq_client", return_value=object()), \
             patch.object(app_module, "call_groq_with_retry", side_effect=[
                 "Retrieval-augmented generation combines vector search with generation [Web 1].",
                 "### CURRENT NEWS — 2026-12-05\n\n1. **Parliament Winter Session Update** [Web 1]",
             ]):
            r_wiki = self.client.post("/ask", headers=self.hdr, json={"question": "What is Retrieval-augmented generation?", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_c"})
            self.assertEqual(r_wiki.status_code, 200)
            r_news = self.client.post("/ask", headers=self.hdr, json={"question": "Today's news", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_c"})
            self.assertEqual(r_news.status_code, 200)
            d_news = r_news.get_json()
            titles = [w["title"] for w in d_news["web_sources"]]
            self.assertEqual(titles, ["Parliament Winter Session Update"])
            self.assertNotIn("Retrieval-augmented generation", titles)
            detail = db.get_conversation_detail("stu431", self.sub_id, "conv_c")
            self.assertEqual([w["title"] for w in detail["last_web_sources"]], ["Parliament Winter Session Update"])

    # Test D: Evidence type metadata fidelity (verified_article vs rss_excerpt) preserved across persistence
    def test_d_evidence_type_metadata_fidelity_persisted(self):
        mixed_news = [
            {
                "type": "web",
                "title": "Full Article Story",
                "publisher": "BBC News",
                "url": "https://www.bbc.com/news/full",
                "snippet": "Short teaser.",
                "excerpt": "Full body content verified via page fetch.",
                "published_date": "2026-12-05",
                "published_datetime": "2026-12-05 08:30 IST",
                "freshness": "today",
                "extraction_status": "verified_article",
                "trust_tier": "High-trust newsroom",
                "verified": True,
            },
            {
                "type": "web",
                "title": "Feed Excerpt Only Story",
                "publisher": "Reuters",
                "url": "https://www.reuters.com/world/excerpt",
                "snippet": "Publisher RSS summary snippet.",
                "excerpt": "Publisher RSS summary snippet.",
                "published_date": "2026-12-05",
                "published_datetime": "2026-12-05 09:45 IST",
                "freshness": "today",
                "extraction_status": "rss_excerpt",
                "trust_tier": "High-trust wire",
                "verified": True,
            },
        ]
        with patch.object(web_search, "research_current_news", return_value={"ok": True, "status": "verified", "web_sources": mixed_news, "has_today_articles": True}), \
             patch.object(app_module, "get_groq_client", return_value=object()), \
             patch.object(app_module, "call_groq_with_retry", return_value="### CURRENT NEWS\n\n1. **Full Article Story** [Web 1]\n2. **Feed Excerpt Only Story** [Web 2]"):
            r = self.client.post("/ask", headers=self.hdr, json={"question": "Latest news", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_d"})
            self.assertEqual(r.status_code, 200)
            ws = r.get_json()["web_sources"]
            self.assertEqual([w["extraction_status"] for w in ws], ["verified_article", "rss_excerpt"])
            detail = db.get_conversation_detail("stu431", self.sub_id, "conv_d")
            last_msg_ws = detail["messages"][-1]["web_sources"]
            self.assertEqual([w["extraction_status"] for w in last_msg_ws], ["verified_article", "rss_excerpt"])

    # Test E: Restored conversation UI scopes Source Passages strictly to the latest assistant turn
    def test_e_apply_restored_conversation_does_not_leak_stale_last_web_sources(self):
        out = _node_eval(
            """
            const fs = require('fs');
            const src = fs.readFileSync('static/js/app.js', 'utf8');
            const start = src.indexOf('function applyRestoredConversation(conv)');
            const end = src.indexOf('async function loadTutorConversations(');
            let captured = null;
            const state = { tutorMessages: [], lastTopicIndex: null, lastPracticeQuestion: '' };
            const docMap = { 'tutor-messages': { innerHTML: '', scrollHeight: 0, scrollTop: 0 } };
            const document = { getElementById: (id) => docMap[id] || null };
            const esc = (s) => String(s ?? '');
            const compactHistoryText = (s) => String(s ?? '');
            const formatMarkdownLite = (s) => String(s ?? '');
            const _sourceModeBannerHtml = (m) => `<div>${m}</div>`;
            const renderMathInContainer = () => {};
            const renderTutorWelcome = () => {};
            const saveConvId = () => {};
            function renderTutorSourcesPanel(sources, signals, notFound, unrel, insuff, mode, webSources) {
              captured = { sources, mode, webSources };
            }
            eval(src.slice(start, end) + `
            applyRestoredConversation({
              id: 'c_old',
              last_source_mode: 'web_unavailable',
              last_web_sources: [{ title: 'Stale Wikipedia Page', url: 'https://en.wikipedia.org/wiki/Vector_database' }],
              messages: [
                { role: 'user', content: "Today's news" },
                { role: 'assistant', content: 'UNABLE TO VERIFY', source_mode: 'web_unavailable', sources: [], web_sources: [] }
              ]
            });
            console.log(JSON.stringify(captured));
            `);
            """
        )
        res = json.loads(out)
        self.assertEqual(res["mode"], "web_unavailable")
        self.assertEqual(res["webSources"], [])
        self.assertEqual(res["sources"], [])

    # Test F: Entity context carryover ("What is the delimitation bill?" -> "Is this bill passed?")
    def test_f_delimitation_bill_followup_resolves_entity_and_country_without_uk_drift(self):
        turn1_web = {
            "ok": True,
            "status": "verified",
            "web_sources": [{
                "type": "web",
                "title": "Delimitation Commission of India",
                "publisher": "Wikipedia",
                "url": "https://en.wikipedia.org/wiki/Delimitation_Commission_of_India",
                "snippet": "Delimitation in India redraws Lok Sabha and Assembly constituencies after Census.",
                "excerpt": "In India, delimitation of parliamentary constituencies is governed by Article 82 and the 84th Constitutional Amendment.",
                "published_date": "2026-01-10",
                "trust_tier": "Encyclopedic",
                "verified": True,
            }],
        }
        turn2_web = {
            "ok": True,
            "status": "verified",
            "web_sources": [{
                "type": "web",
                "title": "PRS India — Delimitation and Women's Reservation Constitutional Provisions",
                "publisher": "PRS India",
                "url": "https://prsindia.org/theprsblog/delimitation-bill-india",
                "snippet": "No standalone Delimitation Bill has enacted fresh seat reallocation before post-2026 census.",
                "excerpt": "Under India's 84th Amendment, Lok Sabha seat delimitation remains frozen until the first census published after 2026.",
                "published_date": "2026-11-20",
                "trust_tier": "High-trust policy research",
                "verified": True,
            }],
        }
        captured_calls = []

        def fake_research(q, **kwargs):
            captured_calls.append({"query": q, "kwargs": kwargs})
            return turn1_web if len(captured_calls) == 1 else turn2_web

        self._seed_physics_notes()
        with patch.object(web_search, "research_online_sources", side_effect=fake_research), \
             patch.object(app_module, "get_groq_client", return_value=object()), \
             patch.object(app_module, "call_groq_with_retry", side_effect=[
                 "In India, the delimitation framework governs redrawing Lok Sabha constituency boundaries [Web 1].",
                 "For India's Delimitation Bill framework, no post-2026 delimitation reallocation bill has yet taken effect; seat counts remain frozen until the first census after 2026 [Web 1].",
             ]):
            r1 = self.client.post("/ask", headers=self.hdr, json={"question": "What is the delimitation bill?", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_f"})
            self.assertEqual(r1.status_code, 200)
            r2 = self.client.post("/ask", headers=self.hdr, json={"question": "Is this bill passed?", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_f"})
            self.assertEqual(r2.status_code, 200)
            d2 = r2.get_json()

        self.assertEqual(len(captured_calls), 2)
        second_search = captured_calls[1]
        self.assertIn("delimitation", second_search["query"].lower())
        self.assertIn("india", second_search["query"].lower())
        self.assertIn("delimitation", second_search["kwargs"].get("required_entity_terms") or [])
        self.assertTrue(second_search["kwargs"].get("is_status_query"))
        self.assertIn("Delimitation Bill", d2["resolved_query"])
        self.assertNotIn("Terminally Ill Adults", d2["answer"])
        detail = db.get_conversation_detail("stu431", self.sub_id, "conv_f")
        self.assertIn("delimitation", (detail["entity_context"].get("main_entity") or "").lower())
        self.assertEqual(detail["entity_context"].get("jurisdiction"), "India")

    # Test G: Pronouns ("Has it been approved?", "What happened after that?") resolve across reload
    def test_g_pronoun_followups_resolve_from_persisted_entity_context(self):
        state = {
            "messages": [
                {"role": "user", "content": "What is the delimitation bill?"},
                {"role": "assistant", "content": "In India, delimitation redraws parliamentary seats."},
            ],
            "topic_memory": ["Delimitation Bill"],
            "last_source_mode": "web_only",
            "entity_context": {
                "main_entity": "Delimitation Bill",
                "entity_type": "bill_or_law",
                "jurisdiction": "India",
            },
        }
        fu1 = app_module.analyze_followup_question("Has it been approved?", state, [], [])
        fu2 = app_module.analyze_followup_question("What happened after that?", state, [], [])
        fu3 = app_module.analyze_followup_question("Why is it delayed or frozen?", state, [], [])
        for fu in (fu1, fu2, fu3):
            self.assertTrue(fu["is_contextual"])
            self.assertFalse(fu["needs_clarification"])
            self.assertIn("Delimitation Bill", fu["resolved_query"])
            self.assertTrue(fu.get("is_status_followup"))
            self.assertIn("delimitation", fu.get("followup_key_terms") or [])
        news_state = {
            "messages": [
                {"role": "user", "content": "Today's news"},
                {"role": "assistant", "content": "### CURRENT NEWS — 2026-12-05\n\n1. **Headline Alpha** [Web 1]"},
            ],
            "topic_memory": ["__current_news__", "Headline Alpha"],
            "last_web_sources": [{"title": "Headline Alpha", "url": "https://www.bbc.com/news/alpha"}],
            "entity_context": {"entity_type": "news_story", "main_entity": "Headline Alpha"},
        }
        self.assertEqual(app_module._is_news_followup_question("Summarize the main point", news_state), (True, 0))
        self.assertEqual(app_module._is_news_followup_question("Summarize the main point of that article", news_state), (True, 0))

    # Test H: Ambiguous follow-up when preceding turn mentioned two distinct bills asks crisp clarification
    def test_h_ambiguous_multi_bill_followup_requests_clarification(self):
        state = {
            "messages": [
                {"role": "user", "content": "Compare the Delimitation Bill and the Women's Reservation Bill."},
                {"role": "assistant", "content": "The Delimitation Bill and the Women's Reservation Bill both relate to Lok Sabha representation."},
            ],
            "topic_memory": ["Delimitation Bill", "Women's Reservation Bill"],
            "last_source_mode": "web_only",
            "entity_context": {
                "main_entity": "Delimitation Bill",
                "entity_type": "bill_or_law",
                "jurisdiction": "India",
            },
        }
        fu = app_module.analyze_followup_question("Is this bill passed?", state, [], [])
        self.assertTrue(fu["is_contextual"])
        self.assertTrue(fu["needs_clarification"])
        self.assertIn("Which bill", fu["clarification_answer"])

    # Test I: Legislative status follow-up checks fresh external sources instead of reusing Turn 1 provenance
    def test_i_status_followup_does_not_reuse_stale_turn1_provenance(self):
        cov = {
            "outcome": source_router.OUTCOME_NOT_COVERED,
            "source_mode": "web_only",
            "max_sim": 0.0,
            "token_coverage": 0.0,
            "matched_concepts": [],
            "missing_concepts": ["delimitation"],
            "inherit_previous_web_provenance": True,
            "is_status_followup": True,
            "followup_entity": "Delimitation Bill",
            "followup_jurisdiction": "India",
            "followup_key_terms": ["delimitation"],
        }
        conv_state = {
            "messages": [{"role": "user", "content": "What is the delimitation bill?"}],
            "last_web_sources": [{
                "type": "web",
                "title": "Stale Turn 1 Page",
                "publisher": "OldWiki",
                "url": "https://en.wikipedia.org/wiki/Old_Turn_1",
                "snippet": "Old summary",
                "excerpt": "Old summary body.",
            }],
            "entity_context": {"main_entity": "Delimitation Bill", "entity_type": "bill_or_law", "jurisdiction": "India"},
        }
        fresh_res = {
            "ok": True,
            "status": "verified",
            "web_sources": [{
                "type": "web",
                "title": "Fresh Parliamentary Status — Delimitation Bill",
                "publisher": "PRS India",
                "url": "https://prsindia.org/billtrack/fresh-status",
                "snippet": "Fresh parliamentary status.",
                "excerpt": "Latest parliamentary record for India's Delimitation framework.",
                "verified": True,
            }],
        }
        with patch.object(web_search, "research_online_sources", return_value=fresh_res) as mock_search, \
             patch.object(app_module, "get_groq_client", return_value=object()), \
             patch.object(app_module, "call_groq_with_retry", return_value="Fresh status confirmed [Web 1]."):
            payload, code = app_module._execute_web_fallback_turn(
                question="Is this bill passed?",
                resolved_query="Is Delimitation Bill (India) passed?",
                student_id="stu431",
                subject_id=self.sub_id,
                selected_doc="",
                conversation_id="conv_i",
                conv_state=conv_state,
                mode="direct",
                explanation_style="detail",
                style_instruction="",
                profile_prompt_block="",
                personalization_ctx={"meta": {}},
                turn_token="",
                raw_last_idx=None,
                coverage_decision=cov,
                notes_chunks=[],
                web_search_enabled=True,
            )
            self.assertEqual(code, 200)
            mock_search.assert_called_once()
            self.assertEqual(payload["web_sources"][0]["title"], "Fresh Parliamentary Status — Delimitation Bill")

    # Test J: Live weather intent vs educational/textbook exclusion
    def test_j_weather_intent_detection_vs_educational_definitions(self):
        self.assertTrue(source_router.detect_weather_query("Today's Bangalore weather")["is_weather"])
        self.assertTrue(source_router.detect_weather_query("Will it rain tomorrow in Mumbai?")["is_weather"])
        self.assertTrue(source_router.detect_weather_query("What is the temperature in New Delhi?")["is_weather"])
        self.assertFalse(source_router.detect_weather_query("Explain what weather means")["is_weather"])
        self.assertFalse(source_router.detect_weather_query("What is the difference between weather and climate?")["is_weather"])
        self.assertFalse(source_router.detect_weather_query("What causes rain?")["is_weather"])

    # Test K: Location alias normalization ("Bangalore" -> Bengaluru, India, rejecting Karachi PK)
    def test_k_bangalore_alias_prefers_bengaluru_india_over_karachi_pakistan(self):
        disp, sname, cc = source_router.normalize_weather_location("Bangalore")
        self.assertEqual((disp, sname, cc), ("Bengaluru", "Bengaluru", "IN"))

        geocode_payload = {
            "results": [
                {"name": "Bangalore Town", "country_code": "PK", "country": "Pakistan", "admin1": "Sindh", "feature_code": "PPLX", "population": 50000, "latitude": 24.88, "longitude": 67.07},
                {"name": "Bengaluru", "country_code": "IN", "country": "India", "admin1": "Karnataka", "feature_code": "PPLA", "population": 8495492, "latitude": 12.97194, "longitude": 77.59369},
            ]
        }
        adapter = web_search.OpenMeteoWeatherAdapter(
            http_get=lambda url, **kw: _fake_http_resp(200, geocode_payload),
            resolver=lambda h, p: [(2, 1, 6, "", ("93.184.216.34", 443))],
        )
        geo = adapter.geocode(sname, country_hint=cc)
        self.assertIsNotNone(geo)
        self.assertEqual(geo["name"], "Bengaluru")
        self.assertEqual(geo["country_code"], "IN")

    # Test L: Open-Meteo geocoding + forecast pipeline returns exact values, timestamp, and Open-Meteo attribution
    def test_l_live_weather_pipeline_uses_open_meteo_with_zero_pdf_mixing(self):
        self._seed_physics_notes()
        fake_geo = {
            "results": [{
                "name": "Bengaluru", "country_code": "IN", "country": "India", "admin1": "Karnataka",
                "feature_code": "PPLA", "population": 8495492, "latitude": 12.97194, "longitude": 77.59369,
            }]
        }
        fake_fc = {
            "timezone": "Asia/Kolkata",
            "timezone_abbreviation": "GMT+5:30",
            "current_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h", "precipitation": "mm"},
            "current": {
                "time": "2026-12-05T19:15",
                "temperature_2m": 22.4,
                "apparent_temperature": 23.1,
                "relative_humidity_2m": 68,
                "precipitation": 0.0,
                "weather_code": 2,
                "wind_speed_10m": 11.5,
            },
            "daily_units": {"temperature_2m_max": "°C"},
            "daily": {
                "time": ["2026-12-05", "2026-12-06", "2026-12-07"],
                "weather_code": [2, 61, 1],
                "temperature_2m_max": [26.5, 25.0, 27.2],
                "temperature_2m_min": [17.0, 16.8, 17.1],
                "precipitation_probability_max": [15, 70, 10],
            },
        }

        def fake_get(url, **kw):
            return _fake_http_resp(200, fake_geo if "geocoding-api.open-meteo.com" in url else fake_fc)

        with patch.object(web_search.httpx2, "get", side_effect=fake_get), \
             patch.object(web_search.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            r = self.client.post("/ask", headers=self.hdr, json={"question": "Today's Bangalore weather", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_l"})
            self.assertEqual(r.status_code, 200)
            d = r.get_json()
            self.assertEqual(d["sources"], [])
            self.assertEqual(d["source_mode"], "web_only")
            self.assertIn("Bengaluru", d["answer"])
            self.assertIn("22.4°C", d["answer"])
            self.assertIn("Partly cloudy", d["answer"])
            self.assertIn("2026-12-05T19:15", d["answer"])
            self.assertEqual(d["web_sources"][0]["publisher"], "Open-Meteo")
            self.assertEqual(d["web_sources"][0]["url"], "https://open-meteo.com/")

    # Test M: Weather query without location and without prior weather context asks for location
    def test_m_weather_missing_location_asks_for_city(self):
        r = self.client.post("/ask", headers=self.hdr, json={"question": "What is today's weather?", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_m"})
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertTrue(d.get("needs_clarification"))
        self.assertIn("Which city or location", d["answer"])
        self.assertEqual(d["sources"], [])

    # Test N: Weather follow-up ("Will it rain tomorrow?") reuses prior Bengaluru location
    def test_n_weather_followup_reuses_prior_bengaluru_location(self):
        fake_geo = {
            "results": [{
                "name": "Bengaluru", "country_code": "IN", "country": "India", "admin1": "Karnataka",
                "feature_code": "PPLA", "population": 8495492, "latitude": 12.97194, "longitude": 77.59369,
            }]
        }
        fake_fc = {
            "timezone": "Asia/Kolkata",
            "timezone_abbreviation": "GMT+5:30",
            "current_units": {"temperature_2m": "°C", "wind_speed_10m": "km/h", "precipitation": "mm"},
            "current": {"time": "2026-12-05T19:15", "temperature_2m": 22.4, "relative_humidity_2m": 68, "precipitation": 0.0, "weather_code": 2, "wind_speed_10m": 11.5},
            "daily_units": {"temperature_2m_max": "°C"},
            "daily": {
                "time": ["2026-12-05", "2026-12-06"],
                "weather_code": [2, 61],
                "temperature_2m_max": [26.5, 24.8],
                "temperature_2m_min": [17.0, 16.5],
                "precipitation_probability_max": [15, 75],
            },
        }
        with patch.object(web_search.httpx2, "get", side_effect=lambda url, **kw: _fake_http_resp(200, fake_geo if "geocoding" in url else fake_fc)), \
             patch.object(web_search.socket, "getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]):
            self.client.post("/ask", headers=self.hdr, json={"question": "Today's Bangalore weather", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_n"})
            r2 = self.client.post("/ask", headers=self.hdr, json={"question": "Will it rain tomorrow?", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_n"})
            self.assertEqual(r2.status_code, 200)
            d2 = r2.get_json()
            self.assertIn("Bengaluru", d2["answer"])
            self.assertIn("Tomorrow's Forecast for Bengaluru", d2["answer"])
            self.assertIn("75%", d2["answer"])

    # Test O: Weather API outage / timeout returns honest error without inventing temperatures
    def test_o_weather_provider_failure_never_fabricates_data(self):
        with patch.object(web_search, "research_live_weather", return_value={"ok": False, "status": "timeout", "error": "Weather API timed out", "web_sources": []}):
            r = self.client.post("/ask", headers=self.hdr, json={"question": "Today's Bangalore weather", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_o"})
            self.assertEqual(r.status_code, 200)
            d = r.get_json()
            self.assertEqual(d["source_mode"], "web_unavailable")
            self.assertTrue(d["not_found"])
            self.assertIn("do not fabricate temperatures", d["answer"].lower())
            self.assertNotIn("°C", d["answer"])

    # Test P: Normal academic / general questions keep standard Notes / General AI routes
    def test_p_normal_academic_and_definition_queries_preserve_existing_routes(self):
        self._seed_physics_notes()
        with patch.object(app_module, "get_groq_client", return_value=object()), \
             patch.object(app_module, "call_groq_with_retry", return_value="Newton's Second Law states $F = ma$ (testnotes.pdf, Page 1)."):
            r_notes = self.client.post("/ask", headers=self.hdr, json={"question": "Explain Newton's Second Law", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_p1"})
            self.assertEqual(r_notes.status_code, 200)
            dn = r_notes.get_json()
            self.assertEqual(dn["source_mode"], "notes_only")
            self.assertTrue(len(dn["sources"]) >= 1)

        with patch.object(web_search, "research_online_sources", return_value={"ok": False, "status": "unavailable", "web_sources": []}), \
             patch.object(app_module, "get_groq_client", return_value=object()), \
             patch.object(app_module, "call_groq_with_retry", return_value="Weather is the short-term atmospheric state of temperature, humidity, wind, and precipitation."):
            r_def = self.client.post("/ask", headers=self.hdr, json={"question": "Explain what weather means", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_p2"})
            self.assertEqual(r_def.status_code, 200)
            dd = r_def.get_json()
            self.assertEqual(dd["source_mode"], "general_ai")
            self.assertFalse(bool(dd.get("weather_briefing")))

    # Test Q: Uploaded PDF notes isolation on both News & Weather routes
    def test_q_news_and_weather_isolate_from_unrelated_uploaded_notes(self):
        self._seed_physics_notes()
        fake_news = [{
            "type": "web", "title": "Tech Policy Headline", "publisher": "The Hindu",
            "url": "https://www.thehindu.com/tech/policy", "snippet": "Policy update.",
            "excerpt": "Detailed policy text.", "published_date": "2026-12-05",
            "published_datetime": "2026-12-05 11:00 IST", "freshness": "today",
            "extraction_status": "verified_article", "trust_tier": "High-trust newsroom", "verified": True,
        }]
        with patch.object(web_search, "research_current_news", return_value={"ok": True, "status": "verified", "web_sources": fake_news, "has_today_articles": True}), \
             patch.object(app_module, "get_groq_client", return_value=object()), \
             patch.object(app_module, "call_groq_with_retry", return_value="### CURRENT NEWS\n\n1. **Tech Policy Headline** [Web 1]"):
            rn = self.client.post("/ask", headers=self.hdr, json={"question": "Today's news", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_q1"})
            self.assertEqual(rn.get_json()["sources"], [])

        with patch.object(web_search, "research_live_weather", return_value={
            "ok": True, "status": "verified", "timeframe": "current",
            "location": {"city": "Bengaluru", "country": "India", "display": "Bengaluru, Karnataka, India"},
            "current": {"observation_time": "2026-12-05T19:15", "timezone_abbreviation": "GMT+5:30", "temperature_2m": 22.0, "temp_unit": "°C", "condition": "Clear sky"},
            "daily": [],
            "web_sources": [{"type": "web", "title": "Open-Meteo Live Weather Forecast — Bengaluru, Karnataka, India", "publisher": "Open-Meteo", "url": "https://open-meteo.com/", "snippet": "22°C", "published_date": "2026-12-05", "verified": True}],
        }):
            rw = self.client.post("/ask", headers=self.hdr, json={"question": "Today's Bangalore weather", "subject": self.sub_id, "student_id": "stu431", "conversation_id": "conv_q2"})
            self.assertEqual(rw.get_json()["sources"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
