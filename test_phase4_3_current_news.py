"""
Phase 4.3 Verification Suite — Time-Sensitive Intent Detection, Dedicated Current News
Route, Freshness Enforcement, Anti-Meta Filtering, Uploaded Notes Isolation, Follow-Up
Provenance Retention, and Regressions (Tests A through M).
"""

import datetime
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import app as app_module
import db
import source_router
import web_search


def _rss_bytes(items: list) -> bytes:
    entries = []
    for it in items:
        pub = f"<pubDate>{it['pubDate']}</pubDate>" if it.get("pubDate") else ""
        src = f"<source>{it['source']}</source>" if it.get("source") else ""
        entries.append(
            f"<item>"
            f"<title>{it['title']}</title>"
            f"<link>{it['url']}</link>"
            f"<description>{it['desc']}</description>"
            f"{pub}{src}"
            f"</item>"
        )
    xml = f'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Feed</title>{"".join(entries)}</channel></rss>'
    return xml.encode("utf-8")


class _StubNewsProvider(web_search.WebSearchAdapter):
    provider_name = "stub_news"

    def __init__(self, fn):
        self.fn = fn

    def search(self, query: str, limit: int = 4):
        return self.fn(query, {})

    def search_news(self, query: str, intent: dict, limit_per_feed: int = 8):
        return self.fn(query, intent)


class TestPhase43CurrentNews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.orig_db_path = db.DB_PATH
        cls.orig_data_dir = app_module.DATA_DIR
        cls.orig_subj_dir = app_module.SUBJECTS_DIR
        cls.orig_meta_file = app_module.METADATA_FILE
        cls.orig_testing_web = app_module.app.config.get("WEB_FALLBACK_IN_TESTS")

        db.DB_PATH = os.path.join(cls.tmp_dir.name, "test_phase4_3.db")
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
        db.ensure_student("stu43", "News Tester")

    def _seed_java_and_physics_subject(self) -> str:
        hdr = {"X-Student-Id": "stu43"}
        res = self.client.post("/subjects", json={"name": "Java & CS"}, headers=hdr)
        self.assertEqual(res.status_code, 201)
        sub_id = res.get_json()["id"]
        chunks = [
            {
                "id": f"{sub_id}_j1",
                "text": "Java Programming Language Today: Object Oriented Programming (OOP) uses classes, inheritance, polymorphism, and JVM bytecode for platform independence.",
                "file": "JAVA_Module_1.pdf",
                "page": 1,
                "ocr_confidence": 98.0,
                "is_unreliable": False,
                "extraction_method": "native_text",
            }
        ]
        outline = [{"title": "1. Java OOP Fundamentals", "file": "JAVA_Module_1.pdf", "page": 1}]
        db.upsert_document(
            sub_id, "JAVA_Module_1.pdf",
            pages_total=1, pages_read_as_text=1, pages_used_ocr=0, chunks_count=1,
            student_id="stu43",
            page_quality=[{"page": 1, "ocr_confidence": 98.0, "quality_status": "good", "is_unreliable": False, "extraction_method": "native_text", "reason": ""}],
            extraction_version=app_module.CURRENT_EXTRACTION_VERSION,
        )
        app_module.save_subject_chunks(sub_id, chunks)
        app_module.save_subject_outline(sub_id, outline)
        return sub_id

    # A. "Today's news" returns actual recent news articles, not descriptions of news orgs
    def test_A_todays_news_returns_real_articles_not_meta_descriptions(self):
        now_ist = datetime.datetime(2026, 12, 5, 18, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        mixed_hits = [
            {
                "title": "Medical News Today",
                "url": "https://en.wikipedia.org/wiki/Medical_News_Today",
                "publisher": "Wikipedia",
                "raw_pub_date": "",
                "snippet": "Medical News Today is a medical news website.",
                "content_excerpt": "Medical News Today is an American online consumer health information portal.",
                "pre_verified": True,
            },
            {
                "title": "Today (American TV program)",
                "url": "https://en.wikipedia.org/wiki/Today_(American_TV_program)",
                "publisher": "Wikipedia",
                "raw_pub_date": "",
                "snippet": "NBC Today morning television program.",
                "content_excerpt": "Today is an American morning television show broadcast on NBC.",
                "pre_verified": True,
            },
            {
                "title": "Global Summit Reaches Clean Energy Financing Pact",
                "url": "https://www.bbc.com/news/world-energy-2026",
                "publisher": "BBC News",
                "raw_pub_date": "Sat, 05 Dec 2026 11:30:00 +0000",
                "snippet": "Delegations agreed on grid storage funding today.",
                "content_excerpt": "Energy ministers approved a multi-billion dollar clean grid financing pact following overnight negotiations in Geneva.",
                "pre_verified": True,
            },
        ]
        res = web_search.research_current_news(
            "Today's news",
            news_intent=source_router.detect_time_sensitive_query("Today's news"),
            providers=[_StubNewsProvider(lambda q, i: mixed_hits)],
            resolver=lambda h, p: [(None, None, None, None, ("93.184.216.34", 443))],
            now_dt=now_ist,
        )
        self.assertTrue(res["ok"])
        titles = [w["title"] for w in res["web_sources"]]
        self.assertEqual(titles, ["Global Summit Reaches Clean Energy Financing Pact"])
        self.assertTrue(res["has_today_articles"])

    # B. "Today's news in India" prioritizes India-related reporting
    def test_B_todays_news_in_india_prioritizes_india_reporting(self):
        intent = source_router.detect_time_sensitive_query("Today's news in India")
        self.assertTrue(intent["is_current_news"])
        self.assertEqual(intent["geo_scope"], "india")

        now_ist = datetime.datetime(2026, 12, 5, 18, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        hits = [
            {
                "title": "European Rail Operators Announce Winter Schedule",
                "url": "https://feeds.npr.org/2026/12/05/eu-rail",
                "publisher": "NPR",
                "raw_pub_date": "Sat, 05 Dec 2026 07:00:00 +0000",
                "snippet": "European rail timetables updated.",
                "content_excerpt": "European rail operators announced updated winter timetables across major corridors.",
                "pre_verified": True,
            },
            {
                "title": "ISRO Completes Heavy-Lift Booster Static Fire Test in Sriharikota",
                "url": "https://www.thehindu.com/news/national/isro-booster-test-2026.ece",
                "publisher": "The Hindu",
                "raw_pub_date": "Sat, 05 Dec 2026 16:45:00 +0530",
                "snippet": "India's space agency completed a milestone static test in Andhra Pradesh today.",
                "content_excerpt": "Indian Space Research Organisation engineers successfully conducted a static booster test in Sriharikota, India.",
                "pre_verified": True,
            },
        ]
        res = web_search.research_current_news(
            "Today's news in India",
            news_intent=intent,
            providers=[_StubNewsProvider(lambda q, i: hits)],
            resolver=lambda h, p: [(None, None, None, None, ("93.184.216.34", 443))],
            now_dt=now_ist,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["web_sources"][0]["publisher"], "The Hindu")
        self.assertIn("ISRO", res["web_sources"][0]["title"])

    # C. "Latest AI news" retrieves recent AI-related articles
    def test_C_latest_ai_news_retrieves_ai_articles(self):
        intent = source_router.detect_time_sensitive_query("Latest AI news")
        self.assertTrue(intent["is_current_news"])
        self.assertEqual(intent["category"], "ai")
        self.assertEqual(intent["intent_type"], "latest_news")

        now_ist = datetime.datetime(2026, 12, 5, 18, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        xml_ai = _rss_bytes([{
            "title": "Open-Weight Reasoning Models Cut Inference Latency in Benchmarks",
            "url": "https://techcrunch.com/2026/12/05/open-weight-reasoning/",
            "desc": "AI researchers released new reasoning model weights showing lower inference cost.",
            "pubDate": "Sat, 05 Dec 2026 09:00:00 +0000",
        }])
        adapter = web_search.NewsRssSearchAdapter(
            http_get=lambda u, **kw: SimpleNamespace(status_code=200, content=xml_ai),
            resolver=lambda h, p: [(None, None, None, None, ("93.184.216.34", 443))],
        )
        res = web_search.research_current_news(
            "Latest AI news",
            news_intent=intent,
            providers=[adapter],
            http_get=lambda u, **kw: SimpleNamespace(
                status_code=200,
                headers={"content-type": "text/html"},
                text="<html><head><title>AI Benchmarks</title></head><body><p>Artificial intelligence teams unveiled faster open-weight reasoning models that reduce cloud compute requirements.</p></body></html>",
            ),
            resolver=lambda h, p: [(None, None, None, None, ("93.184.216.34", 443))],
            now_dt=now_ist,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["web_sources"][0]["extraction_status"], "verified_article")
        self.assertIn("Reasoning Models", res["web_sources"][0]["title"])

    # D. "What happened today?" is recognized as current-events request
    def test_D_what_happened_today_recognized_as_current_news(self):
        for q in ("What happened today?", "What happened today in Bengaluru?", "Current affairs today"):
            ni = source_router.detect_time_sensitive_query(q)
            self.assertTrue(ni["is_current_news"], f"Expected news intent for '{q}'")
            self.assertEqual(ni["intent_type"], "today_news")

    # E. "Explain what a newspaper is" remains normal educational query
    def test_E_explain_what_a_newspaper_is_stays_educational(self):
        ni = source_router.detect_time_sensitive_query("Explain what a newspaper is.")
        self.assertFalse(ni["is_current_news"])

    # F. "Explain today's date" is NOT classified as a news request
    def test_F_explain_todays_date_not_classified_as_news(self):
        ni = source_router.detect_time_sensitive_query("Explain today's date.")
        self.assertFalse(ni["is_current_news"])

    # G. Old articles are NOT presented as today's news
    def test_G_old_articles_not_labeled_as_today_news(self):
        now_ist = datetime.datetime(2026, 12, 5, 18, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        old_hits = [{
            "title": "November Maritime Trade Report Released",
            "url": "https://www.bbc.com/news/business-nov-2026",
            "publisher": "BBC News",
            "raw_pub_date": "Fri, 20 Nov 2026 10:00:00 +0000",
            "snippet": "Shipping volumes rose slightly in November.",
            "content_excerpt": "Maritime shipping statistics published last month showed moderate growth across major trade corridors.",
            "pre_verified": True,
        }]
        res = web_search.research_current_news(
            "Today's news",
            news_intent=source_router.detect_time_sensitive_query("Today's news"),
            providers=[_StubNewsProvider(lambda q, i: old_hits)],
            resolver=lambda h, p: [(None, None, None, None, ("93.184.216.34", 443))],
            now_dt=now_ist,
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["has_today_articles"])
        self.assertEqual(res["web_sources"][0]["freshness"], "older")
        self.assertEqual(res["web_sources"][0]["published_date"], "2026-11-20")

        # Full /ask turn must explicitly flag that no articles dated today were returned
        sub = self._seed_java_and_physics_subject()
        with patch("app.web_search.research_current_news", return_value=res), \
             patch("app.get_groq_client", return_value=MagicMock()), \
             patch("app.call_groq_with_retry", return_value="### CURRENT NEWS — 2026-11-20\n1. **November Maritime Trade Report Released** [Web 1]"):
            resp = self.client.post("/ask", json={"subject": sub, "question": "Today's news"}, headers={"X-Student-Id": "stu43"})
        d = resp.get_json()
        self.assertFalse(d.get("has_today_articles"))
        self.assertIn("no verified articles published today", d["answer"].lower())

    # H. Missing publication dates are NEVER fabricated
    def test_H_missing_publication_dates_not_fabricated(self):
        now_ist = datetime.datetime(2026, 12, 5, 18, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
        no_date_hits = [{
            "title": "Public Transit Expansion Plan Announced",
            "url": "https://www.npr.org/2026/transit-plan",
            "publisher": "NPR",
            "raw_pub_date": "",
            "snippet": "Transit authorities outlined new commuter rail links.",
            "content_excerpt": "Regional transit officials shared an updated timeline for suburban rail modernization.",
            "pre_verified": True,
        }]
        res = web_search.research_current_news(
            "Latest news",
            news_intent=source_router.detect_time_sensitive_query("Latest news"),
            providers=[_StubNewsProvider(lambda q, i: no_date_hits)],
            resolver=lambda h, p: [(None, None, None, None, ("93.184.216.34", 443))],
            now_dt=now_ist,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["web_sources"][0]["published_date"], "")
        self.assertEqual(res["web_sources"][0]["published_datetime"], "")
        self.assertEqual(res["web_sources"][0]["freshness"], "unknown")

    # I. Empty search results produce honest fallback (never General AI headlines)
    def test_I_empty_news_search_produces_honest_refusal(self):
        sub = self._seed_java_and_physics_subject()
        empty_res = {"ok": False, "status": "no_news_found", "web_sources": [], "has_today_articles": False, "error": "I couldn't verify current news articles right now."}
        with patch("app.web_search.research_current_news", return_value=empty_res), \
             patch("app.call_groq_with_retry") as mock_groq:
            resp = self.client.post("/ask", json={"subject": sub, "question": "Today's news"}, headers={"X-Student-Id": "stu43"})
        mock_groq.assert_not_called()
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "web_unavailable")
        self.assertEqual(d["web_sources"], [])
        self.assertTrue(d["not_found"])
        self.assertIn("do not fabricate headlines", d["answer"].lower())

    # J. Search provider failure / disabled produces honest unavailability message
    def test_J_provider_failure_or_disabled_returns_honest_unavailability(self):
        sub = self._seed_java_and_physics_subject()
        with patch("app.call_groq_with_retry") as mock_groq:
            resp = self.client.post(
                "/ask",
                json={"subject": sub, "question": "Today's news", "web_search": False},
                headers={"X-Student-Id": "stu43"},
            )
        mock_groq.assert_not_called()
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "web_unavailable")
        self.assertIn("cannot be verified", d["answer"].lower())

    # K. Uploaded Java notes containing word "Today" do NOT contaminate current-news answer
    def test_K_java_notes_do_not_contaminate_current_news(self):
        sub = self._seed_java_and_physics_subject()
        news_ok = {
            "ok": True,
            "status": "verified",
            "has_today_articles": True,
            "today_date": "2026-12-05",
            "web_sources": [{
                "type": "web",
                "title": "Reserve Bank Updates Digital Payments Framework",
                "publisher": "The Hindu",
                "url": "https://www.thehindu.com/business/rbi-digital-payments-2026.ece",
                "snippet": "RBI released updated payment guidelines.",
                "excerpt": "The central bank issued updated digital payment security standards today.",
                "published_date": "2026-12-05",
                "published_datetime": "2026-12-05 17:10 IST",
                "retrieved_date": "2026-12-05",
                "freshness": "today",
                "extraction_status": "verified_article",
                "trust_tier": "Reputable News Publisher",
                "verified": True,
            }],
        }
        with patch("app.web_search.research_current_news", return_value=news_ok), \
             patch("app.get_groq_client", return_value=MagicMock()), \
             patch("app.call_groq_with_retry", return_value="### CURRENT NEWS — 2026-12-05\n1. **Reserve Bank Updates Digital Payments Framework** [Web 1]"):
            resp = self.client.post("/ask", json={"subject": sub, "document": "JAVA_Module_1.pdf", "question": "Today's news"}, headers={"X-Student-Id": "stu43"})
        d = resp.get_json()
        self.assertEqual(d["source_mode"], "web_only")
        self.assertEqual(d["sources"], [])
        self.assertNotIn("JAVA_Module_1.pdf", d["answer"])

    # L. Normal notes-based, web-based, and general AI tutor questions still work
    def test_L_normal_notes_web_and_general_ai_still_work(self):
        sub = self._seed_java_and_physics_subject()
        with patch("app.web_search.research_online_sources") as mock_web, \
             patch("app.get_groq_client", return_value=MagicMock()), \
             patch("app.call_groq_with_retry", return_value="Java OOP uses classes and polymorphism (JAVA_Module_1.pdf, Page 1)."):
            r_notes = self.client.post("/ask", json={"subject": sub, "question": "Explain Java OOP and polymorphism"}, headers={"X-Student-Id": "stu43"}).get_json()
        mock_web.assert_not_called()
        self.assertEqual(r_notes["source_mode"], "notes_only")

        with patch("app.get_groq_client", return_value=MagicMock()), \
             patch("app.call_groq_with_retry", return_value="Photosynthesis converts light into glucose."):
            r_gen = self.client.post("/ask", json={"subject": sub, "question": "Explain photosynthesis.", "web_search": False}, headers={"X-Student-Id": "stu43"}).get_json()
        self.assertEqual(r_gen["source_mode"], "general_ai")

    # M. Follow-up questions like "Explain the first headline" retain original article provenance
    def test_M_followup_on_headline_retains_original_article_provenance(self):
        sub = self._seed_java_and_physics_subject()
        cid = "conv_news_fu"
        news_ok = {
            "ok": True,
            "status": "verified",
            "has_today_articles": True,
            "today_date": "2026-12-05",
            "web_sources": [
                {
                    "type": "web",
                    "title": "First Headline Story on Solar Grid",
                    "publisher": "BBC News",
                    "url": "https://www.bbc.com/news/solar-grid-2026",
                    "snippet": "Solar grid storage reached record output.",
                    "excerpt": "Utility operators connected 12 GW of new solar battery storage capacity across regional grids.",
                    "published_date": "2026-12-05",
                    "published_datetime": "2026-12-05 14:20 UTC",
                    "retrieved_date": "2026-12-05",
                    "freshness": "today",
                    "extraction_status": "verified_article",
                    "trust_tier": "Reputable News Publisher",
                    "verified": True,
                },
                {
                    "type": "web",
                    "title": "Second Headline Story on Rail Transit",
                    "publisher": "NPR",
                    "url": "https://www.npr.org/2026/12/05/rail",
                    "snippet": "New rail corridor opens.",
                    "excerpt": "Passengers boarded the new high-speed regional line this morning.",
                    "published_date": "2026-12-05",
                    "published_datetime": "2026-12-05 12:00 UTC",
                    "retrieved_date": "2026-12-05",
                    "freshness": "today",
                    "extraction_status": "verified_article",
                    "trust_tier": "Reputable News Publisher",
                    "verified": True,
                },
            ],
        }
        with patch("app.web_search.research_current_news", return_value=news_ok), \
             patch("app.get_groq_client", return_value=MagicMock()), \
             patch("app.call_groq_with_retry", return_value="### CURRENT NEWS — 2026-12-05\n1. **First Headline Story on Solar Grid** [Web 1]\n2. **Second Headline Story on Rail Transit** [Web 2]"):
            r1 = self.client.post("/ask", json={"subject": sub, "question": "Today's news", "conversation_id": cid}, headers={"X-Student-Id": "stu43"}).get_json()
        self.assertEqual(r1["source_mode"], "web_only")
        self.assertEqual(len(r1["web_sources"]), 2)

        with patch("app.web_search.safe_fetch_page", return_value={"ok": True, "text": "Utility operators connected 12 GW of new solar battery storage capacity across regional grids."}), \
             patch("app.get_groq_client", return_value=MagicMock()), \
             patch("app.call_groq_with_retry", return_value="The Solar Grid story details 12 GW of new battery storage connected today [Web 1]."):
            r2 = self.client.post("/ask", json={"subject": sub, "question": "Explain the first headline", "conversation_id": cid}, headers={"X-Student-Id": "stu43"}).get_json()
        self.assertEqual(r2["source_mode"], "web_only")
        self.assertEqual(r2["sources"], [])
        self.assertEqual(len(r2["web_sources"]), 1)
        self.assertEqual(r2["web_sources"][0]["url"], "https://www.bbc.com/news/solar-grid-2026")
        self.assertEqual(r2["web_sources"][0]["published_datetime"], "2026-12-05 14:20 UTC")

        # Verify persisted provenance across conversation reload
        persisted = self.client.get(f"/conversations/{cid}?subject={sub}", headers={"X-Student-Id": "stu43"}).get_json()["conversation"]
        self.assertEqual(persisted["last_source_mode"], "web_only")
        self.assertEqual(persisted["messages"][-1]["web_sources"][0]["url"], "https://www.bbc.com/news/solar-grid-2026")


if __name__ == "__main__":
    unittest.main(verbosity=2)
