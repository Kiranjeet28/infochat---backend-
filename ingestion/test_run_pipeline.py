"""Offline orchestration checks using fake API and Supabase adapters."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from ingestion.compat_uuid_utils import ensure_uuid_utils

ensure_uuid_utils()  # Windows Application Control workaround; before langchain imports

from ingestion import run_pipeline as pipeline


class Response:
    url = "https://api.example.test/notices"
    status_code = 200
    headers = {"content-type": "application/json"}
    def __init__(self, items=None, error=None): self.items, self.error = items or [], error
    def raise_for_status(self):
        if self.error: raise self.error
    def json(self): return {"data":{"items":self.items}}
    def iter_content(self, _size): yield json.dumps(self.json()).encode()
    def close(self): pass


class FakeAPI:
    def __init__(self, pages): self.pages, self.calls = pages, []
    def get(self, _url, *, params, timeout, **_kwargs):
        self.calls.append(params["page"])
        value = self.pages.get(params["page"], [])
        if isinstance(value, Exception): raise value
        return Response(value)


class FakeStore:
    url, key = "https://db.example.test", "not-a-secret"
    def __init__(self, known=(), chunked=None):
        self.rows=list(known)
        self.chunked_ids = {str(row["notice_id"]) for row in self.rows} if chunked is None else set(chunked)
        self.writes=[]
        self.chunk_rows=[]
    def known(self): return self.rows
    def chunked_notice_ids(self): return self.chunked_ids
    def version(self): return "4"
    def persist_notice(self, *args): self.writes.append(("notice",args))
    def delete_chunks(self, *args): self.writes.append(("delete",args))
    def write_chunks(self, rows):
        self.writes.append(("chunks",(rows,)))
        self.chunk_rows.extend(rows)
        return 0
    def mark_superseded(self, *args): self.writes.append(("superseded",args))
    def withdrawn_available(self): return True
    def withdraw_missing(self, *args): self.writes.append(("withdraw",args))
    def invalidate(self, *args): self.writes.append(("invalidate",args)); return 0


class FakeSplitter:
    def split_text(self, text): return [text]


class FakeEmbedder:
    def embed(self, _texts):
        yield [0.0] * pipeline.EMBEDDING_DIMENSIONS


def processed(notices):
    return [dict(n, notice_id=n.get("_id"), text=n.get("text", "x"), content_hash=n.get("content_hash", "h"),
                 extraction_confidence=.9, published_at="2026-10-01T00:00:00Z", version_status="no_match") for n in notices]


class RunPipelineOfflineTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("ingestion.safe_fetch._getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.official_loader = pipeline.official_gndec_sources
        calendars = patch.object(pipeline, "official_gndec_sources", return_value=([], []))
        calendars.start()
        self.addCleanup(calendars.stop)

    def test_supabase_http_error_logs_status_and_code_without_response_body(self):
        response = pipeline.requests.Response()
        response.status_code = 409
        response._content = b'{"code":"42P10","details":"sensitive response text"}'

        class ErrorSession:
            def request(self, *_args, **_kwargs):
                return response

        store = pipeline.RestStore("https://db.example.test", "not-a-secret", session=ErrorSession())
        with self.assertLogs("ingestion.run_pipeline", level="ERROR") as captured:
            with self.assertRaises(pipeline.requests.HTTPError):
                store.request("POST", "chunks")
        self.assertIn("http_status=409", captured.output[0])
        self.assertIn("42P10", captured.output[0])
        self.assertNotIn("sensitive response text", captured.output[0])

    def notice(self, notice_id="n1", content_hash="h1"):
        return {"_id":notice_id,"title":"Notice","url":"https://erp.gndec.ac.in/n","text":"content",
                "content_hash":content_hash}

    def test_incremental_stops_after_all_known_page(self):
        api=FakeAPI({1:[self.notice()]}); store=FakeStore([{"notice_id":"n1","content_hash":"h1"}])
        with patch.object(pipeline,"warm_up"):
            code, summary=pipeline.run(api_url="https://api.example.test",store=store,session=api,processor=processed)
        self.assertEqual(api.calls,[1]); self.assertEqual(summary["unchanged"],1); self.assertEqual(code,0)

    def test_existing_notice_without_chunks_is_backfilled(self):
        notice = self.notice()
        notice["text"] = "content " * 10
        api=FakeAPI({1:[notice]}); store=FakeStore(
            [{"notice_id":"n1","content_hash":"h1"}], chunked=set()
        )

        class FakeEmbedder:
            def embed(self, _texts):
                yield [0.0] * pipeline.EMBEDDING_DIMENSIONS

        with patch.object(pipeline,"warm_up"), patch.object(pipeline,"bump_kb_version") as bump, patch.object(
            pipeline.RecursiveCharacterTextSplitter,
            "from_tiktoken_encoder",
            return_value=FakeSplitter(),
        ):
            pipeline.run(
                api_url="https://api.example.test",
                store=store,
                session=api,
                processor=processed,
                embedder_factory=FakeEmbedder,
            )

        self.assertTrue(store.chunk_rows)
        bump.assert_called_once_with(store.url, store.key)

    def test_full_fetches_through_empty_page_and_honors_cap(self):
        api=FakeAPI({1:[self.notice()],2:[]}); store=FakeStore()
        with patch.object(pipeline,"warm_up"), patch.object(pipeline,"bump_kb_version"), patch.object(pipeline.RecursiveCharacterTextSplitter,"from_tiktoken_encoder",return_value=FakeSplitter()):
            _, summary=pipeline.run(mode="full",max_pages=3,api_url="https://api.example.test",store=store,session=api,processor=processed,embedder_factory=FakeEmbedder)
        self.assertEqual(api.calls,[1,2]); self.assertTrue(summary["fetched"])

    def test_discovered_official_sources_enter_the_normal_ingestion_path(self):
        api = FakeAPI({1: []})
        store = FakeStore()
        processed_titles = []
        discovered = [
            {
                "_id": "calendar-2026",
                "title": "Academic Calendar Jan-June 2026",
                "url": "https://gndec.ac.in/calendar-2026.pdf",
            },
            {
                "_id": "holidays",
                "title": "GNDEC holidays page",
                "url": "https://gndec.ac.in/?q=holidays",
            },
        ]

        def capture(items):
            processed_titles.extend(item["title"] for item in items)
            return processed(items)

        with patch.object(
            pipeline, "official_gndec_sources", return_value=(discovered, [])
        ), patch.object(
            pipeline, "warm_up"
        ), patch.object(
            pipeline,
            "bump_kb_version",
        ), patch.object(
            pipeline.RecursiveCharacterTextSplitter,
            "from_tiktoken_encoder",
            return_value=FakeSplitter(),
        ):
            _, summary = pipeline.run(
                mode="full",
                max_pages=1,
                api_url="https://api.example.test",
                store=store,
                session=api,
                processor=capture,
                embedder_factory=FakeEmbedder,
            )

        self.assertEqual(summary["fetched"], 2)
        self.assertEqual(len(processed_titles), 2)
        self.assertTrue(any("Academic Calendar" in title for title in processed_titles))
        self.assertTrue(any("holidays" in title for title in processed_titles))

    def test_existing_official_urls_keep_their_indexed_notice_ids(self):
        records = [{
            "_id": "gndec-calendar-hash-id",
            "url": "https://www.gndec.ac.in/sites/default/files/calendar.pdf",
            "source": {
                "official_notice_url": "https://www.gndec.ac.in/sites/default/files/calendar.pdf"
            },
        }]
        pipeline._reuse_known_source_ids(
            records,
            [{
                "notice_id": "gndec-academic-calendar-jan-june-2026",
                "source_url": "https://www.gndec.ac.in/sites/default/files/calendar.pdf",
            }],
        )

        self.assertEqual(records[0]["_id"], "gndec-academic-calendar-jan-june-2026")

    def test_source_refresh_failure_skips_full_withdrawal(self):
        api = FakeAPI({1: []})
        store = FakeStore([{"notice_id": "calendar-2026", "content_hash": "old"}])
        with patch.object(pipeline, "official_gndec_sources", side_effect=RuntimeError("offline")), \
                patch.object(pipeline, "warm_up"):
            _, summary = pipeline.run(
                mode="full",
                max_pages=2,
                api_url="https://api.example.test",
                store=store,
                session=api,
                processor=processed,
            )

        self.assertEqual(summary["source_refresh_failures"][0]["error_type"], "RuntimeError")
        self.assertTrue(any("official source refresh failed" in item for item in summary["warnings"]))
        self.assertFalse(any(write[0] == "withdraw" for write in store.writes))

    def test_pdf_failure_keeps_prior_calendar_record_and_skips_its_withdrawal(self):
        api_items = [self.notice(f"api-{index}", f"hash-{index}") for index in range(9)]
        api = FakeAPI({1: api_items, 2: []})
        existing_calendar = {"notice_id": "calendar-2026", "content_hash": "old-calendar"}
        store = FakeStore([existing_calendar])
        calendar = {
            "_id": "calendar-2026",
            "title": "Academic Calendar Jan-June 2026",
            "url": "https://gndec.ac.in/calendar-2026.pdf",
        }

        def process(items):
            results = processed(items)
            for result in results:
                if result.get("_id") == "calendar-2026":
                    result.update(
                        ingestion_status="failed",
                        extraction_status="pdf_error",
                        text="",
                        content_hash="",
                    )
            return results

        with patch.object(
            pipeline, "official_gndec_sources", return_value=([calendar], [])
        ), patch.object(
            pipeline, "warm_up"
        ), patch.object(
            pipeline,
            "bump_kb_version",
        ), patch.object(
            pipeline.RecursiveCharacterTextSplitter,
            "from_tiktoken_encoder",
            return_value=FakeSplitter(),
        ):
            _, summary = pipeline.run(
                mode="full",
                max_pages=3,
                api_url="https://api.example.test",
                store=store,
                session=api,
                processor=process,
                embedder_factory=FakeEmbedder,
            )

        self.assertEqual(summary["failed_notices"]["calendar-2026"], "pdf_extraction_error")
        self.assertFalse(
            any(
                write[0] == "notice" and write[1][0]["notice_id"] == "calendar-2026"
                for write in store.writes
            )
        )
        self.assertFalse(any(write[0] == "withdraw" for write in store.writes))

    def test_chunk_rows_match_supabase_schema(self):
        notice = self.notice()
        notice["text"] = "content " * 10
        api=FakeAPI({1:[notice],2:[]}); store=FakeStore()

        class FakeEmbedder:
            def embed(self, _texts):
                yield [0.0] * pipeline.EMBEDDING_DIMENSIONS

        with patch.object(pipeline,"warm_up"), patch.object(pipeline,"bump_kb_version"), patch.object(pipeline.RecursiveCharacterTextSplitter,"from_tiktoken_encoder",return_value=FakeSplitter()):
            pipeline.run(
                mode="full",
                max_pages=3,
                api_url="https://api.example.test",
                store=store,
                session=api,
                processor=processed,
                embedder_factory=FakeEmbedder,
            )

        self.assertTrue(store.chunk_rows)
        self.assertNotIn("index_version", store.chunk_rows[0])
        self.assertEqual(store.chunk_rows[0]["embedding_status"], "succeeded")
        self.assertIsNone(store.chunk_rows[0]["embedding_error"])

    def test_dry_run_performs_no_writes(self):
        api=FakeAPI({1:[self.notice()],2:[]}); store=FakeStore()
        with patch.object(pipeline,"warm_up"):
            _, summary=pipeline.run(mode="full",dry_run=True,api_url="https://api.example.test",store=store,session=api,processor=processed)
        self.assertEqual(store.writes,[]); self.assertEqual(summary["kb_version_before"],"4")

    def test_infocascade_only_skips_external_page_scraping(self):
        api = FakeAPI({1: []})
        store = FakeStore()
        with (
            patch.object(pipeline, "warm_up"),
            patch.object(pipeline, "official_gndec_sources", side_effect=AssertionError("external scrape")),
        ):
            _, summary = pipeline.run(
                mode="incremental", infocascade_only=True,
                api_url="https://api.example.test", store=store, session=api,
                processor=processed,
            )
        self.assertTrue(summary["infocascade_only"])
        self.assertEqual(api.calls, [1])

    def test_review_gate_lists_missing_conditions(self):
        status,reasons=pipeline.decide_review_status({"title":"","url":"http://bad.test/x","text":"short","extraction_confidence":.1,"published_at":"bad"})
        self.assertEqual(status,"needs_review")
        self.assertIn("missing_title",reasons)
        self.assertIn("source_url_not_https",reasons)
        self.assertIn("published_at_invalid",reasons)

    def test_review_gate_accepts_extraction_date_formats_and_valid_fallback(self):
        base={"title":"T","url":"https://erp.gndec.ac.in/a","text":"x"*40,"extraction_confidence":.6}
        for date_value in ("September 2, 2026", "02/09/2026", "2026-09-02T00:00:00Z"):
            self.assertEqual(pipeline.decide_review_status(dict(base,published_at=date_value))[0],"ok")
        self.assertEqual(pipeline.decide_review_status(dict(base,published_at="invalid",date="September 2, 2026"))[0],"ok")

    def test_domain_accepts_subdomains_and_rejects_suffix_attack(self):
        base={"title":"T","published_at":"2026-10-01T00:00:00Z","text":"x"*40,"extraction_confidence":.6}
        self.assertEqual(pipeline.decide_review_status(dict(base,url="https://gndec.ac.in/a"))[0],"ok")
        self.assertEqual(pipeline.decide_review_status(dict(base,url="https://erp.gndec.ac.in/a"))[0],"ok")
        self.assertIn("source_domain_not_allowed",pipeline.decide_review_status(dict(base,url="https://gndec.ac.in.evil.com/a"))[1])

    def test_default_minimum_length_is_40_and_length_only_is_reported(self):
        self.assertEqual(pipeline.MIN_TEXT_LENGTH,40)
        status,reasons=pipeline.decide_review_status({"title":"T","url":"https://erp.gndec.ac.in/a","published_at":"2026-10-01T00:00:00Z","text":"x","extraction_confidence":.6})
        self.assertEqual((status,reasons),("needs_review",["text_too_short"]))

    def test_incremental_links_new_notice_to_stored_candidate(self):
        old={"notice_id":"old","title":"Exam date sheet semester 5","category":"Examinations","department":"CSE","published_at":"2026-09-01","review_status":"ok","superseded_by":None,"content_hash":"oldhash"}
        new=self.notice("new","newhash")
        new.update(title="Updated exam date sheet semester 5",text="This notice replaces the previous schedule.",category="Examinations",department="CSE")
        api=FakeAPI({1:[new]}); store=FakeStore([old])
        with patch.object(pipeline,"warm_up"), patch.object(pipeline,"bump_kb_version"), patch.object(pipeline.RecursiveCharacterTextSplitter,"from_tiktoken_encoder",return_value=FakeSplitter()):
            _,_=pipeline.run(api_url="https://api.example.test",store=store,session=api,processor=processed,embedder_factory=FakeEmbedder)
        self.assertIn(("superseded",("old","new")),store.writes)

    def test_incremental_keeps_different_open_elective_sessions_separate(self):
        stored = [
            {
                "notice_id": "extension-2026",
                "title": "Notice of Open Elective Choice Filling dates extended up to 7.7.26",
                "category": "Academics",
                "department": None,
                "published_at": "July 6, 2026",
                "review_status": "needs_review",
                "superseded_by": None,
                "content_hash": "extension-hash",
            },
            {
                "notice_id": "oe-2026",
                "title": "OE-II Choice Filling Notice with Syllabus for Session Jan- June 2026",
                "category": "Academics",
                "department": None,
                "semester": "Jan-June 2026",
                "published_at": "June 23, 2026",
                "review_status": "needs_review",
                "superseded_by": None,
                "content_hash": "oe-2026-hash",
            },
        ]
        latest = self.notice("oe-2027", "oe-2027-hash")
        latest.update(
            title="Open elective-II choice notice with Syllabus for session Jan-June 2027",
            text="The open elective choices and syllabus for the January-June 2027 session are available.",
            category="Academics",
            department=None,
            metadata={"semester": "Jan-June 2027"},
        )
        api = FakeAPI({1: [latest], 2: []})
        store = FakeStore(stored)

        with patch.object(pipeline, "warm_up"):
            _, summary = pipeline.run(
                mode="incremental",
                dry_run=True,
                api_url="https://api.example.test",
                store=store,
                session=api,
                processor=processed,
            )

        self.assertEqual(summary["needs_review"], {})
        self.assertEqual(summary["new"], 1)

    def test_workflow_runs_daily_full_without_dry_run(self):
        workflow=Path(__file__).parents[1]/".github/workflows/cascadeiq-ingest.yml"
        source=workflow.read_text(encoding="utf-8")
        self.assertIn("schedule:",source)
        self.assertIn('cron: "17 0 * * *"',source)
        self.assertIn("default: full",source)
        self.assertIn("default: false",source)
        self.assertIn("PIPELINE_MODE: ${{ github.event_name == 'workflow_dispatch' && inputs.mode || 'full' }}",source)
        self.assertIn("PIPELINE_DRY_RUN: ${{ github.event_name == 'workflow_dispatch' && inputs.dry_run || 'false' }}",source)
        self.assertNotIn("INGEST_ENABLED",source)
        self.assertIn("SAFE_FETCH_ALLOWED_HOSTS:",source)
        self.assertLess(source.index("jobs:"),source.index("  ingest:"))
        self.assertLess(source.index("  ingest:"),source.index("    steps:"))


if __name__ == "__main__": unittest.main()
