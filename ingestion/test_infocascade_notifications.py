"""Offline notification tests grounded only in the checked-in InfoCascade feed."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from ingestion.compat_uuid_utils import ensure_uuid_utils

ensure_uuid_utils()

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from starlette.requests import Request

import api
from ingestion.answer_chain import _deterministic_notification_answer, _validate_generation, build_answer_chain
from ingestion.extract_text import extract_notice_text
from ingestion.langchain_retriever import (
    NoticeRetriever,
    _row_matches_notification_category,
    _requested_publication_date,
    _restrict_to_requested_publication_date,
)
from ingestion.load_supabase import _notice_row
from ingestion import retrieve as retrieval_module
from ingestion.retrieve import RetrievalServiceUnavailable


DATA = Path(__file__).parent / "data"
FEED = json.loads((DATA / "notices.json").read_text(encoding="utf-8"))
ENRICHED = json.loads((DATA / "notices_extracted.json").read_text(encoding="utf-8"))
ENRICHED_BY_ID = {str(row.get("_id")): row for row in ENRICHED}


def _captured_rows():
    rows = []
    for record in FEED:
        enriched = ENRICHED_BY_ID.get(str(record.get("_id")), record)
        rows.append(_notice_row(enriched))
    return [row for row in rows if row and row["review_status"] == "ok" and not row["superseded_by"]]


def _request() -> Request:
    return Request({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/api/ask",
        "raw_path": b"/api/ask", "query_string": b"", "headers": [],
        "server": ("testserver", 80), "client": ("testclient", 12345),
    })


class InfoCascadeNotificationTests(unittest.TestCase):
    def setUp(self):
        self.oe = next(row for row in FEED if "OE-II Choice Filling" in row["title"])
        self.oe_extracted = ENRICHED_BY_ID[str(self.oe["_id"])]
        self.oe_row = _notice_row(self.oe_extracted)

    def test_feed_record_context_preserves_publisher_and_visible_excerpt(self):
        row = self.oe_row
        self.assertIn("InfoCascade notification record", row["text"])
        self.assertIn("InfoCascade publisher: administrator", row["text"])
        self.assertIn("OE-II Choice Filling Notice", row["text"])
        self.assertEqual(row["published_at"], self.oe["date"])
        self.assertNotIn("Controller of Examination", row["text"])

    def test_info_cascade_ingestion_does_not_fetch_external_page_or_pdf(self):
        with patch("ingestion.extract_text.safe_get", side_effect=AssertionError("external fetch")):
            extracted = extract_notice_text(self.oe)
        self.assertIn("Jan- June 2026", extracted["text"])
        self.assertIsNone(extracted.get("pdf_url"))

    def test_latest_feed_question_returns_newest_captured_title_publisher_date(self):
        rows = _captured_rows()
        with patch.object(api, "_notice_select", return_value=rows):
            notices = api._latest_notice_rows(None)
        self.assertTrue(notices)
        expected_latest = max(rows, key=lambda row: (
            *api._published_at_sort_key(row), str(row.get("title") or "").casefold(),
            str(row.get("source_url") or ""),
        ))
        self.assertEqual(notices[0]["title"], expected_latest["title"])
        self.assertTrue(notices[0]["title"])
        self.assertTrue(notices[0]["publisher"])
        self.assertTrue(notices[0]["date"])
        with (
            patch.object(api, "_data_as_of", return_value=None),
            patch.object(api, "_latest_notice_rows", return_value=notices),
            patch.object(api, "build_answer_chain", side_effect=AssertionError("generator called")),
            patch.object(api._ask_limiter, "hit", return_value=None),
        ):
            response = api.ask(_request(), api.AskRequest(question="What is the latest notice in InfoCascade?"))
        self.assertEqual(response.status, "latest_notices")
        self.assertIn(notices[0]["title"], response.answer)
        self.assertEqual(response.notices[0].publisher, notices[0]["publisher"])
        self.assertEqual(response.notices[0].date, notices[0]["date"])
        self.assertEqual(response.notices[0].excerpt, notices[0]["excerpt"])
        self.assertEqual(response.notices[0].link, notices[0]["link"])

    def test_captured_open_elective_record_answers_title_and_session_deterministically(self):
        document = Document(
            page_content=self.oe_row["text"],
            metadata={"title": self.oe_row["title"], "source_url": self.oe_row["source_url"],
                      "published_at": self.oe_row["published_at"]},
        )
        title_results = [
            _deterministic_notification_answer({"documents": [document], "question": question})
            for question in (
                "What is the title of the OE-II notification?",
                "Tell me the notice name for Open Elective II.",
            )
        ]
        self.assertEqual(title_results[0]["answer"], title_results[1]["answer"])
        self.assertIn(self.oe["title"], title_results[0]["answer"])
        self.assertEqual(title_results[0]["sources"], title_results[1]["sources"])
        repeated = _deterministic_notification_answer({
            "documents": [document], "question": "What is the title of the OE-II notification?",
        })
        self.assertEqual(title_results[0], repeated)
        for question in ("Which session is mentioned in this notification?", "What term does the notice mention?"):
            answer = _deterministic_notification_answer({"documents": [document], "question": question})
            self.assertIn("Jan-June 2026", answer["answer"])
            self.assertEqual(answer["sources"][0]["source_url"], self.oe["url"])
        wrong_session = _deterministic_notification_answer({
            "documents": [document],
            "question": "What details are in the Open Elective-II notification for Jan-June 2027?",
        })
        self.assertIn("not available in the retrieved InfoCascade notification data", wrong_session["answer"])

    def test_date_specific_query_does_not_fall_through_to_unrelated_notice(self):
        question = "What is the title of the InfoCascade notification published on December 4, 2026 about Open Elective-II?"
        candidates = [
            {"notice_id": "nov-date-sheet", "published_at": "2026-11-23",
             "title": "November date sheet"},
            {"notice_id": str(self.oe["_id"]), "published_at": self.oe["date"],
             "title": self.oe["title"]},
        ]
        self.assertEqual(_requested_publication_date(question), "2026-12-04")
        self.assertEqual(_restrict_to_requested_publication_date(candidates, question), [])
        with patch("ingestion.langchain_retriever.retrieve", return_value=[{
            "chunk_id": "captured-oe", "notice_id": str(self.oe["_id"]),
            "title": self.oe["title"], "published_at": self.oe["date"],
            "source_url": self.oe["url"], "chunk_text": self.oe_row["text"],
        }]):
            self.assertEqual(NoticeRetriever().invoke(question), [])
        matching_question = (
            "What is the title of the InfoCascade notification published on June 23, 2026 about Open Elective-II?"
        )
        with patch("ingestion.langchain_retriever.retrieve", return_value=[{
            "chunk_id": "captured-oe", "notice_id": str(self.oe["_id"]),
            "title": self.oe["title"], "published_at": self.oe["date"],
            "source_url": self.oe["url"], "chunk_text": self.oe_row["text"],
        }]):
            matching = NoticeRetriever().invoke(matching_question)
        self.assertEqual([document.metadata["title"] for document in matching], [self.oe["title"]])

    def test_absent_notification_field_is_reported_as_unavailable(self):
        document = Document(page_content=self.oe_row["text"], metadata={
            "title": self.oe_row["title"], "source_url": self.oe_row["source_url"],
            "published_at": self.oe_row["published_at"],
        })
        result = _deterministic_notification_answer({
            "documents": [document], "question": "What room is listed in the notification?",
        })
        self.assertIn("not available in the retrieved InfoCascade notification data", result["answer"])
        self.assertIn("[1]", result["answer"])

    def test_invalid_generation_with_retrieved_record_returns_grounded_record_summary(self):
        document = Document(page_content=self.oe_row["text"], metadata={
            "notice_id": self.oe_row["notice_id"], "title": self.oe_row["title"],
            "published_at": self.oe_row["published_at"], "source_url": self.oe_row["source_url"],
        })
        result = _validate_generation({
            "documents": [document],
            "question": "Does the OE-II notification mention a syllabus?",
            "generation": {"text": "Unrelated claim [9]", "status": "generated"},
            "current_date": "2026-12-12",
        })
        self.assertEqual(result["status"], "answered")
        self.assertTrue(result["citations_valid"])
        self.assertIn(self.oe["title"], result["answer"])
        self.assertIn(self.oe["url"], result["answer"])
        self.assertEqual(result["sources"][0]["notice_id"], self.oe_row["notice_id"])

    def test_broad_open_elective_question_lists_retrieved_record_without_model_refusal(self):
        document = Document(page_content=self.oe_row["text"], metadata={
            "notice_id": self.oe_row["notice_id"], "title": self.oe_row["title"],
            "published_at": self.oe_row["published_at"], "source_url": self.oe_row["source_url"],
        })
        chain = build_answer_chain(
            retriever=RunnableLambda(lambda _question: [document]),
            answer_generator=lambda _prompt: self.fail("broad record listing should be deterministic"),
        )
        result = chain.invoke({
            "question": "Show me the Open Elective-II notices available in the notifications",
        })
        self.assertEqual(result["status"], "answered")
        self.assertTrue(result["citations_valid"])
        self.assertIn(self.oe["title"], result["answer"])
        self.assertEqual(result["sources"][0]["source_url"], self.oe["url"])

    def test_notification_aliases_match_the_same_captured_open_elective_records(self):
        rows = []
        for row in _captured_rows():
            row = dict(row)
            row["chunk_id"] = row["notice_id"]
            row["chunk_text"] = row.get("text") or ""
            row["rrf_score"] = 0.01
            rows.append(row)
        expected = {
            str(row["notice_id"])
            for row in rows
            if _row_matches_notification_category(row, "open_elective")
        }
        self.assertTrue(expected)
        for query in (
            "Show me the Open Elective-II notices available in the notifications",
            "Show me the OE-II notices available in the notification database",
            "Show me elective-II notices available in InfoCascade",
        ):
            with self.subTest(query=query), patch(
                "ingestion.langchain_retriever.retrieve", return_value=rows,
            ):
                documents = NoticeRetriever().invoke(query)
            self.assertEqual({doc.metadata["notice_id"] for doc in documents}, expected)

    def test_all_results_and_struck_off_queries_return_all_captured_matches(self):
        rows = []
        for row in _captured_rows():
            rows.append({
                "chunk_id": row["notice_id"], "notice_id": row["notice_id"],
                "title": row["title"], "published_at": row["published_at"],
                "source_url": row["source_url"], "chunk_text": row.get("text") or "",
                "rrf_score": 0.01,
            })
        for query, category in (
            ("Show me all exam result notices in the database", "results"),
            ("Show me all struck-off notices in InfoCascade", "struck_off"),
        ):
            expected = {
                row["notice_id"] for row in rows
                if _row_matches_notification_category(row, category)
            }
            with self.subTest(query=query), patch(
                "ingestion.langchain_retriever.retrieve", return_value=rows,
            ):
                documents = NoticeRetriever().invoke(query)
            self.assertEqual({doc.metadata["notice_id"] for doc in documents}, expected)

    def test_november_exam_filter_does_not_borrow_other_captured_sessions(self):
        rows = []
        for row in _captured_rows():
            rows.append({
                "chunk_id": row["notice_id"], "notice_id": row["notice_id"],
                "title": row["title"], "published_at": row["published_at"],
                "source_url": row["source_url"], "chunk_text": row.get("text") or "",
                "rrf_score": 0.01,
            })
        with patch("ingestion.langchain_retriever.retrieve", return_value=rows):
            documents = NoticeRetriever().invoke("Show me all exam notices for November 2026")
        self.assertEqual(documents, [])


class RetrievalRetryTests(unittest.TestCase):
    class Vector(list):
        def tolist(self):
            return list(self)

    class Embedding:
        def embed(self, _questions):
            return iter([RetrievalRetryTests.Vector([0.1])])

    class Response:
        def __init__(self, status_code, rows=None):
            self.status_code = status_code
            self._rows = rows or []
            self.text = ""

        def json(self):
            return self._rows

        def raise_for_status(self):
            return None

    class Session:
        def __init__(self, responses):
            self.responses = iter(responses)
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, *_args, **_kwargs):
            self.calls += 1
            return next(self.responses)

    def test_transient_database_error_retries_then_returns_normal_no_match(self):
        session = self.Session([self.Response(503), self.Response(200), self.Response(200)])
        with (
            patch.dict("os.environ", {"SUPABASE_URL": "https://db.test", "SUPABASE_SERVICE_ROLE_KEY": "test"}),
            patch.object(retrieval_module, "_embedding_model", self.Embedding()),
            patch.object(retrieval_module.requests, "Session", return_value=session),
            patch.object(retrieval_module.time, "sleep"),
        ):
            self.assertEqual(retrieval_module.retrieve("unsupported query"), "not found")
        self.assertEqual(session.calls, 3)

    def test_persistent_transient_database_error_is_service_unavailable(self):
        session = self.Session([self.Response(503), self.Response(503), self.Response(503)])
        with (
            patch.dict("os.environ", {"SUPABASE_URL": "https://db.test", "SUPABASE_SERVICE_ROLE_KEY": "test"}),
            patch.object(retrieval_module, "_embedding_model", self.Embedding()),
            patch.object(retrieval_module.requests, "Session", return_value=session),
            patch.object(retrieval_module.time, "sleep"),
        ):
            with self.assertRaises(RetrievalServiceUnavailable):
                retrieval_module.retrieve("notification query")
        self.assertEqual(session.calls, 3)


if __name__ == "__main__":
    unittest.main()
