"""Offline tests for official GNDEC calendar and holiday discovery and answers."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from ingestion.compat_uuid_utils import ensure_uuid_utils

ensure_uuid_utils()

from langchain_core.documents import Document

from ingestion.answer_chain import _validate_answer, build_answer_chain
from ingestion.extract_text import extract_notice_text, process_notices
from ingestion.gndec_sources import (
    ACADEMIC_CALENDAR_URL,
    HOLIDAYS_URL,
    scrape_gndec_sources,
)
from ingestion.langchain_retriever import NoticeRetriever
from ingestion.load_supabase import _notice_row
from ingestion.run_pipeline import _stamp_indexed_at, decide_review_status
from ingestion.safe_fetch import FetchError


FIXTURES = Path(__file__).parent / "fixtures"
PDF_TEXT = (
    "Academic Calendar for Academic Session Jan-June 2026\n"
    "Start of Semester\n12th January, 2026\n"
)


class FixtureResponse:
    def __init__(self, content: bytes):
        self.content = content


class FixturePdfPage:
    def __init__(self, text=PDF_TEXT):
        self.text = text

    def extract_text(self):
        return self.text


class FixturePdf:
    def __init__(self, text=PDF_TEXT):
        self.pages = [FixturePdfPage(text)]

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class GndecSourceTests(unittest.TestCase):
    def test_calendar_index_discovers_and_extracts_linked_pdf(self):
        pages = {
            ACADEMIC_CALENDAR_URL: FIXTURES.joinpath(
                "gndec_academic_calendar_index.html"
            ).read_bytes(),
            HOLIDAYS_URL: FIXTURES.joinpath("gndec_holidays.html").read_bytes(),
            "https://gndec.ac.in/holiday-notice-2026": FIXTURES.joinpath(
                "gndec_holiday_notice_2026.html"
            ).read_bytes(),
        }
        fetched_urls = []

        def fake_get(url, **_kwargs):
            fetched_urls.append(url)
            return FixtureResponse(pages[url])

        with patch("ingestion.gndec_sources.safe_get", side_effect=fake_get):
            records, failures = scrape_gndec_sources()

        self.assertEqual(failures, [])
        self.assertIn(ACADEMIC_CALENDAR_URL, fetched_urls)
        calendar = next(
            record
            for record in records
            if record["url"].endswith("calendar-jan-june-2026.pdf")
        )
        holiday_page = next(
            record
            for record in records
            if record["url"] == "https://gndec.ac.in/holiday-notice-2026"
        )
        holiday_pdf = next(
            record
            for record in records
            if record["url"].endswith("holiday-notice-2026.pdf")
        )
        self.assertEqual(
            calendar["source"]["source_page_url"], ACADEMIC_CALENDAR_URL
        )
        self.assertEqual(calendar["source"]["origin"], "gndec_official_page")
        self.assertEqual(holiday_page["published_at"], "10 December 2025")
        self.assertEqual(
            holiday_pdf["source"]["source_page_url"],
            "https://gndec.ac.in/holiday-notice-2026",
        )

        with patch(
            "ingestion.extract_text.safe_get",
            return_value=FixtureResponse(
                FIXTURES.joinpath("gndec_calendar_2026.pdf").read_bytes()
            ),
        ) as pdf_fetch, patch(
            "ingestion.extract_text.pdfplumber.open", return_value=FixturePdf()
        ):
            extracted = extract_notice_text(calendar)

        self.assertEqual(
            pdf_fetch.call_args.kwargs["restrict_to_hosts"], ("gndec.ac.in",)
        )
        self.assertIn("Start of Semester", extracted["text"])
        self.assertEqual(extracted["metadata"]["academic_session"], "Jan-June 2026")
        self.assertEqual(
            extracted["metadata"]["pdf_url"],
            "https://www.gndec.ac.in/sites/default/files/calendar-jan-june-2026.pdf",
        )
        _stamp_indexed_at([extracted])
        row = _notice_row(extracted)
        self.assertEqual(row["source_url"], calendar["url"])
        self.assertEqual(row["semester"], "Jan-June 2026")
        self.assertIn(ACADEMIC_CALENDAR_URL, row["text"])
        self.assertIn("Source fetched at:", row["text"])
        self.assertIn("Source indexed at:", row["text"])

    def test_session_question_uses_matching_pdf_and_returns_direct_url(self):
        pdf_url = "https://www.gndec.ac.in/sites/default/files/calendar-jan-june-2026.pdf"
        row = {
            "chunk_id": "calendar-2026",
            "notice_id": "calendar-2026",
            "chunk_text": PDF_TEXT,
            "title": "Academic Calendar for Academic Session Jan-June 2026",
            "semester": "Jan-June 2026",
            "source_url": pdf_url,
            "published_at": "2025-12-17",
        }
        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: {
                "text": "The semester starts on 12 January 2026 [1].",
                "status": "generated",
            },
        )
        with patch(
            "ingestion.langchain_retriever.retrieve",
            return_value=[row],
        ):
            result = chain.invoke(
                {"question": "When does the Jan-June 2026 academic semester start?"}
            )

        self.assertEqual(result["status"], "answered")
        self.assertTrue(result["citations_valid"])
        self.assertEqual(result["sources"][0]["source_url"], pdf_url)

    def test_unpublished_session_abstains_with_academic_index_link(self):
        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: self.fail("model must not run without evidence"),
        )
        with patch(
            "ingestion.langchain_retriever.retrieve", return_value="not found"
        ):
            result = chain.invoke(
                {"question": "When does the Jan-June 2028 semester start?"}
            )

        self.assertEqual(result["status"], "not_found_retrieval")
        self.assertIn("could not find a published calendar for Jan-June 2028", result["answer"])
        self.assertEqual(
            result["sources"][0]["source_url"], ACADEMIC_CALENDAR_URL
        )

    def test_unresolved_session_label_does_not_substitute_another_calendar(self):
        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: self.fail("ambiguous session must abstain"),
        )
        with patch(
            "ingestion.langchain_retriever.retrieve",
            side_effect=AssertionError("unresolved session must not retrieve another year"),
        ):
            result = chain.invoke({"question": "When does academic session 2026 start?"})

        self.assertEqual(result["status"], "not_found_retrieval")
        self.assertEqual(result["sources"][0]["source_url"], ACADEMIC_CALENDAR_URL)

    def test_published_holiday_uses_official_source_link(self):
        pdf_url = "https://gndec.ac.in/sites/default/files/holiday-notice-2026.pdf"
        row = {
            "chunk_id": "holiday-2026",
            "notice_id": "holiday-2026",
            "chunk_text": "The holiday will be observed on 20 October 2026.",
            "title": "GNDEC Holiday Notice 2026",
            "source_url": pdf_url,
            "published_at": "2025-12-10",
        }
        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: {
                "text": "The holiday is on 20 October 2026 [1].",
                "status": "generated",
            },
        )
        with patch(
            "ingestion.langchain_retriever.retrieve", return_value=[row]
        ):
            result = chain.invoke({"question": "When is the 2026 holiday?"})

        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["sources"][0]["source_url"], pdf_url)

    def test_unpublished_future_holiday_abstains_with_holidays_page_link(self):
        calls = []

        def no_matches(query, **_kwargs):
            calls.append(query)
            return "not found"

        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: self.fail("model must not guess"),
        )
        with patch("ingestion.langchain_retriever.retrieve", side_effect=no_matches):
            result = chain.invoke(
                {"question": "What are the upcoming GNDEC holidays in 2027?"}
            )

        self.assertEqual(result["status"], "not_found_retrieval")
        self.assertNotRegex(result["answer"], r"\b\d{1,2}\s+[A-Za-z]+\s+20\d{2}\b")
        self.assertEqual(result["sources"][0]["source_url"], HOLIDAYS_URL)
        self.assertTrue(any(query.startswith("official GNDEC holidays") for query in calls))

    def test_named_session_never_uses_another_sessions_dates(self):
        wrong_session = {
            "chunk_id": "calendar-2025",
            "notice_id": "calendar-2025",
            "chunk_text": "Start of Semester 13 January 2025.",
            "title": "Academic Calendar Jan-June 2025",
            "semester": "Jan-June 2025",
            "source_url": "https://gndec.ac.in/calendar-2025.pdf",
        }
        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: self.fail("wrong session is not evidence"),
        )
        with patch(
            "ingestion.langchain_retriever.retrieve",
            return_value=[wrong_session],
        ):
            result = chain.invoke(
                {"question": "When does the Jan-June 2026 semester start?"}
            )

        self.assertEqual(result["status"], "not_found_retrieval")
        self.assertNotIn("13 January 2025", result["answer"])
        self.assertEqual(result["sources"][0]["source_url"], ACADEMIC_CALENDAR_URL)

    def test_date_not_supported_by_cited_calendar_is_rejected(self):
        evidence = Document(
            page_content="Academic session Jan-June 2026. Start of Semester: 12 January 2026.",
            metadata={"title": "Academic Calendar Jan-June 2026"},
        )
        result = _validate_answer(
            {
                "documents": [evidence],
                "answer": "The semester starts on 13 January 2026 [1].",
                "question": "When does the Jan-June 2026 semester start?",
            }
        )

        self.assertEqual(result["status"], "invalid_citation")
        self.assertFalse(result["citations_valid"])

    def test_future_holiday_cannot_reuse_a_past_or_yearless_date(self):
        evidence = Document(
            page_content="GNDEC holiday notice: holiday observed on 20 October 2025.",
            metadata={"title": "GNDEC holiday notice"},
        )
        for question, answer in (
            (
                "What are the upcoming GNDEC holidays in 2027?",
                "The upcoming holiday is on 20 October 2025 [1].",
            ),
            (
                "What are the upcoming GNDEC holidays in 2027?",
                "The upcoming holiday is on 20 October [1].",
            ),
            (
                "Which GNDEC holidays are listed for 2027?",
                "The holiday is on 20 October 2025 [1].",
            ),
        ):
            with self.subTest(question=question, answer=answer):
                result = _validate_answer(
                    {
                        "documents": [evidence],
                        "answer": answer,
                        "question": question,
                    }
                )
                self.assertEqual(result["status"], "invalid_citation")

    def test_source_page_failures_are_reported_without_page_content(self):
        with patch(
            "ingestion.gndec_sources.safe_get",
            side_effect=FetchError("fixture failure"),
        ):
            records, failures = scrape_gndec_sources()

        self.assertEqual(records, [])
        self.assertEqual(
            failures,
            [
                {"source_page": "academic_calendar_index", "error_type": "FetchError"},
                {"source_page": "holidays_page", "error_type": "FetchError"},
            ],
        )
        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: self.fail("model must not invent dates"),
        )
        with patch("ingestion.langchain_retriever.retrieve", return_value="not found"):
            result = chain.invoke(
                {"question": "When does the Jan-June 2028 semester start?"}
            )
        self.assertEqual(result["sources"][0]["source_url"], ACADEMIC_CALENDAR_URL)
        self.assertNotRegex(result["answer"], r"\b\d{1,2}\s+[A-Za-z]+\s+20\d{2}\b")

    def test_pdf_extraction_failure_keeps_empty_evidence_and_abstains(self):
        notice = {
            "_id": "calendar-2026",
            "title": "Academic Calendar Jan-June 2026",
            "url": "https://gndec.ac.in/calendar-jan-june-2026.pdf",
            "htmlContent": "",
            "source": {
                "official_notice_url": "https://gndec.ac.in/calendar-jan-june-2026.pdf",
                "source_page_url": ACADEMIC_CALENDAR_URL,
                "origin": "gndec_official_page",
                "fetched_at": "2026-12-01T00:00:00+00:00",
            },
        }
        with patch(
            "ingestion.extract_text.safe_get",
            side_effect=FetchError("fixture PDF failure"),
        ):
            failed = process_notices([notice])[0]

        self.assertEqual(failed["ingestion_status"], "failed")
        self.assertEqual(failed["text"], "")
        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: self.fail("model must not invent dates"),
        )
        with patch("ingestion.langchain_retriever.retrieve", return_value="not found"):
            result = chain.invoke(
                {"question": "When does the Jan-June 2026 semester start?"}
            )
        self.assertEqual(result["sources"][0]["source_url"], ACADEMIC_CALENDAR_URL)
        self.assertNotRegex(result["answer"], r"\b\d{1,2}\s+[A-Za-z]+\s+20\d{2}\b")

    def test_calendar_attachment_shape_extracts_and_indexes_named_session(self):
        url = "https://www.gndec.ac.in/sites/default/files/AC%20jan-jun26.pdf"
        page = b'''<main><h1>Academic Calender</h1><table>
          <tr><td><a href="/sites/default/files/AC%20jan-jun26.pdf">Academic Calendar Jan-Jun 2026</a></td></tr>
        </table></main>'''
        with patch("ingestion.gndec_sources.safe_get", return_value=FixtureResponse(page)):
            records, failures = scrape_gndec_sources()
        self.assertEqual(failures, [])
        record = next(item for item in records if item["url"] == url)
        pdf_text = ("The Academic Calendar for Academic Session Jan-June, 2026 is as follows.\n"
                    "Start of Semester 12th January,2026")
        with patch("ingestion.extract_text.safe_get", return_value=FixtureResponse(b"mock pdf")), \
             patch("ingestion.extract_text.pdfplumber.open", return_value=FixturePdf(pdf_text)):
            extracted = extract_notice_text(record)
        self.assertEqual(extracted["metadata"]["academic_session"], "Jan-June 2026")
        self.assertTrue(extracted["metadata"]["calendar_events"])
        review_status, review_reasons = decide_review_status(extracted)
        self.assertEqual((review_status, review_reasons), ("ok", []))
        extracted["review_status"] = review_status
        _stamp_indexed_at([extracted])
        row = _notice_row(extracted)
        self.assertEqual(row["semester"], "Jan-June 2026")
        self.assertIn("Start of Semester", row["text"])
        self.assertIn("Source indexed at:", row["text"])
        chain = build_answer_chain(
            retriever=NoticeRetriever(),
            answer_generator=lambda _prompt: {"text": "The semester starts on 12 January 2026 [1].", "status": "generated"},
        )
        with patch("ingestion.langchain_retriever.retrieve", return_value=[{
            "chunk_id": "official-calendar", "notice_id": row["notice_id"],
            "chunk_text": row["text"], "title": row["title"],
            "semester": row["semester"], "source_url": row["source_url"],
        }]):
            result = chain.invoke({"question": "When does the Jan-Jun 2026 semester start?"})
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["sources"][0]["source_url"], url)

    def test_exam_fee_stages_are_compared_independently_to_fixed_date(self):
        evidence = Document(
            page_content="Exam fee schedule: Stage 1 by 10 December 2026; Stage 2 by 20 December 2026. Amounts are as listed in this notice.",
            metadata={"title": "Exam fee schedule"},
        )
        correct = _validate_answer({
            "documents": [evidence],
            "question": "What are the exam fee deadlines?",
            "current_date": "2026-12-12",
            "answer": "Stage 1, 10 December 2026, has passed; Stage 2, 20 December 2026, is upcoming [1].",
        })
        self.assertEqual(correct["status"], "answered")
        incorrect = _validate_answer({
            "documents": [evidence],
            "question": "What are the exam fee deadlines?",
            "current_date": "2026-12-12",
            "answer": "Stage 1, 10 December 2026, has passed; Stage 2, 20 December 2026, has passed [1].",
        })
        self.assertEqual(incorrect["status"], "invalid_citation")

    def test_fee_deadline_without_clear_year_cannot_be_called_passed(self):
        evidence = Document(
            page_content="Exam fee schedule: Stage 1 by 10 December; Stage 2 by 20 December.",
            metadata={"title": "Exam fee schedule"},
        )
        result = _validate_answer({
            "documents": [evidence],
            "question": "What are the exam fee deadlines?",
            "current_date": "2026-12-12",
            "answer": "The 10 December deadline has passed [1].",
        })
        self.assertEqual(result["status"], "invalid_citation")


if __name__ == "__main__":
    unittest.main()
