"""Offline exam retrieval and answer regressions based on verified GNDEC notices."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from ingestion.compat_uuid_utils import ensure_uuid_utils

ensure_uuid_utils()

from ingestion.answer_chain import _official_source_fallback, _validate_answer, build_answer_chain
from ingestion.langchain_retriever import NoticeRetriever, _exam_search_queries
from langchain_core.documents import Document


NOV_FORM_URL = (
    "https://erp.gndec.ac.in/noticeboard/"
    "examination-form-schedule-regular-reappear-%E2%80%93-nov-2026"
)
DATE_SHEET_NOTICE_URL = (
    "https://erp.gndec.ac.in/noticeboard/"
    "final-date-sheet-for-end-semester-examinations-nov-2026"
)
DATE_SHEET_PAGE_URL = "https://academics.gndec.ac.in/datesheet/"

NOV_FORM_TEXT = """Examination Form Schedule (Regular & Reappear) – Nov-2026
coe_office | November 23, 2026
Following is the Schedule for filling and submission of (Regular and Reappear)
Examination forms (UG & PG) for End Semester Examinations Nov-2026.
FEE DETAIL (Reappear Examination)
Rs. 2800/- per semester (For UG & PG Admission Batch 2024)
"""

MAY_FORM_TEXT = """Schedule for End Semester Makeup Examination May-2026.
Applicable fee: Rs. 1000/- per subject.
"""

DATE_SHEET_TEXT = f"""Final date sheet for End Semester Examinations Nov -2026
coe_office | December 2, 2026
Dated:02-12-2026
Final date sheet for End Semester Examinations Nov -2026 is available at
{DATE_SHEET_PAGE_URL}
"""

TENTATIVE_TEXT = "Tentative Date Sheet for Regular End Semester Examinations – November 2026."
PROVISIONAL_TEXT = "Provisional Date Sheet for End-Semester Examinations – November 2026."


def notice(notice_id: str, title: str, text: str, url: str, published_at: str) -> dict:
    return {
        "chunk_id": f"chunk-{notice_id}",
        "notice_id": notice_id,
        "chunk_text": text,
        "title": title,
        "published_at": published_at,
        "source_url": url,
    }


NOV_FORM = notice(
    "nov-form",
    "Examination Form Schedule (Regular & Reappear) – Nov-2026",
    NOV_FORM_TEXT,
    NOV_FORM_URL,
    "2026-11-23",
)
MAY_FORM = notice(
    "may-form",
    "Schedule for End Semester Makeup Examination May-2026",
    MAY_FORM_TEXT,
    "https://erp.gndec.ac.in/noticeboard/makeup-examination-may-2026",
    "2026-09-02",
)
DATE_SHEET = notice(
    "nov-final-date-sheet",
    "Final date sheet for End Semester Examinations Nov -2026",
    DATE_SHEET_TEXT,
    DATE_SHEET_NOTICE_URL,
    "2026-12-02",
)
TENTATIVE = notice(
    "nov-tentative-date-sheet",
    "Tentative Date Sheet for Regular End Semester Examinations – November 2026",
    TENTATIVE_TEXT,
    "https://erp.gndec.ac.in/noticeboard/tentative-date-sheet-november-2026",
    "2026-10-23",
)
PROVISIONAL = notice(
    "nov-provisional-date-sheet",
    "Provisional Date Sheet for End-Semester Examinations – November 2026",
    PROVISIONAL_TEXT,
    "https://erp.gndec.ac.in/noticeboard/provisional-date-sheet-november-2026",
    "2026-11-12",
)


class ExamRetrievalTests(unittest.TestCase):
    def retrieve_rows(self, query: str, **_kwargs):
        if "date sheet" in query.casefold():
            return [DATE_SHEET, PROVISIONAL, TENTATIVE, NOV_FORM]
        if "form schedule" in query.casefold() or "reappear" in query.casefold():
            return [MAY_FORM, NOV_FORM, DATE_SHEET]
        return [MAY_FORM, NOV_FORM, DATE_SHEET]

    def run_chain(self, question: str, generator):
        chain = build_answer_chain(
            retriever=NoticeRetriever(), answer_generator=generator,
        )
        with patch("ingestion.langchain_retriever.retrieve", side_effect=self.retrieve_rows):
            return chain.invoke({"question": question})

    def test_a_batch_2024_nov_reappear_fee_uses_verified_schedule(self):
        question = "What is the Nov-2026 reappear fee per semester for UG admission batch 2024?"
        result = self.run_chain(question, lambda _prompt: {
            "text": "For UG admission batch 2024, the Nov-2026 reappear fee is Rs. 2,800 per semester [1].",
            "status": "generated",
        })
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["sources"][0]["title"], NOV_FORM["title"])
        self.assertEqual(result["sources"][0]["published_at"], "2026-11-23")
        self.assertEqual(result["sources"][0]["source_url"], NOV_FORM_URL)
        self.assertIsNone(_official_source_fallback(question))

    def test_department_terms_are_carried_into_the_focused_exam_query(self):
        queries = _exam_search_queries(
            "What is the reappear fee for batch 2024 in Civil Engineering Department Nov-2026?"
        )
        self.assertEqual(len(queries), 1)
        self.assertIn("department Civil Engineering", queries[0])

    def test_b_false_confirmation_is_corrected_with_final_notice_citation(self):
        question = "Is the Nov-2026 final date sheet in the examination form schedule?"
        result = self.run_chain(question, lambda _prompt: {
            "text": (
                f"The final date sheet was published separately on December 2, 2026, "
                f"and is available at {DATE_SHEET_PAGE_URL} [1]. "
                "The form schedule covers examination form submission and fees [2]."
            ),
            "status": "generated",
        })
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["sources"][0]["title"], DATE_SHEET["title"])
        self.assertEqual(result["sources"][0]["published_at"], "2026-12-02")
        self.assertEqual(result["sources"][0]["source_url"], DATE_SHEET_NOTICE_URL)
        self.assertIn(DATE_SHEET_PAGE_URL, result["answer"])

    def test_c_direct_final_date_sheet_answer_preserves_page_url_and_notice(self):
        question = "Where is the final date sheet for Nov-2026 End Semester Examinations available?"
        result = self.run_chain(question, lambda _prompt: {
            "text": f"The final date sheet is available at {DATE_SHEET_PAGE_URL} [1].",
            "status": "generated",
        })
        self.assertEqual(result["status"], "answered")
        self.assertIn(DATE_SHEET_PAGE_URL, result["answer"])
        self.assertEqual(result["sources"][0]["title"], DATE_SHEET["title"])
        self.assertEqual(result["sources"][0]["published_at"], "2026-12-02")
        self.assertEqual(result["sources"][0]["source_url"], DATE_SHEET_NOTICE_URL)

    def test_d_confirmation_paraphrases_get_same_focused_evidence(self):
        questions = (
            "Is the Nov-2026 final date sheet in the examination form schedule?",
            "Does the Nov 2026 exam-form notice contain the final date sheet?",
            "Was the final date sheet published separately from the Nov-2026 form schedule?",
        )
        for question in questions:
            with self.subTest(question=question):
                result = self.run_chain(question, lambda _prompt: {
                    "text": f"The final date sheet is available separately at {DATE_SHEET_PAGE_URL} [1].",
                    "status": "generated",
                })
                self.assertEqual(result["status"], "answered")
                self.assertEqual(result["sources"][0]["notice_id"], DATE_SHEET["notice_id"])

    def test_e_unsupported_concession_abstains_and_keeps_closest_notice(self):
        question = "Does the Nov-2026 examination form schedule offer a fee concession for UG admission batch 2024?"
        result = self.run_chain(question, lambda _prompt: {
            "text": "NOT_FOUND", "status": "generated",
        })
        self.assertEqual(result["status"], "not_found_model")
        self.assertIn("could not verify", result["answer"].casefold())
        self.assertNotIn("the fee is", result["answer"].casefold())
        self.assertIn(NOV_FORM["title"], result["answer"])
        self.assertIn("2026-11-23", result["answer"])
        self.assertIn(NOV_FORM_URL, result["answer"])
        self.assertEqual(result["sources"][0]["title"], NOV_FORM["title"])
        self.assertEqual(result["sources"][0]["source_url"], NOV_FORM_URL)
        self.assertIsNone(_official_source_fallback(question))

    def test_f_nov_and_may_exam_sessions_never_cross_support_each_other(self):
        rows = [MAY_FORM, NOV_FORM]
        for question, expected_id in (
            ("What is the Nov-2026 UG batch 2024 reappear fee?", "nov-form"),
            ("What was the May-2026 makeup examination fee?", "may-form"),
        ):
            with self.subTest(question=question), patch(
                "ingestion.langchain_retriever.retrieve", return_value=rows,
            ):
                documents = NoticeRetriever().invoke(question)
            self.assertEqual([document.metadata["notice_id"] for document in documents], [expected_id])

    def test_amount_and_url_must_be_present_in_the_cited_notice(self):
        document = Document(
            page_content=NOV_FORM_TEXT,
            metadata={"title": NOV_FORM["title"], "source_url": NOV_FORM_URL},
        )
        unsupported_amount = _validate_answer({
            "documents": [document], "question": "What is the reappear fee?",
            "answer": "The fee is Rs. 3,800 per semester [1].",
        })
        unsupported_url = _validate_answer({
            "documents": [document], "question": "Where is the final date sheet?",
            "answer": "It is available at https://example.invalid/datesheet/ [1].",
        })
        self.assertEqual(unsupported_amount["status"], "invalid_citation")
        self.assertEqual(unsupported_url["status"], "invalid_citation")


if __name__ == "__main__":
    unittest.main()
