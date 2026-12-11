import unittest
from unittest.mock import patch

import requests

from extract_text import link_notice_versions, process_notices, validate_notice


def make_notice(**overrides):
    notice = {
        "_id": "good-1",
        "title": "Fee payment notice",
        "date": "October 1, 2026",
        "url": "",
        "htmlContent": "<p>Pay the fee by 15 October 2026.</p>",
        "source": {
            "api_url": "https://api.example.test/api/notices?page=1&pageSize=9&sort=latest",
            "official_notice_url": "https://erp.gndec.ac.in/noticeboard/fee-payment",
            "fetched_at": "2026-10-27T10:00:00+05:30",
        },
    }
    notice.update(overrides)
    return notice


class IngestionPipelineTests(unittest.TestCase):
    def test_official_calendar_day_first_publication_date_is_valid(self):
        notice = {
            "title": "Academic Calendar for Session Jan-June 2026",
            "date": "17 December 2025",
            "text": "Academic calendar source text.",
            "source": {"official_notice_url": "https://gndec.ac.in/calendar.pdf"},
        }
        validated = validate_notice(notice)
        self.assertNotIn("missing_or_invalid_date", validated["review_flags"])

    def test_open_elective_extension_does_not_conflict_with_other_sessions(self):
        notices = [
            {
                "_id": "extension-2026",
                "title": "Notice of Open Elective Choice Filling dates extended up to 7.7.26",
                "date": "July 6, 2026",
                "text": "Choice filling dates extended up to July 7, 2026.",
                "metadata": {"category": "Academics", "department": None},
            },
            {
                "_id": "oe-2026",
                "title": "OE-II Choice Filling Notice with Syllabus for Session Jan- June 2026",
                "date": "June 23, 2026",
                "text": "Open elective choices for Jan-June 2026.",
                "metadata": {"category": "Academics", "department": None, "semester": "Jan-June 2026"},
            },
            {
                "_id": "oe-2027",
                "title": "Open elective-II choice notice with Syllabus for session Jan-June 2027",
                "date": "December 4, 2026",
                "text": "Open elective choices for Jan-June 2027.",
                "metadata": {"category": "Academics", "department": None, "semester": "Jan-June 2027"},
            },
        ]

        linked = link_notice_versions(notices)

        self.assertTrue(all(notice["version_status"] == "no_match" for notice in linked))
        self.assertTrue(all(notice.get("review_status") != "needs_review" for notice in linked))

    def test_good_notice_is_saved_with_clean_text_and_hash(self):
        [result] = process_notices([make_notice()])

        self.assertEqual(result["ingestion_status"], "success")
        self.assertEqual(result["text"], "Pay the fee by 15 October 2026.")
        self.assertEqual(len(result["content_hash"]), 64)

    def test_missing_date_is_flagged_without_stopping_batch(self):
        [result] = process_notices([make_notice(_id="missing-date", date=None)])

        self.assertEqual(result["ingestion_status"], "success")
        self.assertEqual(result["review_status"], "needs_review")
        self.assertIn("missing_or_invalid_date", result["review_flags"])

    @patch("extract_text.requests.get", side_effect=requests.ConnectionError("host unavailable"))
    def test_pdf_fetch_failure_is_recorded_and_other_notice_continues(self, _mock_get):
        bad_pdf = make_notice(
            _id="bad-pdf",
            title="Scanned notice",
            url="https://invalid.example.test/missing.pdf",
            htmlContent="",
        )
        results = process_notices([make_notice(), bad_pdf])

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["ingestion_status"], "success")
        self.assertEqual(results[1]["ingestion_status"], "failed")
        self.assertIn("PDF extraction failed", results[1]["ingestion_failure_reason"])


if __name__ == "__main__":
    unittest.main()
