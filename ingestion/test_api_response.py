"""Offline API response tests using an in-process fake answer chain."""

from __future__ import annotations

import os as _os

for _name in ("RATE_LIMIT_PER_MINUTE", "RATE_LIMIT_PER_DAY", "GLOBAL_DAILY_MODEL_CALLS"):
    _os.environ.setdefault(_name, "0")  # off for these tests; limits are tested in test_limits.py

import os
import json
import unittest
from unittest.mock import patch

from starlette.requests import Request

from ingestion.compat_uuid_utils import ensure_uuid_utils

ensure_uuid_utils()  # Windows Application Control workaround; before langchain imports

import api
from ingestion.retrieve import RetrievalServiceUnavailable


def _request() -> Request:
    return Request({
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/ask",
        "raw_path": b"/api/ask",
        "query_string": b"",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 12345),
    })


class FakeChain:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    async def ainvoke(self, _values):
        self.calls += 1
        return self.result


class UnavailableChain:
    def invoke(self, _values):
        raise RetrievalServiceUnavailable("temporary")


class ApiResponseTests(unittest.TestCase):
    def call_api(self, result, *, plain_text="false"):
        with (
            patch.object(api, "_answer_chain", FakeChain(result)),
            patch.dict(os.environ, {"CASCADEIQ_PLAIN_TEXT_ANSWERS": plain_text}),
        ):
            return api.ask(_request(), api.AskRequest(question="test question"))

    @staticmethod
    def source(title):
        return {"notice_id": title, "title": title, "published_at": "2026-09-02",
                "source_url": f"https://example.test/{title}"}

    def test_answer_returns_only_cited_sources_in_citation_order(self):
        response = self.call_api({
            "answer": "Second [2], then first [1], and second again [2].",
            "sources": [self.source("first"), self.source("second"), self.source("related")],
            "status": "answered",
            "citations_valid": True,
        })
        self.assertEqual([source.title for source in response.sources], ["second", "first"])
        self.assertEqual(response.sources_kind, "cited")

    def test_notification_source_fields_are_additive_and_frontend_compatible(self):
        with patch.object(api, "_data_as_of", return_value=None):
            response = self.call_api({
                "answer": "The notice says this [1].",
                "sources": [{**self.source("notification"), "publisher": "administrator",
                             "excerpt": "Visible InfoCascade excerpt."}],
                "status": "answered", "citations_valid": True,
            })
        self.assertEqual(response.sources[0].publisher, "administrator")
        self.assertEqual(response.sources[0].excerpt, "Visible InfoCascade excerpt.")
        self.assertEqual(response.sources[0].source_url, "https://example.test/notification")

    def test_persistent_notification_database_failure_returns_retryable_service_error(self):
        with (
            patch.object(api, "_data_as_of", return_value=None),
            patch.object(api, "_answer_chain", UnavailableChain()),
            patch.object(api._ask_limiter, "hit", return_value=None),
            patch.object(api._model_cap, "reserve", return_value=True),
            patch.object(api._model_cap, "adjust"),
        ):
            response = api.ask(_request(), api.AskRequest(question="What is this notification about?"))
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["Retry-After"], "2")
        self.assertEqual(json.loads(response.body)["status"], "service_unavailable")

    def test_citations_are_renumbered_to_match_trimmed_sources(self):
        response = self.call_api({
            "answer": "Results online [1]; dates [3].",
            "sources": [self.source("first"), self.source("second"), self.source("third")],
            "status": "answered",
            "citations_valid": True,
        })
        self.assertEqual([source.title for source in response.sources], ["first", "third"])
        self.assertEqual(response.answer, "Results online [1]; dates [2].")

        response = self.call_api({
            "answer": "Second [2], then first [1], and second again [2].",
            "sources": [self.source("first"), self.source("second"), self.source("related")],
            "status": "answered",
            "citations_valid": True,
        })
        self.assertEqual(response.answer, "Second [1], then first [2], and second again [1].")

    def test_exam_answer_keeps_direct_link_and_nov_notice_card(self):
        url = "https://academics.gndec.ac.in/datesheet/"
        notice_url = (
            "https://erp.gndec.ac.in/noticeboard/"
            "final-date-sheet-for-end-semester-examinations-nov-2026"
        )
        with patch.object(api, "_data_as_of", return_value=None):
            response = self.call_api({
                "answer": f"The final date sheet is available at {url} [1].",
                "sources": [{
                    "notice_id": "nov-final-date-sheet",
                    "title": "Final date sheet for End Semester Examinations Nov-2026",
                    "published_at": "2026-12-02",
                    "source_url": notice_url,
                }],
                "status": "answered", "citations_valid": True,
            })
        self.assertIn(url, response.answer)
        self.assertEqual(response.sources[0].title, "Final date sheet for End Semester Examinations Nov-2026")
        self.assertEqual(response.sources[0].published_at, "2026-12-02")
        self.assertEqual(response.sources[0].source_url, notice_url)

    def test_renumber_citations_handles_groups_and_ranges(self):
        from ingestion.answer_chain import renumber_citations

        self.assertEqual(renumber_citations("x [2, 4] y", {2: 1, 4: 2}), "x [1, 2] y")
        self.assertEqual(renumber_citations("x [3-5] y", {3: 1, 4: 2, 5: 3}), "x [1-3] y")
        self.assertEqual(renumber_citations("x [3-5] y", {3: 3, 4: 1, 5: 2}), "x [3][1][2] y")
        self.assertEqual(renumber_citations("keep [note] 2026 [x]", {}), "keep [note] 2026 [x]")

    def test_not_found_returns_related_sources(self):
        response = self.call_api({
            "answer": "I could not find a supporting source in the material retrieved.",
            "sources": [self.source("related")],
            "status": "not_found",
            "citations_valid": None,
        })
        self.assertEqual([source.title for source in response.sources], ["related"])
        self.assertEqual(response.sources_kind, "related")

    def test_latest_notices_returns_rows_without_calling_provider(self):
        chain = FakeChain({"answer": "must not run", "sources": [], "status": "answered"})
        rows = [
            {"title": "Newest", "date": "2026-11-05", "link": "https://example.test/new"},
            {"title": "Older", "date": "2026-11-04", "link": "https://example.test/old"},
        ]
        with (
            patch.object(api, "_answer_chain", chain),
            patch.object(api, "_data_as_of", return_value={
                "latest_notice_date": "2026-11-05", "last_ingested_at": "2026-11-06T00:00:00Z",
            }),
            patch.object(api, "_latest_notice_rows", return_value=rows),
            patch.object(api, "cache_enabled", side_effect=AssertionError("cache was consulted")),
            patch.object(api, "build_answer_chain", side_effect=AssertionError("provider was called")),
        ):
            response = api.ask(_request(), api.AskRequest(question="What are the latest notices?"))
        self.assertEqual(response.status, "latest_notices")
        self.assertEqual([notice.title for notice in response.notices], ["Newest", "Older"])
        self.assertEqual(response.notices[0].link, "https://example.test/new")
        self.assertEqual(chain.calls, 0)

    def test_latest_notices_orders_and_filters_topics_with_empty_fallback(self):
        rows = [
            {"title": "Result published", "published_at": "2026-11-05",
             "source_url": "https://erp.gndec.ac.in/noticeboard/result"},
            {"title": "Older result", "published_at": "2026-11-01",
             "source_url": "https://erp.gndec.ac.in/noticeboard/older"},
        ]
        with patch.object(api, "_notice_select", return_value=rows) as select:
            notices = api._latest_notice_rows("result")
        self.assertEqual([notice["title"] for notice in notices], ["Result published", "Older result"])
        self.assertIn("title.ilike", select.call_args.args[0]["or"])
        self.assertIn("text.ilike", select.call_args.args[0]["or"])

        with patch.object(api, "_notice_select", return_value=[]) as select:
            notices = api._latest_notice_rows("fee")
        self.assertEqual(notices, [])
        self.assertEqual(select.call_count, 1)

    def test_latest_notice_sort_uses_calendar_dates_not_text_order(self):
        rows = [
            {"title": "September notice", "published_at": "September 30, 2026",
             "source_url": "https://erp.gndec.ac.in/noticeboard/september"},
            {"title": "December notice", "published_at": "December 4, 2026",
             "source_url": "https://erp.gndec.ac.in/noticeboard/december"},
        ]
        with patch.object(api, "_notice_select", return_value=rows) as select:
            notices = api._latest_notice_rows(None)

        self.assertEqual([notice["title"] for notice in notices], ["December notice", "September notice"])
        self.assertNotIn("order", select.call_args.args[0])

    def test_data_as_of_selects_newest_human_readable_date(self):
        cached_value = api._data_as_of_cache
        cached_at = api._data_as_of_cached_at
        self.addCleanup(setattr, api, "_data_as_of_cache", cached_value)
        self.addCleanup(setattr, api, "_data_as_of_cached_at", cached_at)
        api._data_as_of_cache = None
        api._data_as_of_cached_at = 0.0
        with patch.object(api, "_notice_select", side_effect=[
            [
                {"published_at": "September 30, 2026", "source_url": "https://erp.gndec.ac.in/noticeboard/september"},
                {"published_at": "December 4, 2026", "source_url": "https://erp.gndec.ac.in/noticeboard/december"},
            ],
            [{"fetched_at": "2026-12-07T01:09:53+00:00"}],
        ]) as select:
            freshness = api._data_as_of()

        self.assertEqual(freshness["latest_notice_date"], "December 4, 2026")
        self.assertNotIn("order", select.call_args_list[0].args[0])

    def test_data_as_of_fails_open_when_select_fails(self):
        api._data_as_of_cache = None
        with patch.object(api, "_notice_select", side_effect=api.requests.RequestException("offline")):
            self.assertIsNone(api._data_as_of())

    def test_not_found_includes_latest_noticeboard_guidance(self):
        with patch.object(api, "_data_as_of", return_value={"latest_notice_date": "2026-11-05"}):
            response = self.call_api({
                "answer": "I could not find a supporting source in the material retrieved.",
                "sources": [], "status": "not_found", "citations_valid": None,
            })
        self.assertIn(
            "My latest notice is dated 2026-11-05. Please check the official noticeboard: "
            "https://erp.gndec.ac.in/noticeboard",
            response.answer,
        )

    def test_calendar_fallback_does_not_append_unrelated_notice_date(self):
        answer = (
            "I could not find a published calendar for Jan-June 2028 in the available "
            "official calendars. Check the academic-calendar index for updates."
        )
        with patch.object(
            api,
            "_data_as_of",
            return_value={"latest_notice_date": "2026-11-05"},
        ):
            response = self.call_api({
                "answer": answer,
                "sources": [{
                    "notice_id": "gndec-academic-calendar-index",
                    "title": "GNDEC academic-calendar index",
                    "published_at": None,
                    "source_url": "https://www.gndec.ac.in/?q=node/23",
                }],
                "status": "not_found",
                "citations_valid": None,
            })

        self.assertEqual(response.answer, answer)
        self.assertEqual(
            response.sources[0].source_url, "https://www.gndec.ac.in/?q=node/23"
        )
        self.assertEqual(response.links, [{
            "label": "GNDEC academic-calendar index",
            "url": "https://www.gndec.ac.in/?q=node/23",
        }])

    def test_holiday_fallback_exposes_one_clickable_official_link(self):
        response = self.call_api({
            "answer": "This holiday information is not currently listed. Check the holidays page.",
            "sources": [{
                "notice_id": "gndec-holidays-page", "title": "GNDEC holidays page",
                "source_url": "https://gndec.ac.in/?q=holidays",
            }, {
                "notice_id": "gndec-holidays-page", "title": "Duplicate link",
                "source_url": "https://gndec.ac.in/?q=holidays",
            }],
            "status": "not_found_retrieval", "citations_valid": None,
        })
        self.assertEqual(response.sources_kind, "related")
        self.assertEqual(response.links, [{
            "label": "GNDEC holidays page", "url": "https://gndec.ac.in/?q=holidays",
        }])

    def test_ai_unavailable_and_invalid_citation_keep_related_sources(self):
        for status in ("ai_unavailable", "invalid_citation"):
            with self.subTest(status=status):
                response = self.call_api({
                    "answer": "I could not verify this.",
                    "sources": [self.source("related")],
                    "status": status,
                    "citations_valid": False,
                })
                self.assertEqual([source.title for source in response.sources], ["related"])
                self.assertEqual(response.sources_kind, "related")

    def test_markdown_is_preserved_by_default(self):
        response = self.call_api({
            "answer": "**Bold** [1]",
            "sources": [self.source("notice")],
            "status": "answered",
            "citations_valid": True,
        })
        self.assertEqual(response.answer, "**Bold** [1]")

    def test_configured_plain_text_strips_common_markdown(self):
        response = self.call_api({
            "answer": "# **Important**\n\n- *first*\n- [source](https://example.test/a)\n- `code`\n1. ~~old~~ [1]",
            "sources": [self.source("notice")],
            "status": "answered",
            "citations_valid": True,
        }, plain_text="true")
        self.assertEqual(
            response.answer,
            "Important\n\nfirst\nsource (https://example.test/a)\ncode\nold [1]",
        )


if __name__ == "__main__":
    unittest.main()
