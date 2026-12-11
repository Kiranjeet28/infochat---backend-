"""LangChain adapter for the hybrid notice retrieval function."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

from ingestion.retrieve import retrieve
from ingestion.retrieval_config import RRF_K, TOP_K


_FUTURE_INTENT = re.compile(
    r"\b(?:next|upcoming|forthcoming|future|will|forecast(?:s|ed|ing)?|"
    r"predict(?:s|ed|ing|ion|ions)?|expected|estimate(?:s|d|ing)?)\b",
    re.IGNORECASE,
)
_QUESTION_FILLER = re.compile(
    r"\b(?:when|what|where|which|who|is|are|was|were|do|does|did|would|could|"
    r"should|the|a|an|please|me|about|tell|show|find|give)\b",
    re.IGNORECASE,
)
_ACADEMIC_SESSION = re.compile(
    r"\b(?P<start>jan(?:uary)?|jul(?:y)?)\s*(?:(?P<start_year>20\d{2})\s*)?"
    r"(?:[-\u2013\u2014]|\bto\b)\s*(?P<end>jun(?:e)?|dec(?:ember)?)\.?"
    r"\s*,?\s*(?P<year>20\d{2})?\b",
    re.IGNORECASE,
)
_OFFICIAL_CALENDAR_OR_HOLIDAY = re.compile(
    r"\b(?:academic|calendar|semester|session|term|class(?:es)?|"
    r"holiday|holidays|vacation|vacations)\b",
    re.IGNORECASE,
)
_ACADEMIC_OR_HOLIDAY_INTENT = re.compile(
    r"\b(?:academic|calendar|semester|term|holiday|holidays|vacation|vacations)\b",
    re.IGNORECASE,
)
_UNRESOLVED_NAMED_SESSION = re.compile(
    r"\b(?:jan(?:uary)?|jul(?:y)?)\s*(?:[-\u2013\u2014]|\bto\b)\s*"
    r"(?:jun(?:e)?|dec(?:ember)?)\.?\s*,?\s*20\d{2}\b|"
    r"\bsession\b[^.?!]{0,40}\b20\d{2}\b|"
    r"\b20\d{2}\s*[-\u2013/ ]\s*(?:20)?\d{2}\b[^.?!]{0,40}\bsession\b",
    re.IGNORECASE,
)


def _historical_search_query(query: str) -> str | None:
    if not _FUTURE_INTENT.search(query):
        return None
    subject = _FUTURE_INTENT.sub(" ", query)
    subject = _QUESTION_FILLER.sub(" ", subject)
    subject = re.sub(r"\s+", " ", subject).strip(" \t\r\n?!.,")
    return f"most recent previous {subject}" if subject else None


def _calendar_search_query(query: str) -> tuple[str, str] | None:
    """Build a session-scoped query for a named academic-calendar period."""
    if not _OFFICIAL_CALENDAR_OR_HOLIDAY.search(query):
        return None
    match = _ACADEMIC_SESSION.search(query)
    if not match:
        return None
    start = match.group("start").casefold()
    year = match.group("year") or match.group("start_year")
    if not year:
        return None
    end = match.group("end").casefold()
    if (start.startswith("jan") and not end.startswith("jun")) or (
        start.startswith("jul") and not end.startswith("dec")
    ):
        return None
    session = "Jan-June" if start.startswith("jan") else "July-December"
    normalized_session = f"{session} {year}"
    return (
        f"official GNDEC academic calendar session {normalized_session} "
        "start of semester",
        normalized_session,
    )


def _is_official_schedule_question(query: str) -> bool:
    if _ACADEMIC_OR_HOLIDAY_INTENT.search(query):
        return True
    return bool(
        _ACADEMIC_SESSION.search(query)
        and re.search(r"\bsession\b", query, re.IGNORECASE)
    )


def _holiday_search_query(query: str) -> str | None:
    if not re.search(r"\b(?:holiday|holidays|vacation|vacations)\b", query, re.IGNORECASE):
        return None
    return f"official GNDEC holidays holiday notices published vacation dates {query}"


def _merge_results(result_sets: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    rows_by_chunk: dict[str, dict[str, Any]] = {}
    for rows in result_sets:
        for rank, row in enumerate(rows, start=1):
            chunk_id = row.get("chunk_id")
            if chunk_id is None:
                continue
            key = str(chunk_id)
            score = row.get("rrf_score")
            if not isinstance(score, (int, float)):
                score = 1 / (RRF_K + rank)
            scores[key] = scores.get(key, 0.0) + float(score)
            if key not in rows_by_chunk or float(score) > float(rows_by_chunk[key].get("rrf_score") or 0):
                rows_by_chunk[key] = dict(row)
    merged = []
    for key, row in rows_by_chunk.items():
        row["rrf_score"] = scores[key]
        merged.append(row)
    return sorted(merged, key=lambda row: row["rrf_score"], reverse=True)[:TOP_K * len(result_sets)]


class NoticeRetriever(BaseRetriever):
    """Retrieve current notice chunks as LangChain documents."""

    department: str | None = None
    semester: str | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        queries = [query]
        history_query = (
            None
            if _is_official_schedule_question(query)
            else _historical_search_query(query)
        )
        if history_query:
            queries.append(history_query)
        calendar_query = _calendar_search_query(query)
        if calendar_query is None and _UNRESOLVED_NAMED_SESSION.search(query):
            return []
        calendar_session = None
        if calendar_query:
            search_query, calendar_session = calendar_query
            if search_query not in queries:
                queries.append(search_query)
        holiday_query = _holiday_search_query(query)
        if holiday_query and holiday_query not in queries:
            queries.append(holiday_query)

        result_sets = []
        for search_query in queries:
            results = retrieve(
                search_query,
                department=self.department,
                semester=calendar_session or self.semester,
            )
            if not isinstance(results, str):  # retrieve returns this for "not found".
                if calendar_session:
                    results = [
                        row for row in results
                        if str(row.get("semester") or "").casefold()
                        == calendar_session.casefold()
                    ]
                result_sets.append(results)
        results = result_sets[0] if len(queries) == 1 and result_sets else _merge_results(result_sets)

        documents: list[Document] = []
        for row in results:
            metadata: dict[str, Any] = {
                key: row.get(key)
                for key in (
                    "notice_id",
                    "content_hash",
                    "title",
                    "published_at",
                    "source_url",
                    "category",
                    "chunk_id",
                    "department",
                    "semester",
                    "rrf_score",
                    "similarity_distance",
                    "keyword_score",
                )
                if row.get(key) is not None
            }
            documents.append(
                Document(page_content=row.get("chunk_text") or "", metadata=metadata)
            )
        return documents
