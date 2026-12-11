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
_EXAM_SESSION = re.compile(
    r"\b(?P<month>may|nov(?:ember)?)\s*[-\u2013\u2014/,. ]\s*(?P<year>20\d{2})\b",
    re.IGNORECASE,
)
_EXAM_SESSION_CUE = re.compile(
    r"\b(?:exam(?:ination)?s?|ESE|date[ -]?sheet|reappear|makeup|form\s+schedule)\b",
    re.IGNORECASE,
)
_EXAM_FEE_INTENT = re.compile(
    r"\b(?:reappear|exam(?:ination)?\s+fee|fee\s+(?:per\s+semester|schedule))\b",
    re.IGNORECASE,
)
_EXAM_QUERY_INTENT = re.compile(
    r"\b(?:exam(?:ination)?s?|ESE|reappear|makeup|date[ -]?sheet|form\s+schedule)\b",
    re.IGNORECASE,
)
_DATE_SHEET_INTENT = re.compile(r"\bdate[ -]?sheet\b", re.IGNORECASE)
_FINAL_INTENT = re.compile(r"\bfinal\b", re.IGNORECASE)
_EXAM_FORM_INTENT = re.compile(r"\b(?:examination|exam)\s+form\s+schedule\b", re.IGNORECASE)
_DEPARTMENT_FOLLOWING = re.compile(
    r"\bdepartment\s+of\s+([A-Za-z][A-Za-z &()/-]{0,55})", re.IGNORECASE
)
_DEPARTMENT_PRECEDING = re.compile(
    r"\b([A-Za-z][A-Za-z &()/-]{0,45}?)\s+department\b", re.IGNORECASE
)
_DEPARTMENT_STOP = re.compile(
    r"\b(?:what|when|where|which|who|for|with|in|at|during|regarding|about|"
    r"semester|batch|examination|exam)\b",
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


def _exam_sessions(text: str) -> set[str]:
    return {
        f"{match.group('month')[:3].title()}-{match.group('year')}"
        for match in _EXAM_SESSION.finditer(text)
    }


def _exam_search_queries(question: str) -> list[str]:
    """Add focused lexical queries for named exam schedules and date sheets."""
    if not _EXAM_QUERY_INTENT.search(question):
        return []
    session_matches = list(_EXAM_SESSION.finditer(question))
    sessions = " ".join(dict.fromkeys(
        f"{match.group('month')[:3].title()}-{match.group('year')}"
        for match in session_matches
    ))
    if _DATE_SHEET_INTENT.search(question):
        return [f"official GNDEC final date sheet End Semester Examinations {sessions}".strip()]
    if not session_matches:
        return []
    batch_match = re.search(r"\b(?:admission\s+)?batch\s*(20\d{2})\b", question, re.IGNORECASE)
    batch = f"admission batch {batch_match.group(1)}" if batch_match else ""
    department = _department_terms(question)
    ug_pg = " ".join(
        value
        for value in (
            "UG" if re.search(r"\bUG\b", question, re.IGNORECASE) else "",
            "PG" if re.search(r"\bPG\b", question, re.IGNORECASE) else "",
        )
        if value
    )
    if _EXAM_FEE_INTENT.search(question):
        return [
            f"Examination Form Schedule Regular Reappear {sessions} {ug_pg} {batch} {department} "
            "examination fee per semester"
        ]
    if _EXAM_FORM_INTENT.search(question):
        return [f"Examination Form Schedule Regular Reappear {sessions} {ug_pg} {batch} {department}"]
    return []


def _department_terms(question: str) -> str:
    following = _DEPARTMENT_FOLLOWING.search(question)
    if following:
        value = re.split(_DEPARTMENT_STOP, following.group(1), maxsplit=1)[0]
    else:
        preceding = _DEPARTMENT_PRECEDING.search(question)
        if not preceding:
            return ""
        value = re.split(_DEPARTMENT_STOP, preceding.group(1))[-1]
    value = value.strip(" ,.-")
    return f"department {value}" if value else ""


def _row_has_requested_exam_session(row: dict[str, Any], requested: set[str]) -> bool:
    row_text = " ".join((str(row.get("title") or ""), str(row.get("chunk_text") or "")))
    session_matches = list(_EXAM_SESSION.finditer(row_text))
    if not session_matches:
        return True
    for match in session_matches:
        session = f"{match.group('month')[:3].title()}-{match.group('year')}"
        if session not in requested:
            continue
        nearby = row_text[
            max(0, match.start() - 80): min(len(row_text), match.end() + 60)
        ]
        if _EXAM_SESSION_CUE.search(nearby):
            return True
    return False


def _topic_rank_score(row: dict[str, Any], question: str) -> float:
    title = str(row.get("title") or "").casefold()
    text = str(row.get("chunk_text") or "").casefold()
    score = float(row.get("rrf_score") or 0)
    if _DATE_SHEET_INTENT.search(question) and _FINAL_INTENT.search(question):
        if "final" in title and "date sheet" in title:
            score += 0.05
        if "tentative" in title or "provisional" in title:
            score -= 0.025
    if _EXAM_FEE_INTENT.search(question):
        if "examination form schedule" in title:
            score += 0.025
        if "reappear" in text or "reappear" in title:
            score += 0.015
        batch_match = re.search(r"\bbatch\s*(20\d{2})\b", question, re.IGNORECASE)
        if batch_match and re.search(
            rf"\bbatch\s*{batch_match.group(1)}\b", text, re.IGNORECASE
        ):
            score += 0.025
    department = _department_terms(question).removeprefix("department ").casefold()
    if department and department in (
        str(row.get("department") or "") + " " + title + " " + text
    ).casefold():
        score += 0.03
    return score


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
    ranked = sorted(merged, key=lambda row: row["rrf_score"], reverse=True)
    distinct_notices: list[dict[str, Any]] = []
    seen_notices: set[str] = set()
    for row in ranked:
        notice_id = str(row.get("notice_id") or row.get("chunk_id"))
        if notice_id in seen_notices:
            continue
        seen_notices.add(notice_id)
        distinct_notices.append(row)
        if len(distinct_notices) >= TOP_K:
            break
    return distinct_notices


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
        for exam_query in _exam_search_queries(query):
            if exam_query not in queries:
                queries.append(exam_query)

        result_sets = []
        requested_exam_sessions = (
            _exam_sessions(query) if _EXAM_QUERY_INTENT.search(query) else set()
        )
        for search_query in queries:
            results = retrieve(
                search_query,
                department=self.department,
                semester=calendar_session or self.semester,
            )
            if not isinstance(results, str):  # retrieve returns this for "not found".
                if requested_exam_sessions:
                    results = [
                        row for row in results
                        if _row_has_requested_exam_session(row, requested_exam_sessions)
                    ]
                if calendar_session:
                    results = [
                        row for row in results
                        if str(row.get("semester") or "").casefold()
                        == calendar_session.casefold()
                    ]
                result_sets.append(results)
        results = result_sets[0] if len(queries) == 1 and result_sets else _merge_results(result_sets)
        if len(queries) > 1:
            results = sorted(results, key=lambda row: _topic_rank_score(row, query), reverse=True)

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
