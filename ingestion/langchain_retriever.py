"""LangChain adapter for the hybrid notice retrieval function."""

from __future__ import annotations

import re
from datetime import datetime
import logging
import time
from contextvars import ContextVar, Token
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

from ingestion.retrieve import RETRIEVAL_TOTAL_TIMEOUT_SECONDS, retrieve
from ingestion.retrieval_config import RRF_K, TOP_K
from ingestion.answer_config import (
    MODEL_INPUT_EXCLUDED_CATEGORIES,
    MODEL_INPUT_EXCLUDED_NOTICE_IDS,
    MODEL_INPUT_EXCLUDED_TITLE_MARKERS,
    normalize_marker,
    restricted_notice_patterns,
)

logger = logging.getLogger(__name__)
_RETRIEVAL_REQUEST_ID: ContextVar[str] = ContextVar("retrieval_request_id", default="unavailable")


def set_retrieval_request_id(value: str) -> Token[str]:
    return _RETRIEVAL_REQUEST_ID.set(value)


def reset_retrieval_request_id(token: Token[str]) -> None:
    _RETRIEVAL_REQUEST_ID.reset(token)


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
_INFOCASCADE_NOTIFICATION_INTENT = re.compile(
    r"\b(?:infocascade|notice|notices|notification|notifications|publisher|published|posted|"
    r"date[ -]?sheet|datesheet|reappear|examination\s+form\s+schedule|exam(?:ination)?s?|ESE|"
    r"open\s+elective|elective|OE(?:\s*[- ]?II)?|struck\s*[- ]?off|results?)\b",
    re.IGNORECASE,
)
_ALL_RESULTS_INTENT = re.compile(r"\b(?:all|every|available|list(?:\s+all)?|show\s+all)\b", re.I)
_DATE_SHEET_ALIAS = re.compile(r"\bdatesheet\b|\bexam\s+(?:time\s*table|schedule)\b", re.I)


def _normalize_notification_query(query: str) -> str:
    """Canonicalize common InfoCascade notification wording without changing facts."""
    value = query
    value = _DATE_SHEET_ALIAS.sub("date sheet", value)
    value = re.sub(r"\bopen\s+elective\s*[- ]?II\b", "open elective II", value, flags=re.I)
    value = re.sub(r"\bOE\s*[- ]?II\b|\bOE\b", "open elective II", value, flags=re.I)
    value = re.sub(r"(?<!open )\belective\s*[- ]?II\b", "open elective II", value, flags=re.I)
    value = re.sub(r"\bstruck\s*[- ]\s*off\b", "struck off", value, flags=re.I)
    value = re.sub(r"\bresults\b", "result", value, flags=re.I)
    value = re.sub(r"\bESE\b", "end semester examination", value, flags=re.I)
    return re.sub(r"\s+", " ", value).strip()


def _notification_query_variants(query: str, category: str | None) -> list[str]:
    normalized = _normalize_notification_query(query)
    variants = [normalized]
    if category == "date_sheet":
        variants.append(re.sub(r"\bdate\s+sheet\b", "datesheet", normalized, flags=re.I))
    elif category == "open_elective":
        variants.append(
            re.sub(r"\bopen\s+elective(?:\s+II)?\b", "OE-II", normalized, flags=re.I)
        )
    elif category == "exams":
        variants.append(re.sub(r"\bend\s+semester\s+examination\b", "ESE", normalized, flags=re.I))
    elif category == "results" and "provisional" not in normalized.casefold():
        variants.append(f"provisional result {normalized}")
    unique = []
    for variant in variants:
        variant = re.sub(r"\s+", " ", variant).strip()
        if variant and variant not in unique:
            unique.append(variant)
    return unique[:2]


def is_infocascade_notification_query(query: str) -> bool:
    return bool(_INFOCASCADE_NOTIFICATION_INTENT.search(query))


def _is_infocascade_notification_row(row: dict[str, Any]) -> bool:
    source_url = str(row.get("source_url") or "").casefold()
    content = str(row.get("chunk_text") or "")
    return (
        "infocascade notification record" in content.casefold()
        or source_url.startswith("https://erp.gndec.ac.in/noticeboard/")
    )


def _is_restricted_notification_row(row: dict[str, Any]) -> bool:
    values = {
        str(row.get("notice_id") or "").casefold(),
        normalize_marker(str(row.get("title") or "")),
        normalize_marker(str(row.get("category") or "")),
    }
    return (
        str(row.get("notice_id") or "").casefold()
        in {item.casefold() for item in MODEL_INPUT_EXCLUDED_NOTICE_IDS}
        or any(normalize_marker(item) in values for item in MODEL_INPUT_EXCLUDED_CATEGORIES)
        or any(normalize_marker(item) in values for item in MODEL_INPUT_EXCLUDED_TITLE_MARKERS)
        or any(marker in value for marker in restricted_notice_patterns() for value in values)
    )


def _notification_category(query: str) -> str | None:
    query = _normalize_notification_query(query)
    if re.search(r"\bdate\s+sheet\b", query, re.I):
        return "date_sheet"
    if re.search(r"\b(?:open\s+elective|elective\s*[- ]?II|OE\s*[- ]?II|choice\s+filling)\b", query, re.I):
        return "open_elective"
    if re.search(r"\bstruck\s*[- ]?off\b", query, re.I):
        return "struck_off"
    if re.search(r"\bresults?\b", query, re.I):
        return "results"
    if re.search(r"\b(?:exams?|examinations?|ESE)\b", query, re.I):
        return "exams"
    return None


def _row_matches_notification_category(row: dict[str, Any], category: str | None) -> bool:
    if not category:
        return True
    text = " ".join((
        str(row.get("title") or ""), str(row.get("chunk_text") or ""),
        str(row.get("category") or ""),
    )).casefold().replace("_", " ")
    patterns = {
        "date_sheet": r"date\s*[- ]?sheet|datesheet|exam\s+(?:time\s*table|schedule)",
        "open_elective": r"open\s+elective|\bOE\s*[- ]?II\b|\bOE\b|elective\s*[- ]?II|choice\s+filling",
        "struck_off": r"struck\s*[- ]?off",
        "results": r"\bresults?\b|provisional\s+result",
        "exams": r"\bexam(?:ination)?s?\b|\bESE\b|date\s*[- ]?sheet|datesheet",
    }
    return bool(re.search(patterns[category], text, re.IGNORECASE))


def _academic_session_keys(text: str) -> set[str]:
    keys = set()
    for match in _ACADEMIC_SESSION.finditer(text):
        start = "jan" if match.group("start").casefold().startswith("jan") else "jul"
        end = "jun" if match.group("end").casefold().startswith("jun") else "dec"
        year = match.group("year") or match.group("start_year")
        if year:
            keys.add(f"{start}-{end} {year}")
    return keys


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
        return False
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
    query_terms = {
        term for term in re.findall(r"[a-z0-9]+", question.casefold())
        if len(term) > 2 and term not in {
            "what", "when", "where", "which", "who", "the", "for", "from",
            "about", "tell", "show", "find", "please", "notice", "notices",
            "infocascade", "published", "posted", "title",
        }
    }
    title_terms = set(re.findall(r"[a-z0-9]+", title))
    content_terms = set(re.findall(r"[a-z0-9]+", text))
    if query_terms:
        score += 0.012 * len(query_terms & title_terms)
        score += 0.003 * len(query_terms & content_terms)
    if title and title in question.casefold():
        score += 0.5
    requested_date = _requested_publication_date(question)
    if requested_date and _normalize_publication_date(row.get("published_at")) == requested_date:
        score += 0.5
    requested_sessions = _exam_sessions(question)
    if requested_sessions and _row_has_requested_exam_session(row, requested_sessions):
        score += 0.3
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


def _requested_publication_date(question: str) -> str | None:
    """Parse a date only when the wording identifies it as a publication date."""
    if not re.search(r"\b(?:published|posted|issued|dated)\b", question, re.IGNORECASE):
        return None
    month_pattern = r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
    match = re.search(
        rf"\b(?P<month>{month_pattern})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?[,]?\s+(?P<year>20\d{{2}})\b|"
        rf"\b(?P<day_first>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<month_first>{month_pattern})\.?[,]?\s+(?P<year_first>20\d{{2}})\b",
        question, re.IGNORECASE,
    )
    if not match:
        return None
    month_text = match.group("month") or match.group("month_first")
    day = match.group("day") or match.group("day_first")
    year = match.group("year") or match.group("year_first")
    month = _MONTH_NUMBER.get(month_text[:3].casefold())
    try:
        return datetime(int(year), month, int(day)).date().isoformat() if month else None
    except ValueError:
        return None


def _restrict_to_requested_publication_date(
    rows: list[dict[str, Any]], question: str
) -> list[dict[str, Any]]:
    requested = _requested_publication_date(question)
    if not requested:
        return rows
    return [row for row in rows if _normalize_publication_date(row.get("published_at")) == requested]


def _normalize_publication_date(value: Any) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(text[:10] if fmt == "%Y-%m-%d" else text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _merge_results(
    result_sets: list[list[dict[str, Any]]], *, max_results: int = TOP_K
) -> list[dict[str, Any]]:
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
    ranked = sorted(
        merged,
        key=lambda row: (
            -float(row["rrf_score"]),
            str(row.get("published_at") or ""),
            str(row.get("title") or "").casefold(),
            str(row.get("source_url") or ""),
            str(row.get("notice_id") or ""),
        ),
    )
    distinct_notices: list[dict[str, Any]] = []
    seen_notices: set[str] = set()
    for row in ranked:
        notice_id = str(row.get("notice_id") or row.get("chunk_id"))
        if notice_id in seen_notices:
            continue
        seen_notices.add(notice_id)
        distinct_notices.append(row)
        if len(distinct_notices) >= max_results:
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
        started = time.monotonic()
        notification_query = is_infocascade_notification_query(query)
        normalized_query = _normalize_notification_query(query) if notification_query else query
        category = _notification_category(normalized_query) if notification_query else None
        wants_all = bool(_ALL_RESULTS_INTENT.search(query))
        broad_category = bool(category) and not (
            _EXAM_FORM_INTENT.search(query) or _EXAM_FEE_INTENT.search(query)
        )
        result_limit = 50 if wants_all or broad_category else TOP_K
        notification_deadline = time.monotonic() + RETRIEVAL_TOTAL_TIMEOUT_SECONDS
        queries = (
            _notification_query_variants(normalized_query, category)
            if notification_query else [normalized_query]
        )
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
        for exam_query in _exam_search_queries(normalized_query):
            if exam_query not in queries:
                queries.append(exam_query)

        result_sets = []
        requested_exam_sessions = (
            _exam_sessions(query) if _EXAM_QUERY_INTENT.search(query) else set()
        )
        for search_query in queries:
            if notification_query and time.monotonic() >= notification_deadline:
                break
            retrieve_kwargs = {
                "department": self.department,
                "semester": calendar_session or self.semester,
            }
            if notification_query:
                retrieve_kwargs["match_count"] = result_limit
                retrieve_kwargs["deadline"] = notification_deadline
            results = retrieve(search_query, **retrieve_kwargs)
            if not isinstance(results, str):  # retrieve returns this for "not found".
                if notification_query:
                    results = [row for row in results if _is_infocascade_notification_row(row)]
                    results = [row for row in results if _row_matches_notification_category(row, category)]
                    requested_sessions = _academic_session_keys(query)
                    if requested_sessions:
                        results = [
                            row for row in results
                            if requested_sessions & _academic_session_keys(
                                str(row.get("title") or "") + " " + str(row.get("chunk_text") or "")
                            )
                        ]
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
        results = _merge_results(result_sets, max_results=result_limit)
        requested_publication_date = _requested_publication_date(query)
        if requested_publication_date:
            results = _restrict_to_requested_publication_date(
                [row for group in result_sets for row in group], query
            )
            by_id = {str(row.get("notice_id") or row.get("chunk_id")): row for row in results}
            results = sorted(
                by_id.values(),
                key=lambda row: (
                    -_topic_rank_score(row, query),
                    str(row.get("title") or "").casefold(),
                    str(row.get("notice_id") or ""),
                ),
            )[:TOP_K]
        results = sorted(results, key=lambda row: (
            -_topic_rank_score(row, query), str(row.get("title") or "").casefold(),
            str(row.get("notice_id") or ""),
        ))[:result_limit]

        logger.info(
            "status=notification_retrieval request_id=%s query_chars=%d query_variants=%d result_count=%d result_ids=%s category=%s exact_publication_date=%s duration_ms=%d",
            _RETRIEVAL_REQUEST_ID.get(), len(query), len(queries), len(results),
            [str(row.get("notice_id")) for row in results if row.get("notice_id")],
            category or "none", bool(requested_publication_date),
            round((time.monotonic() - started) * 1000),
        )

        documents: list[Document] = []
        for row in results:
            chunk_text = str(row.get("chunk_text") or "")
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
            if not _is_restricted_notification_row(row):
                publisher = re.search(r"(?im)^InfoCascade publisher:\s*(.+)$", chunk_text)
                excerpt = re.search(r"(?im)^InfoCascade visible notification excerpt:\s*(.+)$", chunk_text)
                if publisher:
                    metadata["publisher"] = publisher.group(1).strip()
                if excerpt:
                    metadata["excerpt"] = excerpt.group(1).strip()
            documents.append(
                Document(page_content=chunk_text, metadata=metadata)
            )
        return documents
