"""LangChain LCEL chain for answering from current notice evidence."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from operator import itemgetter
import re
import unicodedata
from typing import Any, Callable
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnablePassthrough

from ingestion.chat_model import (
    AI_ERROR_MESSAGE,
    AI_UNAVAILABLE_MESSAGE,
    generate_answer,
)
from ingestion.answer_config import (
    FRIENDLY_NOT_FOUND_MESSAGE,
    FRIENDLY_INVALID_CITATION_MESSAGE,
    MODEL_INPUT_EXCLUDED_CATEGORIES,
    MODEL_INPUT_EXCLUDED_NOTICE_IDS,
    MODEL_INPUT_EXCLUDED_TITLE_MARKERS,
    normalize_marker,
    restricted_notice_patterns,
)
from ingestion.langchain_retriever import (
    NoticeRetriever,
    _notification_category,
    is_infocascade_notification_query,
)
from ingestion.prompt import NOTICE_ANSWER_PROMPT
from ingestion.provider_config import ProviderRuntimeConfig
from ingestion.redirects import REDIRECT_CALCULATOR, REDIRECT_TIMETABLE

try:
    INSTITUTION_TIMEZONE = ZoneInfo("Asia/Kolkata")
except ZoneInfoNotFoundError:  # Windows installs may not include the IANA database.
    INSTITUTION_TIMEZONE = timezone(timedelta(hours=5, minutes=30), name="Asia/Kolkata")


def institution_today() -> date:
    return datetime.now(INSTITUTION_TIMEZONE).date()


def format_evidence(documents: Sequence[Document]) -> str:
    """Render retriever documents as numbered, metadata-bearing evidence."""
    if not documents:
        return "(No matching notice evidence was retrieved.)"

    blocks: list[str] = []
    for number, document in enumerate(documents, start=1):
        metadata = document.metadata
        title = metadata.get("title") or "Untitled notice"
        notice_date = metadata.get("published_at") or "not provided"
        source_url = metadata.get("source_url") or "not provided"
        semester = metadata.get("semester")
        if _exclude_full_text(document):
            content = _withheld_summary(document)
        else:
            content = document.page_content
        session_line = f"Academic session: {semester}\n" if semester else ""
        blocks.append(
            f"[{number}]\nNotice: {title}\nNotice date: {notice_date}\n"
            f"Source: {source_url}\n{session_line}{content}"
        )
    return "\n\n".join(blocks)


def _withheld_summary(document: Document) -> str:
    title = normalize_marker(str(document.metadata.get("title") or ""))
    if "struck off" in title or "struck off" in normalize_marker(str(document.metadata.get("category") or "")):
        return (
            "Summary: This notice concerns students struck off the rolls; "
            "individual names and roll numbers are withheld."
        )
    return (
        "Summary: This notice concerns individual students (a student list or personal decisions); "
        "names, roll numbers and other personal details are withheld. Refer the user to the official notice at the Source link."
    )


def _exclude_full_text(document: Document) -> bool:
    """Identify notice types whose contents must not reach the model."""
    metadata = document.metadata
    notice_id = str(metadata.get("notice_id") or "").casefold()
    category = str(metadata.get("category") or "").casefold().replace("-", "_")
    title = str(metadata.get("title") or "").casefold().replace("-", "_")
    excluded_ids = {value.casefold() for value in MODEL_INPUT_EXCLUDED_NOTICE_IDS}
    excluded_categories = {value.casefold().replace("-", "_") for value in MODEL_INPUT_EXCLUDED_CATEGORIES}
    excluded_markers = {value.casefold().replace("-", "_") for value in MODEL_INPUT_EXCLUDED_TITLE_MARKERS}
    restricted = restricted_notice_patterns()
    searchable = (normalize_marker(str(metadata.get("title") or "")), normalize_marker(str(metadata.get("category") or "")))
    return (
        notice_id in excluded_ids
        or category in excluded_categories
        or any(marker in title for marker in excluded_markers)
        or any(pattern in text for pattern in restricted for text in searchable)
    )


def normalize_answer(text: str) -> str:
    """Normalize Unicode whitespace and dash artifacts before use or display."""
    normalized: list[str] = []
    invisible = {"\u200b", "\u200c", "\u200d", "\ufeff"}
    forced_spaces = {"\u2009", "\u200a", "\u2060", "\u202f", "\u00a0"}
    for character in text:
        if character in invisible:
            continue
        category = unicodedata.category(character)
        if character in forced_spaces or category in {"Zs", "Zl", "Zp"} or character in "\t\f\v":
            normalized.append(" ")
        elif category == "Pd" or character in {"\u2212", "\u00ad"}:
            normalized.append("-")
        else:
            normalized.append(character)
    text = "".join(normalized).replace("\r\n", "\n").replace("\r", "\n")
    for joined, separated in (
        (r"\bThenotice\b", "The notice"),
        (r"\bThepublished\b", "The published"),
        (r"\bMakeupExam\b", "Makeup Exam"),
    ):
        text = re.sub(joined, separated, text, flags=re.IGNORECASE)
    lines = [re.sub(r" {2,}", " ", line).rstrip(" ") for line in text.split("\n")]
    return "\n".join(lines).strip()


_CITATION_TOKEN_PATTERN = re.compile(
    r"\[(?:[0-9]+(?:\s*,\s*[0-9]+)?|[0-9]+\s*-\s*[0-9]+)\]"
)


def citation_tokens(text: str) -> list[str]:
    """Return only bracket tokens in the supported numeric citation forms."""
    return [match.group(0) for match in _CITATION_TOKEN_PATTERN.finditer(text)]


def extract_citations(text: str) -> tuple[list[int], bool]:
    """Return citation indexes; unrelated bracketed text is ignored."""
    citations: list[int] = []
    syntax_valid = True
    for token in citation_tokens(text):
        group = token[1:-1]
        if "-" in group:
            start_text, end_text = (part.strip() for part in group.split("-", 1))
            start, end = int(start_text), int(end_text)
            if end < start:
                syntax_valid = False
            else:
                citations.extend(range(start, end + 1))
        else:
            citations.extend(int(part.strip()) for part in group.split(","))
    return citations, syntax_valid


def renumber_citations(text: str, mapping: dict[int, int]) -> str:
    """Rewrite citation tokens so old source numbers become their new positions."""

    def replace(match: re.Match[str]) -> str:
        group = match.group(0)[1:-1]
        is_range = "-" in group
        if is_range:
            start, end = (int(part) for part in group.split("-", 1))
            old = list(range(start, end + 1))
        else:
            old = [int(part) for part in group.split(",")]
        new = [mapping.get(number, number) for number in old]
        if is_range and len(new) > 1 and new == list(range(new[0], new[0] + len(new))):
            return f"[{new[0]}-{new[-1]}]"
        if not is_range and len(new) <= 2:
            return "[" + ", ".join(str(number) for number in new) + "]"
        return "".join(f"[{number}]" for number in new)

    return _CITATION_TOKEN_PATTERN.sub(replace, text)


_MONTH_NUMBER = {
    name[:3].casefold(): number
    for number, name in enumerate(
        ("January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"),
        start=1,
    )
}
_MONTH_PATTERN = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_DATE_PATTERNS = (
    re.compile(
        r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+"
        rf"(?P<month>{_MONTH_PATTERN})"
        r",?\s*(?P<year>20\d{2})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<month>{_MONTH_PATTERN})"
        r"\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s*(?P<year>20\d{2})\b",
        re.IGNORECASE,
    ),
)
_NUMERIC_DATE_PATTERN = re.compile(
    r"\b(?P<first>\d{1,2})\s*[./-]\s*(?P<second>\d{1,2})"
    r"\s*[./-]\s*(?P<year>20\d{2})\b"
)
_ISO_DATE_PATTERN = re.compile(
    r"\b(?P<year>20\d{2})-(?P<month>\d{1,2})-(?P<day>\d{1,2})(?=T|\b)"
)
_ANSWER_DATE_PATTERNS = _DATE_PATTERNS + (
    _NUMERIC_DATE_PATTERN,
    _ISO_DATE_PATTERN,
)
_YEARLESS_DATE_PATTERNS = (
    re.compile(
        rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+"
        rf"(?P<month>{_MONTH_PATTERN})\b(?!\s*,?\s*20\d{{2}})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<month>{_MONTH_PATTERN})\s+"
        r"(?P<day>\d{1,2})(?:st|nd|rd|th)?\b(?!\s*,?\s*20\d{2})",
        re.IGNORECASE,
    ),
)
_NEGATED_DATE_PREFIX = re.compile(
    r"(?:\bnot\b|\brather\s+than\b|\binstead\s+of\b|\bdoes\s+not\s+say\b)"
    r"(?:\s+the)?\s*$",
    re.IGNORECASE,
)
_HOLIDAY_QUESTION = re.compile(r"\b(?:holiday|holidays|vacation|vacations)\b", re.IGNORECASE)
_ACADEMIC_QUESTION = re.compile(
    r"\b(?:academic|calendar|semester|term|session)\b", re.IGNORECASE
)
_ACADEMIC_CALENDAR_FALLBACK_QUESTION = re.compile(
    r"\b(?:academic\s+calendar|calendar|academic\s+session|semester\s+(?:start|begin|dates?))\b",
    re.IGNORECASE,
)
_FUTURE_QUESTION = re.compile(
    r"\b(?:next|upcoming|forthcoming|future|will|when\s+is\s+the\s+next)\b",
    re.IGNORECASE,
)
_ACADEMIC_SESSION_QUESTION = re.compile(
    r"\b(?P<start>jan(?:uary)?|jul(?:y)?)\s*(?:(?P<start_year>20\d{2})\s*)?"
    r"(?:[-\u2013\u2014]|\bto\b)\s*(?P<end>jun(?:e)?|dec(?:ember)?)\.?"
    r"\s*,?\s*(?P<year>20\d{2})?\b",
    re.IGNORECASE,
)
_FEE_QUESTION = re.compile(r"\b(?:exam(?:ination)?\s+fee|fee\s+(?:payment|stage|schedule)|fee\s+deadline)\b", re.IGNORECASE)
_PAST_DEADLINE = re.compile(
    r"\b(?:has\s+passed|have\s+passed|already\s+passed|(?<!not )(?<!yet )passed|past|expired|was\s+due)\b",
    re.IGNORECASE,
)
_FUTURE_DEADLINE = re.compile(
    r"\b(?:upcoming|future|remains\s+open|will\s+be\s+due|not\s+yet\s+due|not\s+(?:yet\s+)?passed|not\s+yet\s+expired)\b",
    re.IGNORECASE,
)
_CURRENT_DEADLINE = re.compile(r"\b(?:due\s+today|today|currently\s+due|due\s+now)\b", re.IGNORECASE)
_CURRENCY_AMOUNT = re.compile(r"(?:\bRs\.?|\bINR|₹)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_ANSWER_URL = re.compile(r"https?://[^\s)\]>]+", re.IGNORECASE)


def _date_values(text: str) -> set[date]:
    values: set[date] = set()
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            month = _MONTH_NUMBER[match.group("month").casefold()[:3]]
            try:
                values.add(date(int(match.group("year")), month, int(match.group("day"))))
            except ValueError:
                continue
    for match in _NUMERIC_DATE_PATTERN.finditer(text):
        first, second, year = (
            int(match.group("first")),
            int(match.group("second")),
            int(match.group("year")),
        )
        try:
            values.add(date(year, second, first))
        except ValueError:
            continue
    for match in _ISO_DATE_PATTERN.finditer(text):
        try:
            values.add(
                date(
                    int(match.group("year")),
                    int(match.group("month")),
                    int(match.group("day")),
                )
            )
        except ValueError:
            continue
    return values


def _yearless_date_values(text: str) -> set[tuple[int, int]]:
    values: set[tuple[int, int]] = set()
    for pattern in _YEARLESS_DATE_PATTERNS:
        for match in pattern.finditer(text):
            month = _MONTH_NUMBER[match.group("month").casefold()[:3]]
            day = int(match.group("day"))
            try:
                date(2000, month, day)
            except ValueError:
                continue
            values.add((month, day))
    return values


def _answer_dates_supported(
    answer: str,
    documents: Sequence[Document],
    question: str = "",
    current_date: date | None = None,
) -> bool:
    """Require each asserted answer date to occur in evidence it cites."""
    current_date = current_date or date.today()
    future_year_requested = any(
        int(year) > current_date.year for year in re.findall(r"\b20\d{2}\b", question)
    )
    future_official_schedule_question = bool(
        (_HOLIDAY_QUESTION.search(question) or _ACADEMIC_QUESTION.search(question))
        and (_FUTURE_QUESTION.search(question) or future_year_requested)
    )
    for sentence in re.split(r"(?<=[!?])\s+|(?<=[.])\s+(?=[A-Z])", answer):
        citations, syntax_valid = extract_citations(sentence)
        if not syntax_valid:
            return False
        cited_documents = [
            documents[number - 1]
            for number in citations
            if 1 <= number <= len(documents)
        ]
        for match in (
            match
            for pattern in _ANSWER_DATE_PATTERNS
            for match in pattern.finditer(sentence)
        ):
            if _NEGATED_DATE_PREFIX.search(sentence[max(0, match.start() - 48) : match.start()]):
                continue
            value = _date_values(match.group(0))
            if future_official_schedule_question and value and min(value) < current_date:
                return False
            if not value or not any(
                value & _date_values(
                    document.page_content
                    + " "
                    + str(document.metadata.get("published_at") or "")
                )
                for document in cited_documents
            ):
                return False
        for pattern in _YEARLESS_DATE_PATTERNS:
            for match in pattern.finditer(sentence):
                if _NEGATED_DATE_PREFIX.search(
                    sentence[max(0, match.start() - 48) : match.start()]
                ):
                    continue
                month = _MONTH_NUMBER[match.group("month").casefold()[:3]]
                day = int(match.group("day"))
                if future_official_schedule_question:
                    return False
                if not any(
                    (month, day)
                    in _yearless_date_values(
                        document.page_content
                        + " "
                        + str(document.metadata.get("published_at") or "")
                    )
                    | {
                        (event_date.month, event_date.day)
                        for event_date in _date_values(
                            document.page_content
                            + " "
                            + str(document.metadata.get("published_at") or "")
                        )
                    }
                    for document in cited_documents
                ):
                    return False
        if _FEE_QUESTION.search(question):
            fee_dates = [match for pattern in _ANSWER_DATE_PATTERNS for match in pattern.finditer(sentence)]
            fee_dates.extend(match for pattern in _YEARLESS_DATE_PATTERNS for match in pattern.finditer(sentence))
            status_matches = [
                (match.start(), kind)
                for kind, pattern in (("past", _PAST_DEADLINE), ("future", _FUTURE_DEADLINE), ("current", _CURRENT_DEADLINE))
                for match in pattern.finditer(sentence)
            ]
            for match in fee_dates:
                nearby_statuses = sorted(
                    (min(abs(position - match.end()), abs(position - match.start())), kind)
                    for position, kind in status_matches
                    if abs(position - match.end()) <= 36 or abs(position - match.start()) <= 36
                )
                if (
                    len(nearby_statuses) > 1
                    and nearby_statuses[0][0] == nearby_statuses[1][0]
                    and nearby_statuses[0][1] != nearby_statuses[1][1]
                ):
                    return False
                status = nearby_statuses[0][1] if nearby_statuses else None
                has_year = bool(re.search(r"\b20\d{2}\b", match.group(0)))
                if status and not has_year:
                    return False
                parsed = _date_values(match.group(0))
                if parsed:
                    deadline = min(parsed)
                    if status == "past" and deadline >= current_date:
                        return False
                    if status == "future" and deadline <= current_date:
                        return False
                    if status == "current" and deadline != current_date:
                        return False
    return True


def _answer_claims_supported(answer: str, documents: Sequence[Document]) -> bool:
    """Validate concrete amount and URL claims against the documents each sentence cites."""
    for sentence in re.split(r"(?<=[!?])\s+|(?<=[.])\s+(?=[A-Z])", answer):
        citations, syntax_valid = extract_citations(sentence)
        if not syntax_valid:
            return False
        cited_documents = [documents[index - 1] for index in citations if 1 <= index <= len(documents)]
        evidence = "\n".join(
            document.page_content + " " + str(document.metadata.get("source_url") or "")
            for document in cited_documents
        )
        evidence_amounts = {
            match.group(1).replace(",", "")
            for match in _CURRENCY_AMOUNT.finditer(evidence)
        }
        for match in _CURRENCY_AMOUNT.finditer(sentence):
            if match.group(1).replace(",", "") not in evidence_amounts:
                return False
        evidence_urls = set(_ANSWER_URL.findall(evidence))
        for match in _ANSWER_URL.findall(sentence):
            if match.rstrip(".,;") not in {url.rstrip(".,;") for url in evidence_urls}:
                return False
    return True


def _validate_answer(values: dict[str, Any]) -> dict[str, Any]:
    """Reject answers without citations or with citations outside retrieved evidence."""
    documents: Sequence[Document] = values["documents"]
    answer = normalize_answer(str(values["answer"]))
    question = str(values.get("question") or "")
    citations, syntax_valid = extract_citations(answer)
    sources = [
        {
            key: document.metadata.get(key)
            for key in ("notice_id", "title", "published_at", "source_url", "content_hash", "publisher", "excerpt")
        }
        for document in documents
    ]
    if answer in {REDIRECT_CALCULATOR, REDIRECT_TIMETABLE}:
        return {
            "answer": answer,
            "sources": [],
            "status": "redirect",
            "citations_valid": True,
        }
    if answer == "NOT_FOUND" and not citations:
        return {
            "answer": _question_specific_not_found(question, sources),
            "sources": sources,
            "status": "not_found_model",
            "citations_valid": None,
        }
    valid = bool(citations) and syntax_valid and all(
        1 <= number <= len(documents) for number in citations
    ) and _answer_dates_supported(
        answer, documents, question,
        current_date=date.fromisoformat(values["current_date"])
        if values.get("current_date") else None,
    ) and _answer_claims_supported(answer, documents)
    return {
        "answer": answer if valid else FRIENDLY_INVALID_CITATION_MESSAGE,
        "sources": sources,
        "status": "answered" if valid else "invalid_citation",
        "citations_valid": valid,
    }


def _validate_generation(values: dict[str, Any]) -> dict[str, Any]:
    """Validate provider text and attach generation diagnostics to the result."""
    generation: dict[str, Any] = values["generation"]
    documents: Sequence[Document] = values["documents"]
    status = generation.get("status")
    if status == "generated":
        validated = _validate_answer({
            "documents": documents,
            "answer": generation.get("text", ""),
            "question": values.get("question", ""),
            "current_date": values.get("current_date"),
        })
        if validated["status"] == "redirect":
            return {
                **validated,
                **{key: generation.get(key) for key in (
                    "provider", "model", "latency_seconds", "token_usage", "attempts",
                    "retry_wait_seconds", "error_type",
                )},
            }
        fallback = (
            None if is_infocascade_notification_query(str(values.get("question") or ""))
            else _official_source_fallback(str(values.get("question") or ""))
        )
        if fallback and validated["status"] in {
            "invalid_citation", "not_found_model", "not_found_retrieval"
        }:
            validated = {
                **validated,
                "answer": fallback["answer"],
                "sources": [fallback["source"]],
            }
        if (
            is_infocascade_notification_query(str(values.get("question") or ""))
            and validated["status"] in {"invalid_citation", "not_found_model"}
        ):
            listing = _retrieved_notification_listing(values)
            if listing is not None:
                validated = listing
    else:
        sources = [
            {
                key: document.metadata.get(key)
                for key in ("notice_id", "title", "published_at", "source_url", "content_hash", "publisher", "excerpt")
            }
            for document in documents
        ]
        validated = {
            "answer": AI_UNAVAILABLE_MESSAGE if status == "ai_unavailable" else AI_ERROR_MESSAGE,
            "sources": sources,
            "status": status or "error",
            "citations_valid": None,
        }
        if is_infocascade_notification_query(str(values.get("question") or "")):
            listing = _retrieved_notification_listing(values)
            if listing is not None:
                validated = listing
    return {
        **validated,
        **{
            key: generation.get(key)
            for key in (
                "provider", "model", "latency_seconds", "token_usage", "attempts",
                "retry_wait_seconds", "error_type",
            )
        },
    }


def _no_evidence(values: dict[str, Any]) -> dict[str, Any]:
    question = str(values.get("question") or "")
    fallback = None if is_infocascade_notification_query(question) else _official_source_fallback(question)
    if fallback:
        return {
            "answer": fallback["answer"],
            "sources": [fallback["source"]],
            "status": "not_found_retrieval",
            "citations_valid": None,
            "provider": None,
            "model": None,
            "latency_seconds": 0.0,
            "token_usage": None,
            "attempts": 0,
            "retry_wait_seconds": 0.0,
            "error_type": None,
        }
    return {
        "answer": _question_specific_not_found(question),
        "sources": [],
        "status": "not_found_retrieval",
        "citations_valid": None,
        "provider": None,
        "model": None,
        "latency_seconds": 0.0,
        "token_usage": None,
        "attempts": 0,
        "retry_wait_seconds": 0.0,
        "error_type": None,
    }


def _deterministic_notification_answer(values: dict[str, Any]) -> dict[str, Any] | None:
    """Answer simple record-field questions directly to avoid model variance."""
    documents: Sequence[Document] = values["documents"]
    if not documents:
        return None
    question = str(values.get("question") or "")
    if not is_infocascade_notification_query(question):
        return None
    first = documents[0]
    title = str(first.metadata.get("title") or "").strip()
    evidence = first.page_content
    answer = None
    if title and re.search(r"\b(?:title|name)\b", question, re.IGNORECASE):
        answer = f'The notification title is “{title}” [1].'
    elif re.search(r"\b(?:session|semester|term)\b", question, re.IGNORECASE):
        session_pattern = r"\b(Jan(?:uary)?|July)\s*[-–—]\s*(June|December)\s*,?\s*(20\d{2})\b"
        requested_session = re.search(session_pattern, question, re.IGNORECASE)
        found_sessions = list(re.finditer(session_pattern, f"{title}\n{evidence}", re.IGNORECASE))
        match = next((candidate for candidate in found_sessions if not requested_session or (
            candidate.group(1).casefold().startswith(requested_session.group(1).casefold()[:3])
            and candidate.group(2).casefold().startswith(requested_session.group(2).casefold()[:3])
            and candidate.group(3) == requested_session.group(3)
        )), None)
        if match:
            start = "Jan" if match.group(1).casefold().startswith("jan") else "July"
            end = "June" if match.group(2).casefold().startswith("jun") else "December"
            answer = f"The notification mentions the {start}-{end} {match.group(3)} session [1]."
        elif re.search(r"\b(?:what|which|is|does|mentioned|mentions)\b", question, re.IGNORECASE):
            answer = "The session is not available in the retrieved InfoCascade notification data [1]."
    elif re.search(r"\bpublisher\b|\bwho published\b", question, re.IGNORECASE):
        match = re.search(r"(?im)^InfoCascade publisher:\s*(.+)$", evidence)
        if match:
            answer = f"The notification lists {match.group(1).strip()} as its publisher [1]."
        else:
            answer = "The publisher is not available in the retrieved InfoCascade notification data [1]."
    elif re.search(r"\b(?:excerpt|visible text|what does (?:the )?(?:notice|notification) say)\b", question, re.IGNORECASE):
        match = re.search(r"(?im)^InfoCascade visible notification excerpt:\s*(.+)$", evidence)
        if match:
            answer = f'The InfoCascade notification excerpt reads: “{match.group(1).strip()}” [1].'
        else:
            answer = "The excerpt is not available in the retrieved InfoCascade notification data [1]."
    elif re.search(r"\b(?:room|venue|location)\b", question, re.IGNORECASE):
        if not re.search(r"\b(?:room|venue|location)\b", evidence, re.IGNORECASE):
            answer = "That detail is not available in the retrieved InfoCascade notification data [1]."
    if answer is None:
        return None
    result = _validate_answer({
        "documents": [first], "answer": answer, "question": question,
        "current_date": values.get("current_date"),
    })
    result.update({
        "provider": None, "model": None, "latency_seconds": 0.0,
        "token_usage": None, "attempts": 0, "retry_wait_seconds": 0.0,
        "error_type": None,
    })
    return result


def _wants_notification_list(question: str) -> bool:
    if not is_infocascade_notification_query(question):
        return False
    category = _notification_category(question)
    if re.search(r"\b(?:all|every|available|list|show)\b", question, re.IGNORECASE):
        return True
    if not category:
        return False
    return not re.search(
        r"\b(?:final|tentative|provisional|specific|exact|title\s+of)\b",
        question,
        re.IGNORECASE,
    )


def _is_safe_infocascade_notice_url(value: str) -> bool:
    parsed = urlparse(value)
    try:
        safe_port = parsed.port in (None, 443)
    except ValueError:
        safe_port = False
    return (
        parsed.scheme == "https"
        and parsed.hostname == "erp.gndec.ac.in"
        and parsed.username is None
        and parsed.password is None
        and safe_port
        and parsed.path.startswith("/noticeboard/")
    )


def _retrieved_notification_listing(values: dict[str, Any]) -> dict[str, Any] | None:
    """Return the matching records when a list is requested or generation fails."""
    documents: Sequence[Document] = values["documents"]
    if not documents:
        return None
    lines = ["Matching InfoCascade notifications:"]
    for number, document in enumerate(documents, start=1):
        title = str(document.metadata.get("title") or "Untitled notification")
        published_at = document.metadata.get("published_at")
        source_url = document.metadata.get("source_url")
        line = f"- {title}"
        if published_at:
            line += f" — published {published_at}"
        if isinstance(source_url, str) and _is_safe_infocascade_notice_url(source_url):
            line += f" — {source_url}"
        lines.append(f"{line} [{number}]")
    answer = "\n".join(lines)
    result = _validate_answer({
        "documents": documents,
        "answer": answer,
        "question": str(values.get("question") or ""),
        "current_date": values.get("current_date"),
    })
    if result["status"] != "answered" or not result.get("citations_valid"):
        return None
    result.update({
        "provider": None, "model": None, "latency_seconds": 0.0,
        "token_usage": None, "attempts": 0, "retry_wait_seconds": 0.0,
        "error_type": None,
    })
    return result


def _question_specific_not_found(question: str, sources: Sequence[dict[str, Any]] = ()) -> str:
    info_cascade_question = is_infocascade_notification_query(question)
    if info_cascade_question:
        message = "I could not verify that detail in the available InfoCascade notification records."
    elif re.search(r"\b(?:fee|reappear)\b", question, re.IGNORECASE):
        message = "I could not verify that examination-fee detail in the available official notices."
    elif re.search(r"\bdate[ -]?sheet\b", question, re.IGNORECASE):
        message = "I could not verify that date-sheet detail in the available official notices."
    else:
        message = FRIENDLY_NOT_FOUND_MESSAGE
    for source in sources:
        url = source.get("source_url")
        if not isinstance(url, str):
            continue
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").casefold().rstrip(".")
        try:
            safe_port = parsed.port in (None, 443)
        except ValueError:
            safe_port = False
        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.password is not None
            or not safe_port
            or not (hostname == "gndec.ac.in" or hostname.endswith(".gndec.ac.in"))
        ):
            continue
        title = str(source.get("title") or "Official notice")
        published_at = source.get("published_at")
        date_text = f" ({published_at})" if published_at else ""
        return f"{message} Closest related official notice: {title}{date_text}. {url}"
    return message


def _official_source_fallback(question: str) -> dict[str, Any] | None:
    if _HOLIDAY_QUESTION.search(question):
        return {
            "answer": (
                "This holiday information is not currently listed in the available "
                "official GNDEC information. Check the holidays page for updates."
            ),
            "source": {
                "notice_id": "gndec-holidays-page",
                "title": "GNDEC holidays page",
                "published_at": None,
                "source_url": "https://gndec.ac.in/?q=holidays",
                "content_hash": None,
            },
        }
    if _ACADEMIC_CALENDAR_FALLBACK_QUESTION.search(question):
        session_match = _ACADEMIC_SESSION_QUESTION.search(question)
        if session_match:
            start_key = session_match.group("start").casefold()
            end_key = session_match.group("end").casefold()
            year = session_match.group("year") or session_match.group("start_year")
            expected_end = "jun" if start_key.startswith("jan") else "dec"
            if not year or not end_key.startswith(expected_end):
                session_match = None
            else:
                start = "Jan-June" if start_key.startswith("jan") else "July-December"
                session = f"{start} {year}"
        if session_match:
            answer = (
                f"I could not find a published calendar for {session} in the available official calendars. "
                "Check the academic-calendar index for updates."
            )
        else:
            answer = (
                "I could not find that detail in the available official academic calendars. "
                "Check the academic-calendar index for updates."
            )
        return {
            "answer": answer,
            "source": {
                "notice_id": "gndec-academic-calendar-index",
                "title": "GNDEC academic-calendar index",
                "published_at": None,
                "source_url": "https://www.gndec.ac.in/?q=node/23",
                "content_hash": None,
            },
        }
    return None


def build_answer_chain(
    retriever: NoticeRetriever | None = None,
    *,
    answer_generator: Callable[[Any], dict[str, Any]] | None = None,
    provider_config: ProviderRuntimeConfig | None = None,
    raw_output_callback: Callable[[Any], None] | None = None,
) -> Runnable:
    """Build the question → retrieval → evidence → prompt → model → text chain."""
    selected_retriever = retriever or NoticeRetriever()
    selected_generator = answer_generator or (
        lambda prompt: generate_answer(prompt, provider_config=provider_config)
    )

    prepared = (
        {
            "question": itemgetter("question"),
            "current_date": RunnableLambda(lambda _values: institution_today().isoformat()),
            "documents": itemgetter("question") | selected_retriever,
        }
        | RunnablePassthrough.assign(
            evidence=RunnableLambda(lambda values: format_evidence(values["documents"]))
        )
    )
    generation = NOTICE_ANSWER_PROMPT | RunnableLambda(selected_generator)
    if raw_output_callback is not None:
        generation = generation | RunnableLambda(
            lambda result: (raw_output_callback(result.get("text")), result)[1]
        )
    answer = (
        RunnablePassthrough.assign(generation=generation)
        | RunnableLambda(_validate_generation)
    )
    return prepared | RunnableBranch(
        (lambda values: not values["documents"], RunnableLambda(_no_evidence)),
        (
            lambda values: _deterministic_notification_answer(values) is not None,
            RunnableLambda(lambda values: _deterministic_notification_answer(values)),
        ),
        (
            lambda values: _wants_notification_list(str(values.get("question") or "")),
            RunnableLambda(_retrieved_notification_listing),
        ),
        answer,
    )
