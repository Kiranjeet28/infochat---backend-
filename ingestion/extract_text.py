"""Extract and clean text from API notice records."""

from __future__ import annotations

import json
import hashlib
import re
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin

import pdfplumber
import requests  # noqa: F401  (tests patch extract_text.requests.get)
from bs4 import BeautifulSoup

try:
    from ingestion.safe_fetch import FetchError, HostNotAllowedError, HTML_TYPES, MAX_PDF_BYTES, MAX_TEXT_BYTES, PDF_TYPES, safe_get
except ImportError:  # run directly from the ingestion folder
    from safe_fetch import FetchError, HostNotAllowedError, HTML_TYPES, MAX_PDF_BYTES, MAX_TEXT_BYTES, PDF_TYPES, safe_get


INPUT_PATH = Path(__file__).parent / "data" / "notices.json"
OUTPUT_PATH = Path(__file__).parent / "data" / "notices_extracted.json"
MAX_PDF_PAGES = 100
MAX_TEXT_CHARS = 500_000
FETCH_DEADLINE_SECONDS = 90
PAGE_NUMBER = re.compile(r"^(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?$", re.IGNORECASE)
DATE_PATTERN = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+[A-Z][a-z]+(?:\s+20\d{2})?|"
    r"[A-Z][a-z]+\s+\d{1,2}(?:,?\s+20\d{2})?|\d{1,2}[./-]\d{1,2}[./-]\d{2,4})\b"
)
DEADLINE_CUE = re.compile(
    r"\b(?:deadline|last date|on or before|by|due date|submit by|up\s*to|upto|till|until|before)\b",
    re.IGNORECASE,
)
SEMESTER_PATTERN = re.compile(
    r"\b(?:semester\s*(?:no\.?\s*)?\d{1,2}|\d{1,2}(?:st|nd|rd|th)?\s*semester|"
    r"(?:odd|even)\s*(?:semester|term)|(?:january|jan|july|jul)[- ](?:june|jun|december|dec)"
    r"(?:\s*,?\s*20\d{2})?)\b",
    re.IGNORECASE,
)
DEPARTMENT_PATTERN = re.compile(
    r"\b(?:department\s+of\s+[A-Z][A-Za-z&()/ -]{1,50}|"
    r"[A-Z][A-Za-z&()/ -]{1,40}\s+Department|[A-Z]{2,6}\s+Dept\.?|"
    r"[A-Z][A-Za-z&()/ -]{1,40}\s+Dept\.?)\b"
)
ACTION_PATTERN = re.compile(
    r"^\s*(?:\d+[.)]\s*)?(?:please\s+|(?:eligible\s+)?students?\b[^.!?\n]{0,100}\b"
    r"(?:can|may|must|should|are\s+(?:advised|directed|required|requested))\s+(?:to\s+)?|"
    r"interested(?:\s+students)?\s+may\s+|students?\s+(?:are|should|must)\s+"
    r"(?:advised|required|requested)\s+to\s+)?"
    r"(?:submit|fill(?:ing|\s+in|\s+out)?|register|apply|pay|deposit|upload|collect|"
    r"report|appear|attend|contact|verify|download|complete|present)\b[^.!?\n]*",
    re.IGNORECASE,
)
STUDENT_ACTION_PATTERN = re.compile(
    r"\b(?:students?|applicants?|candidates?)\b[^.!?\n]{0,180}?"
    r"\b(?:can|may|must|should|are\s+(?:advised|directed|required|requested))\s+(?:to\s+)?"
    r"(?:submit|fill(?:ing|\s+in|\s+out)?|register|apply|pay|deposit|upload|collect|"
    r"report|appear|attend|contact|verify|download|complete|present|view|make)\b[^.!?\n]*",
    re.IGNORECASE,
)
TOPIC_STOPWORDS = {
    "a", "an", "and", "for", "from", "in", "is", "of", "on", "or", "the", "to",
    "notice", "regarding", "2026", "2025", "2024", "may", "june", "july", "august",
}
REPLACEMENT_CUE = re.compile(
    r"\b(?:revised|corrigendum|supersed(?:e|es|ed|ing)|in place of|replaces?|"
    r"re-opening|reopening|corrected)\b",
    re.IGNORECASE,
)
ACADEMIC_SESSION_PATTERN = re.compile(
    r"\b(jan(?:uary)?|jul(?:y)?)\s*(?:20\d{2}\s*)?"
    r"(?:[-–—]|\bto\b)\s*(jun(?:e)?|dec(?:ember)?)\.?"
    r"\s*,?\s*(20\d{2})\b",
    re.IGNORECASE,
)
CALENDAR_EVENT_DATE_PATTERN = re.compile(
    r"\b(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+"
    r"(?P<month>[A-Za-z]+),?\s*(?P<year>20\d{2})\b",
    re.IGNORECASE,
)
OFFICIAL_PUBLICATION_DATE_PATTERN = re.compile(
    r"\b(?:published|publication|revised|revision|issued|dated)\b[^.\n]{0,40}?"
    r"(?P<date>\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+\s+20\d{2}|"
    r"[A-Za-z]+\s+\d{1,2},?\s+20\d{2}|\d{1,2}[./-]\d{1,2}[./-]20\d{2})",
    re.IGNORECASE,
)


def clean_text(text: str, page_texts: list[str] | None = None) -> str:
    """Normalize whitespace and remove page numbers and repeated page furniture."""
    text = text.replace("\ufffd", " ")
    repeated: set[str] = set()
    if page_texts and len(page_texts) > 1:
        normalized_pages = [
            {re.sub(r"\s+", " ", line).strip().casefold() for line in page.splitlines() if line.strip()}
            for page in page_texts
        ]
        counts = Counter(line for lines in normalized_pages for line in lines)
        repeated = {
            line
            for line, count in counts.items()
            if count >= 2 and count / len(normalized_pages) >= 0.5
        }

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        if not line or PAGE_NUMBER.fullmatch(line):
            continue
        if line.casefold() in repeated:
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


class OfficialPageUnavailable(FetchError):
    """The official notice page could not be read, so only a teaser is available."""


class OfficialPageNotAllowed(OfficialPageUnavailable):
    """The official page is on a host that is not allowed, so it was never contacted."""


def _text_and_pdf_link(notice: dict) -> tuple[str, str | None]:
    html = notice.get("htmlContent") or ""
    soup = BeautifulSoup(html, "html.parser")
    source = notice.get("source") or {}
    # For notification-only retrieval, InfoCascade's own visible excerpt is
    # the evidence boundary. Do not fetch the ERP page or linked PDF.
    if source.get("api_url"):
        return clean_text(soup.get_text("\n", strip=True)), None
    if source.get("origin") == "gndec_official_page" and html.strip():
        return clean_text(soup.get_text("\n", strip=True)), None

    pdf_link = None
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if ".pdf" in href.casefold():
            pdf_link = urljoin(notice.get("url") or "", href)
            break

    notice_url = notice.get("url") or ""
    if pdf_link is None and ".pdf" in notice_url.casefold():
        pdf_link = notice_url

    html_text = soup.get_text("\n", strip=True)

    if pdf_link:
        return "", pdf_link

    if notice_url and len(html_text) >= 160 and not _is_api_summary(html_text):
        return clean_text(html_text), None

    # API htmlContent can be a short generated teaser. Prefer the official
    # notice body and its PDF attachment whenever that teaser points students
    # elsewhere for the actual details. The teaser is never used as the notice
    # text when the official page cannot be read (that would replace real text).
    if notice_url:
        try:
            response = safe_get(notice_url, allowed_content_types=HTML_TYPES, max_bytes=MAX_TEXT_BYTES,
                                deadline_seconds=FETCH_DEADLINE_SECONDS)
            page = BeautifulSoup(response.text, "html.parser")
            editor = page.select_one(".ql-editor")
            if editor:
                for anchor in editor.select("a[href]"):
                    href = anchor.get("href", "").strip()
                    if ".pdf" in href.casefold():
                        return "", urljoin(response.url, href)
                official_text = editor.get_text("\n", strip=True)
                if _is_link_instructions(official_text):
                    return "", None
                if official_text:
                    return clean_text(official_text), None
        except HostNotAllowedError as error:
            raise OfficialPageNotAllowed(str(error)) from None
        except FetchError as error:
            raise OfficialPageUnavailable(str(error)) from None
        raise OfficialPageUnavailable("official page has no readable notice body")

    return html_text, pdf_link


def _is_api_summary(text: str) -> bool:
    lowered = text.casefold()
    return any(
        phrase in lowered
        for phrase in (
            "check the erp noticeboard",
            "check the erp notice",
            "check erp for",
            "refer to the complete",
            "refer to the erp notice",
            "refer to erp for",
            "refer to the complete notice",
            "read the complete notice",
            "for full details",
            "for all details and instructions",
            "for further details",
            "full notice on erp",
            "essential document is now available for review",
            "this schedule is for",
            "has been issued",
        )
    )


def _is_link_instructions(text: str) -> bool:
    lowered = text.casefold()
    return "click on the link" in lowered or (
        "notice link" in lowered and ".pdf" in lowered
    )


def _extract_pdf(
    pdf_url: str,
    *,
    extra_allowed_hosts: tuple[str, ...] = (),
    restrict_to_hosts: tuple[str, ...] = (),
) -> tuple[str, str]:
    response = safe_get(pdf_url, allowed_content_types=PDF_TYPES, max_bytes=MAX_PDF_BYTES,
                        deadline_seconds=FETCH_DEADLINE_SECONDS,
                        extra_allowed_hosts=extra_allowed_hosts,
                        restrict_to_hosts=restrict_to_hosts)
    if b"%PDF" not in response.content[:1024]:
        raise FetchError("file is not a PDF")
    with pdfplumber.open(BytesIO(response.content)) as pdf:
        pages = [(page.extract_text() or "") for page in pdf.pages[:MAX_PDF_PAGES]]
    text = clean_text("\n".join(pages), page_texts=pages)[:MAX_TEXT_CHARS]
    return text, "extracted" if text else "needs_ocr"


def extract_metadata(notice: dict, text: str) -> dict:
    """Keep supplied values and infer only missing notice metadata."""
    source_metadata = notice.get("source") or {}
    metadata = {
        "date": notice.get("date"),
        "category": notice.get("category") or _infer_category(notice.get("title", ""), text),
        "department": notice.get("department"),
        "semester": notice.get("semester"),
        "deadline": notice.get("deadline"),
        "deadline_source_sentence": notice.get("deadline_source_sentence"),
        "required_action": notice.get("required_action"),
        "source_page_url": source_metadata.get("source_page_url"),
        "pdf_url": notice.get("pdf_url") or source_metadata.get("pdf_url"),
        "fetched_at": notice.get("fetched_at") or source_metadata.get("fetched_at"),
        "indexed_at": source_metadata.get("indexed_at"),
        "publication_date": notice.get("published_at") or notice.get("publication_date"),
    }
    source = "\n".join(value for value in (notice.get("title", ""), text) if value)
    if (
        source_metadata.get("origin") == "gndec_official_page"
        and not metadata["publication_date"]
    ):
        publication_match = OFFICIAL_PUBLICATION_DATE_PATTERN.search(source)
        if publication_match:
            metadata["publication_date"] = publication_match.group("date")
            metadata["date"] = metadata["date"] or metadata["publication_date"]
    calendar_metadata = _academic_calendar_metadata(notice.get("title", ""), text)
    metadata.update(calendar_metadata)
    if calendar_metadata.get("academic_session"):
        metadata["semester"] = calendar_metadata["academic_session"]
    sentences = [
        line.strip()
        for line in re.split(r"(?<=[!?])\s+|(?<!\d)\.(?!\d)\s+|\n+", source)
        if line.strip()
    ]

    if not metadata["deadline"]:
        for sentence in sentences:
            if DEADLINE_CUE.search(sentence):
                matches = list(DATE_PATTERN.finditer(sentence))
                if matches:
                    cue = DEADLINE_CUE.search(sentence)
                    dates_after_cue = [match for match in matches if match.start() >= cue.end()]
                    match = dates_after_cue[0] if dates_after_cue else matches[-1]
                    metadata["deadline"] = match.group(0)
                    metadata["deadline_source_sentence"] = sentence
                    break
    if not metadata["deadline"] and re.search(r"\b(?:submit|submission)\b", source, re.IGNORECASE):
        for line in text.splitlines():
            matches = list(DATE_PATTERN.finditer(line))
            if len(matches) >= 2 and re.search(r"\bto\b|[-–—]", line, re.IGNORECASE):
                metadata["deadline"] = matches[-1].group(0)
                metadata["deadline_source_sentence"] = line.strip()
                break

    if not metadata["semester"]:
        match = SEMESTER_PATTERN.search(source)
        if match:
            metadata["semester"] = re.sub(r"\s+", " ", match.group(0)).strip()

    if not metadata["department"]:
        if "concerned department" not in source.casefold():
            for match in DEPARTMENT_PATTERN.finditer(source):
                department = re.sub(r"\s+", " ", match.group(0)).strip()
                if not re.search(r"\b(?:schedule|submission|submitted)\b", department, re.IGNORECASE):
                    metadata["department"] = department
                    break

    if not metadata["required_action"]:
        for sentence in sentences:
            match = ACTION_PATTERN.search(sentence) or STUDENT_ACTION_PATTERN.search(sentence)
            if match:
                action = re.sub(r"\s+", " ", match.group(0)).strip()
                action = re.sub(r"^\d+[.)]\s*", "", action)
                action = re.sub(r"\s+\d{1,2}$", "", action)
                metadata["required_action"] = action
                break

    return metadata


def _academic_calendar_metadata(title: str, text: str) -> dict:
    """Extract session and dated calendar events only from an academic calendar."""
    source = f"{title}\n{text}"
    if not re.search(r"\bacademic\s+calendar\b", source, re.IGNORECASE):
        return {}

    session_match = ACADEMIC_SESSION_PATTERN.search(source)
    if not session_match:
        return {}

    start_month, end_month, session_year = session_match.groups()
    expected_end = "jun" if start_month.casefold().startswith("jan") else "dec"
    if not end_month.casefold().startswith(expected_end):
        return {}
    session = (
        "Jan-June" if start_month.casefold().startswith("jan")
        else "July-December"
    )
    metadata = {
        "academic_session": f"{session} {session_year}",
        # Preserve only the year explicitly named by the session; do not infer
        # a multi-year academic-year range from a January-June session.
        "academic_year": session_year,
        "calendar_events": [],
    }

    start_event = re.search(r"\bstart\s+of\s+semester\b", text, re.IGNORECASE)
    if start_event:
        nearby_text = text[start_event.end() : start_event.end() + 180]
        date_match = CALENDAR_EVENT_DATE_PATTERN.search(nearby_text)
        if date_match:
            try:
                day = int(date_match.group("day"))
                month = datetime.strptime(date_match.group("month"), "%B").month
            except ValueError:
                try:
                    day = int(date_match.group("day"))
                    month = datetime.strptime(date_match.group("month"), "%b").month
                except ValueError:
                    month = 0
            if month:
                try:
                    event_date = datetime(
                        int(date_match.group("year")), month, day
                    ).date().isoformat()
                except ValueError:
                    event_date = None
                if event_date:
                    metadata["calendar_events"].append(
                        {"event": "Start of Semester", "event_date": event_date}
                    )
    return metadata


def _infer_category(title: str, text: str) -> str | None:
    """Infer a broad category when the source record does not supply one."""
    def match_category(value: str) -> str | None:
        source = value.casefold().replace("_", " ")
        if re.search(r"\bacademic\s+calendar\b", source):
            return "Academics"
        if re.search(r"\b(?:examinations?|exams?|results?|date sheet|centres?|centers?)\b", source):
            return "Examinations"
        if re.search(r"\b(?:readmission|struck[ -]?off)\b", source):
            return "Student Affairs"
        if re.search(r"\b(?:admissions?|admitted|original documents|id cards?)\b", source):
            return "Admissions"
        if re.search(r"\b(?:open electives?|electives?|semester|classes|progress presentation|detention|registration|course)\b", source):
            return "Academics"
        return None

    return match_category(title) or match_category(text)


def _valid_notice_date(value: str | None) -> bool:
    if not value:
        return False
    for date_format in (
        "%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
        "%d.%m.%Y", "%d-%m-%Y", "%d %B %Y", "%d %b %Y",
        "%d/%m/%y", "%m/%d/%y", "%d.%m.%y", "%d-%m-%y",
    ):
        try:
            datetime.strptime(value.strip(), date_format)
            return True
        except ValueError:
            continue
    return False


def validate_notice(notice: dict) -> dict:
    """Flag incomplete or inconsistent records and score their evidence quality."""
    metadata = notice.get("metadata") or {}
    source = notice.get("source") or {}
    flags: list[str] = []
    score = 0.0

    if notice.get("title", "").strip():
        score += 0.15
    else:
        flags.append("missing_title")

    notice_date = metadata.get("date") or notice.get("date")
    if _valid_notice_date(notice_date):
        score += 0.20
    else:
        flags.append("missing_or_invalid_date")

    if notice.get("text", "").strip():
        score += 0.20
    else:
        flags.append("missing_text")

    if source.get("official_notice_url"):
        score += 0.16
    else:
        flags.append("missing_official_notice_url")

    if source.get("api_url") or source.get("origin") == "gndec_official_page":
        score += 0.04
    else:
        flags.append("missing_api_url")

    fetched_at = source.get("fetched_at")
    try:
        parsed_fetched_at = datetime.fromisoformat(fetched_at) if fetched_at else None
        if parsed_fetched_at and parsed_fetched_at.tzinfo:
            score += 0.04
        else:
            flags.append("missing_or_invalid_fetched_at")
    except (TypeError, ValueError):
        flags.append("missing_or_invalid_fetched_at")

    expected_hash = hashlib.sha256(notice.get("text", "").encode("utf-8")).hexdigest()
    if notice.get("content_hash") == expected_hash:
        score += 0.15
    else:
        flags.append("missing_or_mismatched_content_hash")

    if metadata.get("category"):
        score += 0.06
    else:
        flags.append("missing_category")

    deadline = metadata.get("deadline")
    if deadline and not metadata.get("deadline_source_sentence"):
        flags.append("deadline_missing_source_sentence")
        score = max(0.0, score - 0.15)
    elif deadline and metadata["deadline"] not in metadata["deadline_source_sentence"]:
        flags.append("deadline_not_found_in_source_sentence")
        score = max(0.0, score - 0.15)
    elif deadline:
        deadline_date = _parse_notice_date(deadline)
        published_date = _parse_notice_date(notice_date)
        if deadline_date and published_date and deadline_date.date() < published_date.date():
            flags.append("deadline_precedes_notice_date")
            score = max(0.0, score - 0.15)

    notice["review_flags"] = flags
    notice["review_status"] = "needs_review" if flags else "ok"
    notice["extraction_confidence"] = round(max(0.0, min(1.0, score)), 2)
    return notice


def _topic_tokens(title: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", title.casefold())
        if len(token) > 2 and token not in TOPIC_STOPWORDS
    }


def _notice_period_key(notice: dict) -> str | None:
    metadata = notice.get("metadata") or {}
    value = metadata.get("semester")
    if not value:
        source = "\n".join((notice.get("title") or "", notice.get("text") or ""))
        match = SEMESTER_PATTERN.search(source)
        value = match.group(0) if match else None
    if not value:
        return None

    month_aliases = {
        "january": "jan", "february": "feb", "march": "mar", "april": "apr",
        "may": "may", "june": "jun", "july": "jul", "august": "aug",
        "september": "sep", "october": "oct", "november": "nov", "december": "dec",
    }
    tokens = re.findall(r"[a-z]+|\d+", str(value).casefold())
    return " ".join(month_aliases.get(token, token) for token in tokens)


def link_notice_versions(notices: list[dict]) -> list[dict]:
    """Link only evidenced replacements; flag similar, unresolved notice pairs."""
    for notice in notices:
        notice["supersedes_id"] = None
        notice["superseded_by"] = None
        notice["version_status"] = "no_match"

    ambiguous_pairs: list[tuple[dict, dict]] = []
    for index, first in enumerate(notices):
        first_tokens = _topic_tokens(first.get("title", ""))
        for second in notices[index + 1 :]:
            second_tokens = _topic_tokens(second.get("title", ""))
            shared = first_tokens & second_tokens
            union = first_tokens | second_tokens
            topic_match = len(shared) >= 2 and bool(union) and len(shared) / len(union) >= 0.18
            if not topic_match:
                continue
            first_period = _notice_period_key(first)
            second_period = _notice_period_key(second)
            if first_period and second_period and first_period != second_period:
                continue

            first_meta = first.get("metadata") or {}
            second_meta = second.get("metadata") or {}
            same_category_and_department = (
                first_meta.get("category")
                and second_meta.get("category")
                and first_meta.get("category") == second_meta.get("category")
                and first_meta.get("department")
                and second_meta.get("department")
                and first_meta.get("department") == second_meta.get("department")
            )
            replacement_evidence = bool(
                REPLACEMENT_CUE.search(first.get("title", "") + "\n" + first.get("text", ""))
            ) or bool(REPLACEMENT_CUE.search(second.get("title", "") + "\n" + second.get("text", "")))

            # Similar titles alone are common for separate notices (for example,
            # different students' presentations or different examination groups).
            # Consider them version candidates only with explicit update language,
            # or when category and department already establish the shared scope.
            if not replacement_evidence and not same_category_and_department:
                continue

            if replacement_evidence and same_category_and_department:
                first_date = first_meta.get("date") or first.get("date")
                second_date = second_meta.get("date") or second.get("date")
                first_parsed = _parse_notice_date(first_date)
                second_parsed = _parse_notice_date(second_date)
                if first_parsed and second_parsed and first_parsed != second_parsed:
                    older, newer = (first, second) if first_parsed < second_parsed else (second, first)
                    newer["supersedes_id"] = older.get("_id")
                    older["superseded_by"] = newer.get("_id")
                    older["version_status"] = "superseded"
                    newer["version_status"] = "supersedes"
                    continue

            ambiguous_pairs.append((first, second))

    for first, second in ambiguous_pairs:
        for notice, other in ((first, second), (second, first)):
            notice["version_status"] = "needs_review"
            notice.setdefault("version_review_candidates", []).append(other.get("_id"))
            flags = notice.setdefault("review_flags", [])
            if "version_relationship_ambiguous" not in flags:
                flags.append("version_relationship_ambiguous")
            notice["review_status"] = "needs_review"
            notice["extraction_confidence"] = round(
                max(0.0, notice.get("extraction_confidence", 0.0) - 0.10), 2
            )

    return notices


def add_ingestion_status(notice: dict) -> dict:
    """Record whether usable notice text was produced, with a failure reason."""
    if notice.get("extraction_status") in {"text_available", "extracted"} and notice.get("text", "").strip():
        notice["ingestion_status"] = "success"
        notice.pop("ingestion_failure_reason", None)
        return notice

    status = notice.get("extraction_status")
    if status == "needs_ocr":
        reason = "PDF has no extractable text; OCR is required."
    elif status == "official_page_not_allowed":
        reason = "The notice text is only on a host that is not allowed (SAFE_FETCH_ALLOWED_HOSTS); only the notices API is contacted."
    elif status == "official_page_unreachable":
        reason = "Official notice page could not be read; the API teaser text was not used."
    elif status == "pdf_error":
        error = notice.get("extraction_error", "unknown PDF extraction error")
        reason = f"PDF extraction failed: {error}"
    elif status == "no_text_or_pdf":
        reason = "Notice has no text and no direct PDF link."
    else:
        reason = "No usable notice text was produced."

    notice["ingestion_status"] = "failed"
    notice["ingestion_failure_reason"] = reason
    return notice


def _parse_notice_date(value: str | None) -> datetime | None:
    if not value:
        return None
    for date_format in (
        "%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y",
        "%d.%m.%Y", "%d-%m-%Y", "%d/%m/%y", "%m/%d/%y", "%d.%m.%y", "%d-%m-%y",
    ):
        try:
            return datetime.strptime(value.strip(), date_format)
        except ValueError:
            continue
    return None


def process_notices(notices: list[dict]) -> list[dict]:
    """Process a batch independently so one malformed notice cannot stop it."""
    extracted = []
    for notice in notices:
        try:
            result = extract_notice_text(notice)
        except Exception as error:
            result = dict(notice)
            pdf_url = None
            if not isinstance(error, OfficialPageUnavailable):  # do not fetch the failing page again
                try:
                    _, pdf_url = _text_and_pdf_link(notice)
                except Exception:
                    pdf_url = None
            result["pdf_url"] = pdf_url
            result["text"] = ""
            if isinstance(error, OfficialPageNotAllowed):
                result["extraction_status"] = "official_page_not_allowed"
            elif isinstance(error, OfficialPageUnavailable):
                result["extraction_status"] = "official_page_unreachable"
            else:
                result["extraction_status"] = "pdf_error"
            result["content_hash"] = hashlib.sha256(b"").hexdigest()
            result["metadata"] = extract_metadata(notice, "")
            result["extraction_error"] = str(error)
            result = validate_notice(result)
        extracted.append(add_ingestion_status(result))

    return link_notice_versions(extracted)


def extract_notice_text(notice: dict) -> dict:
    """Return a copy with cleaned text, extraction status, and PDF provenance."""
    result = dict(notice)
    existing_text, pdf_url = _text_and_pdf_link(notice)

    if existing_text.strip():
        result["text"] = clean_text(existing_text)
        result["extraction_status"] = "text_available"
        result["content_hash"] = hashlib.sha256(result["text"].encode("utf-8")).hexdigest()
        result["metadata"] = extract_metadata(notice, result["text"])
        return validate_notice(result)

    if not pdf_url:
        result["text"] = ""
        result["extraction_status"] = "no_text_or_pdf"
        result["content_hash"] = hashlib.sha256(b"").hexdigest()
        result["metadata"] = extract_metadata(notice, "")
        return validate_notice(result)

    result["pdf_url"] = pdf_url
    if (notice.get("source") or {}).get("origin") == "gndec_official_page":
        result["text"], result["extraction_status"] = _extract_pdf(
            pdf_url,
            extra_allowed_hosts=("gndec.ac.in",),
            restrict_to_hosts=("gndec.ac.in",),
        )
    else:
        result["text"], result["extraction_status"] = _extract_pdf(pdf_url)
    result["content_hash"] = hashlib.sha256(result["text"].encode("utf-8")).hexdigest()
    result["metadata"] = extract_metadata(notice, result["text"])
    return validate_notice(result)


def main() -> None:
    notices = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    extracted = process_notices(notices)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(extracted, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    counts = Counter(item["extraction_status"] for item in extracted)
    print(f"Saved {len(extracted)} notices to {OUTPUT_PATH}")
    print("Statuses: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))


if __name__ == "__main__":
    main()
