"""Discover official GNDEC calendar and holiday sources for ingestion."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from ingestion.safe_fetch import FetchError, HTML_TYPES, MAX_TEXT_BYTES, safe_get


ACADEMIC_CALENDAR_URL = "https://www.gndec.ac.in/?q=node/23"
HOLIDAYS_URL = "https://gndec.ac.in/?q=holidays"
OFFICIAL_HOST = "gndec.ac.in"
MAX_LINKED_DOCUMENTS = 12
MAX_LINKED_NOTICE_PAGES = 4
FETCH_DEADLINE_SECONDS = 90
_CALENDAR_LINK = re.compile(r"\b(?:academic|calendar|semester|session)\b", re.IGNORECASE)
_HOLIDAY_LINK = re.compile(r"\b(?:holiday|holidays|vacation|closure|gazetted|restricted)\b", re.IGNORECASE)
_PUBLICATION_DATE = re.compile(
    r"\b(?:published|publication|revised|revision|issued|dated)\b[^.\n]{0,40}?"
    r"(?P<date>\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+\s+20\d{2}|"
    r"[A-Za-z]+\s+\d{1,2},?\s+20\d{2}|\d{1,2}[./-]\d{1,2}[./-]20\d{2})",
    re.IGNORECASE,
)


def _official_https_url(url: str) -> bool:
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    return (
        parsed.scheme == "https"
        and parsed.username is None
        and parsed.password is None
        and (hostname == OFFICIAL_HOST or hostname.endswith("." + OFFICIAL_HOST))
    )


def _stable_id(kind: str, url: str) -> str:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
    return f"gndec-{kind}-{digest}"


def _page_container(soup: BeautifulSoup):
    for selector in ("main", "article", "#content", ".region-content", ".node__content"):
        container = soup.select_one(selector)
        if container:
            return container
    return soup.body or soup


def _source_record(
    *,
    kind: str,
    title: str,
    url: str,
    source_page_url: str,
    fetched_at: str,
    category: str,
    body_text: str | None = None,
    publication_date: str | None = None,
) -> dict:
    source = {
        "official_notice_url": url,
        "source_page_url": source_page_url,
        "fetched_at": fetched_at,
        "origin": "gndec_official_page",
    }
    record = {
        "_id": _stable_id(kind, url),
        "title": title,
        "category": category,
        "url": url,
        "htmlContent": body_text or "",
        "source": source,
    }
    if publication_date:
        record["date"] = publication_date
        record["published_at"] = publication_date
    if url.casefold().split("?", 1)[0].endswith(".pdf"):
        record["pdf_url"] = url
        record["source"]["pdf_url"] = url
    return record


def _read_page(url: str):
    response = safe_get(
        url,
        allowed_content_types=HTML_TYPES,
        max_bytes=MAX_TEXT_BYTES,
        deadline_seconds=FETCH_DEADLINE_SECONDS,
        extra_allowed_hosts=(OFFICIAL_HOST,),
        restrict_to_hosts=(OFFICIAL_HOST,),
    )
    return BeautifulSoup(response.content, "html.parser"), datetime.now(timezone.utc).isoformat()


def _page_body_text(container) -> str:
    body = BeautifulSoup(str(container), "html.parser")
    for element in body.select("a, script, style, nav, footer, header"):
        element.decompose()
    return body.get_text("\n", strip=True)


def _anchor_candidates(container, base_url: str, *, holidays: bool) -> list[tuple[str, str, str]]:
    candidates = []
    seen: set[str] = set()
    for anchor in container.find_all("a", href=True):
        if anchor.find_parent(["nav", "footer", "header"]):
            continue
        href = urljoin(base_url, anchor["href"].strip())
        if not _official_https_url(href):
            continue
        label = " ".join(anchor.get_text(" ", strip=True).split())
        context = " ".join(
            part for part in (label, anchor.get("title", ""), anchor.parent.get_text(" ", strip=True) if anchor.parent else "")
            if part
        )
        is_pdf = urlparse(href).path.casefold().endswith(".pdf")
        if not is_pdf and (not holidays or not _HOLIDAY_LINK.search(context + " " + href)):
            continue
        if not is_pdf and not holidays:
            continue
        if href in seen:
            continue
        seen.add(href)
        candidates.append((href, label, context))
    return candidates


def _publication_date(text: str) -> str | None:
    match = _PUBLICATION_DATE.search(text)
    return match.group("date") if match else None


def scrape_gndec_sources() -> tuple[list[dict], list[dict[str, str]]]:
    """Fetch the two official pages and discover a bounded set of linked records."""
    records: list[dict] = []
    failures: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for page_url, kind, category, is_holidays in (
        (ACADEMIC_CALENDAR_URL, "calendar", "Academics", False),
        (HOLIDAYS_URL, "holiday", "Holidays", True),
    ):
        try:
            soup, fetched_at = _read_page(page_url)
        except FetchError as error:
            failures.append({
                "source_page": "holidays_page" if is_holidays else "academic_calendar_index",
                "error_type": type(error).__name__,
            })
            continue

        container = _page_container(soup)
        title = f"GNDEC {'holidays' if is_holidays else 'academic calendar'} official page"
        body_text = _page_body_text(container)
        records.append(
            _source_record(
                kind=kind,
                title=title,
                url=page_url,
                source_page_url=page_url,
                fetched_at=fetched_at,
                category=category,
                body_text=body_text,
            )
        )
        seen_urls.add(page_url)
        candidates = _anchor_candidates(container, page_url, holidays=is_holidays)
        linked_page_count = 0
        linked_record_count = 0
        for href, label, context in candidates:
            if linked_record_count >= MAX_LINKED_DOCUMENTS:
                break
            if href in seen_urls:
                continue
            seen_urls.add(href)
            if urlparse(href).path.casefold().endswith(".pdf"):
                document_title = label or (
                    "GNDEC holiday notice" if is_holidays else "GNDEC academic calendar"
                )
                if not is_holidays and not _CALENDAR_LINK.search(document_title + " " + context):
                    document_title = f"Academic calendar: {document_title}"
                records.append(
                    _source_record(
                        kind=kind,
                        title=document_title,
                        url=href,
                        source_page_url=page_url,
                        fetched_at=fetched_at,
                        category=category,
                        publication_date=_publication_date(context),
                    )
                )
                linked_record_count += 1
                continue

            if (
                not is_holidays
                or linked_page_count >= MAX_LINKED_NOTICE_PAGES
                or linked_record_count >= MAX_LINKED_DOCUMENTS
            ):
                continue
            linked_page_count += 1
            try:
                linked_soup, linked_fetched_at = _read_page(href)
            except FetchError as error:
                failures.append({
                    "source_page": "holiday_notice_page",
                    "error_type": type(error).__name__,
                })
                continue
            linked_container = _page_container(linked_soup)
            linked_text = _page_body_text(linked_container)
            linked_title = label or "GNDEC holiday notice"
            records.append(
                _source_record(
                    kind="holiday",
                    title=f"GNDEC holiday notice: {linked_title}",
                    url=href,
                    source_page_url=page_url,
                    fetched_at=linked_fetched_at,
                    category="Holidays",
                    body_text=linked_text,
                    publication_date=_publication_date(linked_text),
                )
            )
            linked_record_count += 1
            for pdf_url, pdf_label, pdf_context in _anchor_candidates(
                linked_container, href, holidays=True
            ):
                if (
                    urlparse(pdf_url).path.casefold().endswith(".pdf")
                    and pdf_url not in seen_urls
                    and linked_record_count < MAX_LINKED_DOCUMENTS
                ):
                    seen_urls.add(pdf_url)
                    records.append(
                        _source_record(
                            kind="holiday",
                            title=pdf_label or linked_title,
                            url=pdf_url,
                            source_page_url=href,
                            fetched_at=linked_fetched_at,
                            category="Holidays",
                            publication_date=_publication_date(pdf_context),
                        )
                    )
                    linked_record_count += 1

    return records, failures
