"""Load enriched notice JSON files into Supabase, ignoring known content hashes."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from bs4 import BeautifulSoup
from ingestion.cache_store import invalidate_notice_cache


DATA_DIR = Path(__file__).parent / "data"
load_dotenv(Path(__file__).resolve().parent.parent / ".env")
BATCH_SIZE = 100
PAGE_SIZE = 1000
REQUEST_TIMEOUT_SECONDS = 30


def _notice_row(notice: dict[str, Any]) -> dict[str, Any] | None:
    """Map the extraction JSON shape to the public.notices table columns."""
    content_hash = notice.get("content_hash")
    if not isinstance(content_hash, str) or not content_hash.strip():
        return None

    metadata = notice.get("metadata") or {}
    source = notice.get("source") or {}
    notice_id = notice.get("notice_id", notice.get("_id"))
    if notice_id is None:
        raise ValueError(f"Notice with content_hash {content_hash!r} has no notice_id or _id")

    text = notice.get("text")
    is_infocascade_record = bool(source.get("api_url")) or str(
        notice.get("url") or source.get("official_notice_url") or ""
    ).startswith("https://erp.gndec.ac.in/noticeboard/")
    source_context = "" if is_infocascade_record else _calendar_search_context(metadata)
    notification_context = _infocascade_notification_context(notice)
    contexts = [value for value in (notification_context, source_context) if value]
    if is_infocascade_record:
        # The InfoCascade card excerpt is the only answer evidence in this flow;
        # ignore OCR text copied from linked external PDFs/pages.
        text = notification_context
    elif contexts:
        text = "\n\n".join(contexts + ([text] if isinstance(text, str) and text.strip() else []))

    row = {
        "notice_id": str(notice_id),
        "title": notice.get("title") or "Untitled notice",
        "source_url": source.get("official_notice_url") or notice.get("source_url") or notice.get("url"),
        # For InfoCascade records, only the feed's publication field is a
        # publication date; OCR metadata may be an event/deadline instead.
        "published_at": (
            notice.get("published_at") or notice.get("date")
            or (None if is_infocascade_record else metadata.get("date"))
        ),
        "category": notice.get("category") if is_infocascade_record else notice.get("category", metadata.get("category")),
        "department": notice.get("department") if is_infocascade_record else notice.get("department", metadata.get("department")),
        "semester": notice.get("semester") if is_infocascade_record else notice.get("semester", metadata.get("semester")),
        "deadline": notice.get("deadline") if is_infocascade_record else notice.get("deadline", metadata.get("deadline")),
        "required_action": notice.get("required_action") if is_infocascade_record else notice.get("required_action", metadata.get("required_action")),
        "content_hash": content_hash,
        "fetched_at": notice.get("fetched_at") or source.get("fetched_at"),
        "review_status": notice.get("review_status") or "needs_review",
        "extraction_confidence": notice.get("extraction_confidence"),
        "supersedes_id": notice.get("supersedes_id"),
        "superseded_by": notice.get("superseded_by") or None,
        "text": text,
    }
    if row["fetched_at"] is None:
        del row["fetched_at"]  # Let the database's now() default apply.
    return row


def _infocascade_notification_context(notice: dict[str, Any]) -> str:
    """Preserve searchable fields that exist on the InfoCascade feed record."""
    source = notice.get("source") or {}
    if not source.get("api_url") and not (notice.get("url") or (notice.get("source") or {}).get("official_notice_url") or "").startswith(
        "https://erp.gndec.ac.in/noticeboard/"
    ):
        return ""
    parts = ["InfoCascade notification record"]
    title = notice.get("title")
    if isinstance(title, str) and title.strip():
        parts.append(f"InfoCascade title: {title.strip()}")
    publisher = notice.get("publisher") or notice.get("author")
    if isinstance(publisher, str) and publisher.strip():
        parts.append(f"InfoCascade publisher: {publisher.strip()}")
    published = notice.get("published_at") or notice.get("date")
    if isinstance(published, str) and published.strip():
        parts.append(f"InfoCascade publication date: {published.strip()}")
    excerpt = notice.get("htmlContent")
    if isinstance(excerpt, str) and excerpt.strip():
        excerpt_text = BeautifulSoup(excerpt, "html.parser").get_text(" ", strip=True)
        if excerpt_text:
            parts.append(f"InfoCascade visible notification excerpt: {excerpt_text}")
    return "\n".join(parts)


def _calendar_search_context(metadata: dict[str, Any]) -> str:
    """Keep official GNDEC provenance and calendar facts searchable without schema changes."""
    session = metadata.get("academic_session")
    academic_year = metadata.get("academic_year")
    events = metadata.get("calendar_events")
    details = []
    for label, key in (
        ("Official source page", "source_page_url"),
        ("Official PDF", "pdf_url"),
        ("Source fetched at", "fetched_at"),
        ("Source indexed at", "indexed_at"),
        ("Publication or revision date", "publication_date"),
    ):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            details.append(f"{label}: {value.strip()}")
    if session:
        details.append(f"Academic session: {session}")
    if academic_year:
        details.append(f"Academic year/session year stated by source: {academic_year}")
    if isinstance(events, list):
        for event in events:
            if not isinstance(event, dict):
                continue
            name, value = event.get("event"), event.get("event_date")
            if not name or not isinstance(value, str):
                continue
            try:
                rendered_date = datetime.fromisoformat(value).strftime("%d %B %Y")
            except ValueError:
                continue
            details.append(f"Event: {name}; event date: {rendered_date}")
    return "Official GNDEC source metadata: " + "; ".join(details) + "." if details else ""


def read_notice_rows(data_dir: Path = DATA_DIR) -> tuple[list[dict[str, Any]], int, int]:
    """Read notices*.json, dropping unhashed raw records and duplicate input hashes."""
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    ignored_unhashed = 0
    ignored_duplicate_files = 0

    for path in sorted(data_dir.glob("notices*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected a JSON array in {path}")
        for notice in payload:
            if not isinstance(notice, dict):
                raise ValueError(f"Expected notice objects in {path}")
            row = _notice_row(notice)
            if row is None:
                ignored_unhashed += 1
                continue
            if row["content_hash"] in seen_hashes:
                ignored_duplicate_files += 1
                continue
            seen_hashes.add(row["content_hash"])
            rows.append(row)

    if not rows:
        raise ValueError(f"No notices with content_hash found in {data_dir}")
    return rows, ignored_unhashed, ignored_duplicate_files


def notices_missing_published_at(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Return identifiers and titles for rows without an explicit publication date."""
    return [
        {"notice_id": str(row.get("notice_id") or "unknown"), "title": str(row.get("title") or "Untitled notice")}
        for row in rows
        if not str(row.get("published_at") or "").strip()
    ]


def _fetch_existing_notices(
    session: requests.Session, endpoint: str, headers: dict[str, str]
) -> tuple[dict[str, str], set[str]]:
    """Return current hashes keyed by notice ID and all hashes already stored."""
    by_id: dict[str, str] = {}
    hashes: set[str] = set()
    offset = 0
    while True:
        response = session.get(
            endpoint,
            params={
                "select": "notice_id,content_hash",
                "order": "notice_id.asc",
                "limit": PAGE_SIZE,
                "offset": offset,
            },
            headers=headers,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        page = response.json()
        for existing in page:
            by_id[existing["notice_id"]] = existing["content_hash"]
            hashes.add(existing["content_hash"])
        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE
    return by_id, hashes


def load_notices() -> tuple[int, int, int, int]:
    """Skip known hashes, update changed notice IDs, and insert new notices."""
    project_url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    service_role_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not project_url or not service_role_key:
        raise RuntimeError(
            "Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in the process environment. "
            "Do not commit the service role key to the repository."
        )

    rows, ignored_unhashed, ignored_duplicate_files = read_notice_rows()
    missing_publication_dates = notices_missing_published_at(rows)
    if missing_publication_dates:
        print("Notices missing published_at (no dates inferred):")
        for notice in missing_publication_dates:
            print(f"- {notice['notice_id']}: {notice['title']}")
    else:
        print("All loaded notices have published_at.")
    endpoint = f"{project_url}/rest/v1/notices"
    headers = {
        "apikey": service_role_key,
        "Authorization": f"Bearer {service_role_key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=ignore-duplicates,return=representation",
    }

    inserted = updated = skipped_existing = 0
    changed_notice_ids: set[str] = set()
    insert_rows: list[dict[str, Any]] = []
    with requests.Session() as session:
        existing_by_id, existing_hashes = _fetch_existing_notices(session, endpoint, headers)
        for row in rows:
            notice_id = row["notice_id"]
            content_hash = row["content_hash"]
            current_hash = existing_by_id.get(notice_id)

            if content_hash in existing_hashes:
                skipped_existing += 1
                continue

            if current_hash is not None:
                # Keep the operator's review decision when refreshing changed notice content.
                update_row = {key: value for key, value in row.items() if key != "review_status"}
                response = session.patch(
                    endpoint,
                    params={"notice_id": f"eq.{notice_id}"},
                    headers={**headers, "Prefer": "return=minimal"},
                    json=update_row,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                existing_hashes.discard(current_hash)
                existing_hashes.add(content_hash)
                existing_by_id[notice_id] = content_hash
                updated += 1
                changed_notice_ids.add(notice_id)
            else:
                insert_rows.append(row)

        for start in range(0, len(insert_rows), BATCH_SIZE):
            response = session.post(
                endpoint,
                params={"on_conflict": "content_hash"},
                headers=headers,
                json=insert_rows[start : start + BATCH_SIZE],
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            result = response.json()
            inserted += len(result) if isinstance(result, list) else 0
            if isinstance(result, list):
                changed_notice_ids.update(str(item["notice_id"]) for item in result if item.get("notice_id"))

    skipped_existing += len(insert_rows) - inserted
    if changed_notice_ids:
        invalidate_notice_cache(changed_notice_ids)
    print(f"Inserted {inserted} notices")
    print(f"Updated {updated} notices with changed content_hash")
    print(f"Skipped {skipped_existing} notices with an existing content_hash")
    print(f"Ignored {ignored_unhashed} raw notices without content_hash")
    print(f"Ignored {ignored_duplicate_files} duplicate hashes across JSON files")
    return inserted, updated, skipped_existing, ignored_unhashed


if __name__ == "__main__":
    load_notices()
