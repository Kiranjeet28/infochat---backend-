"""Hybrid semantic and keyword retrieval for indexed notice chunks."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from threading import Lock
import time
from typing import Any

import requests
from dotenv import load_dotenv
from ingestion.embedding_config import EMBEDDING_MODEL, create_embedding_model
from ingestion.retrieval_config import (
    RRF_K,
    SIMILARITY_DISTANCE_CUTOFF,
    TOP_K,
)


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

REQUEST_TIMEOUT_SECONDS = 10
RETRIEVAL_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = (0.1, 0.25)
RETRYABLE_HTTP_STATUSES = {408, 425, 429, 500, 502, 503, 504}
RETRIEVAL_TOTAL_TIMEOUT_SECONDS = 20
logger = logging.getLogger(__name__)


class RetrievalServiceUnavailable(RuntimeError):
    """The notice database could not be reached after bounded retries."""

_embedding_model: Any | None = None
_embedding_lock = Lock()
_INSTITUTION_PATTERNS = (
    re.compile(
        r"\bGuru\s+Nanak\s+Dev\s+(?:Engineering|Engg\.?)\s+College"
        r"(?:\s*,?\s*Ludhiana)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![A-Za-z0-9])G\.?\s*N\.?\s*D\.?\s*E\.?\s*C\.?(?![A-Za-z0-9])",
        re.IGNORECASE,
    ),
)
_KEYWORD_FILLER = re.compile(
    r"\b(?:a|an|the|is|are|was|were|has|have|had|do|does|did|will|would|"
    r"when|what|where|which|who|for|to|of|in|on|at|please|tell|show|find|"
    r"give|me|about|start|starts|started|any|all|every|available|list|show|notice|notices|"
    r"notification|notifications|the|this|these|those)\b",
    re.IGNORECASE,
)


def _normalize_keyword_query(question: str) -> str:
    """Normalize institution aliases and exam phrasing for full-text search only."""
    query = question
    query = re.sub(r"\bdatesheet\b", "date sheet", query, flags=re.IGNORECASE)
    query = re.sub(r"\bexam\s+(?:time\s*table|schedule)\b", "date sheet", query, flags=re.IGNORECASE)
    query = re.sub(r"\bopen\s+elective\s*[- ]?II\b", "open elective II", query, flags=re.IGNORECASE)
    query = re.sub(r"\bOE\s*[- ]?II\b|\bOE\b", "open elective II", query, flags=re.IGNORECASE)
    query = re.sub(r"(?<!open )\belective\s*[- ]?II\b", "open elective II", query, flags=re.IGNORECASE)
    query = re.sub(r"\bstruck\s*[- ]\s*off\b", "struck off", query, flags=re.IGNORECASE)
    for pattern in _INSTITUTION_PATTERNS:
        query = pattern.sub(" ", query)
    query = re.sub(r"\bESE\b", "end semester examination", query, flags=re.IGNORECASE)
    query = re.sub(r"\bexams?\b", "examination", query, flags=re.IGNORECASE)
    query = re.sub(r"\bexaminations\b", "examination", query, flags=re.IGNORECASE)
    if not re.search(
        r"\b(?:exam(?:ination)?\s+form|exam(?:ination)?)\s+schedule\b",
        query,
        re.IGNORECASE,
    ):
        query = re.sub(r"\bschedule\b", "date sheet", query, flags=re.IGNORECASE)
    query = _KEYWORD_FILLER.sub(" ", query)
    query = re.sub(r"[^\w\s]", " ", query)
    return re.sub(r"\s+", " ", query).strip()


def initialize_embedding_model() -> Any:
    """Load the local embedding model before the API begins serving requests."""
    global _embedding_model
    if _embedding_model is None:
        try:
            _embedding_model = create_embedding_model()
        except Exception:
            raise RuntimeError(
                "FastEmbed model cache is missing or unusable; restore the configured model "
                "under backend/models_cache before starting the API."
            ) from None
    return _embedding_model


def retrieve(
    question: str,
    department: str | None = None,
    semester: str | None = None,
    *,
    diagnostics: bool = False,
    match_count: int = TOP_K,
    deadline: float | None = None,
) -> list[dict[str, Any]] | str | dict[str, Any]:
    """Return the five best chunks using reciprocal rank fusion.

    Requires ``SUPABASE_URL`` and ``SUPABASE_SERVICE_ROLE_KEY`` in the
    environment (or the repository's local ``.env`` file).
    """
    if not question.strip():
        raise ValueError("question must not be empty")
    if not isinstance(match_count, int) or not 1 <= match_count <= 50:
        raise ValueError("match_count must be between 1 and 50")
    retrieval_started = time.monotonic()
    retrieval_deadline = min(
        deadline if deadline is not None else retrieval_started + RETRIEVAL_TOTAL_TIMEOUT_SECONDS,
        retrieval_started + RETRIEVAL_TOTAL_TIMEOUT_SECONDS,
    )

    project_url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    service_role_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "")
    if not project_url or not service_role_key:
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY.")

    with _embedding_lock:
        query_vector = next(initialize_embedding_model().embed([question])).tolist()
    keyword_query = _normalize_keyword_query(question)

    headers = {
        "apikey": service_role_key,
        "Authorization": f"Bearer {service_role_key}",
        "Content-Type": "application/json",
    }
    with requests.Session() as session:
        similarity_response = _post_rpc_with_retry(
            session,
            f"{project_url}/rest/v1/rpc/search_chunks_similarity",
            headers=headers,
            payload={
                "query_embedding": query_vector,
                "match_count": match_count,
                "filter_department": department,
                "filter_semester": semester,
            },
            deadline=retrieval_deadline,
        )
        similarity_rows = similarity_response.json()

        keyword_response = _post_rpc_with_retry(
            session,
            f"{project_url}/rest/v1/rpc/search_chunks_keyword",
            headers=headers,
            payload={
                "search_query": keyword_query,
                "match_count": match_count,
                "filter_department": department,
                "filter_semester": semester,
            },
            deadline=retrieval_deadline,
        )
        keyword_rows = keyword_response.json()

    best_distance = similarity_rows[0].get("score") if similarity_rows else None
    similarity_distances: dict[Any, float] = {}
    for row in similarity_rows:
        chunk_id = row.get("chunk_id")
        distance = row.get("score")
        if chunk_id is not None and distance is not None:
            similarity_distances[chunk_id] = float(distance)

    fused: dict[str, dict[str, Any]] = {}
    keyword_chunk_ids = {
        row.get("chunk_id") for row in keyword_rows if row.get("chunk_id") is not None
    }
    for search_type, rows in (("similarity", similarity_rows), ("keyword", keyword_rows)):
        seen_chunk_ids: set[Any] = set()
        for rank, row in enumerate(rows, start=1):
            chunk_id = row.get("chunk_id")
            if chunk_id is None or chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)
            item = fused.setdefault(chunk_id, {**row, "rrf_score": 0.0})
            if search_type == "similarity":
                item["similarity_distance"] = row.get("score")
            else:
                item["keyword_score"] = row.get("score")
            item["rrf_score"] += 1.0 / (RRF_K + rank)

    eligible = [
        row for chunk_id, row in fused.items()
        if chunk_id in keyword_chunk_ids
        or similarity_distances.get(chunk_id, float("inf")) < SIMILARITY_DISTANCE_CUTOFF
    ]
    results = sorted(eligible, key=lambda item: item["rrf_score"], reverse=True)[:match_count]
    not_found = not results
    if diagnostics:
        return {
            "results": results,
            "best_distance": best_distance,
            "keyword_found": bool(keyword_rows),
            "not_found": not_found,
        }
    return "not found" if not_found else results


def _post_rpc_with_retry(
    session: requests.Session,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    deadline: float,
) -> requests.Response:
    function = url.rsplit("/", 1)[-1]
    for attempt in range(RETRIEVAL_ATTEMPTS):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.warning(
                "status=notice_db_unavailable function=%s attempts=%d reason=deadline",
                function, attempt,
            )
            raise RetrievalServiceUnavailable(
                "The InfoCascade notification database is temporarily unavailable."
            )
        try:
            response = session.post(
                url, headers=headers, json=payload,
                timeout=min(REQUEST_TIMEOUT_SECONDS, remaining),
            )
        except (requests.Timeout, requests.ConnectionError) as error:
            remaining = deadline - time.monotonic()
            if attempt + 1 == RETRIEVAL_ATTEMPTS or remaining <= RETRY_BACKOFF_SECONDS[attempt]:
                logger.warning(
                    "status=notice_db_unavailable function=%s attempts=%d error_type=%s",
                    function, attempt + 1, type(error).__name__,
                )
                raise RetrievalServiceUnavailable(
                    "The InfoCascade notification database is temporarily unavailable."
                ) from None
            time.sleep(RETRY_BACKOFF_SECONDS[attempt])
            continue

        status_code = getattr(response, "status_code", 200)
        if status_code in RETRYABLE_HTTP_STATUSES:
            remaining = deadline - time.monotonic()
            if attempt + 1 == RETRIEVAL_ATTEMPTS or remaining <= RETRY_BACKOFF_SECONDS[attempt]:
                logger.warning(
                    "status=notice_db_unavailable function=%s attempts=%d http_status=%d",
                    function, attempt + 1, status_code,
                )
                raise RetrievalServiceUnavailable(
                    "The InfoCascade notification database is temporarily unavailable."
                )
            time.sleep(RETRY_BACKOFF_SECONDS[attempt])
            continue
        if status_code >= 400:
            _raise_rpc_error(
                function,
                response,
                set(payload),
            )
        return response

    raise RetrievalServiceUnavailable("The InfoCascade notification database is temporarily unavailable.")


def _raise_rpc_error(function: str, response: requests.Response, parameters: set[str]) -> None:
    """Raise useful PostgREST errors without ever exposing request credentials."""
    try:
        payload = response.json()
        code = payload.get("code") if isinstance(payload, dict) else None
    except ValueError:
        payload, code = None, None
    logger.warning(
        "status=supabase_rpc_error function=%s http_status=%d error_code=%r",
        function,
        response.status_code,
        code,
    )
    if code in {"PGRST202", "PGRST203"}:
        raise RuntimeError(
            f"{code} from {function}; parameter names sent: {', '.join(sorted(parameters))}. "
            f"Exact response: {response.status_code} {response.text}"
        )
    response.raise_for_status()
