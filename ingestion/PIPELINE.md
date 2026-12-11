# CascadeIQ ingestion pipeline

Repository settings: add `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` as Actions secrets. `NOTICES_API_URL` is optional and defaults to `https://infocascade-database.onrender.com/api/notices`; set it as an Actions variable to override the default. The workflow maps these only into its run step.

The workflow runs automatically every day at 00:17 UTC (05:47 IST), using full mode with writes enabled. Its scheduled run does not require an `INGEST_ENABLED` repository variable. Manual `workflow_dispatch` runs also default to full mode with writes enabled; the mode and dry-run inputs remain available for intentional overrides.

The pipeline exits with code `2` when ingestion completes with warnings; the workflow marks that run complete with a warning annotation and uploads the summary. Exit code `1` remains a hard failure. Failed notice summaries contain only notice IDs and safe failure codes, not notice text or exception details.

To run manually, open **Actions → CascadeIQ ingestion → Run workflow** and review the mode and dry-run inputs before starting; the defaults are full mode and writes enabled. The pipeline summary JSON is uploaded as a seven day artifact; the step summary contains counts and review reason codes by notice ID. Warnings explain an incomplete fetch or a skipped full mode withdrawal (fetch incomplete, threshold exceeded, or missing `withdrawn` column).

For local dry run, set the three values in the process environment or in `backend/.env`. Include `SAFE_FETCH_ALLOWED_HOSTS=gndec.ac.in` when retrieving the curated calendar PDFs, then run from the repository root:

```powershell
python .\ingestion\run_pipeline.py --mode incremental --dry-run
```

The scheduled job needs the `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` Actions secrets. GitHub may disable scheduled workflows in public repositories after 60 days without repository activity; re-enable the workflow in Actions if that happens. The API warm-up and source text extraction need network access when run outside this offline development sandbox.

The minimum notice text length is configurable with `MIN_NOTICE_TEXT_LENGTH` (default `40`).

Successfully embedded chunk rows include `embedding_status="succeeded"` and
`embedding_error=null`, matching the targeted chunk backfill writer. Supabase
HTTP failures log only the status and PostgREST error code, not credentials or
response bodies.

## Official academic calendars

`academic_calendars.json` is a small allowlisted set of official GNDEC PDF
sources. The regular ingestion run fetches and processes these records alongside
the notices API; they use the same PDF size/type checks, review gate, chunker,
and Supabase indexing path. Keep each entry's publication date and source URL
verified against the linked official PDF.

Calendar extraction records the named session in the existing `semester` field,
the year stated by the session (without inferring a multi-year range), and
recognized event/date pairs. A source-derived metadata line is stored with the
PDF text so the year and event are available to both full-text and embedding
search without a database schema change. Queries naming a Jan-June or
July-December session also use an exact session filter. Retrieval does not apply
a publication-age cutoff: an older calendar remains eligible for its named
session unless it is superseded or withdrawn.

The golden set includes verified Jan-June 2025 and Jan-June 2026 start-date
checks; these facts were confirmed from the official PDF URLs in each case.
Golden cases not marked `verified: true` remain drafts.

## Fetch safety (all notice fetches go through `ingestion/safe_fetch.py`)

- https only, no credentials in URLs, standard port. **Notices come only from the host of `NOTICES_API_URL`** (default `infocascade-database.onrender.com`); no other host is contacted unless you list it in `SAFE_FETCH_ALLOWED_HOSTS` (comma separated, exact or subdomain match, for example `gndec.ac.in`). A blocked host is refused before any DNS lookup or connection. Note: the notices API carries only short summaries; the full notice text and PDFs are on the college site, so with the default a notice whose text is not in the API fails as `official_page_not_allowed` and nothing is written (the run exits 1 with a hint). The review gate's `ALLOWED_SOURCE_DOMAINS` (`gndec.ac.in`) only checks the link shown to students; it contacts nothing.
- Every address the host resolves to must be public (private, loopback, link-local, multicast and reserved ranges are refused), re-checked on every redirect. At most 5 redirects, never https to http.
- Body caps: 25 MB for PDFs, 5 MB for HTML and JSON (decoded bytes). Content types allowed: `application/pdf`, `text/html`, `application/json`. A PDF served with another type is refused. PDFs are capped at 100 pages and 500000 characters.
- Errors never contain URLs, query strings or keys.
- If the official notice page cannot be read, the notice is marked failed (`official_page_unreachable`) and the API teaser text is never stored instead. If more than 20 percent of notices fail, the run exits 1.
- Warm-up of the notices API: 10 s connect timeout, 90 s read timeout, at most 4 attempts with exponential backoff, one overall deadline `WARMUP_DEADLINE_SECONDS` (default 240).

## Review gate and restricted notices

Notices that fail the gate stay `needs_review` and are never chunked or searched. Approval is always a manual decision (see `qa/review_queue.md` for the current list). Notices whose title or category matches `RESTRICTED_NOTICE_PATTERNS` (default `struck off,list of oe,readmission`) are shown to the model only as a privacy summary with the source link, even after approval.

Version matching ignores notices with different parsed semester periods. A generic deadline extension is not treated as evidence that another notice replaces it.

## Backfilling chunks for named notices

After you approve notices, index only those (nothing else is touched):

```powershell
python -m ingestion.chunk_notices --ids <id1>,<id2> --dry-run   # shows what would be written
python -m ingestion.chunk_notices --ids <id1>,<id2>             # writes chunks and embeddings
```

Then bump the knowledge-base version once with `SELECT public.bump_kb_version();` so cached answers refresh.

## Settings (names; defaults in `.env.example`)

`NOTICES_API_URL`, `SAFE_FETCH_ALLOWED_HOSTS`, `ALLOWED_SOURCE_DOMAINS`, `MIN_NOTICE_TEXT_LENGTH`, `WARMUP_DEADLINE_SECONDS`, `RESTRICTED_NOTICE_PATTERNS`, `EMBEDDING_ALLOW_DOWNLOAD`.
