"""Fetch paper chunks from academic-paper-system API for evaluation.

Usage:
    # Generic query (baseline)
    python scripts/fetch_papers.py --api-url http://localhost:8020 --out data/chunks.json

    # Per-evaluation-query fetch of real, full chunks (recommended for accurate
    # Recall measurement). Without --snippet-length 0 the API returns only the
    # first 200 characters of each chunk, so the pool is made of fragments.
    python scripts/fetch_papers.py --api-url http://localhost:8020 \
        --gold-set eval/gold_set.json --chunk-mode large --snippet-length 0 \
        --out data/chunks_large_perquery.json
"""

import argparse
import json
import math
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode

from eval.cli_helpers import non_negative_int, positive_int, write_json_or_exit
from eval.evaluate import load_gold

# Shared with nugget_rag.embedder: scheme/netloc validation, a redirect-refusing
# urlopen (see #147 — redirects would forward headers to arbitrary hosts) and the
# retry loop.
from nugget_rag.http_util import (
    READ_ERRORS,
    read_capped,
    request_with_retry,
    urlopen,
    validate_url,
)
from nugget_rag.paper_registry import ARXIV_MAP
from nugget_rag.schema import make_chunk

# Unified timeout constants
_TIMEOUT_PAPERS = 15
# The API's own default; it returns only the first N characters of each chunk (0 = full text).
DEFAULT_SNIPPET_LENGTH = 200
_TIMEOUT_CHUNKS = 30

# Retry policy (exponential backoff, shared with the embedding client via http_util)
_MAX_RETRIES = 3
_RETRY_BACKOFF = 1.0

# Upper bound on one response body (same value and name as nugget_rag.embedder; #305).
# A larger body is a FetchError, not retried.
MAX_RESPONSE_BYTES = 32 * 1024 * 1024

# Everything _urlopen_with_retry can raise that callers convert to FetchError.
_FETCH_ERRORS = (URLError, HTTPError, *READ_ERRORS)


class FetchError(Exception):
    """Raised when an HTTP/network fetch fails."""


def _urlopen_with_retry(
    url: str,
    timeout: int,
    max_retries: int = _MAX_RETRIES,
    retry_backoff: float = _RETRY_BACKOFF,
) -> bytes:
    """Fetch *url* with exponential-backoff retry, returning the response body.

    Retries up to *max_retries* times on URLError, 5xx/408/429 HTTPError, or errors raised
    while reading the body (timeout, connection reset, IncompleteRead) so a single
    transient error does not silently drop a paper. Other 4xx errors are re-raised
    immediately without retrying (permanent failures).

    Raises:
        FetchError: the body is larger than MAX_RESPONSE_BYTES (not retried).
        HTTPError | URLError | TimeoutError | ConnectionError | HTTPException: on non-retryable errors or after retries exhausted.
    """

    def open_and_read() -> bytes:
        with urlopen(url, timeout=timeout) as http_resp:
            raw = read_capped(http_resp, MAX_RESPONSE_BYTES)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise FetchError(f"Response exceeds {MAX_RESPONSE_BYTES} bytes; refusing to parse")
        return raw

    return request_with_retry(open_and_read, max_retries, retry_backoff)


def fetch_papers(api_url: str, limit: int = 100) -> list[dict]:
    validate_url(api_url)
    url = f"{api_url}/papers?{urlencode({'limit': limit, 'sort': 'score'})}"
    try:
        body = _urlopen_with_retry(url, timeout=_TIMEOUT_PAPERS)
    except _FETCH_ERRORS as exc:
        raise FetchError(f"Failed to fetch papers: {exc}") from exc
    try:
        papers = json.loads(body)["papers"]
        # main() reads p["id"]; validate here so a bad entry is a FetchError too.
        if not isinstance(papers, list) or any(
            not isinstance(p, dict)
            or not isinstance(p.get("id"), int)
            or isinstance(p.get("id"), bool)
            for p in papers
        ):
            raise ValueError("papers must be a list of objects with an int id")
    except (ValueError, KeyError, TypeError) as exc:
        raise FetchError(f"Malformed papers response: {exc!r}") from exc
    return papers


def _sanitize_query(query: str) -> str:
    """Strip FTS5 special chars that cause SQLite parse errors (e.g. '-' → NOT operator)."""
    import re

    return re.sub(r"[^\w\s]", " ", query).strip()


def fetch_chunks_for_paper(
    api_url: str,
    paper_id: int,
    query: str,
    limit: int = 20,
    snippet_length: int = DEFAULT_SNIPPET_LENGTH,
) -> list[dict]:
    validate_url(api_url)
    safe_query = _sanitize_query(query)
    params = {
        "q": safe_query,
        "mode": "hybrid",
        "paper_id": paper_id,
        "limit": limit,
        "snippet_length": snippet_length,
    }
    url = f"{api_url}/search?{urlencode(params)}"
    try:
        body = _urlopen_with_retry(url, timeout=_TIMEOUT_CHUNKS)
    except _FETCH_ERRORS as exc:
        raise FetchError(f"Failed to fetch chunks for paper {paper_id}: {exc}") from exc
    chunks = []
    try:
        results = json.loads(body)["results"]
        if not isinstance(results, list):
            raise ValueError("results must be a list")
        for r in results:
            # Value types are checked here so downstream code (.split(), hashing
            # as a dedup key, max()) cannot crash outside the FetchError path (#241).
            idx, snippet, score = r["chunk_index"], r["snippet"], r["score"]
            if (
                not isinstance(idx, int)
                or isinstance(idx, bool)
                or not isinstance(snippet, str)
                or not isinstance(score, (int, float))
                or isinstance(score, bool)
                # json.loads reads NaN / Infinity; they would poison max() and ranking (#305).
                # math.isfinite raises OverflowError for an int too large for a float.
                or not math.isfinite(score)
            ):
                raise ValueError("chunk_index must be int, snippet str, score finite number")
            chunks.append(make_chunk(paper_id, snippet, score, chunk_index=idx))
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise FetchError(f"Malformed search response for paper {paper_id}: {exc!r}") from exc
    return chunks


def combine_large_chunks(chunks: list[dict], paper_id: int, target_tokens: int) -> list[dict]:
    """Merge chunks up to target_tokens words, in document order.

    入力は検索スコア順でもよい。chunk_index 昇順に整列してから結合する (#247)。
    入力リストは変更しない。単独で target を超えるチャンクは分割せずそのまま 1 件として出す。
    """
    combined = []
    current = None
    current_size = 0
    for chunk in sorted(chunks, key=lambda c: c["chunk_index"]):
        chunk_size = len(chunk["text"].split())
        if current is not None and current_size + chunk_size <= target_tokens:
            current["text"] += " " + chunk["text"]
            current["chunk_indices"].append(chunk["chunk_index"])
            current["score"] = max(current["score"], chunk["score"])
            current_size += chunk_size
        else:
            if current is not None:
                combined.append(current)
            current = make_chunk(
                paper_id, chunk["text"], chunk["score"], chunk_indices=[chunk["chunk_index"]]
            )
            current_size = chunk_size
    if current:
        combined.append(current)
    return combined


def fetch_per_query(
    api_url: str,
    gold: list[dict],
    chunk_mode: str,
    target_tokens: int,
    fail_fast: bool = False,
    snippet_length: int = DEFAULT_SNIPPET_LENGTH,
) -> tuple[list[dict], int]:
    """Fetch chunks using each gold set query for its target paper.

    Returns a tuple of (deduplicated chunks, failure_count). A chunk is keyed
    by (paper_id, chunk_index) so the same physical chunk fetched by multiple
    queries is stored only once — the highest-scoring copy wins. In ``large``
    mode this dedup happens on the raw chunks, before they are combined once
    per paper, so a physical chunk never appears in two combined chunks.

    Gold items may use ``arxiv_id`` (preferred) or ``paper_id`` (legacy).
    Unregistered ``arxiv_id`` values are skipped and also counted in
    ``failure_count``.

    When *fail_fast* is ``False`` (default), individual fetch failures are
    logged as warnings and skipped so partial results are preserved.  When
    *fail_fast* is ``True``, the first ``FetchError`` is re-raised immediately.
    """
    # Raw chunks are deduplicated by (paper_id, chunk_index) in both modes; in large
    # mode they are combined per paper once, after all queries (#266).
    seen: dict[tuple, dict] = {}
    failure_count = 0
    for item in gold:
        # Resolve paper_id: prefer arxiv_id field, fall back to paper_id int
        # A null/empty arxiv_id falls back to paper_id (#230).
        if item.get("arxiv_id"):
            pid = ARXIV_MAP.get(item["arxiv_id"])
            if pid is None:
                print(
                    f"  WARNING: unknown arxiv_id '{item['arxiv_id']}', skipping", file=sys.stderr
                )
                # Count it so --max-failures gates unregistered ids (#230).
                failure_count += 1
                continue
        else:
            pid = item["paper_id"]
        query = item["query"]
        try:
            raw = fetch_chunks_for_paper(
                api_url, pid, query, limit=30, snippet_length=snippet_length
            )
        except FetchError as exc:
            if fail_fast:
                raise
            print(f"  WARNING: {exc}, skipping paper {pid}", file=sys.stderr)
            failure_count += 1
            continue

        if chunk_mode == "large":
            candidates = raw
        else:
            # A whitespace-only snippet would make validate_chunks reject the whole
            # chunks file, so drop it at the source (small mode only).
            candidates = [c for c in raw if c["text"].strip()]

        for c in candidates:
            k = (c["paper_id"], c["chunk_index"])
            if k not in seen or c["score"] > seen[k]["score"]:
                seen[k] = c

        print(
            f"  paper {pid} | query '{query[:40]}': {len(raw)} chunks",
            file=sys.stderr,
        )

    if chunk_mode != "large":
        return list(seen.values()), failure_count

    by_paper: dict[int, list[dict]] = {}
    for c in seen.values():
        by_paper.setdefault(c["paper_id"], []).append(c)
    combined: list[dict] = []
    for pid, paper_chunks in by_paper.items():
        merged = combine_large_chunks(paper_chunks, pid, target_tokens)
        print(f"  paper {pid}: {len(paper_chunks)} → {len(merged)} large chunks", file=sys.stderr)
        combined.extend(merged)
    return combined, failure_count


def _api_url_type(v: str) -> str:
    """Argparse type for --api-url: validate scheme and host, suggest http:// on bare host.

    urlparse('localhost:8020') treats 'localhost' as the scheme. Detect this
    pattern (no '://' in the value) and emit a friendly did-you-mean message.
    """
    stripped = v.rstrip("/")
    if "://" not in stripped:
        raise argparse.ArgumentTypeError(
            "Missing URL scheme (the value is not shown, it may carry credentials). "
            "Did you mean 'http://<host>:<port>'?"
        )
    try:
        validate_url(stripped)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return stripped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", default="http://localhost:8020", type=_api_url_type)
    parser.add_argument("--out", default="data/chunks.json")
    parser.add_argument(
        "--query",
        default="method results contribution",
        help="Generic query used when --gold-set is not provided",
    )
    parser.add_argument(
        "--gold-set",
        default=None,
        help="Path to gold_set.json. When provided, fetches chunks per evaluation query "
        "for each paper, so the top results for that query are in the pool (relevant chunks "
        "are likely, not guaranteed, to be among them; use with --snippet-length 0).",
    )
    parser.add_argument(
        "--chunk-mode",
        choices=["small", "large"],
        default="small",
        help="small: individual chunks (~20 tokens), large: combined chunks (~512 tokens)",
    )
    parser.add_argument(
        "--large-chunk-target",
        type=positive_int,
        default=512,
        help="Target token count for large chunk mode (must be >= 1)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        default=False,
        help="Abort on first fetch error instead of skipping and continuing",
    )
    parser.add_argument(
        "--snippet-length",
        type=non_negative_int,
        default=DEFAULT_SNIPPET_LENGTH,
        help="Max characters of chunk text the API returns per result (0 = full chunk text). "
        "The API default (200) returns only the head of each chunk, so results built with "
        "it are not real chunks. Default kept at 200 for comparability with earlier results.",
    )
    parser.add_argument(
        "--max-failures",
        type=non_negative_int,
        default=None,
        help="Exit with code 1 when failure count (fetch errors + unregistered arxiv_id) "
        "exceeds this threshold (must be >= 0; default: any failure exits 1)",
    )
    args = parser.parse_args()

    api = args.api_url  # already validated and stripped by _api_url_type
    failure_count = 0

    if args.gold_set:
        gold = load_gold(args.gold_set, "--gold-set", error_prefix=f"gold={args.gold_set}: ")
        print(f"Per-query fetch for {len(gold)} gold items", file=sys.stderr)
        try:
            all_chunks, failure_count = fetch_per_query(
                api,
                gold,
                args.chunk_mode,
                args.large_chunk_target,
                fail_fast=args.fail_fast,
                snippet_length=args.snippet_length,
            )
        except FetchError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            sys.exit(1)
    else:
        try:
            papers = fetch_papers(api)
        except FetchError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            sys.exit(1)
        print(f"Found {len(papers)} papers", file=sys.stderr)
        all_chunks = []
        for p in papers:
            pid = p["id"]
            try:
                raw = fetch_chunks_for_paper(
                    api, pid, args.query, snippet_length=args.snippet_length
                )
            except FetchError as exc:
                if args.fail_fast:
                    print(f"[ERROR] {exc}", file=sys.stderr)
                    sys.exit(1)
                print(f"  WARNING: {exc}, skipping paper {pid}", file=sys.stderr)
                failure_count += 1
                continue
            if args.chunk_mode == "large":
                chunks = combine_large_chunks(raw, pid, args.large_chunk_target)
                print(f"  paper {pid}: {len(raw)} → {len(chunks)} large chunks", file=sys.stderr)
            else:
                # Same small-mode rule as fetch_per_query: drop whitespace-only snippets.
                chunks = [c for c in raw if c["text"].strip()]
                print(f"  paper {pid}: {len(chunks)} chunks", file=sys.stderr)
            all_chunks.extend(chunks)

    out = Path(args.out)
    if not all_chunks:
        print(
            f"[ERROR] no chunks fetched (failures: {failure_count}); "
            f"not overwriting existing {out}",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:  # an --out ancestor is a file, permission denied, ...
        sys.exit(f"[ERROR] cannot create output dir: {out.parent} ({exc})")
    write_json_or_exit(out, all_chunks, "--out")
    print(f"Wrote {len(all_chunks)} chunks to {out}", file=sys.stderr)

    if failure_count > 0:
        threshold = args.max_failures if args.max_failures is not None else 0
        if failure_count > threshold:
            print(
                f"[ERROR] {failure_count} failure(s) (fetch errors + unregistered arxiv_id) exceeded threshold ({threshold})",
                file=sys.stderr,
            )
            sys.exit(1)


if __name__ == "__main__":
    main()
