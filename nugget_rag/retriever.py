"""Full-chunk and nugget retrieval modes for comparison."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import NamedTuple

from nugget_rag.chunker import _LEADING_CLOSERS, split_sentences
from nugget_rag.scorer import bm25_scores, expand_window, rank_sentences

# Marks a gap between non-adjacent picked sentences (#301). It must be a word character:
# the normalized match mode drops whitespace/punctuation, so any other separator would
# vanish and the two sentences would still match across the gap. U+01C0 is a letter
# (survives NFKC + lower) and absent from the data. It is glued to the next sentence
# (" " + marker + sentence) so the whitespace word count is the same as a plain join.
_SEAM = "\u01c0"
# Sentence ends after which split_sentences() removed no whitespace (see chunker._SENT_RE):
# a CJK terminator, optionally followed by the closing brackets/quotes the splitter keeps
# in the same sentence (chunker._LEADING_CLOSERS, reused so the two sets cannot drift).
_CJK_ENDS = "。！？"
_CJK_SENTENCE_END = re.compile(f"[{_CJK_ENDS}](?:{_LEADING_CLOSERS.pattern})?\\Z")


def _join_nuggets(sentences: list[str], indices: list[int]) -> str:
    """Join picked sentences without creating text that is absent from the chunk (#301).

    Consecutive sentences are joined as in the source: no space after a CJK sentence end
    (including closing brackets/quotes after it, as in ``。」``), one space otherwise. A gap between non-adjacent picks gets ``" " + _SEAM`` so no span
    can match across it.
    """
    out = ""
    prev: int | None = None
    for i in indices:
        if prev is None:
            out = sentences[i]
        elif i == prev + 1:
            out += ("" if _CJK_SENTENCE_END.search(sentences[prev]) else " ") + sentences[i]
        else:
            out += f" {_SEAM}{sentences[i]}"
        prev = i
    return out


def rank_chunks(chunks: list[dict], query: str) -> list[dict]:
    """Rank chunks by BM25 score against query (best first; ties keep the input order).

    The result can be passed as ``ranked=`` to :func:`retrieve_full_chunk`,
    :func:`select_nuggets` and :func:`retrieve_nuggets` so several retrievals over the same
    (chunks, query) rank only once (#390).
    """
    if not chunks:
        return []
    texts = [c.get("text", "") for c in chunks]
    scores = bm25_scores(query, texts)
    ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [c for _, c in ranked]


def retrieve_full_chunk(
    chunks: list[dict], query: str, top_k: int = 5, ranked: list[dict] | None = None
) -> list[dict]:
    """Return top-k chunks ranked by BM25 relevance to query.

    ``ranked`` is ``rank_chunks(chunks, query)`` computed by the caller; it skips the ranking.
    """
    return (rank_chunks(chunks, query) if ranked is None else ranked)[:top_k]


def _embed_batch(
    embed_fn: Callable[[list[str]], list[list[float]]], query: str, sentences: list[str]
) -> tuple[list[float], list[list[float]]]:
    """Embed query + sentences in one call; return (query_vec, sentence_vecs) (#150, #251)."""
    vecs = embed_fn([query] + sentences)
    if len(vecs) != 1 + len(sentences):
        raise ValueError(f"embed_fn returned {len(vecs)} vectors, expected {1 + len(sentences)}")
    return vecs[0], vecs[1:]


class NuggetSelection(NamedTuple):
    """One top-k chunk with its sentences and the indices picked as nuggets (document order).

    ``order`` is every sentence index, best first, from the scores the picks were made with
    (BM25 or hybrid; before the window is applied). ``indices`` are the top
    ``nuggets_per_chunk`` of it plus their window neighbours.
    """

    chunk: dict
    sentences: list[str]
    indices: list[int]
    order: list[int]

    @property
    def text(self) -> str:
        """The nugget text evaluate scores: the picks joined by :func:`_join_nuggets` (#327)."""
        return _join_nuggets(self.sentences, self.indices)


def select_nuggets(
    chunks: list[dict],
    query: str,
    top_k: int = 5,
    nuggets_per_chunk: int = 3,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    embed_weight: float = 0.5,
    window: int = 0,
    ranked: list[dict] | None = None,
) -> list[NuggetSelection]:
    """Pick nugget sentences from the query-ranked top-k chunks (#248).

    The single place where chunk ranking, sentence splitting and sentence selection (BM25,
    hybrid embedding, window) are decided. ``retrieve_nuggets`` joins the picks into text;
    ``scripts/analyze_nugget_failures.py`` classifies misses from the same picks.

    When embed_fn is provided and embed_weight > 0, selection uses BM25 + embedding hybrid
    scoring. embed_weight == 0 is BM25-only and never calls embed_fn (#239).

    Batching optimisation (#150): when embed_fn is provided, all sentences
    from the top-k chunks are collected into a single embed_fn call together
    with the query.  This reduces HTTP round-trips from O(top_k) to O(1)
    per query and eliminates repeated query-vector computation.

    ``ranked`` is ``rank_chunks(chunks, query)`` computed by the caller (#390); it skips the
    ranking and must be the ranking of the same chunks and query.

    The numeric arguments are not range-checked here; the caller must keep ``top_k`` >= 1,
    ``nuggets_per_chunk`` >= 1, ``window`` >= 0 and ``embed_weight`` in [0, 1]. ``EvalConfig``
    (eval/evaluate.py) and the CLIs check these; an out-of-range value can silently change the result.
    """
    ranked_chunks = (rank_chunks(chunks, query) if ranked is None else ranked)[:top_k]
    chunk_sentences: list[list[str]] = [split_sentences(c["text"]) for c in ranked_chunks]

    # weight 0 -> embedding adds nothing to the score; skip the service call (#239)
    query_vec: list[float] | None = None
    flat_sent_vecs: list[list[float]] | None = None
    all_sentences = [s for sents in chunk_sentences for s in sents]
    if embed_fn is not None and embed_weight != 0 and all_sentences:
        query_vec, flat_sent_vecs = _embed_batch(embed_fn, query, all_sentences)

    selections = []
    offset = 0
    for chunk, sentences in zip(ranked_chunks, chunk_sentences):
        n = len(sentences)
        sent_vecs = None
        if flat_sent_vecs is not None:
            sent_vecs = flat_sent_vecs[offset : offset + n]
            offset += n
        order = rank_sentences(query, sentences, embed_weight, query_vec, sent_vecs)
        indices = expand_window(order[:nuggets_per_chunk], window, n)
        selections.append(NuggetSelection(chunk, sentences, indices, order))
    return selections


def retrieve_nuggets(
    chunks: list[dict],
    query: str,
    top_k: int = 5,
    nuggets_per_chunk: int = 3,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    embed_weight: float = 0.5,
    window: int = 0,
    ranked: list[dict] | None = None,
) -> list[dict]:
    """Extract top nugget sentences from query-ranked chunks, then return top-k.

    ``window`` > 0 also returns that many neighbouring sentences around each pick (#201).
    Selection (BM25 / hybrid embedding / window, batching) is :func:`select_nuggets`.
    ``ranked`` is a precomputed :func:`rank_chunks` result (#390).

    Numeric arguments are not range-checked here (``top_k`` >= 1, ``nuggets_per_chunk`` >= 1,
    ``window`` >= 0, ``embed_weight`` in [0, 1] are the caller's job; see :func:`select_nuggets`).
    """
    selections = select_nuggets(
        chunks, query, top_k, nuggets_per_chunk, embed_fn, embed_weight, window, ranked
    )
    return [{**sel.chunk, "nugget": sel.text} for sel in selections]
