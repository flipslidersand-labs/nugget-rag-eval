"""Score sentences within a chunk against a query."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from functools import cache

from nugget_rag.vectors import embed_scores


def _char_ngrams(text: str, n: int = 2) -> list[str]:
    """Return character n-grams for a CJK run (whitespace already stripped).

    Uses ``"".join(text.split())`` so that full-width spaces, newlines, and
    tabs are all removed before n-gram generation — not just ASCII spaces.
    """
    text = "".join(text.split()).lower()
    return [text[i : i + n] for i in range(len(text) - n + 1)] if len(text) >= n else list(text)


_BIGRAM_SCRIPTS = (
    "CJK",
    "IDEOGRAPHIC",
    "HIRAGANA",
    "KATAKANA",
    "KANA",
    "HENTAIGANA",
    "HANGUL",
    "BOPOMOFO",
    "HANGZHOU",
    "MASU",
)


@cache
def _is_bigram_char(ch: str) -> bool:
    """True for ideographs/kana/hangul, which have no word spaces and get bigrams.

    Substring match on the Unicode name so that e.g. the prolonged sound mark
    ("KATAKANA-HIRAGANA PROLONGED SOUND MARK") is included.

    Known limits of the name match: "KANA" also hits U+16D2 (runic BERKANAN) and
    U+10094 (Linear B KANAKO), which get bigrams needlessly; unspaced scripts such
    as Yi, Tangut, Nushu and Khitan are not matched and stay whole word tokens.
    """
    if ch.isascii():
        return False
    name = unicodedata.name(ch, "")
    return any(sc in name for sc in _BIGRAM_SCRIPTS)


@cache
def _char_kind(ch: str) -> str:
    """Classify one char for _tokenize: "c" bigram char, "w" word char, "m" mark, "-" separator."""
    if ch.isalnum():
        return "c" if _is_bigram_char(ch) else "w"
    return "m" if unicodedata.category(ch)[0] == "M" else "-"


def _tokenize(text: str) -> list[str]:
    """Hybrid tokenizer that handles mixed-language text uniformly.

    Strategy (applied to every text regardless of language ratio):
    - Text is NFKC-normalized and lowercased (full-width "ＧＰＴ" -> "gpt").
    - Word tokens are maximal runs of letters/digits of any script except
      CJK/Hiragana/Katakana/Hangul (so "café" and Greek stay whole), with
      combining marks kept. Everything else (ASCII or Unicode punctuation,
      symbols, spaces, format chars) is a separator. Hyphens and decimal points
      split: "gpt-4" -> "gpt", "4" (measured on gold_set_hard: joining them
      lowered Recall@5, see #262).
    - CJK/Kana/Hangul runs are decomposed into character bigrams so that Japanese/Chinese terms can be matched even when the query
      is written in a different script.

    This ensures that an English query and a Japanese sentence share the same
    token space (e.g. "KV" matches "KV" inside "KVキャッシュ"), eliminating the
    structural mismatch that caused BM25 to return all-zero scores for
    cross-language pairs.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    kinds = "".join(_char_kind(ch) for ch in text)
    tokens: list[str] = []
    # A combining mark stays with the base char before it (letter, or e.g. U+3099/309A that
    # NFKC cannot compose); a mark after a separator matches nothing and is dropped.
    for m in re.finditer(r"c[cm]*|w[wm]*", kinds):
        run = text[m.start() : m.end()]
        if kinds[m.start()] == "c":
            tokens.extend(_char_ngrams(run))
        else:
            tokens.append(run)
    return tokens


def bm25_scores(
    query: str,
    sentences: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Return BM25 score for each sentence relative to the query."""
    if not sentences:
        return []
    tokenized = [_tokenize(s) for s in sentences]
    avgdl = sum(len(t) for t in tokenized) / len(tokenized)
    q_terms = _tokenize(query)
    # Pre-compute document frequency (df) for each query term:
    # df[term] = number of documents in the corpus that contain term.
    # This must be computed outside the per-document loop so that IDF
    # reflects corpus-level rarity, not the current document's TF.
    N = len(sentences)
    df: dict[str, int] = {term: sum(1 for doc in tokenized if term in doc) for term in set(q_terms)}
    scores = []
    for doc in tokenized:
        tf = Counter(doc)
        dl = len(doc)
        score = 0.0
        for term in q_terms:
            f = tf.get(term, 0)  # within-document term frequency (TF)
            n = df[term]  # corpus document frequency (DF) used for IDF
            idf = math.log(1 + (N - n + 0.5) / (n + 0.5))
            numerator = f * (k1 + 1)
            denominator = f + k1 * (1 - b + b * dl / max(avgdl, 1))
            score += idf * (numerator / denominator)
        scores.append(score)
    return scores


def _normalize(scores: list[float]) -> list[float]:
    """Min-max normalize to [0, 1]. Returns zeros if all scores equal."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]


def rank_sentences(
    query: str,
    sentences: list[str],
    embed_weight: float = 0.5,
    query_vec: list[float] | None = None,
    sent_vecs: list[list[float]] | None = None,
) -> list[int]:
    """Return every sentence index, best first (ties keep the input order) (#248).

    When ``query_vec`` and ``sent_vecs`` are provided, scores are a weighted blend of
    BM25 and cosine similarity (embed_weight controls the embedding contribution).
    Without them, falls back to BM25-only. This function never calls an embedding
    service: the caller embeds (see ``retriever.retrieve_nuggets``, which batches one
    call per query, #150).
    Providing only one of ``query_vec`` / ``sent_vecs`` raises ValueError.
    """
    if not sentences:
        return []

    bm25 = _normalize(bm25_scores(query, sentences))

    if (query_vec is None) != (sent_vecs is None):
        raise ValueError("query_vec and sent_vecs must be provided together")
    if query_vec is not None and sent_vecs is not None:
        if len(sent_vecs) != len(sentences):
            raise ValueError(
                f"sent_vecs has {len(sent_vecs)} vectors for {len(sentences)} sentences"
            )
        emb = _normalize(embed_scores(query_vec, sent_vecs))
        combined = [(1 - embed_weight) * b + embed_weight * e for b, e in zip(bm25, emb)]
    else:
        combined = bm25

    return sorted(range(len(combined)), key=lambda i: combined[i], reverse=True)


def expand_window(picks: list[int], window: int, n: int) -> list[int]:
    """Add ``window`` neighbours on each side of every pick; document order, within 0..n-1 (#248)."""
    selected = set(picks)
    for i in picks:
        selected.update(j for j in range(i - window, i + window + 1) if 0 <= j < n)
    return sorted(selected)


def top_nugget_indices(
    query: str,
    sentences: list[str],
    top_k: int = 2,
    embed_weight: float = 0.5,
    query_vec: list[float] | None = None,
    sent_vecs: list[list[float]] | None = None,
    window: int = 0,
) -> list[int]:
    """Return indices (document order) of the top-k sentences most relevant to query.

    ``window`` adds that many neighbouring sentences on each side of every
    selected sentence (0 = off, behaviour unchanged). Output stays in document order.
    Scoring is :func:`rank_sentences` (BM25, or BM25 + embedding when both vectors are given).
    """
    order = rank_sentences(query, sentences, embed_weight, query_vec, sent_vecs)
    return expand_window(order[:top_k], window, len(sentences))


def top_nuggets(query: str, sentences: list[str], *args, **kwargs) -> list[str]:
    """Return top-k sentences most relevant to query (see :func:`top_nugget_indices`)."""
    return [sentences[i] for i in top_nugget_indices(query, sentences, *args, **kwargs)]
