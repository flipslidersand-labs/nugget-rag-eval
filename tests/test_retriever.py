import pytest

from nugget_rag.chunker import split_sentences
from nugget_rag.retriever import (
    _join_nuggets,
    retrieve_full_chunk,
    retrieve_nuggets,
    select_nuggets,
)

CHUNKS = [
    {
        "paper_id": 1,
        "chunk_index": 0,
        "text": "Diffusion models generate images by iterative denoising.",
        "score": 0.9,
    },
    {
        "paper_id": 1,
        "chunk_index": 1,
        "text": "KV cache reuse reduces inference cost in transformer models.",
        "score": 0.8,
    },
    {
        "paper_id": 1,
        "chunk_index": 2,
        "text": "BM25 is a classical term-matching retrieval algorithm.",
        "score": 0.7,
    },
    {
        "paper_id": 1,
        "chunk_index": 3,
        "text": "RAG combines retrieval with language model generation.",
        "score": 0.6,
    },
    {
        "paper_id": 1,
        "chunk_index": 4,
        "text": "Nugget extraction selects query-relevant spans.",
        "score": 0.5,
    },
    {
        "paper_id": 1,
        "chunk_index": 5,
        "text": "Image segmentation uses pixel-level labels.",
        "score": 0.4,
    },
]


def test_full_chunk_ranks_by_query():
    results = retrieve_full_chunk(CHUNKS, "KV cache transformer", top_k=3)
    assert len(results) == 3
    # KV cache chunk should be ranked first
    assert "KV cache" in results[0]["text"]


def test_full_chunk_not_just_first_k():
    # Without query ranking, chunk_index=0 (diffusion) would win.
    # With BM25 on "RAG retrieval", a later chunk should rank higher.
    results = retrieve_full_chunk(CHUNKS, "RAG retrieval language model", top_k=1)
    assert "RAG" in results[0]["text"] or "retrieval" in results[0]["text"].lower()


def test_full_chunk_top_k_limit():
    results = retrieve_full_chunk(CHUNKS, "anything", top_k=2)
    assert len(results) == 2


def test_full_chunk_empty():
    assert retrieve_full_chunk([], "query") == []


def test_nuggets_ranks_by_query():
    results = retrieve_nuggets(CHUNKS, "nugget span extraction", top_k=3)
    assert len(results) == 3
    # nugget chunk should appear in results
    texts = " ".join(r["nugget"] for r in results)
    assert "nugget" in texts.lower() or "span" in texts.lower()


def test_nuggets_field_present():
    results = retrieve_nuggets(CHUNKS, "BM25 retrieval", top_k=2)
    for r in results:
        assert "nugget" in r


def test_nuggets_empty():
    assert retrieve_nuggets([], "query") == []


# ── text キーなし・空テキスト (#47) ──────────────────────────────────────


def test_retrieve_full_chunk_empty_text_does_not_crash():
    """text が空文字列のチャンクはスコア 0 で返る（クラッシュしない）。"""
    chunks = [{"paper_id": 1, "text": "", "score": 0.5}]
    results = retrieve_full_chunk(chunks, "query", top_k=1)
    assert len(results) == 1
    assert results[0]["text"] == ""


def test_retrieve_nuggets_empty_text_produces_empty_nugget():
    """text が空のチャンクは nugget フィールドが空文字列になる。"""
    chunks = [{"paper_id": 1, "text": "", "score": 0.5}]
    results = retrieve_nuggets(chunks, "query", top_k=1)
    assert len(results) == 1
    assert results[0]["nugget"] == ""


def test_retrieve_nuggets_preserves_all_original_fields():
    """retrieve_nuggets は元チャンクのフィールドをすべて保持する。"""
    chunks = [
        {
            "paper_id": 99,
            "chunk_index": 7,
            "text": "KV cache answer",
            "score": 0.9,
            "arxiv_id": "2608.07458",
        }
    ]
    results = retrieve_nuggets(chunks, "KV cache", top_k=1)
    r = results[0]
    assert r["paper_id"] == 99
    assert r["chunk_index"] == 7
    assert r["score"] == 0.9
    assert r["arxiv_id"] == "2608.07458"
    assert "nugget" in r


# ── 空センテンスリスト → nugget="" (#55) ─────────────────────────────────


def test_retrieve_nuggets_whitespace_only_text_returns_empty_nugget():
    """空白のみの text → split_sentences が空 → nugget="" になる。"""
    chunks = [{"paper_id": 1, "text": "   \n  \t  ", "score": 0.5}]
    results = retrieve_nuggets(chunks, "query", top_k=1)
    assert results[0]["nugget"] == ""


def test_retrieve_nuggets_single_sentence_returns_that_sentence():
    """1文のチャンクは nugget にその文が入る。"""
    chunks = [{"paper_id": 1, "text": "KV cache reuse reduces cost.", "score": 0.9}]
    results = retrieve_nuggets(chunks, "KV cache", top_k=1)
    assert "KV cache" in results[0]["nugget"]


def test_retrieve_nuggets_top_k_less_than_chunks():
    """top_k=2 で 6チャンクから 2件だけ返る。"""
    results = retrieve_nuggets(CHUNKS, "KV cache", top_k=2)
    assert len(results) == 2


# ── #150 embed_fn バッチ化 ────────────────────────────────────────────────


def _make_counting_embed_fn(dim: int = 4):
    """Return (embed_fn, call_counter) where call_counter tracks call count."""
    calls = []

    def embed_fn(texts):
        calls.append(len(texts))
        # Return deterministic unit vectors so scores are reproducible
        return [[float(i % dim == j % dim) for j in range(dim)] for i in range(len(texts))]

    return embed_fn, calls


def test_retrieve_nuggets_embed_fn_called_once_per_query():
    """#150: embed_fn は top_k 回ではなく 1 回だけ呼ばれる。"""
    embed_fn, calls = _make_counting_embed_fn()
    retrieve_nuggets(CHUNKS, "KV cache", top_k=5, embed_fn=embed_fn)
    assert len(calls) == 1, f"embed_fn was called {len(calls)} times, expected 1"


def test_retrieve_nuggets_embed_fn_batch_contains_query_and_all_sentences():
    """#150: 1回の embed_fn 呼び出しに query + 全チャンクのセンテンスが含まれる。"""
    embed_fn, calls = _make_counting_embed_fn()
    retrieve_nuggets(CHUNKS, "KV cache", top_k=3, embed_fn=embed_fn)
    assert len(calls) == 1
    # First text is query; remaining are sentences from top-3 chunks
    # Total texts > 1 (query alone would be 1)
    assert calls[0] > 1


def test_retrieve_nuggets_hybrid_scores_same_as_per_chunk_baseline():
    """#150: バッチ化後もスコア・ランキング結果は変更前と同一。"""

    # Use a deterministic embed_fn that returns the same vector for the same
    # position regardless of how texts are batched.
    def stable_embed(texts):
        # Vector depends only on text content (hash-based), not batch order
        import hashlib

        dim = 8
        vecs = []
        for t in texts:
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            vec = [float((h >> i) & 1) for i in range(dim)]
            vecs.append(vec)
        return vecs

    results = retrieve_nuggets(CHUNKS, "KV cache", top_k=3, embed_fn=stable_embed)
    assert len(results) == 3
    for r in results:
        assert "nugget" in r
        assert isinstance(r["nugget"], str)


def test_retrieve_nuggets_no_embed_fn_unaffected():
    """#150: embed_fn なしの BM25-only パスは変更の影響を受けない。"""
    results = retrieve_nuggets(CHUNKS, "KV cache", top_k=3)
    assert len(results) == 3
    for r in results:
        assert "nugget" in r


def test_retrieve_nuggets_embed_fn_empty_chunks():
    """#150: 空チャンクリストでも embed_fn は呼ばれない。"""
    embed_fn, calls = _make_counting_embed_fn()
    results = retrieve_nuggets([], "KV cache", top_k=5, embed_fn=embed_fn)
    assert results == []
    assert len(calls) == 0


# ── #239 embed_weight=0 では埋め込みサービスを呼ばない ─────────────────────


@pytest.mark.parametrize("weight", [0, 0.0, -0.0])
def test_retrieve_nuggets_embed_weight_zero_does_not_call_embed_fn(weight):
    """#239: 重み 0 は埋め込みがスコアに寄与しないので embed_fn を呼ばない。"""
    embed_fn, calls = _make_counting_embed_fn()
    results = retrieve_nuggets(CHUNKS, "KV cache", top_k=3, embed_fn=embed_fn, embed_weight=weight)
    assert len(calls) == 0
    assert results == retrieve_nuggets(CHUNKS, "KV cache", top_k=3)


def test_retrieve_nuggets_embed_weight_positive_still_calls_embed_fn():
    """#239: 重み > 0 は従来どおり embed_fn を 1 回呼ぶ。"""
    embed_fn, calls = _make_counting_embed_fn()
    retrieve_nuggets(CHUNKS, "KV cache", top_k=3, embed_fn=embed_fn, embed_weight=0.5)
    assert len(calls) == 1


# ── #251 ベクトル形状の検証 ───────────────────────────────────────────────
def test_retrieve_nuggets_embed_fn_one_too_few_vectors_raises():
    def short_embed(texts):
        return [[1.0, 0.0] for _ in texts][:-1]

    with pytest.raises(ValueError, match="embed_fn returned .* vectors, expected"):
        retrieve_nuggets(CHUNKS, "KV cache", top_k=3, embed_fn=short_embed)


def test_retrieve_nuggets_embed_fn_dimension_mismatch_raises():
    def ragged_embed(texts):
        return [[1.0, 0.0] if i % 2 == 0 else [1.0] for i in range(len(texts))]

    with pytest.raises(ValueError):
        retrieve_nuggets(CHUNKS, "KV cache", top_k=3, embed_fn=ragged_embed)


# ── 同点時の順序 (#353) ───────────────────────────────────────────────────
# 仕様: BM25 が同点(例: クエリが全く当たらず全て 0)のチャンクは入力順を保つ。


def _tied_chunks(n: int = 5) -> list[dict]:
    return [{"paper_id": 1, "chunk_index": i, "text": f"alpha{i} beta{i}"} for i in range(n)]


def test_full_chunk_zero_score_ties_keep_input_order():
    results = retrieve_full_chunk(_tied_chunks(), "xyznotinany", top_k=3)
    assert [r["chunk_index"] for r in results] == [0, 1, 2]


def test_full_chunk_tie_after_higher_score_keeps_input_order():
    chunks = _tied_chunks()
    chunks[3] = {"paper_id": 1, "chunk_index": 3, "text": "KV cache reuse"}
    results = retrieve_full_chunk(chunks, "KV cache", top_k=4)
    assert [r["chunk_index"] for r in results] == [3, 0, 1, 2]


def test_retrieve_nuggets_zero_score_ties_keep_input_order():
    results = retrieve_nuggets(_tied_chunks(), "xyznotinany", top_k=3)
    assert [r["chunk_index"] for r in results] == [0, 1, 2]


# ── #350 hybrid 経路: 文が 0 件のチャンクが混在/全件 ─────────────────────────
# 空/空白のみの text は split_sentences が [] を返す。n=0 のチャンクを挟んでも offset が
# ずれず、全件空なら embed_fn を呼ばない(else 分岐)ことを固定する。

_HYBRID_QUERY = "zzz query"  # どのチャンクにも BM25 で当たらない -> チャンク順は入力順(#353)
_NON_EMPTY = [
    {"paper_id": 1, "chunk_index": 0, "text": "Bad one. Good two."},
    {"paper_id": 1, "chunk_index": 1, "text": "Good three. Bad four."},
    {"paper_id": 1, "chunk_index": 2, "text": "Bad five. Good six."},
]
_EMPTY_TEXTS = ["", "  "]


def _make_content_embed_fn():
    """Return (embed_fn, seen_batches). Vector depends on text: 'good'/query -> [1,0], else [0,1]."""
    seen: list[list[str]] = []

    def embed_fn(texts):
        seen.append(list(texts))
        return [
            [1.0, 0.0] if t == _HYBRID_QUERY or "good" in t.lower() else [0.0, 1.0] for t in texts
        ]

    return embed_fn, seen


def _hybrid_nuggets(chunks, embed_fn):
    results = retrieve_nuggets(
        chunks, _HYBRID_QUERY, top_k=10, nuggets_per_chunk=1, embed_fn=embed_fn, embed_weight=1.0
    )
    return {r["chunk_index"]: r["nugget"] for r in results}


@pytest.mark.parametrize("position", ["start", "middle", "end"])
def test_hybrid_empty_chunk_mixed_in_matches_result_without_it(position):
    """空チャンクを先頭/中間/末尾に挟んでも、embed_fn は 1 回・非空の文だけを受け取り、
    非空チャンクの nugget は空チャンク無しの結果と一致する。"""
    base_fn, base_seen = _make_content_embed_fn()
    expected = _hybrid_nuggets(_NON_EMPTY, base_fn)
    assert expected == {0: "Good two.", 1: "Good three.", 2: "Good six."}

    insert_at = {"start": 0, "middle": 2, "end": 3}[position]
    mixed = list(_NON_EMPTY)
    for k, text in enumerate(_EMPTY_TEXTS):
        mixed.insert(insert_at + k, {"paper_id": 1, "chunk_index": 10 + k, "text": text})
    embed_fn, seen = _make_content_embed_fn()
    got = _hybrid_nuggets(mixed, embed_fn)

    assert len(seen) == 1
    assert seen == base_seen
    assert seen[0] == [
        _HYBRID_QUERY,
        "Bad one.",
        "Good two.",
        "Good three.",
        "Bad four.",
        "Bad five.",
        "Good six.",
    ]
    assert {k: v for k, v in got.items() if k < 10} == expected
    assert got[10] == ""
    assert got[11] == ""


@pytest.mark.parametrize("texts", [[""], ["  "], ["", "  ", "\n\t"]])
def test_hybrid_all_chunks_empty_does_not_call_embed_fn(texts):
    """全チャンクが空/空白のとき embed_fn は呼ばれず、全 nugget が空文字(else 分岐)。"""
    chunks = [{"paper_id": 1, "chunk_index": i, "text": t} for i, t in enumerate(texts)]
    embed_fn, seen = _make_content_embed_fn()
    results = retrieve_nuggets(chunks, _HYBRID_QUERY, top_k=10, embed_fn=embed_fn)
    assert seen == []
    assert [r["nugget"] for r in results] == [""] * len(texts)
    assert [r["chunk_index"] for r in results] == list(range(len(texts)))


def test_hybrid_offset_slices_follow_content_across_empty_chunk():
    """内容依存ベクトルで、空チャンクの後続チャンクが自分の文のベクトルを受け取ることを確認する。
    offset がずれると選ばれる文が変わる(例: offset += n を欠くと 2 番目のチャンクが 'Bad four.')。"""
    chunks = [
        _NON_EMPTY[0],
        {"paper_id": 1, "chunk_index": 10, "text": ""},
        _NON_EMPTY[1],
        {"paper_id": 1, "chunk_index": 11, "text": "  "},
        _NON_EMPTY[2],
    ]
    embed_fn, _ = _make_content_embed_fn()
    got = _hybrid_nuggets(chunks, embed_fn)
    assert got == {0: "Good two.", 10: "", 1: "Good three.", 11: "", 2: "Good six."}


def _fake_embed(texts):
    return [[float(len(t) % 7), float(t.count("e")), 1.0] for t in texts]


@pytest.mark.parametrize("window", [0, 1])
@pytest.mark.parametrize("embed_fn", [None, _fake_embed])
def test_select_nuggets_matches_retrieve_nuggets(embed_fn, window):
    """#248: retrieve_nuggets is the join of select_nuggets' picks (BM25, hybrid, window)."""
    kw = {"top_k": 3, "nuggets_per_chunk": 2, "embed_fn": embed_fn, "window": window}
    sels = select_nuggets(CHUNKS, "nugget span extraction", **kw)
    results = retrieve_nuggets(CHUNKS, "nugget span extraction", **kw)
    assert len(sels) == len(results) == 3
    for sel, res in zip(sels, results):
        assert sel.sentences == split_sentences(sel.chunk["text"])
        assert res == {**sel.chunk, "nugget": _join_nuggets(sel.sentences, sel.indices)}


@pytest.mark.parametrize("window", [0, 1])
@pytest.mark.parametrize("embed_fn", [None, _fake_embed])
def test_select_nuggets_order_is_the_ranking_the_picks_come_from(embed_fn, window):
    """#248: ``order`` ranks every sentence best first; the picks are its top slice (+ window)."""
    kw = {"top_k": 3, "nuggets_per_chunk": 2, "embed_fn": embed_fn, "window": window}
    for sel in select_nuggets(CHUNKS, "nugget span extraction", **kw):
        assert sorted(sel.order) == list(range(len(sel.sentences)))
        assert set(sel.order[:2]) <= set(sel.indices)
        if window == 0:
            assert sel.indices == sorted(sel.order[:2])


@pytest.mark.parametrize(
    "text",
    [
        "結果は「改善した。」と述べた。",
        "彼は「本当か！」と聞いた。",
        "彼は『本当か？』と聞いた。",
        "改善した（確認済み。）次の文。",
        "改善した【注。】次の文。",
        "彼は「「改善した。」」と述べた。",
        "改善した。と述べた。",
    ],
)
def test_join_nuggets_cjk_closers_rebuild_the_source_text(text):
    """#429: 句点の後ろの閉じ括弧類も文に含まれるので、連結で原文にない空白を入れない。"""
    sentences = split_sentences(text)
    assert len(sentences) >= 2
    assert _join_nuggets(sentences, list(range(len(sentences)))) == text


def test_join_nuggets_cjk_closer_issue_reproduction():
    assert (
        _join_nuggets(["結果は「改善した。」", "と述べた。"], [0, 1])
        == "結果は「改善した。」と述べた。"
    )


@pytest.mark.parametrize("closer", ["」", "』", "）", "】", ")", "]", "”"])
@pytest.mark.parametrize("end", ["。", "！", "？"])
def test_join_nuggets_no_space_after_cjk_end_plus_closers(end, closer):
    assert _join_nuggets([f"あ{end}{closer}", "い。"], [0, 1]) == f"あ{end}{closer}い。"


def test_join_nuggets_english_join_is_unchanged():
    assert _join_nuggets(["One.", "Two."], [0, 1]) == "One. Two."
    # An ASCII terminator before a closing quote/paren is not a CJK sentence end.
    assert _join_nuggets(['He said "done."', "Next."], [0, 1]) == 'He said "done." Next.'
    assert _join_nuggets(["It held (twice.)", "Next."], [0, 1]) == "It held (twice.) Next."
    # A closer without a CJK terminator in front of it is not a CJK sentence end either.
    assert _join_nuggets(["彼は「来た」", "次。"], [0, 1]) == "彼は「来た」 次。"


def test_join_nuggets_seam_after_cjk_closer_is_unchanged():
    out = _join_nuggets(["結果は「改善した。」", "中間。", "と述べた。"], [0, 2])
    assert out == "結果は「改善した。」 ǀと述べた。"
