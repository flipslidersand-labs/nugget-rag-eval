"""Tests for scripts/sweep_embed_weight.py (#199): embed once, resume, sweep from cache."""

from __future__ import annotations

import json

import pytest

from eval.schema import build_chunks_index
from nugget_rag.embedder import EmbedError
from nugget_rag.paper_registry import ARXIV_MAP
from scripts import sweep_embed_weight as sw

PID = ARXIV_MAP["2410.10071"]
CHUNKS = [
    {
        "paper_id": PID,
        "arxiv_id": "2410.10071",
        "chunk_indices": [0],
        "text": "Alpha one is here. Beta two is there. Gamma three follows. Delta four ends.",
        "score": 1.0,
    },
    {
        "paper_id": PID,
        "arxiv_id": "2410.10071",
        "chunk_indices": [1],
        "text": "Alpha one is here. Epsilon five appears. Zeta six closes.",
        "score": 1.0,
    },
]
GOLD = [
    {"arxiv_id": "2410.10071", "query": "alpha one", "answer_spans": ["Gamma three follows"]},
    {"arxiv_id": "2410.10071", "query": "epsilon five", "answer_spans": ["Zeta six closes"]},
]


def _fake_embedder():
    calls: list[list[str]] = []

    def embed(texts):
        calls.append(list(texts))
        # deterministic 2-d vector from the text, so cosine differs per sentence
        return [[float(len(t) % 7), float(sum(map(ord, t)) % 11)] for t in texts]

    return embed, calls


def test_collect_texts_matches_what_evaluate_will_request():
    by = build_chunks_index(CHUNKS)
    texts = sw.collect_texts(by, GOLD, top_k=5, match="exact")
    assert "alpha one" in texts and "epsilon five" in texts  # queries are embedded
    assert "Zeta six closes." in texts
    assert len(texts) == len(set(texts))  # unique


def test_collect_texts_same_as_default_weight():
    """#239: collect_texts uses an explicit non-zero weight; texts equal the old default (0.5)."""
    from eval.evaluate import evaluate

    by = build_chunks_index(CHUNKS)
    seen: list[str] = []

    def rec(texts):
        seen.extend(texts)
        return [[0.0] for _ in texts]

    evaluate(by, GOLD, top_k=5, embed_fn=rec, match="exact")  # default weight 0.5
    assert sw.collect_texts(by, GOLD, top_k=5, match="exact") == list(dict.fromkeys(seen))


def test_each_unique_text_is_embedded_exactly_once_across_all_weights():
    by = build_chunks_index(CHUNKS)
    texts = sw.collect_texts(by, GOLD, top_k=5, match="exact")
    embed, calls = _fake_embedder()
    cache: dict = {}
    n = sw.warm_cache(texts, embed, cache, log=lambda *_: None)
    assert n == len(texts)
    embedded = [t for batch in calls for t in batch]
    assert sorted(embedded) == sorted(texts)  # once each, no repeats

    weights = [0.0, 0.3, 0.5, 0.7, 1.0]
    before = len(calls)
    res = sw.sweep(by, {"g": GOLD}, weights, sw.cached_embed_fn(cache), match="exact")
    assert len(calls) == before  # the sweep never touches the network
    assert set(res) == {("g", w) for w in weights}


def test_resume_embeds_only_what_is_missing(tmp_path):
    by = build_chunks_index(CHUNKS)
    texts = sw.collect_texts(by, GOLD, top_k=5, match="exact")
    cache_path = tmp_path / "cache.json"
    embed, calls = _fake_embedder()
    cache = {t: [1.0, 1.0] for t in texts[:3]}  # pretend an earlier run finished 3
    sw.save_cache(cache_path, cache)

    loaded = sw.load_cache(cache_path)
    n = sw.warm_cache(texts, embed, loaded, cache_path, log=lambda *_: None)
    assert n == len(texts) - 3
    assert {t for b in calls for t in b} == set(texts[3:])
    assert set(json.loads(cache_path.read_text())) == set(texts)  # persisted
    assert not cache_path.with_suffix(".tmp").exists()


def test_warm_cache_batches_and_reports_progress():
    texts = [f"t{i}" for i in range(300)]
    embed, calls = _fake_embedder()
    logs: list[str] = []
    sw.warm_cache(texts, embed, {}, log=logs.append)
    assert [len(b) for b in calls] == [128, 128, 44]
    assert any("300/300" in line for line in logs)


def test_warm_cache_rejects_a_short_response():
    with pytest.raises(RuntimeError, match="returned 1 vectors for 2"):
        sw.warm_cache(["a", "b"], lambda ts: [[0.0]], {}, log=lambda *_: None)


@pytest.mark.parametrize("bad", [None, ["a"], [], [True], [float("nan")], [float("inf")]])
def test_warm_cache_does_not_persist_invalid_vectors(tmp_path, bad):
    """#326: a malformed vector must not reach the cache file (load_cache would then exit)."""
    path = tmp_path / "cache.json"
    with pytest.raises(EmbedError, match="vector 1"):
        sw.warm_cache(["a", "b"], lambda ts: [[1.0], bad], {}, path, log=lambda *_: None)
    assert not path.exists()


def test_cached_embed_fn_fails_loudly_on_a_missing_text():
    fn = sw.cached_embed_fn({"a": [1.0]})
    assert fn(["a"]) == [[1.0]]
    with pytest.raises(KeyError, match="not pre-embedded"):
        fn(["a", "b"])


def test_embed_weight_actually_changes_the_nugget_that_is_chosen():
    """The answer sentence shares no words with the query: BM25 (w=0) cannot find it among
    the 3 kept sentences, the embedding (w=1) can. The sweep must show that difference."""
    chunk = {
        "paper_id": PID,
        "arxiv_id": "2410.10071",
        "chunk_indices": [0],
        "text": "Alpha one is here. Bb cc. Dd ee. Ff gg. Hh ii. Zeta six closes.",
        "score": 1.0,
    }
    gold = [{"arxiv_id": "2410.10071", "query": "alpha one", "answer_spans": ["Zeta six closes"]}]
    by = build_chunks_index([chunk])
    texts = sw.collect_texts(by, gold, top_k=5, match="exact")
    # query and the answer sentence point the same way; every other sentence is orthogonal
    cache = {t: [1.0, 0.0] if t in ("alpha one", "Zeta six closes.") else [0.0, 1.0] for t in texts}
    res = sw.sweep(by, {"g": gold}, [0.0, 1.0], sw.cached_embed_fn(cache), match="exact")
    assert res[("g", 0.0)]["nugget"]["recall"] == 0.0
    assert res[("g", 1.0)]["nugget"]["recall"] == 1.0
    assert res[("g", 0.0)]["full_chunk"] == res[("g", 1.0)]["full_chunk"]  # full-chunk ignores w


def test_sweep_ranks_each_query_once_however_many_weights(monkeypatch):
    """#390: the BM25 chunk ranking does not depend on the weight, so it is not redone per weight."""
    from nugget_rag import retriever

    by = build_chunks_index(CHUNKS)
    texts = sw.collect_texts(by, GOLD, top_k=5, match="exact")
    cache = {t: [1.0, 0.5] for t in texts}
    ranked_queries: list[str] = []
    real = retriever.bm25_scores

    def counting(query, texts):
        ranked_queries.append(query)
        return real(query, texts)

    monkeypatch.setattr(retriever, "bm25_scores", counting)
    sw.sweep(by, {"g": GOLD}, [0.0, 0.3, 0.5, 0.7, 1.0], sw.cached_embed_fn(cache), match="exact")
    assert ranked_queries == [g["query"] for g in GOLD]


def test_sweep_results_are_the_same_as_evaluating_each_weight_on_its_own():
    from eval.evaluate import evaluate, pop_diagnostics

    by = build_chunks_index(CHUNKS)
    texts = sw.collect_texts(by, GOLD, top_k=5, match="exact")
    cache = {t: [float(len(t) % 5), float(len(t) % 3 + 1)] for t in texts}
    embed = sw.cached_embed_fn(cache)
    weights = [0.0, 0.5, 1.0]
    res = sw.sweep(by, {"g": GOLD}, weights, embed, match="exact")
    for w in weights:
        alone = pop_diagnostics(
            evaluate(by, GOLD, top_k=5, embed_fn=embed, embed_weight=w, match="exact")
        )
        got = res[("g", w)]
        for d in (alone, got):
            d.pop("latency_ms")
        assert got == alone


def test_format_table_lists_every_run():
    by = build_chunks_index(CHUNKS)
    texts = sw.collect_texts(by, GOLD, top_k=5, match="exact")
    cache = {t: [1.0, 0.5] for t in texts}
    res = sw.sweep(by, {"g": GOLD}, [0.0, 0.5], sw.cached_embed_fn(cache), match="exact")
    table = sw.format_table(res)
    assert "g | 0.0 |" in table and "g | 0.5 |" in table


def _run_main(monkeypatch, tmp_path, gold_data, embed, out_dir=None):
    """main() を実ネットワークなしで走らせる。EmbedClient は差し替える。"""
    import sys

    import nugget_rag.embedder as embedder

    class FakeClient:
        def __init__(self, url, collection="search-engine"):
            self.embed = embed

    monkeypatch.setattr(embedder, "EmbedClient", FakeClient)
    c, g = tmp_path / "c.json", tmp_path / "my_gold.json"
    c.write_text(json.dumps(CHUNKS))
    g.write_text(json.dumps(gold_data))
    argv = ["sweep", "--chunks", str(c), "--gold", str(g), "--embedding-url", "http://x"]
    out = out_dir if out_dir is not None else tmp_path / "out"
    monkeypatch.setattr(sys, "argv", argv + ["--out-dir", str(out)])
    with pytest.raises(SystemExit) as exc:
        sw.main()
    return str(exc.value.code)


def _assert_out_dir_error_before_embedding(monkeypatch, tmp_path, out_dir):
    """--out-dir を作れないとき、[ERROR] で終わり、embedding も sweep も一度も呼ばれない。"""
    embed_calls: list[list[str]] = []
    sweep_calls: list[int] = []

    def embed(texts):
        embed_calls.append(texts)
        return [[1.0, 0.5] for _ in texts]

    monkeypatch.setattr(sw, "sweep", lambda *a, **k: sweep_calls.append(1))
    msg = _run_main(monkeypatch, tmp_path, GOLD, embed, out_dir=out_dir)
    assert msg.startswith(f"[ERROR] cannot create output dir: {out_dir} (")
    assert embed_calls == []
    assert sweep_calls == []


def test_main_out_dir_that_is_a_regular_file_is_an_error_not_a_traceback(monkeypatch, tmp_path):
    out_dir = tmp_path / "out_file"
    out_dir.write_text("not a directory")
    _assert_out_dir_error_before_embedding(monkeypatch, tmp_path, out_dir)
    assert out_dir.read_text() == "not a directory"


def test_main_out_dir_whose_parent_is_a_regular_file_is_an_error(monkeypatch, tmp_path):
    parent = tmp_path / "parent_file"
    parent.write_text("not a directory")
    _assert_out_dir_error_before_embedding(monkeypatch, tmp_path, parent / "out")


@pytest.mark.parametrize("pre_create", [False, True])
def test_main_new_and_existing_out_dir_still_work(monkeypatch, tmp_path, pre_create):
    import sys

    import nugget_rag.embedder as embedder

    class FakeClient:
        def __init__(self, url, collection="search-engine"):
            self.embed = lambda ts: [[1.0, 0.5] for _ in ts]

    monkeypatch.setattr(embedder, "EmbedClient", FakeClient)
    c, g = tmp_path / "c.json", tmp_path / "my_gold.json"
    c.write_text(json.dumps(CHUNKS))
    g.write_text(json.dumps(GOLD))
    out_dir = tmp_path / "nested" / "out"
    if pre_create:
        out_dir.mkdir(parents=True)
    argv = ["sweep", "--chunks", str(c), "--gold", str(g), "--embedding-url", "http://x"]
    monkeypatch.setattr(sys, "argv", argv + ["--out-dir", str(out_dir)])
    sw.main()  # SystemExit が出ないこと
    assert (out_dir / "summary.json").is_file()
    assert any(out_dir.glob("embed_cache.*.json"))


def test_main_reports_a_short_embedding_response_as_error(monkeypatch, tmp_path):
    msg = _run_main(monkeypatch, tmp_path, GOLD, lambda ts: [[0.0]][: len(ts) - 1])
    assert msg.startswith("[ERROR] ") and "vectors for" in msg


def test_main_summary_write_failure_is_an_error_not_a_traceback(monkeypatch, tmp_path):
    out_dir = tmp_path / "out"
    (out_dir / "summary.json").mkdir(parents=True)  # os.replace onto a directory -> OSError
    msg = _run_main(monkeypatch, tmp_path, GOLD, lambda ts: [[1.0, 0.5] for _ in ts])
    assert msg.startswith("[ERROR] cannot write sweep summary: ")


def test_save_cache_failure_is_an_error_not_a_traceback(tmp_path):
    with pytest.raises(SystemExit) as exc:
        sw.save_cache(tmp_path / "no_such_dir" / "cache.json", {"t": [1.0]})
    assert str(exc.value.code).startswith("[ERROR] cannot write embed cache: ")


def test_main_invalid_gold_error_names_the_gold(monkeypatch, tmp_path):
    msg = _run_main(monkeypatch, tmp_path, [{"arxiv_id": "2410.10071"}], lambda ts: [])
    assert msg.startswith("[ERROR] gold=my_gold: gold[0] missing required fields")


def test_sweep_shows_a_coverage_warning_once_per_gold(capsys):
    gold = GOLD + [{"arxiv_id": "2512.00001", "query": "x", "answer_spans": ["y"]}]
    by_paper = build_chunks_index(CHUNKS)
    embed, _ = _fake_embedder()
    results = sw.sweep(by_paper, {"G": gold}, [0.0, 0.5, 1.0], embed, match="exact")
    err = capsys.readouterr().err
    assert err.count("[WARN]") == 1
    assert err.startswith("[gold=G] [WARN] 1/3 gold queries have no chunks")
    assert all("warnings" not in r and "misses" not in r for r in results.values())
