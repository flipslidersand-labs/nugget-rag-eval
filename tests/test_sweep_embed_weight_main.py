"""main() and cache-file paths of scripts/sweep_embed_weight.py (#246). tmp only, fake embedder."""

from __future__ import annotations

import json
import sys

import pytest

from nugget_rag import embedder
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
    }
]
GOLD = [{"arxiv_id": "2410.10071", "query": "alpha one", "answer_spans": ["Gamma three follows"]}]
URL = "http://embed.invalid"


class FakeClient:
    instances: list[FakeClient] = []

    def __init__(self, url, collection="search-engine"):
        self.url, self.collection, self.calls = url, collection, []
        FakeClient.instances.append(self)

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts]


@pytest.fixture
def env(tmp_path, monkeypatch):
    FakeClient.instances = []
    monkeypatch.setattr(embedder, "EmbedClient", FakeClient)
    chunks, gold = tmp_path / "chunks.json", tmp_path / "gold.json"
    chunks.write_text(json.dumps(CHUNKS), encoding="utf-8")
    gold.write_text(json.dumps(GOLD), encoding="utf-8")
    return tmp_path, chunks, gold


def _run(monkeypatch, tmp_path, chunks, gold, *extra):
    argv = ["sw", "--chunks", str(chunks), "--gold", str(gold)]
    argv += ["--embedding-url", "http://embed.invalid", "--out-dir", str(tmp_path / "out"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    sw.main()


def test_main_writes_summary_and_cache(env, monkeypatch, capsys):
    tmp_path, chunks, gold = env
    _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.0", "0.5")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"gold_w0.0", "gold_w0.5"}
    cache = sw.cache_path_for(tmp_path / "out", URL, "search-engine")
    assert json.loads(cache.read_text(encoding="utf-8"))
    assert "gold | w |" in capsys.readouterr().out
    assert FakeClient.instances[0].url == "http://embed.invalid"


def test_main_with_two_gold_files_summarises_both(env, monkeypatch):
    tmp_path, chunks, gold = env
    gold2 = tmp_path / "gold_hard.json"
    gold2.write_text(json.dumps(GOLD), encoding="utf-8")
    argv = ["sw", "--chunks", str(chunks), "--gold", str(gold), str(gold2)]
    argv += ["--embedding-url", "http://embed.invalid", "--out-dir", str(tmp_path / "out")]
    argv += ["--weights", "0.5"]
    monkeypatch.setattr(sys, "argv", argv)
    sw.main()
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) == {"gold_w0.5", "gold_hard_w0.5"}


def test_main_rejects_gold_files_with_the_same_stem(env, monkeypatch):
    tmp_path, chunks, gold = env
    other = tmp_path / "sub" / "gold.json"
    other.parent.mkdir()
    other.write_text(json.dumps(GOLD), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        argv = ["sw", "--chunks", str(chunks), "--gold", str(gold), str(other)]
        argv += ["--embedding-url", "http://embed.invalid", "--out-dir", str(tmp_path / "out")]
        monkeypatch.setattr(sys, "argv", argv)
        sw.main()
    assert str(exc.value).startswith("[ERROR] gold name 'gold' is used twice")
    assert not FakeClient.instances
    assert not (tmp_path / "out" / "summary.json").exists()


def test_main_resumes_from_existing_cache_without_calling_embed(env, monkeypatch):
    tmp_path, chunks, gold = env
    _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.5")
    _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.5")
    assert FakeClient.instances[0].calls
    assert FakeClient.instances[1].calls == []


def _caches(tmp_path):
    return sorted((tmp_path / "out").glob("embed_cache*.json"))


def test_main_other_collection_does_not_reuse_the_cache(env, monkeypatch):
    tmp_path, chunks, gold = env
    _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.5")
    (first,) = _caches(tmp_path)
    before = first.read_bytes()
    _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.5", "--embedding-collection", "other")
    assert FakeClient.instances[1].calls  # embedded again, not served from the first cache
    assert len(_caches(tmp_path)) == 2
    assert first.read_bytes() == before


def test_cache_path_ignores_trailing_slash_and_separates_collections(tmp_path):
    a = sw.cache_path_for(tmp_path, URL, "c")
    assert a == sw.cache_path_for(tmp_path, URL + "/", "c")
    assert a != sw.cache_path_for(tmp_path, URL, "d")
    assert a != sw.cache_path_for(tmp_path, "http://other.invalid", "c")
    assert a.parent == tmp_path and a.name.startswith("embed_cache.") and a.suffix == ".json"


def test_main_does_not_leak_the_embedding_host(env, monkeypatch, capsys):
    tmp_path, chunks, gold = env
    _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.5")
    captured = capsys.readouterr()
    out = tmp_path / "out"
    assert "embed.invalid" not in captured.out + captured.err
    assert "embed.invalid" not in (out / "summary.json").read_text(encoding="utf-8")
    assert all("embed.invalid" not in p.name for p in out.iterdir())


def test_main_warns_about_and_leaves_a_legacy_cache(env, monkeypatch, capsys):
    tmp_path, chunks, gold = env
    out = tmp_path / "out"
    out.mkdir()
    legacy = out / "embed_cache.json"
    legacy.write_text('{"x": [9.0, 9.0]}', encoding="utf-8")
    _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.5")
    assert "[WARN] ignoring legacy embed_cache.json (no service fingerprint)" in (
        capsys.readouterr().err
    )
    assert legacy.read_text(encoding="utf-8") == '{"x": [9.0, 9.0]}'
    assert FakeClient.instances[0].calls  # the legacy vectors were not used
    assert (out / "summary.json").exists()


@pytest.mark.parametrize("which", ["chunks", "gold"])
def test_main_exits_on_corrupt_json(env, monkeypatch, which):
    tmp_path, chunks, gold = env
    {"chunks": chunks, "gold": gold}[which].write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold)
    assert f"--{which} file is not valid JSON" in str(exc.value)
    assert not FakeClient.instances


def test_main_exits_on_schema_error_in_chunks(env, monkeypatch):
    tmp_path, chunks, gold = env
    chunks.write_text(json.dumps([{"paper_id": PID, "text": ""}]), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold)
    assert str(exc.value).startswith("[ERROR] chunks[0]")


def test_main_exits_on_schema_error_in_gold(env, monkeypatch):
    tmp_path, chunks, gold = env
    gold.write_text(json.dumps([{"arxiv_id": "2410.10071", "query": "q"}]), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold)
    assert str(exc.value).startswith("[ERROR] gold=gold: gold[0] missing required fields")


@pytest.mark.parametrize(
    "extra", [["--weights", "1.5"], ["--weights", "-0.1"], ["--top-k", "0"], ["--match", "fuzzy"]]
)
def test_main_rejects_bad_arguments(env, monkeypatch, extra, capsys):
    tmp_path, chunks, gold = env
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold, *extra)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "usage:" in err and extra[0] in err


@pytest.mark.parametrize(
    ("weights", "dups"),
    [
        (["0.5", "0.5"], "[0.5]"),
        (["0.5", "0.50"], "[0.5]"),  # same float, different spelling
        (["0", "0.0"], "[0.0]"),
        (["1", "1.0"], "[1.0]"),
        (["0", "-0"], "[-0.0]"),  # -0.0 == 0.0 and would share one result key
        (["0.3", "0.5", "0.3", "0.5", "0.3"], "[0.3, 0.5]"),  # each value once, in input order
    ],
)
def test_main_rejects_duplicate_weights_before_any_work(env, monkeypatch, weights, dups):
    """Duplicates would collapse into one result key and run evaluate twice (silently)."""
    tmp_path, chunks, gold = env
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold, "--weights", *weights)
    assert str(exc.value.code) == f"[ERROR] --weights has duplicate value(s): {dups}"
    assert not FakeClient.instances  # no embedding service call
    assert not (tmp_path / "out").exists()


def test_main_accepts_distinct_weights_in_input_order(env, monkeypatch):
    tmp_path, chunks, gold = env
    _run(monkeypatch, tmp_path, chunks, gold, "--weights", "1", "0.5", "0")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert list(summary) == ["gold_w1.0", "gold_w0.5", "gold_w0.0"]


def test_main_rejects_missing_input_file(env, monkeypatch, capsys):
    tmp_path, _, gold = env
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, tmp_path / "nope.json", gold)
    assert exc.value.code == 2
    assert "file not found" in capsys.readouterr().err


def test_load_cache_missing_file_or_none_gives_empty(tmp_path):
    assert sw.load_cache(None) == {}
    assert sw.load_cache(tmp_path / "absent.json") == {}


def test_main_exits_when_gold_and_chunks_do_not_match(env, monkeypatch):
    tmp_path, chunks, gold = env
    other = [{**CHUNKS[0], "paper_id": ARXIV_MAP["2508.11836"], "arxiv_id": "2508.11836"}]
    chunks.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.0")
    assert "no gold paper key found in chunks" in str(exc.value.code)


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        "null",
        '"text"',
        '{"a": "not a vector"}',
        '{"a": null}',
        '{"a": [1.0, "x"]}',
        '{"a": [true]}',
        '{"a": []}',
        # json.loads accepts these non-standard literals; they would make similarity NaN (#305)
        '{"a": [1.0, NaN]}',
        '{"a": [Infinity, 1.0]}',
        '{"a": [1.0, -Infinity]}',
        '{"a": [1e999]}',
        '{"a": [1' + "0" * 400 + "]}",  # int too large for a float
    ],
)
def test_main_exits_on_corrupt_cache(env, monkeypatch, content):
    tmp_path, chunks, gold = env
    out = tmp_path / "out"
    out.mkdir()
    cache = sw.cache_path_for(out, URL, "search-engine")
    cache.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold)
    msg = str(exc.value)
    assert msg.startswith("[ERROR] cache file is corrupt") and str(cache) in msg
    assert not FakeClient.instances
    assert cache.read_text(encoding="utf-8") == content  # not discarded or overwritten


@pytest.mark.parametrize(
    "cache",
    [{}, {"a": [1, 2], "b": [3]}, {"a": [1, 2.5], "b": [0.5, 3]}],
)
def test_load_cache_accepts_valid_cache(tmp_path, cache):
    path = tmp_path / "embed_cache.json"
    path.write_text(json.dumps(cache), encoding="utf-8")
    assert sw.load_cache(path) == cache


def test_load_cache_exits_on_unreadable_file(tmp_path, monkeypatch):
    path = tmp_path / "embed_cache.json"
    path.write_text("{}", encoding="utf-8")

    def deny(self, *args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(type(path), "read_text", deny)
    with pytest.raises(SystemExit) as exc:
        sw.load_cache(path)
    assert str(exc.value).startswith("[ERROR] permission denied reading cache file")
    assert str(path) in str(exc.value)


def test_main_error_names_the_failing_gold(env, monkeypatch):
    tmp_path, chunks, gold = env
    other = [{**CHUNKS[0], "paper_id": ARXIV_MAP["2508.11836"], "arxiv_id": "2508.11836"}]
    chunks.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.0")
    assert str(exc.value.code).startswith("[ERROR] gold=gold: no gold paper key found")


def test_main_bad_embedding_url_exits_without_traceback_or_out_dir(env, monkeypatch):
    tmp_path, chunks, gold = env
    monkeypatch.undo()  # use the real EmbedClient, which validates the URL
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold, "--embedding-url", "ftp://x")
    assert str(exc.value.code).startswith("[ERROR]")
    assert not (tmp_path / "out").exists()


def test_main_embedding_collection_is_passed_to_client(env, monkeypatch):
    tmp_path, chunks, gold = env
    _run(monkeypatch, tmp_path, chunks, gold, "--embedding-collection", "my-coll")
    assert FakeClient.instances[0].collection == "my-coll"


def test_main_embedding_collection_defaults_to_search_engine(env, monkeypatch):
    tmp_path, chunks, gold = env
    _run(monkeypatch, tmp_path, chunks, gold)
    assert FakeClient.instances[0].collection == "search-engine"


def test_main_warns_when_api_key_missing(env, monkeypatch, capsys):
    tmp_path, chunks, gold = env
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    _run(monkeypatch, tmp_path, chunks, gold)
    assert "[WARN] EMBEDDING_API_KEY not set" in capsys.readouterr().err


def test_main_no_warning_when_api_key_set(env, monkeypatch, capsys):
    tmp_path, chunks, gold = env
    monkeypatch.setenv("EMBEDDING_API_KEY", "dummy-for-test")
    _run(monkeypatch, tmp_path, chunks, gold)
    assert "[WARN] EMBEDDING_API_KEY not set" not in capsys.readouterr().err


def test_sweep_has_no_embed_weight_option(env, monkeypatch, capsys):
    """--weights is the sweep's own axis; the shared helper must not add --embed-weight."""
    tmp_path, chunks, gold = env
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold, "--embed-weight", "0.3")
    assert exc.value.code == 2
    assert "--embed-weight" in capsys.readouterr().err


def test_main_embed_error_exits_with_error_line(env, monkeypatch):
    tmp_path, chunks, gold = env

    class Failing(FakeClient):
        def embed(self, texts):
            raise embedder.EmbedError("service down")

    monkeypatch.setattr(embedder, "EmbedClient", Failing)
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold)
    assert str(exc.value.code).startswith("[ERROR]") and "service down" in str(exc.value.code)


def test_main_validation_error_leaves_no_out_dir(env, monkeypatch):
    tmp_path, chunks, gold = env
    chunks.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit):
        _run(monkeypatch, tmp_path, chunks, gold)
    assert not (tmp_path / "out").exists()


def test_main_exits_on_mixed_dimension_vectors(env, monkeypatch):
    tmp_path, chunks, gold = env

    class MixedDim(FakeClient):
        def embed(self, texts):
            return [[1.0] * (1 + len(t) % 2 + (i % 2)) for i, t in enumerate(texts)]

    monkeypatch.setattr(embedder, "EmbedClient", MixedDim)
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path, chunks, gold, "--weights", "0.5")
    assert exc.value.code != 0 and str(exc.value.code).startswith("[ERROR]")
