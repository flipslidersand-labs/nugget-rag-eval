"""In-process tests for scripts/fetch_papers.py main(): success path and the
failure_count / --max-failures gate (#176).

scripts/* is omitted from coverage (pyproject.toml), so the off-by-one-prone
threshold comparison is only protected by these tests.
"""

from __future__ import annotations

import json
import sys

import pytest

from scripts import fetch_papers as fp


def _chunk(pid: int, idx: int, text: str = "some text here") -> dict:
    return {"paper_id": pid, "chunk_index": idx, "text": text, "score": 1.0}


def _run(monkeypatch, tmp_path, *extra, papers=(1, 2), fail_pids=()):
    """Run main() with a fake API. Papers in *fail_pids* raise FetchError."""
    out = tmp_path / "out" / "chunks.json"
    monkeypatch.setattr(fp, "fetch_papers", lambda api: [{"id": p} for p in papers])

    def fake_fetch(api, pid, query, *a, **kw):
        if pid in fail_pids:
            raise fp.FetchError(f"boom {pid}")
        return [_chunk(pid, 0), _chunk(pid, 1)]

    monkeypatch.setattr(fp, "fetch_chunks_for_paper", fake_fetch)
    monkeypatch.setattr(sys, "argv", ["fetch_papers.py", "--out", str(out), *extra])
    return out


def test_success_path_writes_all_chunks_atomically(monkeypatch, tmp_path, capsys):
    out = _run(monkeypatch, tmp_path)
    fp.main()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [(c["paper_id"], c["chunk_index"]) for c in data] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert "Wrote 4 chunks" in capsys.readouterr().err
    assert not out.with_suffix(".tmp").exists()  # tmp file replaced, not left behind


def test_success_creates_missing_output_directory(monkeypatch, tmp_path):
    out = _run(monkeypatch, tmp_path)
    assert not out.parent.exists()
    fp.main()
    assert out.is_file()


def test_large_chunk_mode_combines_chunks(monkeypatch, tmp_path):
    out = _run(monkeypatch, tmp_path, "--chunk-mode", "large", "--large-chunk-target", "100")
    fp.main()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data) == 2  # one combined chunk per paper
    assert data[0]["chunk_indices"] == [0, 1]


def test_default_threshold_zero_any_failure_exits_1(monkeypatch, tmp_path, capsys):
    _run(monkeypatch, tmp_path, fail_pids=(2,))
    with pytest.raises(SystemExit) as exc:
        fp.main()
    assert exc.value.code == 1
    assert (
        "1 failure(s) (fetch errors + unregistered arxiv_id) exceeded threshold (0)"
        in capsys.readouterr().err
    )


def test_failures_equal_to_threshold_do_not_exit(monkeypatch, tmp_path):
    """Boundary: failure_count == --max-failures is allowed (strictly greater fails)."""
    out = _run(monkeypatch, tmp_path, "--max-failures", "1", fail_pids=(2,))
    fp.main()  # must not raise
    assert out.is_file()


def test_failures_one_over_threshold_exit_1(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, "--max-failures", "1", fail_pids=(1, 2))
    with pytest.raises(SystemExit) as exc:
        fp.main()
    assert exc.value.code == 1


def test_max_failures_zero_with_no_failures_passes(monkeypatch, tmp_path):
    out = _run(monkeypatch, tmp_path, "--max-failures", "0")
    fp.main()
    assert out.is_file()


def test_partial_results_are_written_even_when_gate_fails(monkeypatch, tmp_path):
    """The output file is written before the gate, so partial data survives an exit 1."""
    out = _run(monkeypatch, tmp_path, fail_pids=(2,))
    with pytest.raises(SystemExit):
        fp.main()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert {c["paper_id"] for c in data} == {1}


def test_fail_fast_aborts_before_writing(monkeypatch, tmp_path, capsys):
    out = _run(monkeypatch, tmp_path, "--fail-fast", fail_pids=(1,))
    with pytest.raises(SystemExit) as exc:
        fp.main()
    assert exc.value.code == 1
    assert "[ERROR]" in capsys.readouterr().err
    assert not out.exists()


def test_per_query_path_honours_failure_gate(monkeypatch, tmp_path):
    """--gold-set path: failure_count returned by fetch_per_query feeds the same gate."""
    gold = tmp_path / "gold.json"
    gold.write_text(
        json.dumps([{"arxiv_id": "2410.10071", "query": "q", "answer_spans": ["s"]}]),
        encoding="utf-8",
    )
    out = tmp_path / "chunks.json"
    monkeypatch.setattr(fp, "fetch_per_query", lambda *a, **kw: ([_chunk(1, 0)], 2))
    monkeypatch.setattr(
        sys, "argv", ["fetch_papers.py", "--gold-set", str(gold), "--out", str(out)]
    )
    with pytest.raises(SystemExit) as exc:
        fp.main()
    assert exc.value.code == 1
    assert json.loads(out.read_text(encoding="utf-8")) == [_chunk(1, 0)]

    monkeypatch.setattr(
        sys,
        "argv",
        ["fetch_papers.py", "--gold-set", str(gold), "--out", str(out), "--max-failures", "2"],
    )
    fp.main()  # 2 failures == threshold 2 -> allowed


def _run_with_read_timeout(monkeypatch, tmp_path, *extra):
    """main() through the real fetch path; paper 2's search read() times out."""
    from unittest.mock import MagicMock

    out = tmp_path / "out" / "chunks.json"
    monkeypatch.setattr(fp, "fetch_papers", lambda api: [{"id": 1}, {"id": 2}])
    monkeypatch.setattr("nugget_rag.http_util.time.sleep", lambda s: None)
    body = json.dumps({"results": [{"chunk_index": 0, "snippet": "t", "score": 1.0}]}).encode()

    def fake_urlopen(url, timeout):
        resp = MagicMock()
        if "paper_id=2" in url:
            resp.read.side_effect = TimeoutError("read timed out")
        else:
            resp.read.return_value = body
        cm = MagicMock()
        cm.__enter__.return_value = resp
        cm.__exit__.return_value = False
        return cm

    monkeypatch.setattr(fp, "urlopen", fake_urlopen)
    monkeypatch.setattr(sys, "argv", ["fetch_papers.py", "--out", str(out), *extra])
    return out


def test_read_timeout_without_fail_fast_writes_fetched_papers(monkeypatch, tmp_path, capsys):
    out = _run_with_read_timeout(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as exc:
        fp.main()
    assert exc.value.code == 1  # failure gate still trips, but partial data is written
    assert {c["paper_id"] for c in json.loads(out.read_text(encoding="utf-8"))} == {1}
    assert "skipping paper 2" in capsys.readouterr().err


def test_read_timeout_with_fail_fast_errors_and_writes_nothing(monkeypatch, tmp_path, capsys):
    out = _run_with_read_timeout(monkeypatch, tmp_path, "--fail-fast")
    with pytest.raises(SystemExit) as exc:
        fp.main()
    assert exc.value.code == 1
    assert "[ERROR]" in capsys.readouterr().err
    assert not out.exists()


def test_write_failure_exits_with_error_not_traceback(monkeypatch, tmp_path, capsys):
    """--out の位置にディレクトリがあり書き出せないとき、OSError の traceback ではなく
    [ERROR] cannot write で SystemExit する。"""
    out = _run(monkeypatch, tmp_path)
    out.mkdir(parents=True)  # os.replace(file -> directory) fails with OSError
    with pytest.raises(SystemExit) as exc:
        fp.main()
    assert str(exc.value.code).startswith("[ERROR] cannot write --out")
    assert not [p for p in out.parent.iterdir() if p.name.endswith(".tmp")]


def test_write_failure_after_partial_fetch_still_exits_with_write_error(monkeypatch, tmp_path):
    """一部の論文の取得に失敗した状態で書き出しも失敗しても、取得失敗の WARNING は先に出ており、
    終了は [ERROR] cannot write の SystemExit (traceback にならない)。"""
    out = _run(monkeypatch, tmp_path, fail_pids=(2,))
    out.mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        fp.main()
    assert str(exc.value.code).startswith("[ERROR] cannot write --out")


def test_query_path_small_mode_drops_blank_snippets(monkeypatch, tmp_path):
    """--gold-set なしの --query 経路でも、small モードは空白だけの snippet を出力しない。"""
    out = tmp_path / "out" / "chunks.json"
    monkeypatch.setattr(fp, "fetch_papers", lambda api: [{"id": 1}])
    monkeypatch.setattr(
        fp,
        "fetch_chunks_for_paper",
        lambda api, pid, query, *a, **kw: [_chunk(pid, 0, "  \n "), _chunk(pid, 1)],
    )
    monkeypatch.setattr(sys, "argv", ["fetch_papers.py", "--out", str(out)])
    fp.main()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [c["chunk_index"] for c in data] == [1]
