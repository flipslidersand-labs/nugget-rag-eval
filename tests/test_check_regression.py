"""Tests for eval/check_regression.py — main() PASS / FAIL paths."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from nugget_rag.paper_registry import ARXIV_MAP


def _write_json(path, data):
    path.write_text(json.dumps(data))


def _passing_data(tmp_path):
    """Chunks and gold where both full-chunk and nugget recall = 1.0."""
    paper_id = ARXIV_MAP["2410.10071"]  # == 1
    chunks = [
        {"paper_id": paper_id, "text": "correct answer here", "nugget": "correct answer here"}
    ]
    gold = [{"arxiv_id": "2410.10071", "query": "q", "answer_spans": ["correct answer here"]}]
    c_path, g_path = tmp_path / "chunks.json", tmp_path / "gold.json"
    _write_json(c_path, chunks)
    _write_json(g_path, gold)
    return c_path, g_path


def _failing_data(tmp_path):
    """Chunks and gold where recall = 0 (no answer match)."""
    chunks = [{"paper_id": 1, "text": "totally unrelated content", "nugget": "totally unrelated"}]
    gold = [{"paper_id": 1, "query": "q", "answer_spans": ["missing answer"]}]
    c_path, g_path = tmp_path / "chunks.json", tmp_path / "gold.json"
    _write_json(c_path, chunks)
    _write_json(g_path, gold)
    return c_path, g_path


# ── subprocess runner ─────────────────────────────────────────────────────────


def _run_main(args: list[str]) -> subprocess.CompletedProcess:
    """Run check_regression.py as a subprocess.

    Returns a CompletedProcess with .stdout, .stderr, and .returncode.
    Uses a fresh interpreter each call — zero shared module state.
    """
    import pathlib

    repo_root = str(pathlib.Path(__file__).parent.parent)
    return subprocess.run(
        [sys.executable, "-m", "eval.check_regression", *args],
        capture_output=True,
        text=True,
        cwd=repo_root,
    )


# ── PASS tests ────────────────────────────────────────────────────────────────


def test_main_pass_exits_zero(tmp_path):
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.5"])
    assert result.returncode == 0
    assert "[PASS]" in result.stdout


def test_main_pass_prints_recall_values(tmp_path):
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.5"])
    assert "full-chunk" in result.stdout
    assert "nugget" in result.stdout
    assert "threshold" in result.stdout


def test_main_pass_custom_threshold(tmp_path):
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.1"])
    assert "[PASS]" in result.stdout
    assert "0.1" in result.stdout


def test_main_pass_custom_top_k(tmp_path):
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(
        ["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.5", "--top-k", "3"]
    )
    assert "[PASS]" in result.stdout
    assert "Recall@3" in result.stdout


# ── FAIL tests ────────────────────────────────────────────────────────────────


def test_main_fail_exits_one_on_low_recall(tmp_path):
    c_path, g_path = _failing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.95"])
    assert result.returncode == 1


def test_main_fail_prints_fail_message(tmp_path):
    c_path, g_path = _failing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.95"])
    assert "[FAIL]" in result.stdout
    assert "Recall regression" in result.stdout


def test_main_fail_mentions_both_failing_modes(tmp_path):
    c_path, g_path = _failing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.95"])
    assert "full-chunk" in result.stdout
    assert "nugget" in result.stdout


def test_main_fail_threshold_zero_still_passes(tmp_path):
    """threshold=0.0 means any recall (even 0.0) passes."""
    c_path, g_path = _failing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.0"])
    assert "[PASS]" in result.stdout


def test_main_default_threshold_is_0_95(tmp_path):
    """Running without --threshold uses 0.95 default and prints it."""
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert "0.95" in result.stdout


# ── arxiv_id-keyed chunks (PR #78 追加テスト) ────────────────────────────────


def test_arxiv_id_only_chunks_do_not_raise_key_error(tmp_path):
    """arxiv_id のみを持つチャンク（paper_id なし）でも KeyError が出ない。"""
    chunks = [{"arxiv_id": "2410.10071", "text": "answer text", "nugget": "answer text"}]
    gold = [{"arxiv_id": "2410.10071", "query": "q", "answer_spans": ["answer"]}]
    c_path, g_path = tmp_path / "c.json", tmp_path / "g.json"
    _write_json(c_path, chunks)
    _write_json(g_path, gold)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.0"])
    assert "KeyError" not in result.stderr, "KeyError が発生した"


# ── --verbose flag ────────────────────────────────────────────────────────────


def test_verbose_on_fail_prints_nugget_miss_to_stderr(tmp_path):
    """--verbose + FAIL: 失敗クエリの情報が stderr に出力される。"""
    paper_id = ARXIV_MAP["2410.10071"]
    chunks = [{"paper_id": paper_id, "text": "unrelated content here", "nugget": "unrelated"}]
    gold = [{"arxiv_id": "2410.10071", "query": "KV cache", "answer_spans": ["KV cache"]}]
    c_path, g_path = tmp_path / "c.json", tmp_path / "g.json"
    _write_json(c_path, chunks)
    _write_json(g_path, gold)
    result = _run_main(
        [
            "--chunks",
            str(c_path),
            "--gold",
            str(g_path),
            "--threshold",
            "0.95",
            "--verbose",
        ]
    )
    assert result.returncode == 1
    assert "Nugget Recall Misses" in result.stderr


def test_verbose_not_set_no_miss_output(tmp_path):
    """--verbose なし: stderr に Nugget Recall Misses が出ない。"""
    paper_id = ARXIV_MAP["2410.10071"]
    chunks = [{"paper_id": paper_id, "text": "unrelated", "nugget": "unrelated"}]
    gold = [{"arxiv_id": "2410.10071", "query": "KV cache", "answer_spans": ["KV cache"]}]
    c_path, g_path = tmp_path / "c.json", tmp_path / "g.json"
    _write_json(c_path, chunks)
    _write_json(g_path, gold)
    result = _run_main(
        [
            "--chunks",
            str(c_path),
            "--gold",
            str(g_path),
            "--threshold",
            "0.95",
        ]
    )
    assert result.returncode == 1
    assert "Nugget Recall Misses" not in result.stderr


# ── error handling: missing / invalid files (#103) ────────────────────────────


def test_missing_chunks_file_exits_with_message(tmp_path):
    """--chunks に存在しないファイルを渡すと argparse 段階でエラーメッセージが出る。"""
    g_path = tmp_path / "gold.json"
    _write_json(g_path, [])
    result = _run_main(["--chunks", str(tmp_path / "no_such.json"), "--gold", str(g_path)])
    assert result.returncode != 0
    assert "file not found" in result.stderr


def test_missing_gold_file_exits_with_message(tmp_path):
    """--gold に存在しないファイルを渡すと argparse 段階でエラーメッセージが出る。"""
    c_path = tmp_path / "chunks.json"
    _write_json(c_path, [])
    result = _run_main(["--chunks", str(c_path), "--gold", str(tmp_path / "no_such.json")])
    assert result.returncode != 0
    assert "file not found" in result.stderr


def test_negative_threshold_rejected_at_argparse(tmp_path):
    """負の --threshold は argparse エラー (exit 2)。CI 常時 PASS を防ぐ。"""
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "-0.1"])
    assert result.returncode == 2
    assert "must be in [0, 1]" in result.stderr


def test_threshold_above_one_rejected_at_argparse(tmp_path):
    """1 超の --threshold は argparse エラー (exit 2)。常時 FAIL を防ぐ。"""
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "1.1"])
    assert result.returncode == 2
    assert "must be in [0, 1]" in result.stderr


@pytest.mark.parametrize("flag", ["--threshold", "--max-drop"])
def test_nan_rejected_at_argparse(tmp_path, flag):
    """NaN の --threshold / --max-drop は argparse エラー (exit 2)。比較が常に偽になり PASS するのを防ぐ。"""
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), flag, "nan"])
    assert result.returncode == 2
    assert "must be in [0, 1]" in result.stderr


def test_top_k_zero_rejected_at_argparse(tmp_path):
    """--top-k 0 は argparse エラー (exit 2)。空 retrieval による偽 FAIL を防ぐ。"""
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--top-k", "0"])
    assert result.returncode == 2
    assert "must be >= 1" in result.stderr


def test_invalid_gold_schema_prints_error_not_traceback(tmp_path):
    """gold スキーマ不正時は traceback でなく [ERROR] 1 行 + exit 1。"""
    c_path, _ = _passing_data(tmp_path)
    g_path = tmp_path / "bad_gold.json"
    _write_json(g_path, [{"query": "q"}])  # missing required fields
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert result.returncode == 1
    assert "[ERROR]" in result.stderr
    assert "Traceback" not in result.stderr


def test_invalid_json_chunks_exits_with_error_message(tmp_path):
    """不正 JSON の --chunks は [ERROR] メッセージを出して終了する。"""
    c_path = tmp_path / "chunks.json"
    c_path.write_text("{{not json")
    g_path = tmp_path / "gold.json"
    _write_json(g_path, [])
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert result.returncode != 0
    assert "ERROR" in result.stderr


# ── validate_chunks: chunks schema errors exit 1 with [ERROR] (#149) ──────────


def test_chunks_dict_instead_of_list_exits_with_error(tmp_path):
    """chunks が JSON オブジェクト（dict）の場合は [ERROR] + exit 1。"""
    c_path = tmp_path / "bad_chunks.json"
    c_path.write_text(json.dumps({"paper_id": 1, "text": "x"}))
    # gold は非空にする (空だと validate_chunks を外しても gold 側のエラーで通る)
    _, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert result.returncode != 0
    assert "[ERROR]" in result.stderr


def test_chunks_missing_id_exits_with_error(tmp_path):
    """ID フィールドが両方欠落した chunk は [ERROR] + exit 1。"""
    c_path = tmp_path / "bad_chunks.json"
    _write_json(c_path, [{"text": "some content"}])
    # gold は非空にする (空だと validate_chunks を外しても gold 側のエラーで通る)
    _, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert result.returncode != 0
    assert "[ERROR]" in result.stderr
    assert "chunks[0]" in result.stderr  # validate_chunks 由来のメッセージ


def test_chunks_missing_text_exits_with_error(tmp_path):
    """text フィールドが欠落した chunk は [ERROR] + exit 1。"""
    c_path = tmp_path / "bad_chunks.json"
    _write_json(c_path, [{"paper_id": 1}])
    # gold は非空にする (空だと validate_chunks を外しても gold 側のエラーで通る)
    _, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert result.returncode != 0
    assert "[ERROR]" in result.stderr


def _unmatched_data(tmp_path):
    """chunks は 2410.10071 だけ、gold は 2508.11836 だけ (gold の paper キーが全件 chunks に無い)。"""
    c_path, g_path = tmp_path / "chunks.json", tmp_path / "gold.json"
    _write_json(
        c_path,
        [{"paper_id": ARXIV_MAP["2410.10071"], "text": "chunk body", "nugget": "chunk body"}],
    )
    _write_json(
        g_path,
        [{"arxiv_id": "2508.11836", "query": "SECRET-QUERY", "answer_spans": ["SECRET-SPAN"]}],
    )
    return c_path, g_path


@pytest.mark.parametrize("extra", [[], ["--advisory"]])
def test_gold_keys_all_missing_from_chunks_exits_with_error(tmp_path, extra):
    """gold の paper キーが全件 chunks に無いと [ERROR] + exit 1 (traceback も [PASS] も出さない)。"""
    c_path, g_path = _unmatched_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), *extra])
    assert result.returncode == 1
    assert result.stderr.startswith("[ERROR] no gold paper key found in chunks")
    # 原因のキー (2508.11836 の登録済み paper_id) を示す
    assert f"examples: ['{ARXIV_MAP['2508.11836']}']" in result.stderr
    assert "Traceback" not in result.stderr
    assert "[PASS]" not in result.stdout
    # クエリや正解スパンの中身はメッセージに出さない
    assert "SECRET-QUERY" not in result.stderr
    assert "SECRET-SPAN" not in result.stderr


def test_gold_keys_all_missing_does_not_write_baseline(tmp_path):
    """--write-baseline 付きでも、全件キー不一致なら基準ファイルを作らず exit 1。"""
    c_path, g_path = _unmatched_data(tmp_path)
    b_path = tmp_path / "baseline.json"
    result = _run_main(
        ["--chunks", str(c_path), "--gold", str(g_path), "--write-baseline", str(b_path)]
    )
    assert result.returncode == 1
    assert result.stderr.startswith("[ERROR] no gold paper key found in chunks")
    assert "[WRITTEN]" not in result.stdout
    assert not b_path.exists()


@pytest.mark.parametrize(
    "parent_is_file", [False, True], ids=["missing-parent", "parent-is-a-file"]
)
def test_write_baseline_unwritable_path_is_an_error_not_a_traceback(tmp_path, parent_is_file):
    c_path, g_path = _passing_data(tmp_path)
    if parent_is_file:
        (tmp_path / "afile").write_text("x", encoding="utf-8")
        b_path = tmp_path / "afile" / "baseline.json"
    else:
        b_path = tmp_path / "no_such_dir" / "baseline.json"
    result = _run_main(
        ["--chunks", str(c_path), "--gold", str(g_path), "--write-baseline", str(b_path)]
    )
    assert result.returncode == 1
    assert result.stderr.startswith("[ERROR] cannot write baseline: ")
    assert "Traceback" not in result.stderr
    assert "[WRITTEN]" not in result.stdout


@pytest.mark.parametrize("which", [0, 1, 2], ids=["missing-parent", "parent-is-a-file", "is-a-dir"])
def test_write_baseline_bad_path_fails_before_the_evaluation(monkeypatch, tmp_path, capsys, which):
    import eval.check_regression as cr

    c_path, g_path = _passing_data(tmp_path)
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    bad = [tmp_path / "no_such_dir" / "b.json", tmp_path / "afile" / "b.json", tmp_path][which]
    monkeypatch.setattr(
        sys,
        "argv",
        ["check_regression", "--chunks", str(c_path), "--gold", str(g_path)]
        + ["--write-baseline", str(bad)],
    )

    def must_not_run(*a, **k):
        raise AssertionError("evaluation started although --write-baseline cannot be written")

    monkeypatch.setattr(cr, "evaluate", must_not_run)
    with pytest.raises(SystemExit) as exc:
        cr.main()
    assert str(exc.value.code).startswith("[ERROR] cannot write baseline: ")
    assert capsys.readouterr().out == ""


def test_write_baseline_without_the_option_does_not_precheck_anything(monkeypatch, tmp_path):
    import eval.check_regression as cr

    c_path, g_path = _passing_data(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["check_regression", "--chunks", str(c_path)] + ["--gold", str(g_path)]
    )

    def must_not_run(*a, **k):
        raise AssertionError("precheck ran without --write-baseline")

    monkeypatch.setattr(cr, "require_writable_parent", must_not_run)
    cr.main()  # PASS path returns normally


def test_write_baseline_overwrites_an_existing_baseline(tmp_path):
    c_path, g_path = _passing_data(tmp_path)
    b_path = tmp_path / "baseline.json"
    b_path.write_text("old", encoding="utf-8")
    result = _run_main(
        ["--chunks", str(c_path), "--gold", str(g_path), "--write-baseline", str(b_path)]
    )
    assert result.returncode == 0
    assert "[WRITTEN] baseline" in result.stdout
    assert json.loads(b_path.read_text(encoding="utf-8"))  # replaced, valid JSON


def test_gold_keys_partly_missing_warns_and_continues(tmp_path):
    """gold の一部のキーだけ chunks に無いときはエラーにせず、[WARN] を出して評価を続ける。"""
    c_path, g_path = _passing_data(tmp_path)
    gold = json.loads(g_path.read_text())
    gold.append({"arxiv_id": "2508.11836", "query": "q2", "answer_spans": ["x"]})
    _write_json(g_path, gold)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.4"])
    assert result.returncode == 0
    key = ARXIV_MAP["2508.11836"]
    assert f"[WARN] 1/2 gold queries have no chunks (keys not in chunks data): ['{key}']" in (
        result.stderr
    )
    assert "[ERROR]" not in result.stderr
    assert "[PASS]" in result.stdout


def test_chunks_empty_text_exits_with_error(tmp_path):
    """text が空文字列の chunk は [ERROR] + exit 1（サイレント recall 低下を防ぐ）。"""
    c_path = tmp_path / "bad_chunks.json"
    _write_json(c_path, [{"paper_id": 1, "text": ""}])
    # gold は非空にする (空だと validate_chunks を外しても gold 側のエラーで通る)
    _, g_path = _passing_data(tmp_path)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert result.returncode != 0
    assert "[ERROR]" in result.stderr


# ── real data gate (#140) ─────────────────────────────────────────────────────


def test_real_data_files_are_committed():
    """CI 実データゲートが参照するファイルがリポジトリに存在する。"""
    import pathlib

    repo_root = pathlib.Path(__file__).parent.parent
    assert (repo_root / "data" / "chunks_large.json").is_file()
    assert (repo_root / "eval" / "gold_set_ci.json").is_file()


def test_real_data_gate_passes_threshold():
    """実データ（chunks_large + gold_set_ci）で Recall@5 >= 0.95 を満たす。"""
    result = _run_main(
        [
            "--chunks",
            "data/chunks_large.json",
            "--gold",
            "eval/gold_set_ci.json",
            "--threshold",
            "0.95",
        ]
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[PASS]" in result.stdout


# ── #269: non-string text / query exit 1 with [ERROR], no traceback ──────────


@pytest.mark.parametrize("text", [123, "   "])
def test_chunks_non_string_or_blank_text_exits_with_error(tmp_path, text):
    # gold は空でない (paper_id=1 に当たる) ものを使う。gold が空だと chunks が
    # 評価されず、検証が無くてもトレースバックが出ないため検出力がなくなる。
    _, g_path = _passing_data(tmp_path)
    c_path = tmp_path / "bad_chunks.json"
    _write_json(c_path, [{"paper_id": 1, "text": text}])
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert result.returncode == 1
    assert "[ERROR]" in result.stderr
    assert "Traceback" not in result.stderr


def test_gold_non_string_query_exits_with_error(tmp_path):
    c_path, _ = _passing_data(tmp_path)
    g_path = tmp_path / "bad_gold.json"
    _write_json(g_path, [{"arxiv_id": "2410.10071", "query": 123, "answer_spans": ["x"]}])
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path)])
    assert result.returncode == 1
    assert "[ERROR]" in result.stderr
    assert "Traceback" not in result.stderr


def _result(hits, n=37, shown=0.5):
    return {"n_queries": n, "full_chunk": {"recall": shown}, "hits": hits}


def test_raw_recall_uses_hits_over_n():
    from eval.check_regression import raw_recall

    assert raw_recall(_result({"full_chunk": 3}, n=4), "full_chunk") == 0.75


def test_raw_recall_falls_back_to_displayed_value_on_invalid_hits():
    from eval.check_regression import raw_recall

    invalid = [
        None,  # hits itself is None
        "full_chunk",  # hits is a string
        [1, 2],  # hits is a list
        {"full_chunk": None},
        {"full_chunk": "3"},
        {"full_chunk": True},
        {"full_chunk": 3.5},
        {"full_chunk": -1},
        {"full_chunk": 99},  # more hits than queries
    ]
    for hits in invalid:
        assert raw_recall(_result(hits), "full_chunk") == 0.5, hits


def test_raw_recall_falls_back_on_invalid_n_queries():
    from eval.check_regression import raw_recall

    for n in (None, 0, "37", -5):
        assert raw_recall(_result({"full_chunk": 3}, n=n), "full_chunk") == 0.5, n


# ── #302: baseline のモード・top_k・gold・n の照合 ─────────────────────────────


def _run_with_baseline(tmp_path, baseline, extra=()):
    c_path, g_path = _passing_data(tmp_path)
    b_path = tmp_path / "baseline.json"
    _write_json(b_path, baseline)
    args = ["--chunks", str(c_path), "--gold", str(g_path), "--baseline", str(b_path), *extra]
    return _run_main(args), g_path


def test_baseline_empty_list_fails_with_mode_names(tmp_path):
    result, _ = _run_with_baseline(tmp_path, [])
    assert result.returncode == 1, result.stdout
    assert "[FAIL]" in result.stdout
    assert "full_chunk" in result.stdout and "nugget" in result.stdout


def test_baseline_unknown_mode_name_fails_and_shows_both_mode_sets(tmp_path):
    result, _ = _run_with_baseline(tmp_path, {"full": {"recall": 0.9}})
    assert result.returncode == 1, result.stdout
    assert "full" in result.stdout and "nugget" in result.stdout


def test_baseline_mode_mismatch_is_warn_under_advisory(tmp_path):
    result, _ = _run_with_baseline(tmp_path, {"full": {"recall": 0.9}}, ["--advisory"])
    assert result.returncode == 0
    assert "[WARN]" in result.stdout


def test_baseline_top_k_mismatch_fails(tmp_path):
    base = {"top_k": 5, "full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result, _ = _run_with_baseline(tmp_path, base, ["--top-k", "10"])
    assert result.returncode == 1, result.stdout
    assert "top_k" in result.stdout


def test_baseline_n_mismatch_fails(tmp_path):
    base = {"n": 37, "full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result, _ = _run_with_baseline(tmp_path, base)
    assert result.returncode == 1, result.stdout
    assert "baseline n 37 != current n 1" in result.stdout


def test_baseline_gold_mismatch_fails(tmp_path):
    base = {"gold": "eval/gold_set_hard.json", "full_chunk": {"recall": 1.0}}
    result, _ = _run_with_baseline(tmp_path, base)
    assert result.returncode == 1, result.stdout
    assert "gold" in result.stdout


def test_baseline_without_metadata_keys_still_passes(tmp_path):
    base = {"full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result, _ = _run_with_baseline(tmp_path, base)
    assert result.returncode == 0, result.stdout + result.stderr


def test_baseline_matching_metadata_passes(tmp_path):
    c_path, g_path = _passing_data(tmp_path)
    base = {
        "gold": str(g_path),
        "top_k": 5,
        "n": 1,
        "full_chunk": {"recall": 1.0},
        "nugget": {"recall": 1.0},
    }
    b_path = tmp_path / "baseline.json"
    _write_json(b_path, base)
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--baseline", str(b_path)])
    assert result.returncode == 0, result.stdout + result.stderr


# 存在しない --baseline は失敗ではなく「比較スキップ + [NOTE]」。現状の挙動を固定する。
# [NOTE] は stdout に出る (stderr は診断専用で空)。--json など機械可読の出力は無い。


def test_missing_baseline_is_skipped_with_note_and_exit_0(tmp_path):
    c_path, g_path = _passing_data(tmp_path)
    missing = tmp_path / "none.json"
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--baseline", str(missing)])
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"[NOTE] baseline not found ({missing}); drop check skipped" in result.stdout
    assert "[NOTE]" not in result.stderr
    assert "[PASS]" in result.stdout


def test_missing_baseline_does_not_disable_threshold_gate(tmp_path):
    c_path, g_path = _failing_data(tmp_path)
    missing = tmp_path / "none.json"
    result = _run_main(["--chunks", str(c_path), "--gold", str(g_path), "--baseline", str(missing)])
    assert result.returncode == 1, result.stdout + result.stderr
    assert "[NOTE] baseline not found" in result.stdout
    assert "[FAIL] Recall regression detected" in result.stdout


def test_baseline_directory_is_skipped_like_missing_file(tmp_path):
    # check_baseline は Path.is_file() で判定するため、ディレクトリも同じスキップ扱い。
    c_path, g_path = _passing_data(tmp_path)
    result = _run_main(
        ["--chunks", str(c_path), "--gold", str(g_path), "--baseline", str(tmp_path)]
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[NOTE] baseline not found" in result.stdout
    assert "drop check skipped" in result.stdout


def test_real_baseline_hard_matches_current_run_settings(monkeypatch):
    """eval/baseline_hard.json (README の呼び出し形式) が照合で FAIL にならない。"""
    import pathlib

    from eval.check_regression import check_baseline

    repo_root = pathlib.Path(__file__).parent.parent
    # README の呼び出しはリポジトリルートからの相対指定。cwd に依存しないよう固定する。
    monkeypatch.chdir(repo_root)
    gold = json.loads((repo_root / "eval" / "gold_set_hard.json").read_text(encoding="utf-8"))
    baseline = json.loads((repo_root / "eval" / "baseline_hard.json").read_text(encoding="utf-8"))
    result = {"modes": ["full_chunk", "nugget"], "n_queries": len(gold)}
    for mode in result["modes"]:
        result[mode] = {"recall": baseline[mode]["recall"]}
    failures, note = check_baseline(
        result,
        str(repo_root / "eval" / "baseline_hard.json"),
        0.05,
        top_k=5,
        gold_path="eval/gold_set_hard.json",
    )
    assert failures == [] and note == ""


def test_ci_gold_gate_passes_with_baseline_gold(monkeypatch):
    """CI の実データゲート (--baseline eval/baseline_gold.json --max-drop 0.0) が現在の実測で通る。"""
    import pathlib

    repo_root = pathlib.Path(__file__).parent.parent
    monkeypatch.chdir(repo_root)  # CI と同じくリポジトリルートから実行する
    result = _run_main(
        [
            "--chunks",
            "data/chunks_large.json",
            "--gold",
            "eval/gold_set_ci.json",
            "--threshold",
            "0.95",
            "--baseline",
            "eval/baseline_gold.json",
            "--max-drop",
            "0.0",
        ]
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "[PASS]" in result.stdout


def _gold_check(baseline_gold, gold_path, tmp_path):
    from eval.check_regression import check_baseline

    b = tmp_path / "b.json"
    _write_json(b, {"gold": baseline_gold, "full_chunk": {"recall": 0.5}})
    result = {"modes": ["full_chunk"], "n_queries": 1, "full_chunk": {"recall": 0.5}}
    return check_baseline(result, str(b), 0.05, top_k=5, gold_path=gold_path)[0]


def test_baseline_gold_is_cwd_independent(tmp_path, monkeypatch):
    import pathlib

    repo_root = pathlib.Path(__file__).parent.parent
    abs_gold = str(repo_root / "eval" / "gold_set_hard.json")
    monkeypatch.chdir(tmp_path)  # outside the repository
    assert _gold_check("eval/gold_set_hard.json", abs_gold, tmp_path) == []
    monkeypatch.chdir(repo_root / "eval")
    assert _gold_check("eval/gold_set_hard.json", "gold_set_hard.json", tmp_path) == []
    assert _gold_check("eval/gold_set_hard.json", "./gold_set_hard.json", tmp_path) == []
    monkeypatch.chdir(repo_root)
    assert _gold_check("eval/gold_set_hard.json", "./eval/gold_set_hard.json", tmp_path) == []


def test_baseline_gold_different_file_fails_from_any_cwd(tmp_path, monkeypatch):
    import pathlib

    repo_root = pathlib.Path(__file__).parent.parent
    monkeypatch.chdir(tmp_path)
    other = str(repo_root / "eval" / "gold_set.json")
    failures = _gold_check("eval/gold_set_hard.json", other, tmp_path)
    assert len(failures) == 1 and "gold" in failures[0]


# ── #314: --advisory でも metadata 不一致は「比較不能」と明記する（exit 0 のまま） ──────


def test_advisory_metadata_mismatch_is_warn_exit0_and_says_incomparable(tmp_path):
    base = {"n": 37, "full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result, _ = _run_with_baseline(tmp_path, base, ["--advisory"])
    assert result.returncode == 0, result.stdout
    assert "[WARN]" in result.stdout and "[FAIL]" not in result.stdout
    assert "baseline n 37 != current n 1" in result.stdout  # which item differs is kept
    assert "比較不能" in result.stdout


def test_advisory_top_k_mismatch_says_incomparable(tmp_path):
    base = {"top_k": 5, "full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result, _ = _run_with_baseline(tmp_path, base, ["--top-k", "10", "--advisory"])
    assert result.returncode == 0, result.stdout
    assert "比較不能" in result.stdout


def test_advisory_pure_recall_drop_does_not_say_incomparable(tmp_path):
    c_path, g_path = _failing_data(tmp_path)
    b_path = tmp_path / "baseline.json"
    _write_json(b_path, {"full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}})
    args = ["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0"]
    result = _run_main([*args, "--baseline", str(b_path), "--advisory"])
    assert result.returncode == 0, result.stdout
    assert "[WARN]" in result.stdout and "dropped" in result.stdout
    assert "比較不能" not in result.stdout


def test_non_advisory_metadata_mismatch_still_fails(tmp_path):
    base = {"n": 37, "full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result, _ = _run_with_baseline(tmp_path, base)
    assert result.returncode == 1, result.stdout
    assert "[FAIL]" in result.stdout


# ── 閾値割れと baseline の低下・比較不能が同時に起きたら両方を出す ───────────────────────


def _run_threshold_and_baseline(tmp_path, baseline, extra=()):
    c_path, g_path = _failing_data(tmp_path)
    b_path = tmp_path / "baseline.json"
    _write_json(b_path, baseline)
    args = ["--chunks", str(c_path), "--gold", str(g_path), "--threshold", "0.95"]
    return _run_main([*args, "--baseline", str(b_path), *extra])


def test_threshold_fail_also_prints_baseline_drops(tmp_path):
    base = {"full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result = _run_threshold_and_baseline(tmp_path, base)
    assert result.returncode == 1, result.stdout
    assert "Recall regression detected" in result.stdout
    assert "Baseline check failed" in result.stdout and "dropped" in result.stdout


def test_threshold_fail_also_prints_incomparable_baseline(tmp_path):
    base = {"n": 37, "full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result = _run_threshold_and_baseline(tmp_path, base)
    assert result.returncode == 1, result.stdout
    assert "Recall regression detected" in result.stdout
    assert "baseline n 37 != current n 1" in result.stdout


def test_threshold_fail_under_advisory_still_exits_one_and_shows_baseline(tmp_path):
    base = {"n": 37, "full_chunk": {"recall": 1.0}, "nugget": {"recall": 1.0}}
    result = _run_threshold_and_baseline(tmp_path, base, ["--advisory"])
    assert result.returncode == 1, result.stdout
    assert "Recall regression detected" in result.stdout
    assert "[WARN]" in result.stdout and "baseline n 37 != current n 1" in result.stdout
    assert "比較不能" in result.stdout
    assert "advisory: exit 0" not in result.stdout


# ── MRR in the baseline (a ranking change that Recall@5 cannot see) ──────────


def _real_gate_inputs():
    import pathlib

    from eval.evaluate import load_inputs

    root = pathlib.Path(__file__).parent.parent
    return load_inputs(
        str(root / "data" / "chunks_large.json"), str(root / "eval" / "gold_set_ci.json")
    )


def _evaluate_real(reverse_bm25, monkeypatch):
    from eval.evaluate import EvalConfig, evaluate
    from nugget_rag import retriever

    if reverse_bm25:
        orig = retriever.bm25_scores
        monkeypatch.setattr(retriever, "bm25_scores", lambda q, texts: [-s for s in orig(q, texts)])
    chunks_by_paper, gold = _real_gate_inputs()
    result = evaluate(chunks_by_paper, gold, EvalConfig(top_k=5, match="exact", nugget_window=0))
    return result


def _baseline_from(result, tmp_path, with_mrr):
    from eval.check_regression import build_baseline

    baseline = build_baseline(result, "eval/gold_set_ci.json")
    if not with_mrr:
        for mode in result["modes"]:
            del baseline[mode]["mrr"]
    path = tmp_path / "b.json"
    _write_json(path, baseline)
    return str(path)


def test_write_baseline_records_mrr_and_it_passes_right_after(monkeypatch, tmp_path):
    from eval.check_regression import check_baseline

    result = _evaluate_real(False, monkeypatch)
    path = _baseline_from(result, tmp_path, with_mrr=True)
    recorded = json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    assert recorded["nugget"]["mrr"] == result["nugget"]["mrr"]
    failures, _ = check_baseline(result, path, 0.0, top_k=5, gold_path="eval/gold_set_ci.json")
    assert failures == []


def test_reversed_bm25_fails_full_chunk_mrr_but_not_recall_only(monkeypatch, tmp_path):
    from eval.check_regression import check_baseline

    base_result = _evaluate_real(False, monkeypatch)
    with_mrr = _baseline_from(base_result, tmp_path, with_mrr=True)
    recall_only = tmp_path / "recall_only.json"
    data = json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    for mode in base_result["modes"]:
        del data[mode]["mrr"]
    _write_json(recall_only, data)

    mutated = _evaluate_real(True, monkeypatch)
    gold = "eval/gold_set_ci.json"
    assert mutated["full_chunk"]["recall"] == 1.0  # the gap this guards: recall is blind to it
    assert check_baseline(mutated, str(recall_only), 0.0, top_k=5, gold_path=gold)[0] == []
    failures, _ = check_baseline(mutated, with_mrr, 0.0, top_k=5, gold_path=gold)
    assert any(f.startswith("full_chunk mrr ") for f in failures), failures


def test_committed_baseline_gold_fails_on_reversed_bm25(monkeypatch):
    from eval.check_regression import check_baseline

    mutated = _evaluate_real(True, monkeypatch)
    import pathlib

    committed = str(pathlib.Path(__file__).parent.parent / "eval" / "baseline_gold.json")
    failures, _ = check_baseline(
        mutated, committed, 0.0, top_k=5, gold_path="eval/gold_set_ci.json"
    )
    assert any(f.startswith("full_chunk mrr ") for f in failures), failures


def test_baseline_mrr_out_of_range_is_an_error(tmp_path):
    baseline = {"full_chunk": {"recall": 0.5, "mrr": 1.5}}
    result, _ = _run_with_baseline(tmp_path, baseline)
    assert result.returncode != 0
    assert "mrr" in result.stderr + result.stdout
