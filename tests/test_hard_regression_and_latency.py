"""Tests for the baseline drop check (#202) and latency reporting in evaluate()."""

from __future__ import annotations

import json
import math
import sys

import pytest

from eval import check_regression
from eval.check_regression import check_baseline
from eval.evaluate import evaluate
from eval.metrics import percentile
from nugget_rag.paper_registry import ARXIV_MAP

RESULT = {
    "modes": ["full_chunk", "nugget"],  # evaluate() always reports its mode list (#181)
    "full_chunk": {"recall": 0.5},
    "nugget": {"recall": 0.2},
}


def _baseline(tmp_path, full=0.525, nugget=0.2):
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps({"full_chunk": {"recall": full}, "nugget": {"recall": nugget}}))
    return str(p)


def test_baseline_within_max_drop_passes(tmp_path):
    failures, note = check_baseline(RESULT, _baseline(tmp_path), max_drop=0.05)
    assert failures == [] and note == ""


def test_baseline_drop_over_max_fails(tmp_path):
    failures, _ = check_baseline(RESULT, _baseline(tmp_path, full=0.7), max_drop=0.05)
    assert len(failures) == 1 and "full_chunk" in failures[0]


def test_baseline_improvement_is_not_a_failure(tmp_path):
    failures, _ = check_baseline(RESULT, _baseline(tmp_path, full=0.1, nugget=0.0), max_drop=0.0)
    assert failures == []


def _drop_failures(tmp_path, base, now, max_drop):
    """check_baseline failures for a full_chunk-only run (one mode keeps the assertions simple)."""
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps({"full_chunk": {"recall": base}}))
    result = {"modes": ["full_chunk"], "full_chunk": {"recall": now}}
    failures, note = check_baseline(result, str(p), max_drop=max_drop)
    assert note == ""
    return failures


@pytest.mark.parametrize(
    ("base", "now", "max_drop"),
    [
        (0.75, 0.5, 0.25),  # exact in binary: drop == max_drop with no rounding error
        (0.55, 0.5, 0.05),  # 0.55 - 0.5 == 0.05000000000000004; round() absorbs it
        (0.95, 0.90, 0.05),  # 0.95 - 0.90 == 0.04999999999999993 (below, but also not exact)
        (0.5, 0.5, 0.0),  # no drop at max_drop 0.0
    ],
)
def test_baseline_drop_equal_to_max_drop_passes(tmp_path, base, now, max_drop):
    assert _drop_failures(tmp_path, base, now, max_drop) == []


@pytest.mark.parametrize(
    ("base", "now", "max_drop", "dropped"),
    [
        (0.751, 0.5, 0.25, "0.251"),
        (0.551, 0.5, 0.05, "0.051"),
        (0.951, 0.90, 0.05, "0.051"),
        (0.501, 0.5, 0.0, "0.001"),
    ],
)
def test_baseline_drop_one_milli_over_max_drop_fails(tmp_path, base, now, max_drop, dropped):
    failures = _drop_failures(tmp_path, base, now, max_drop)
    assert len(failures) == 1
    assert "full_chunk" in failures[0] and f"dropped {dropped}" in failures[0]


@pytest.mark.parametrize(("base", "now", "max_drop"), [(0.75, 0.5, 0.25), (0.55, 0.5, 0.05)])
def test_baseline_max_drop_has_no_tolerance_beyond_rounding(tmp_path, base, now, max_drop):
    # The rounded drop equals max_drop exactly: one ulp tighter FAILs, one ulp looser PASSes,
    # so no epsilon is added to the comparison (the `>` vs `>=` choice is pinned by the
    # equal-to-max_drop test above).
    tighter = math.nextafter(max_drop, 0.0)
    looser = math.nextafter(max_drop, 1.0)
    assert len(_drop_failures(tmp_path, base, now, tighter)) == 1
    assert _drop_failures(tmp_path, base, now, looser) == []


def test_baseline_sub_milli_float_noise_is_absorbed_by_rounding(tmp_path):
    # An ulp either side of the recall values must not flip the verdict at the boundary.
    base = math.nextafter(0.55, 1.0)
    now = math.nextafter(0.5, 0.0)
    assert _drop_failures(tmp_path, base, now, 0.05) == []


def test_baseline_missing_file_is_skipped(tmp_path):
    failures, note = check_baseline(RESULT, str(tmp_path / "nope.json"), max_drop=0.05)
    assert failures == [] and "skipped" in note


def test_baseline_invalid_file_exits(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"full_chunk": 1}')
    with pytest.raises(SystemExit) as exc:
        check_baseline(RESULT, str(p), max_drop=0.05)
    assert "invalid baseline" in str(exc.value.code)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), -0.1, 1.5])
def test_baseline_non_finite_or_out_of_range_recall_exits(tmp_path, bad):
    # json.dumps emits NaN/Infinity by default; NaN would make `drop > max_drop` always False (#389).
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"full_chunk": {"recall": bad}, "nugget": {"recall": 0.2}}))
    with pytest.raises(SystemExit) as exc:
        check_baseline(RESULT, str(p), max_drop=0.05)
    assert "invalid baseline" in str(exc.value.code)


def _write_main_inputs(tmp_path):
    pid = ARXIV_MAP["2410.10071"]
    chunks = [{"paper_id": pid, "text": "alpha beta gamma", "nugget": "alpha beta gamma"}]
    gold = [{"arxiv_id": "2410.10071", "query": "alpha", "answer_spans": ["alpha beta"]}]
    c, g = tmp_path / "c.json", tmp_path / "g.json"
    c.write_text(json.dumps(chunks))
    g.write_text(json.dumps(gold))
    return c, g


def _run_main(monkeypatch, tmp_path, *extra):
    c, g = _write_main_inputs(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["check_regression.py", "--chunks", str(c), "--gold", str(g), *extra]
    )
    check_regression.main()


def test_main_baseline_drop_fails_unless_advisory(monkeypatch, tmp_path, capsys):
    base = _baseline(tmp_path, full=1.0, nugget=1.0)  # actual recall is 1.0 -> no drop
    _run_main(monkeypatch, tmp_path, "--baseline", base)
    assert "[PASS]" in capsys.readouterr().out


def test_main_baseline_regression_exit_1(monkeypatch, tmp_path):
    # force a recorded baseline above reality by requiring a gold span that is absent
    c, g = _write_main_inputs(tmp_path)
    g.write_text(
        json.dumps([{"arxiv_id": "2410.10071", "query": "alpha", "answer_spans": ["zzz"]}])
    )
    base = _baseline(tmp_path, full=0.9, nugget=0.9)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--chunks",
            str(c),
            "--gold",
            str(g),
            "--threshold",
            "0",
            "--baseline",
            base,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        check_regression.main()
    assert exc.value.code == 1


def test_main_baseline_regression_advisory_exits_0(monkeypatch, tmp_path, capsys):
    c, g = _write_main_inputs(tmp_path)
    g.write_text(
        json.dumps([{"arxiv_id": "2410.10071", "query": "alpha", "answer_spans": ["zzz"]}])
    )
    base = _baseline(tmp_path, full=0.9, nugget=0.9)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_regression.py",
            "--chunks",
            str(c),
            "--gold",
            str(g),
            "--threshold",
            "0",
            "--baseline",
            base,
            "--advisory",
        ],
    )
    check_regression.main()  # must not raise
    out = capsys.readouterr().out
    assert "[WARN]" in out and "advisory" in out


def test_percentile_nearest_rank():
    assert percentile([], 95) == 0.0
    assert percentile([5.0], 50) == 5.0
    vals = [float(i) for i in range(1, 101)]
    assert percentile(vals, 50) == 50.0
    assert percentile(vals, 95) == 95.0


def test_percentile_boundaries_and_float_pct():
    # n=1: every pct returns the only value.
    for pct in (0, 50, 95, 99, 100):
        assert percentile([7.0], pct) == 7.0
    # pct=0 -> first (min), pct=100 -> last (max), regardless of input order.
    assert percentile([3.0, 1.0, 2.0], 0) == 1.0
    assert percentile([3.0, 1.0, 2.0], 100) == 3.0
    # n divisible vs not divisible by the pct step: rank = ceil(n * pct / 100).
    ten = [float(i) for i in range(1, 11)]
    assert percentile(ten, 50) == 5.0  # 10 * 50 / 100 = 5 exactly
    assert percentile(ten, 95) == 10.0  # ceil(9.5) = 10
    assert percentile(ten, 99) == 10.0
    seven = [float(i) for i in range(1, 8)]
    assert percentile(seven, 50) == 4.0  # ceil(3.5) = 4
    # float pct must not be pushed over an integer rank by rounding error.
    hundred = [float(i) for i in range(1, 101)]
    assert percentile(hundred, 50.0) == 50.0
    assert percentile(hundred, 99.9) == 100.0
    assert percentile(hundred, 99.0) == 99.0
    thousand = [float(i) for i in range(1, 1001)]
    assert percentile(thousand, 99.9) == 999.0


def test_evaluate_reports_latency_without_embed():
    pid = ARXIV_MAP["2410.10071"]
    chunks = {pid: [{"paper_id": pid, "text": "alpha beta gamma"}]}
    gold = [{"arxiv_id": "2410.10071", "query": "alpha", "answer_spans": ["alpha"]}]
    lat = evaluate(chunks, gold)["latency_ms"]
    assert set(lat) == {"full_chunk", "nugget"}
    assert lat["nugget"]["p95"] >= lat["nugget"]["p50"] >= 0


def test_evaluate_separates_embed_time():
    pid = ARXIV_MAP["2410.10071"]
    chunks = {pid: [{"paper_id": pid, "text": "alpha beta gamma. delta epsilon."}]}
    gold = [{"arxiv_id": "2410.10071", "query": "alpha", "answer_spans": ["alpha"]}]
    calls = []

    def fake_embed(texts):
        calls.append(len(texts))
        return [[1.0, 0.0] for _ in texts]

    lat = evaluate(chunks, gold, embed_fn=fake_embed)["latency_ms"]
    assert calls, "embed_fn must be called through the timing wrapper"
    assert "nugget_embed_calls" in lat
