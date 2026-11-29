"""Tests for scripts/make_eval_report.py."""

from __future__ import annotations

import json
import sys

import pytest

from eval.schema import build_chunks_index
from nugget_rag.paper_registry import ARXIV_MAP
from scripts import make_eval_report as mr

PID1, PID2 = ARXIV_MAP["2410.10071"], ARXIV_MAP["2508.11836"]
CHUNKS = [
    {
        "paper_id": PID1,
        "arxiv_id": "2410.10071",
        "chunk_indices": [0],
        "text": "Alpha one is here. Beta two is there. Gamma three follows.",
        "score": 1.0,
    },
    {
        "paper_id": PID2,
        "arxiv_id": "2508.11836",
        "chunk_indices": [0],
        "text": "Alpha one appears here too. Delta four ends it.",
        "score": 1.0,
    },
]
GOLD = [{"arxiv_id": "2410.10071", "query": "alpha one", "answer_spans": ["Gamma three follows"]}]


def test_parse_named_variants():
    assert mr.parse_named("B=data/x.json", "p") == ("B", "data/x.json", None)
    assert mr.parse_named("C=data/x.json:normalized", "p") == ("C", "data/x.json", "normalized")
    # a colon that is not a match suffix stays part of the path
    assert mr.parse_named("D=C:/tmp/x.json", "p") == ("D", "C:/tmp/x.json", None)
    for bad in ("nopath", "=x.json", "N="):
        with pytest.raises(ValueError):
            mr.parse_named(bad, "p")


def test_run_matrix_has_one_row_per_combination():
    pools = {"P": (build_chunks_index(CHUNKS), "exact")}
    rows = mr.run_matrix(pools, {"G": GOLD}, windows=[0, 1])
    assert len(rows) == 4  # 1 pool x 1 gold x 2 scopes x 2 windows
    assert {(r["scope"], r["window"]) for r in rows} == {
        ("paper", 0),
        ("paper", 1),
        ("all", 0),
        ("all", 1),
    }
    assert all(r["pool"] == "P" and r["gold"] == "G" for r in rows)


def test_run_matrix_shows_a_coverage_warning_once_with_pool_and_gold(capsys):
    """scope x window で評価は複数回走るが、警告は (pool, gold) ごとに 1 回・名前付き (#391)。"""
    gold = GOLD + [{"arxiv_id": "2512.00001", "query": "x", "answer_spans": ["y"]}]
    pools = {"P": (build_chunks_index(CHUNKS), "exact")}
    rows = mr.run_matrix(pools, {"G": gold}, windows=[0, 1])
    assert len(rows) == 4
    err = capsys.readouterr().err
    assert err.count("[WARN]") == 1
    assert err.startswith("[pool=P gold=G] [WARN] 1/2 gold queries have no chunks")
    assert all("warnings" not in r and "misses" not in r for r in rows)


def test_all_papers_scope_really_widens_the_search_range():
    """The answer lives only in another paper's chunk: invisible in 'paper' scope, found in 'all'."""
    gold = [
        {"arxiv_id": "2410.10071", "query": "delta four", "answer_spans": ["Delta four ends it"]}
    ]
    pools = {"P": (build_chunks_index(CHUNKS), "exact")}
    paper = mr.run_matrix(pools, {"G": gold}, [0], scopes=("paper",))[0]
    allp = mr.run_matrix(pools, {"G": gold}, [0], scopes=("all",))[0]
    assert paper["full_chunk"]["recall"] == 0.0
    assert allp["full_chunk"]["recall"] == 1.0
    assert allp["n_queries"] == paper["n_queries"] == 1  # same gold, only the range differs


def test_markdown_has_both_tables_and_every_row():
    pools = {"P": (build_chunks_index(CHUNKS), "exact")}
    rows = mr.run_matrix(pools, {"G": GOLD}, [0, 1])
    md = mr.format_markdown(rows)
    assert md.count("| P | G |") == 2 * len(rows)  # once per row in each table
    assert "正解論文のみ" in md and "全論文" in md
    assert "McNemar p" in md
    assert ("できる" in md) or ("できない" in md)  # every comparison row states a verdict


def _comparison_cells(md: str) -> list[list[str]]:
    """Cells of every row in the paired-comparison table (after its header)."""
    lines = md.split("### full-chunk と nugget の差（paired）")[1].splitlines()
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in lines if ln.startswith("| P |")]


def test_markdown_shows_dash_not_None_when_recall_retained_is_undefined():
    """full-chunk Recall 0 makes compare() return recall_retained=None; the table must show '-'."""
    gold = [{"arxiv_id": "2410.10071", "query": "alpha one", "answer_spans": ["no such text"]}]
    pools = {"P": (build_chunks_index(CHUNKS), "exact")}
    rows = mr.run_matrix(pools, {"G": gold}, [0], scopes=("paper",))
    assert rows[0]["full_chunk"]["recall"] == 0.0
    assert rows[0]["comparison"]["recall_retained"] is None
    md = mr.format_markdown(rows)
    assert "None" not in md
    (cells,) = _comparison_cells(md)
    assert cells[7] == "-"  # 保持率


def test_markdown_shows_dash_for_every_undefined_comparison_value():
    """token_ratio / recall_retained / CI95 are each None -> '-'; defined values stay as-is."""
    pools = {"P": (build_chunks_index(CHUNKS), "exact")}
    row = mr.run_matrix(pools, {"G": GOLD}, [0], scopes=("paper",))[0]
    defined = _comparison_cells(mr.format_markdown([row]))[0]
    assert not defined[4].endswith(" -") and "-" not in defined[5:8]  # nothing missing here

    comp = dict(row["comparison"], token_ratio=None, recall_retained=None, recall_diff_ci95=None)
    md = mr.format_markdown([dict(row, comparison=comp)])
    assert "None" not in md
    cells = _comparison_cells(md)[0]
    assert cells[4].endswith(" -")  # Recall 差と 95% 区間: diff then '-' for the missing CI
    assert cells[6] == "-" and cells[7] == "-"  # 語数/full, 保持率
    assert cells[5] == defined[5] and cells[8] == defined[8]  # p and verdict untouched


def test_main_writes_markdown_and_json(monkeypatch, tmp_path, capsys):
    c, g, j = tmp_path / "c.json", tmp_path / "g.json", tmp_path / "r.json"
    c.write_text(json.dumps(CHUNKS))
    g.write_text(json.dumps(GOLD))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rep",
            "--pool",
            f"P={c}:normalized",
            "--gold",
            f"G={g}",
            "--windows",
            "0",
            "--scopes",
            "paper",
            "--json",
            str(j),
        ],
    )
    mr.main()
    assert "| P | G | 正解論文のみ | 0 |" in capsys.readouterr().out
    rows = json.loads(j.read_text(encoding="utf-8"))
    assert len(rows) == 1 and rows[0]["match"] == "normalized"


def _json_out_argv(tmp_path, json_path):
    c, g = tmp_path / "c.json", tmp_path / "g.json"
    c.write_text(json.dumps(CHUNKS))
    g.write_text(json.dumps(GOLD))
    return ["rep", "--pool", f"P={c}", "--gold", f"G={g}", "--json", str(json_path)]


def _bad_json_paths(tmp_path):
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    return [tmp_path / "no_such_dir" / "r.json", tmp_path / "afile" / "r.json"]


@pytest.mark.parametrize("which", [0, 1], ids=["missing-parent", "parent-is-a-file"])
def test_main_bad_json_path_fails_before_the_evaluation(monkeypatch, tmp_path, capsys, which):
    bad = _bad_json_paths(tmp_path)[which]
    monkeypatch.setattr(sys, "argv", _json_out_argv(tmp_path, bad))

    def must_not_run(*a, **k):
        raise AssertionError("evaluation started although --json cannot be written")

    monkeypatch.setattr(mr, "run_matrix", must_not_run)
    with pytest.raises(SystemExit) as exc:
        mr.main()
    assert str(exc.value.code).startswith("[ERROR] cannot write --json: ")
    assert capsys.readouterr().out == ""  # no Markdown table was printed first


@pytest.mark.parametrize("which", [0, 1], ids=["missing-parent", "parent-is-a-file"])
def test_main_json_write_failure_after_the_evaluation_is_an_error_not_a_traceback(
    monkeypatch, tmp_path, which
):
    # The up-front check is skipped here to exercise the final write (the check cannot
    # rule out a directory that disappears or turns read-only during a long evaluation).
    bad = _bad_json_paths(tmp_path)[which]
    monkeypatch.setattr(sys, "argv", _json_out_argv(tmp_path, bad))
    monkeypatch.setattr(mr, "require_writable_parent", lambda path, label: None)
    with pytest.raises(SystemExit) as exc:
        mr.main()
    assert str(exc.value.code).startswith("[ERROR] cannot write --json: ")


def test_main_bad_spec_exits(monkeypatch, tmp_path):
    g = tmp_path / "g.json"
    g.write_text(json.dumps(GOLD))
    monkeypatch.setattr(sys, "argv", ["rep", "--pool", "nopath", "--gold", f"G={g}"])
    with pytest.raises(SystemExit) as exc:
        mr.main()
    assert "NAME=PATH" in str(exc.value.code)


def test_main_exits_when_gold_and_chunks_do_not_match(monkeypatch, tmp_path):
    c, g = tmp_path / "c.json", tmp_path / "g.json"
    c.write_text(json.dumps([CHUNKS[1]]))
    g.write_text(json.dumps(GOLD))
    monkeypatch.setattr(sys, "argv", ["rep", "--pool", f"P={c}", "--gold", f"G={g}"])
    with pytest.raises(SystemExit) as exc:
        mr.main()
    assert "no gold paper key found in chunks" in str(exc.value.code)


def test_main_error_names_the_failing_pool_and_gold(monkeypatch, tmp_path):
    c, g = tmp_path / "c.json", tmp_path / "g.json"
    c.write_text(json.dumps([CHUNKS[1]]))
    g.write_text(json.dumps(GOLD))
    monkeypatch.setattr(sys, "argv", ["rep", "--pool", f"P={c}", "--gold", f"G={g}"])
    with pytest.raises(SystemExit) as exc:
        mr.main()
    assert str(exc.value.code).startswith("[ERROR] pool=P gold=G: no gold paper key found")


def test_main_invalid_pool_error_names_the_pool(monkeypatch, tmp_path):
    c, g = tmp_path / "c.json", tmp_path / "g.json"
    c.write_text(json.dumps([{"arxiv_id": "2410.10071", "text": ""}]))
    g.write_text(json.dumps(GOLD))
    monkeypatch.setattr(sys, "argv", ["rep", "--pool", f"PoolX={c}", "--gold", f"G={g}"])
    with pytest.raises(SystemExit) as exc:
        mr.main()
    assert str(exc.value.code).startswith("[ERROR] pool=PoolX: chunks[0]")


def test_main_invalid_gold_error_names_the_gold(monkeypatch, tmp_path):
    c, g = tmp_path / "c.json", tmp_path / "g.json"
    c.write_text(json.dumps(CHUNKS))
    g.write_text(json.dumps([{"arxiv_id": "2410.10071"}]))
    monkeypatch.setattr(sys, "argv", ["rep", "--pool", f"P={c}", "--gold", f"GoldX={g}"])
    with pytest.raises(SystemExit) as exc:
        mr.main()
    assert str(exc.value.code).startswith("[ERROR] gold=GoldX: gold[0] missing required fields")


def test_main_pool_pointing_at_a_directory_exits_without_traceback(monkeypatch, tmp_path):
    g = tmp_path / "g.json"
    g.write_text(json.dumps(GOLD))
    monkeypatch.setattr(sys, "argv", ["rep", "--pool", f"P={tmp_path}", "--gold", f"G={g}"])
    with pytest.raises(SystemExit) as exc:
        mr.main()
    assert str(exc.value.code).startswith("[ERROR] cannot read --pool P file: ")


@pytest.mark.parametrize("kind", ["pool", "gold"])
def test_main_rejects_a_name_given_twice(monkeypatch, tmp_path, kind):
    c, g = tmp_path / "c.json", tmp_path / "g.json"
    c.write_text(json.dumps(CHUNKS))
    g.write_text(json.dumps(GOLD))
    pools = [f"P={c}", f"P={c}"] if kind == "pool" else [f"P={c}"]
    golds = [f"G={g}", f"G={g}"] if kind == "gold" else [f"G={g}"]
    argv = ["rep"] + [a for s in pools for a in ("--pool", s)]
    argv += [a for s in golds for a in ("--gold", s)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        mr.main()
    expected = "P" if kind == "pool" else "G"
    assert str(exc.value.code) == f"[ERROR] {kind} name '{expected}' is used twice"
