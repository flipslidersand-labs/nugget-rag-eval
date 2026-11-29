"""Tests for evaluate.py — mrr_at_k, evaluate() arxiv_id resolution, validate_gold, validate_chunks, build_chunks_index."""

import pytest

from eval.evaluate import evaluate, format_diagnostics
from eval.metrics import mrr_at_k, recall_at_k
from eval.schema import (
    build_chunks_index,
    check_gold_chunk_coverage,
    validate_chunks,
    validate_gold,
)
from nugget_rag.paper_registry import ARXIV_MAP
from tests.conftest import make_results

_make_results = make_results  # backward-compat alias for existing tests


# ---- mrr_at_k basic cases ----


def test_mrr_hit_at_rank1():
    results = _make_results(["the answer is here", "something else", "unrelated"])
    assert mrr_at_k(results, ["answer"], "text") == 1.0


def test_mrr_hit_at_rank2():
    results = _make_results(["first result", "the answer is here", "unrelated"])
    rr = mrr_at_k(results, ["answer"], "text")
    assert abs(rr - 0.5) < 1e-9


def test_mrr_hit_at_rank3():
    results = _make_results(["first", "second", "the answer is here"])
    rr = mrr_at_k(results, ["answer"], "text")
    assert abs(rr - 1 / 3) < 1e-9


def test_mrr_no_hit_returns_zero():
    results = _make_results(["apple", "banana", "cherry"])
    assert mrr_at_k(results, ["answer"], "text") == 0.0


def test_mrr_empty_results():
    assert mrr_at_k([], ["answer"], "text") == 0.0


def test_mrr_case_insensitive():
    results = _make_results(["The Answer Is Here"])
    assert mrr_at_k(results, ["answer is"], "text") == 1.0


def test_mrr_multiple_spans_first_match_wins():
    # span2 hits at rank 1, span1 at rank 2 — RR should be 1.0
    results = _make_results(["span2 content", "span1 content"])
    assert mrr_at_k(results, ["span1", "span2"], "text") == 1.0


# ---- mrr_at_k with nugget field ----


def test_mrr_nugget_field_rank1():
    results = [{"nugget": "relevant span"}, {"nugget": "other"}]
    assert mrr_at_k(results, ["relevant"], "nugget") == 1.0


def test_mrr_nugget_field_rank2():
    results = [{"nugget": "unrelated"}, {"nugget": "relevant span"}]
    rr = mrr_at_k(results, ["relevant"], "nugget")
    assert abs(rr - 0.5) < 1e-9


# ---- rank ordering matters ----


def test_mrr_rank_ordering_affects_score():
    """Hitting at rank 1 vs rank 3 should give different MRR."""
    results_early = _make_results(["the answer", "b", "c"])
    results_late = _make_results(["a", "b", "the answer"])
    rr_early = mrr_at_k(results_early, ["answer"], "text")
    rr_late = mrr_at_k(results_late, ["answer"], "text")
    assert rr_early > rr_late
    assert abs(rr_early - 1.0) < 1e-9
    assert abs(rr_late - 1 / 3) < 1e-9


# ---- evaluate() arxiv_id → paper_id resolution (#39) ----


def test_evaluate_arxiv_id_resolves_via_arxiv_map():
    """evaluate() must resolve arxiv_id through ARXIV_MAP to find chunks."""
    paper_id = ARXIV_MAP["2608.07458"]  # == 10
    chunks_by_paper = {paper_id: [{"text": "KV cache reuse answer", "nugget": "KV cache reuse"}]}
    gold = [{"arxiv_id": "2608.07458", "query": "KV cache", "answer_spans": ["KV cache"]}]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert result["full_chunk"]["recall"] == 1.0
    assert result["nugget"]["recall"] == 1.0


def test_evaluate_arxiv_id_not_in_map_returns_zero():
    """Unknown arxiv_id falls back to str key — chunks not found → recall 0 for that query."""
    chunks_by_paper = {99: [{"text": "something", "nugget": "something"}]}
    gold = [
        {"arxiv_id": "9999.99999", "query": "q", "answer_spans": ["something"]},
        {"paper_id": 99, "query": "q2", "answer_spans": ["no match here"]},
    ]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert result["full_chunk"]["recall"] == 0.0


def test_evaluate_legacy_paper_id_still_works():
    """Gold items with paper_id (no arxiv_id) continue to work."""
    chunks_by_paper = {10: [{"text": "KV cache answer", "nugget": "KV cache"}]}
    gold = [{"paper_id": 10, "query": "KV cache", "answer_spans": ["KV cache"]}]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert result["full_chunk"]["recall"] == 1.0


# ── arxiv_id / paper_id 両存在時の優先度 (#54) ───────────────────────────


def test_evaluate_arxiv_id_takes_priority_over_paper_id():
    """gold に arxiv_id と paper_id が両存在する場合、arxiv_id が優先される。"""
    real_paper_id = ARXIV_MAP["2410.10071"]  # == 1
    # chunks は arxiv_id 解決先（paper_id=1）に置く
    chunks_by_paper = {
        real_paper_id: [{"text": "correct answer here", "nugget": "correct answer here"}],
        999: [{"text": "wrong chunk", "nugget": "wrong chunk"}],
    }
    # paper_id=999 だが arxiv_id=2410.10071 → ARXIV_MAP 経由で paper_id=1 を選ぶ
    gold = [
        {
            "arxiv_id": "2410.10071",
            "paper_id": 999,
            "query": "q",
            "answer_spans": ["correct answer"],
        }
    ]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert result["full_chunk"]["recall"] == 1.0  # arxiv_id 優先で正解チャンクに当たる


def test_evaluate_empty_string_arxiv_id_falls_back_to_paper_id():
    """arxiv_id が空文字列（falsy）なら paper_id にフォールバック。"""
    chunks_by_paper = {42: [{"text": "answer here", "nugget": "answer here"}]}
    gold = [{"arxiv_id": "", "paper_id": 42, "query": "q", "answer_spans": ["answer here"]}]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert result["full_chunk"]["recall"] == 1.0


def test_evaluate_none_arxiv_id_falls_back_to_paper_id():
    """arxiv_id が None（falsy）なら paper_id にフォールバック。"""
    chunks_by_paper = {42: [{"text": "answer here", "nugget": "answer here"}]}
    gold = [{"arxiv_id": None, "paper_id": 42, "query": "q", "answer_spans": ["answer here"]}]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert result["full_chunk"]["recall"] == 1.0


def test_evaluate_unknown_arxiv_id_returns_zero_recall():
    """ARXIV_MAP にない arxiv_id は str キーとして使われ chunks を見つけられない。"""
    chunks_by_paper = {1: [{"text": "answer", "nugget": "answer"}]}
    gold = [
        {"arxiv_id": "9999.99999", "query": "q", "answer_spans": ["answer"]},
        {"paper_id": 1, "query": "q2", "answer_spans": ["zzz no match"]},
    ]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    # 9999.99999 は ARXIV_MAP にないので str キーで探し、chunks は int キー → miss
    assert result["full_chunk"]["recall"] == 0.0


# ── gold key ↔ chunks クロス整合性チェック (#145) ────────────────────────────


def test_evaluate_warns_on_partially_missing_keys(capsys):
    """chunks に無い gold key があれば result["warnings"] に [WARN] 文が入り、stderr には出さない (#391)。"""
    chunks_by_paper = {1: [{"text": "answer here", "nugget": "answer here"}]}
    gold = [
        {"paper_id": 1, "query": "q", "answer_spans": ["answer here"]},
        {"paper_id": 999, "query": "q2", "answer_spans": ["answer here"]},
    ]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert capsys.readouterr().err == ""
    (warning,) = result["warnings"]
    assert "[WARN]" in warning
    assert "1/2" in warning
    assert "999" in warning
    assert result["n_queries_without_chunks"] == 1


def test_evaluate_raises_when_all_keys_missing():
    """gold の全 key が chunks に無ければ ValueError で fail-fast。"""
    chunks_by_paper = {1: [{"text": "answer", "nugget": "answer"}]}
    gold = [
        {"paper_id": 998, "query": "q", "answer_spans": ["answer"]},
        {"arxiv_id": "9999.99999", "query": "q2", "answer_spans": ["answer"]},
    ]
    with pytest.raises(ValueError, match="no gold paper key found in chunks"):
        evaluate(chunks_by_paper, gold, top_k=5)


def test_evaluate_no_warning_when_all_keys_present(capsys):
    """正常データでは警告なし・n_queries_without_chunks=0。"""
    chunks_by_paper = {1: [{"text": "answer here", "nugget": "answer here"}]}
    gold = [{"paper_id": 1, "query": "q", "answer_spans": ["answer here"]}]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert capsys.readouterr().err == ""
    assert result["warnings"] == []
    assert result["n_queries_without_chunks"] == 0


def test_evaluate_warn_examples_capped_at_five(capsys):
    """未解決 key の例は最大5件まで。"""
    chunks_by_paper = {1: [{"text": "answer here", "nugget": "answer here"}]}
    gold = [{"paper_id": 1, "query": "q", "answer_spans": ["answer here"]}] + [
        {"paper_id": 900 + i, "query": f"q{i}", "answer_spans": ["x"]} for i in range(7)
    ]
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert capsys.readouterr().err == ""
    (warning,) = result["warnings"]
    assert "7/8" in warning
    assert warning.count("90") <= 5  # 900..906 のうち例示は5件まで
    assert result["n_queries_without_chunks"] == 7


def test_check_gold_chunk_coverage_is_pure(capsys):
    """check_gold_chunk_coverage は (件数, 警告文のリスト) を返し、何も出力しない (#391)。"""
    chunks_by_paper = {1: [{"text": "a", "nugget": "a"}]}
    gold = [
        {"paper_id": 1, "query": "q", "answer_spans": ["a"]},
        {"paper_id": 999, "query": "q2", "answer_spans": ["a"]},
    ]
    n, warnings = check_gold_chunk_coverage(chunks_by_paper, gold)
    assert n == 1
    assert len(warnings) == 1 and warnings[0].startswith("[WARN] 1/2 gold queries have no chunks")
    assert check_gold_chunk_coverage(chunks_by_paper, gold[:1]) == (0, [])
    assert capsys.readouterr().err == ""
    with pytest.raises(ValueError, match="no gold paper key found in chunks"):
        check_gold_chunk_coverage(chunks_by_paper, gold[1:])


def test_evaluate_returns_misses_per_mode_without_printing(capsys):
    """miss は (index, query[:40], span[:50]) として result["misses"][mode] に全件入る (#391)。"""
    chunks_by_paper = {i: [{"text": "x", "nugget": "x"}] for i in range(1, 9)}
    gold = [{"paper_id": i, "query": f"q{i}", "answer_spans": ["miss"]} for i in range(1, 9)]
    gold[3]["answer_spans"] = ["x"]  # hit
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert capsys.readouterr().err == ""
    assert set(result["misses"]) == {"full_chunk", "nugget"}
    assert len(result["misses"]["nugget"]) == 7  # 件数の上限は表示側 (CLI) で掛ける
    assert result["misses"]["nugget"][0] == {"index": 0, "query": "q1", "span": "miss"}
    assert all(m["index"] != 3 for m in result["misses"]["nugget"])


def test_format_diagnostics_matches_the_old_stderr_text():
    result = {
        "warnings": ["[WARN] w"],
        "misses": {
            "full_chunk": [{"index": 9, "query": "hidden", "span": "s"}],
            "nugget": [{"index": i, "query": f"q{i}", "span": "sp"} for i in range(7)],
        },
    }
    assert format_diagnostics(result) == ["[WARN] w"]
    lines = format_diagnostics(result, verbose=True)
    assert lines[:3] == ["[WARN] w", "\n## Nugget Recall Misses:", "  [0] q0... → sp..."]
    assert len(lines) == 3 + 4  # 5 件まで。full_chunk は show_misses=False なので出さない
    assert format_diagnostics(result, verbose=False, prefix="[pool=P gold=G] ") == [
        "[pool=P gold=G] [WARN] w"
    ]


# ── validate_gold (#108) ──────────────────────────────────────────────────────


def _valid_item(**overrides) -> dict:
    base = {"paper_id": 1, "query": "q", "answer_spans": ["span"]}
    base.update(overrides)
    return base


def test_validate_gold_passes_on_valid_items():
    gold = [_valid_item(), _valid_item(paper_id=2, answer_spans=["a", "b"])]
    validate_gold(gold)  # must not raise


def test_validate_gold_empty_list_raises():
    """空の gold は評価対象 0 件で全指標 0 になるため拒否する (#323)。"""
    with pytest.raises(ValueError, match="gold is empty"):
        validate_gold([])


def test_evaluate_empty_gold_raises():
    """evaluate() も空 gold を n=0 の成功結果として返さない (#323)。"""
    with pytest.raises(ValueError, match="gold is empty"):
        evaluate({}, [])


def test_validate_gold_missing_query_raises():
    item = {"paper_id": 1, "answer_spans": ["span"]}
    with pytest.raises(ValueError, match="missing required fields"):
        validate_gold([item])


def test_validate_gold_missing_answer_spans_raises():
    item = {"paper_id": 1, "query": "q"}
    with pytest.raises(ValueError, match="missing required fields"):
        validate_gold([item])


def test_validate_gold_missing_both_id_fields_raises():
    item = {"query": "q", "answer_spans": ["span"]}
    with pytest.raises(ValueError, match="'arxiv_id' or 'paper_id'"):
        validate_gold([item])


def test_validate_gold_paper_id_null_raises():
    item = {"paper_id": None, "query": "q", "answer_spans": ["span"]}
    with pytest.raises(ValueError, match="'arxiv_id' or 'paper_id'"):
        validate_gold([item])


def test_validate_gold_empty_arxiv_id_without_paper_id_raises():
    item = {"arxiv_id": "", "query": "q", "answer_spans": ["span"]}
    with pytest.raises(ValueError, match="'arxiv_id' or 'paper_id'"):
        validate_gold([item])


def test_validate_gold_empty_arxiv_id_and_null_paper_id_raises():
    item = {"arxiv_id": "", "paper_id": None, "query": "q", "answer_spans": ["span"]}
    with pytest.raises(ValueError, match="'arxiv_id' or 'paper_id'"):
        validate_gold([item])


def test_validate_gold_paper_id_zero_is_valid():
    validate_gold([_valid_item(paper_id=0)])  # 0 is a real id, not "missing"


def test_validate_gold_empty_answer_spans_raises():
    item = _valid_item(answer_spans=[])
    with pytest.raises(ValueError, match="'answer_spans' is empty"):
        validate_gold([item])


def test_validate_gold_answer_spans_not_list_raises():
    item = _valid_item(answer_spans="span")
    with pytest.raises(ValueError, match="must be a list"):
        validate_gold([item])


def test_validate_gold_answer_spans_non_string_element_raises():
    item = _valid_item(answer_spans=[42, "ok"])
    with pytest.raises(ValueError, match="non-string elements"):
        validate_gold([item])


def test_validate_gold_reports_correct_index():
    gold = [_valid_item(), _valid_item(answer_spans=[])]
    with pytest.raises(ValueError, match=r"gold\[1\]"):
        validate_gold(gold)


def test_validate_gold_arxiv_id_only_is_valid():
    item = {"arxiv_id": "2410.10071", "query": "q", "answer_spans": ["span"]}
    validate_gold([item])  # must not raise


def test_validate_gold_both_ids_present_is_valid():
    item = {"arxiv_id": "2410.10071", "paper_id": 1, "query": "q", "answer_spans": ["span"]}
    validate_gold([item])  # must not raise


def test_evaluate_raises_on_empty_answer_spans():
    """evaluate() must propagate validate_gold's ValueError on empty answer_spans."""
    chunks_by_paper = {1: [{"text": "x", "nugget": "x"}]}
    gold = [{"paper_id": 1, "query": "q", "answer_spans": []}]
    with pytest.raises(ValueError, match="'answer_spans' is empty"):
        evaluate(chunks_by_paper, gold)


def test_evaluate_raises_on_missing_query():
    """evaluate() must propagate validate_gold's ValueError on missing query."""
    chunks_by_paper = {1: [{"text": "x", "nugget": "x"}]}
    gold = [{"paper_id": 1, "answer_spans": ["span"]}]
    with pytest.raises(ValueError, match="missing required fields"):
        evaluate(chunks_by_paper, gold)


# ---- recall_at_k per-result judgment (#146) ----


def test_recall_hit_within_single_result():
    results = make_results(["the answer span is here", "other text"])
    assert recall_at_k(results, ["answer span"]) is True


def test_recall_no_hit_returns_false():
    results = make_results(["nothing relevant", "still nothing"])
    assert recall_at_k(results, ["answer span"]) is False


def test_recall_empty_results():
    assert recall_at_k([], ["answer span"]) is False


def test_recall_case_insensitive():
    results = make_results(["The ANSWER Span"])
    assert recall_at_k(results, ["answer span"]) is True


def test_recall_nugget_field():
    results = make_results(["answer span here"], field="nugget")
    assert recall_at_k(results, ["answer span"], field="nugget") is True


def test_recall_no_cross_boundary_false_positive():
    """Span matching only across the join of two adjacent results must not count (#146)."""
    results = make_results(["tail of chunk answer", "span head of next chunk"])
    # "answer span" only appears if results are joined with a space
    assert "answer span" in " ".join(r["text"] for r in results)
    assert recall_at_k(results, ["answer span"]) is False


def test_recall_matches_mrr_positivity():
    """Invariant: recall_at_k(...) == (mrr_at_k(...) > 0) on the same inputs."""
    cases = [
        make_results(["the answer span is here"]),
        make_results(["miss", "answer span"]),
        make_results(["tail of chunk answer", "span head of next chunk"]),
        make_results(["no hit at all"]),
        [],
    ]
    for results in cases:
        assert recall_at_k(results, ["answer span"]) == (mrr_at_k(results, ["answer span"]) > 0)


# ── validate_chunks (#149) ─────────────────────────────────────────────────────


def test_validate_chunks_passes_on_valid_list():
    chunks = [
        {"paper_id": 1, "text": "some text"},
        {"arxiv_id": "2410.10071", "text": "other text"},
    ]
    validate_chunks(chunks)  # must not raise


def test_validate_chunks_passes_on_empty_list():
    validate_chunks([])  # empty chunks is valid (evaluate() returns zeros)


def test_validate_chunks_rejects_dict():
    """A JSON object (dict) instead of array must raise ValueError immediately."""
    with pytest.raises(ValueError, match="must be a JSON array"):
        validate_chunks({"paper_id": 1, "text": "x"})  # type: ignore[arg-type]


def test_validate_chunks_missing_both_id_fields_raises():
    chunk = {"text": "some text"}
    with pytest.raises(ValueError, match="'arxiv_id' or 'paper_id'"):
        validate_chunks([chunk])


def test_validate_chunks_missing_text_raises():
    chunk = {"paper_id": 1}
    with pytest.raises(ValueError, match="missing or empty 'text'"):
        validate_chunks([chunk])


def test_validate_chunks_empty_text_raises():
    chunk = {"paper_id": 1, "text": ""}
    with pytest.raises(ValueError, match="missing or empty 'text'"):
        validate_chunks([chunk])


def test_validate_chunks_reports_correct_index():
    chunks = [
        {"paper_id": 1, "text": "ok"},
        {"paper_id": 2, "text": ""},  # index 1 is bad
    ]
    with pytest.raises(ValueError, match=r"chunks\[1\]"):
        validate_chunks(chunks)


def test_validate_chunks_arxiv_id_only_is_valid():
    chunk = {"arxiv_id": "2410.10071", "text": "valid text"}
    validate_chunks([chunk])  # must not raise


def test_validate_chunks_both_ids_present_is_valid():
    chunk = {"arxiv_id": "2410.10071", "paper_id": 1, "text": "valid text"}
    validate_chunks([chunk])  # must not raise


# ── build_chunks_index (#149) ──────────────────────────────────────────────────


def test_build_chunks_index_groups_by_paper_id():
    chunks = [
        {"paper_id": 1, "text": "a"},
        {"paper_id": 2, "text": "b"},
        {"paper_id": 1, "text": "c"},
    ]
    idx = build_chunks_index(chunks)
    assert set(idx.keys()) == {1, 2}
    assert len(idx[1]) == 2
    assert len(idx[2]) == 1


def test_build_chunks_index_prefers_arxiv_id():
    """arxiv_id resolves via ARXIV_MAP to the canonical paper_id, ignoring a
    stale/mismatched paper_id field on the chunk itself (#183)."""
    real_paper_id = ARXIV_MAP["2410.10071"]  # == 1
    chunks = [{"arxiv_id": "2410.10071", "paper_id": 999, "text": "x"}]
    idx = build_chunks_index(chunks)
    assert real_paper_id in idx
    assert 999 not in idx


def test_build_chunks_index_falls_back_to_paper_id_when_arxiv_id_falsy():
    chunks = [{"arxiv_id": "", "paper_id": 42, "text": "x"}]
    idx = build_chunks_index(chunks)
    assert 42 in idx
    assert "" not in idx


def test_build_chunks_index_matches_evaluate_key_for_fetch_papers_style_chunks():
    """Regression (#183): chunks carrying both arxiv_id and paper_id (as
    scripts/fetch_papers.py always writes them) must key identically in
    build_chunks_index() and evaluate()'s gold resolution — previously
    build_chunks_index used the raw arxiv_id string while evaluate()
    resolved through ARXIV_MAP to an int, so lookups silently missed."""
    chunks = [{"arxiv_id": "2608.07458", "paper_id": 10, "text": "KV cache reuse answer"}]
    gold = [{"arxiv_id": "2608.07458", "query": "KV cache", "answer_spans": ["KV cache"]}]
    chunks_by_paper = build_chunks_index(chunks)
    result = evaluate(chunks_by_paper, gold, top_k=5)
    assert result["full_chunk"]["recall"] == 1.0


def test_build_chunks_index_empty_input_returns_empty_dict():
    assert build_chunks_index([]) == {}


# ---- #231: empty span / type validation ----


@pytest.mark.parametrize("bad", [{"a": 1}, None, "str"])
def test_validate_gold_rejects_non_list_top_level(bad):
    with pytest.raises(ValueError, match="gold must be a JSON array"):
        validate_gold(bad)


@pytest.mark.parametrize("bad", [None, ["x"], 1, "str"])
def test_validate_gold_rejects_non_dict_element(bad):
    with pytest.raises(ValueError, match=r"gold\[0\] must be a dict"):
        validate_gold([bad])


@pytest.mark.parametrize("span", ["", "   ", "\n\t"])
def test_validate_gold_rejects_blank_span(span):
    with pytest.raises(ValueError, match="empty|blank"):
        validate_gold([{"arxiv_id": "2401.00001", "query": "q", "answer_spans": ["ok", span]}])


@pytest.mark.parametrize("span", ["abc ", " abc", "\nabc", "abc\n", "\tabc\t", "abc　"])
def test_validate_gold_rejects_span_with_leading_or_trailing_whitespace(span):
    # exact mode matches the span as-is (no strip), so "abc " would silently miss
    # where normalized mode hits; reject it with the position, never the value.
    gold = [_valid_item(), _valid_item(answer_spans=["ok", span])]
    with pytest.raises(ValueError, match=r"gold\[1\] 'answer_spans'\[1\] .*whitespace") as exc:
        validate_gold(gold)
    assert span.strip() not in str(exc.value)


def test_validate_gold_accepts_span_with_inner_whitespace():
    validate_gold([_valid_item(answer_spans=["a b\nc", "two  spaces"])])


@pytest.mark.parametrize("bad", [None, "x", 1, ["x"]])
def test_validate_chunks_rejects_non_dict_element(bad):
    with pytest.raises(ValueError, match="dict"):
        validate_chunks([bad])


def test_recall_exact_ignores_empty_span():
    results = _make_results(["anything"])
    assert recall_at_k(results, [""], "text", normalize=False) is False
    assert mrr_at_k(results, [""], "text") == 0.0


# ── #269: non-string text / query must raise ValueError ──────────────────────


@pytest.mark.parametrize("text", [123, ["a"], None, "   "])
def test_validate_chunks_non_string_or_blank_text_raises(text):
    with pytest.raises(ValueError, match="'text'"):
        validate_chunks([{"paper_id": 1, "text": text}])


@pytest.mark.parametrize("query", [123, ["q"], None])
def test_validate_gold_non_string_query_raises(query):
    with pytest.raises(ValueError, match="'query'"):
        validate_gold([_valid_item(query=query)])


def test_validate_gold_blank_query_message_says_blank_not_type():
    with pytest.raises(ValueError, match="'query'") as exc:
        validate_gold([_valid_item(query="   ")])
    msg = str(exc.value)
    assert "blank" in msg
    assert "got 'str'" not in msg


@pytest.mark.parametrize("query", [123, ["q"], None])
def test_validate_gold_non_string_query_message_names_type(query):
    with pytest.raises(ValueError, match="'query'") as exc:
        validate_gold([_valid_item(query=query)])
    assert f"got {type(query).__name__!r}" in str(exc.value)


# ── #324: arxiv_id / paper_id の型検査 ───────────────────────────────────────


@pytest.mark.parametrize("arxiv_id", [["x"], {"a": 1}, 123, 1.5, True])
def test_validate_gold_non_string_arxiv_id_raises(arxiv_id):
    item = {"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}
    with pytest.raises(ValueError, match=r"gold\[0\] 'arxiv_id' must be a string") as exc:
        validate_gold([item])
    assert f"got {type(arxiv_id).__name__!r}" in str(exc.value)


@pytest.mark.parametrize("paper_id", ["3", ["x"], {"a": 1}, 1.5, True])
def test_validate_gold_non_int_paper_id_raises(paper_id):
    item = {"paper_id": paper_id, "query": "q", "answer_spans": ["a"]}
    with pytest.raises(ValueError, match=r"gold\[0\] 'paper_id' must be an int") as exc:
        validate_gold([item])
    assert f"got {type(paper_id).__name__!r}" in str(exc.value)


@pytest.mark.parametrize("arxiv_id", [["x"], {"a": 1}, 123])
def test_validate_chunks_non_string_arxiv_id_raises(arxiv_id):
    with pytest.raises(ValueError, match=r"chunks\[1\] 'arxiv_id' must be a string"):
        validate_chunks([{"paper_id": 1, "text": "t"}, {"arxiv_id": arxiv_id, "text": "t"}])


@pytest.mark.parametrize("paper_id", ["3", ["x"], True])
def test_validate_chunks_non_int_paper_id_raises(paper_id):
    with pytest.raises(ValueError, match=r"chunks\[0\] 'paper_id' must be an int"):
        validate_chunks([{"paper_id": paper_id, "text": "t"}])


def test_validate_gold_bad_paper_id_type_raises_even_with_valid_arxiv_id():
    item = _valid_item(arxiv_id="2410.10071", paper_id="3")
    with pytest.raises(ValueError, match="'paper_id' must be an int"):
        validate_gold([item])


def test_validate_ids_none_and_empty_string_arxiv_id_still_allowed_with_paper_id():
    validate_gold([{"arxiv_id": None, "paper_id": 1, "query": "q", "answer_spans": ["a"]}])
    validate_chunks([{"arxiv_id": "", "paper_id": 1, "text": "t"}])


# ── Issue 430: 空白だけの arxiv_id ───────────────────────────────────────────

_BLANK_ARXIV_IDS = ["  ", "\t", "\n", " \t\n", "　"]


@pytest.mark.parametrize("arxiv_id", _BLANK_ARXIV_IDS)
def test_validate_gold_blank_arxiv_id_raises(arxiv_id):
    item = {"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}
    with pytest.raises(ValueError, match=r"gold\[0\] 'arxiv_id' is blank"):
        validate_gold([item])


@pytest.mark.parametrize("arxiv_id", _BLANK_ARXIV_IDS)
def test_validate_chunks_blank_arxiv_id_raises(arxiv_id):
    with pytest.raises(ValueError, match=r"chunks\[1\] 'arxiv_id' is blank"):
        validate_chunks([{"paper_id": 1, "text": "t"}, {"arxiv_id": arxiv_id, "text": "t"}])


@pytest.mark.parametrize("arxiv_id", _BLANK_ARXIV_IDS)
def test_validate_blank_arxiv_id_with_paper_id_raises(arxiv_id):
    # resolve_paper_key would pick the blank string over paper_id (silent recall 0).
    with pytest.raises(ValueError, match="'arxiv_id' is blank"):
        validate_gold([{"arxiv_id": arxiv_id, "paper_id": 3, "query": "q", "answer_spans": ["a"]}])
    with pytest.raises(ValueError, match="'arxiv_id' is blank"):
        validate_chunks([{"arxiv_id": arxiv_id, "paper_id": 3, "text": "t"}])


def test_blank_arxiv_id_message_does_not_echo_value():
    with pytest.raises(ValueError) as exc:
        validate_gold([{"arxiv_id": " \t ", "query": "q", "answer_spans": ["a"]}])
    assert "\t" not in str(exc.value)


_PADDED_ARXIV_IDS = [
    " 2410.10071",
    "2410.10071 ",
    " 2410.10071 ",
    "\t2410.10071\n",
    "2410.10071\n",
    " 2410.10071",
]


@pytest.mark.parametrize("arxiv_id", _PADDED_ARXIV_IDS)
def test_validate_gold_padded_arxiv_id_raises(arxiv_id):
    # Replaces the Issue 430 test that pinned "padded ids are accepted": the value
    # would be the registry key as-is, miss ARXIV_MAP, and silently give recall 0.
    item = {"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}
    with pytest.raises(ValueError, match=r"gold\[0\] 'arxiv_id' has leading/trailing whitespace"):
        validate_gold([item])


@pytest.mark.parametrize("arxiv_id", _PADDED_ARXIV_IDS)
def test_validate_chunks_padded_arxiv_id_raises(arxiv_id):
    with pytest.raises(ValueError, match=r"chunks\[1\] 'arxiv_id' has leading/trailing whitespace"):
        validate_chunks([{"paper_id": 1, "text": "t"}, {"arxiv_id": arxiv_id, "text": "t"}])


@pytest.mark.parametrize("arxiv_id", _PADDED_ARXIV_IDS)
def test_validate_padded_arxiv_id_with_paper_id_raises(arxiv_id):
    with pytest.raises(ValueError, match="'arxiv_id' has leading/trailing whitespace"):
        validate_gold([{"arxiv_id": arxiv_id, "paper_id": 3, "query": "q", "answer_spans": ["a"]}])
    with pytest.raises(ValueError, match="'arxiv_id' has leading/trailing whitespace"):
        validate_chunks([{"arxiv_id": arxiv_id, "paper_id": 3, "text": "t"}])


# Invisible characters that str.strip() does not remove (category Cf).
_INVISIBLE_ONLY_ARXIV_IDS = ["​", "﻿", "​​", "​ ﻿", "⁠"]


@pytest.mark.parametrize("arxiv_id", _INVISIBLE_ONLY_ARXIV_IDS)
def test_validate_gold_invisible_only_arxiv_id_raises(arxiv_id):
    item = {"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}
    with pytest.raises(ValueError, match=r"gold\[0\] 'arxiv_id' is blank"):
        validate_gold([item])


@pytest.mark.parametrize("arxiv_id", _INVISIBLE_ONLY_ARXIV_IDS)
def test_validate_chunks_invisible_only_arxiv_id_raises(arxiv_id):
    with pytest.raises(ValueError, match=r"chunks\[1\] 'arxiv_id' is blank"):
        validate_chunks([{"paper_id": 1, "text": "t"}, {"arxiv_id": arxiv_id, "text": "t"}])


@pytest.mark.parametrize("arxiv_id", _INVISIBLE_ONLY_ARXIV_IDS)
def test_validate_invisible_only_arxiv_id_with_paper_id_raises(arxiv_id):
    with pytest.raises(ValueError, match="'arxiv_id' is blank"):
        validate_gold([{"arxiv_id": arxiv_id, "paper_id": 3, "query": "q", "answer_spans": ["a"]}])
    with pytest.raises(ValueError, match="'arxiv_id' is blank"):
        validate_chunks([{"arxiv_id": arxiv_id, "paper_id": 3, "text": "t"}])


@pytest.mark.parametrize("arxiv_id", ["2410​.10071", "​2410.10071", "2410.10071﻿"])
def test_validate_arxiv_id_with_embedded_invisible_char_raises(arxiv_id):
    with pytest.raises(ValueError, match=r"gold\[0\] 'arxiv_id' contains an invisible character"):
        validate_gold([{"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}])
    with pytest.raises(ValueError, match=r"chunks\[0\] 'arxiv_id' contains an invisible character"):
        validate_chunks([{"arxiv_id": arxiv_id, "text": "t"}])


# Invisible characters that are not category Cf and not whitespace: braille blank
# (U+2800) and the Hangul fillers (U+115F, U+1160, U+3164, U+FFA0).
_BLANK_LOOKING_CHARS = ["\u2800", "\u115f", "\u1160", "\u3164", "\uffa0"]
_BLANK_LOOKING_ONLY_ARXIV_IDS = [*_BLANK_LOOKING_CHARS, "\u2800\u3164", "\u3164 \u200b"]
_BLANK_LOOKING_EMBEDDED_ARXIV_IDS = [f"2410{ch}.10071" for ch in _BLANK_LOOKING_CHARS] + [
    "\u28002410.10071",
    "2410.10071\u3164",
]
# Whitespace in the middle of an id (leading/trailing is a separate check).
_INNER_SPACE_ARXIV_IDS = ["2410 .10071", "2410\t.10071", "2410\u00a0.10071", "2410.1007 1v2"]


@pytest.mark.parametrize("arxiv_id", _BLANK_LOOKING_ONLY_ARXIV_IDS)
def test_validate_blank_looking_only_arxiv_id_raises(arxiv_id):
    with pytest.raises(ValueError, match=r"gold\[0\] 'arxiv_id' is blank"):
        validate_gold([{"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}])
    with pytest.raises(ValueError, match=r"chunks\[1\] 'arxiv_id' is blank"):
        validate_chunks([{"paper_id": 1, "text": "t"}, {"arxiv_id": arxiv_id, "text": "t"}])
    # Next to a paper_id it is still rejected (resolve_paper_key would pick the blank key).
    with pytest.raises(ValueError, match="'arxiv_id' is blank"):
        validate_gold([{"arxiv_id": arxiv_id, "paper_id": 3, "query": "q", "answer_spans": ["a"]}])
    with pytest.raises(ValueError, match="'arxiv_id' is blank"):
        validate_chunks([{"arxiv_id": arxiv_id, "paper_id": 3, "text": "t"}])


@pytest.mark.parametrize("arxiv_id", _BLANK_LOOKING_EMBEDDED_ARXIV_IDS)
def test_validate_arxiv_id_with_embedded_blank_looking_char_raises(arxiv_id):
    with pytest.raises(ValueError, match=r"gold\[0\] 'arxiv_id' contains an invisible character"):
        validate_gold([{"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}])
    with pytest.raises(ValueError, match=r"chunks\[0\] 'arxiv_id' contains an invisible character"):
        validate_chunks([{"arxiv_id": arxiv_id, "text": "t"}])


@pytest.mark.parametrize("arxiv_id", _INNER_SPACE_ARXIV_IDS)
def test_validate_arxiv_id_with_inner_whitespace_raises(arxiv_id):
    with pytest.raises(ValueError, match=r"gold\[0\] 'arxiv_id' contains whitespace inside"):
        validate_gold([{"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}])
    with pytest.raises(ValueError, match=r"chunks\[0\] 'arxiv_id' contains whitespace inside"):
        validate_chunks([{"arxiv_id": arxiv_id, "text": "t"}])
    with pytest.raises(ValueError, match="'arxiv_id' contains whitespace inside"):
        validate_gold([{"arxiv_id": arxiv_id, "paper_id": 3, "query": "q", "answer_spans": ["a"]}])


@pytest.mark.parametrize("arxiv_id", _BLANK_LOOKING_ONLY_ARXIV_IDS)
def test_has_paper_id_blank_looking_only_arxiv_id_is_not_an_id(arxiv_id):
    from eval.schema import has_paper_id

    assert not has_paper_id({"arxiv_id": arxiv_id})
    assert has_paper_id({"arxiv_id": arxiv_id, "paper_id": 3})


@pytest.mark.parametrize("arxiv_id", ["2410 .10071", "2410\u2800.10071", "2410.10071\u3164"])
def test_newly_rejected_arxiv_id_message_does_not_echo_value(arxiv_id):
    for call in (
        lambda: validate_gold([{"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}]),
        lambda: validate_chunks([{"arxiv_id": arxiv_id, "text": "t"}]),
    ):
        with pytest.raises(ValueError) as exc:
            call()
        msg = str(exc.value)
        assert "2410" not in msg
        assert ".10071" not in msg
        assert not any(c in msg for c in _BLANK_LOOKING_CHARS)


@pytest.mark.parametrize("arxiv_id", [" 2410.10071", "2410.10071\n", "​", "﻿", "2410​.10071"])
def test_rejected_arxiv_id_message_does_not_echo_value(arxiv_id):
    for call in (
        lambda: validate_gold([{"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}]),
        lambda: validate_chunks([{"arxiv_id": arxiv_id, "text": "t"}]),
    ):
        with pytest.raises(ValueError) as exc:
            call()
        msg = str(exc.value)
        assert "2410" not in msg
        assert arxiv_id.strip() not in msg
        assert not any(c in msg for c in "​﻿\t")


@pytest.mark.parametrize("arxiv_id", ["2410.10071", "2410.10071v2", "hep-th/9901001"])
def test_validate_clean_arxiv_id_still_accepted(arxiv_id):
    validate_gold([{"arxiv_id": arxiv_id, "query": "q", "answer_spans": ["a"]}])
    validate_chunks([{"arxiv_id": arxiv_id, "text": "t"}])


def test_validate_paper_id_only_and_valid_arxiv_id_still_accepted():
    validate_gold([{"paper_id": 3, "query": "q", "answer_spans": ["a"]}])
    validate_gold([{"arxiv_id": "2410.10071", "query": "q", "answer_spans": ["a"]}])
    validate_chunks([{"paper_id": 3, "text": "t"}, {"arxiv_id": "2410.10071", "text": "t"}])


@pytest.mark.parametrize("arxiv_id", _BLANK_ARXIV_IDS)
def test_has_paper_id_blank_arxiv_id_is_not_an_id(arxiv_id):
    from eval.schema import has_paper_id

    assert not has_paper_id({"arxiv_id": arxiv_id})
    assert has_paper_id({"arxiv_id": arxiv_id, "paper_id": 3})


@pytest.mark.parametrize("arxiv_id", _INVISIBLE_ONLY_ARXIV_IDS)
def test_has_paper_id_invisible_only_arxiv_id_is_not_an_id(arxiv_id):
    from eval.schema import has_paper_id

    assert not has_paper_id({"arxiv_id": arxiv_id})
    assert has_paper_id({"arxiv_id": arxiv_id, "paper_id": 3})
