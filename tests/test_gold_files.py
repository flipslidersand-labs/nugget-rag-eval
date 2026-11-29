"""コミット済み gold ファイル自体のスキーマ・レジストリ整合性テスト (#332).

gold_set_hard.json は apply_gold_review.py 等で書き換えられるが、CI の実データゲートは
gold_set_ci.json しか通らない。arxiv_id の誤記・空 span・重複 query が混入しても気づける
ように、実ファイルを validate_gold / ARXIV_MAP / baseline と突き合わせる。
件数のハードコードはせず、baseline の n との照合に留める。

同梱してよい論文の集合も固定する (再混入防止)。data/chunks_large.json は本文の抜粋を含むので、
CC BY 4.0 の論文だけを入れる。出典の表は docs/data-sources.md。
"""

from __future__ import annotations

import copy
import json
import pathlib

import pytest

from eval.schema import validate_chunks, validate_gold
from nugget_rag.paper_registry import ARXIV_MAP, resolve_paper_key

REPO_ROOT = pathlib.Path(__file__).parent.parent
EVAL_DIR = REPO_ROOT / "eval"

# gold ファイル名 -> 対応する baseline ファイル名
GOLD_BASELINES = {
    "gold_set_ci.json": "baseline_gold.json",
    "gold_set_hard.json": "baseline_hard.json",
}
# gold_set.json (19 件) は CI のゲートを通らず baseline も持たない。スキーマ検査だけ行う。
GOLD_FILES = ["gold_set.json", *GOLD_BASELINES]

# data/chunks_large.json に本文を入れてよい論文 (CC BY 4.0)。表は docs/data-sources.md。
# 追加するときは arXiv の `<license>` 要素を確かめ、表も更新する。
BUNDLED_ARXIV_IDS = frozenset({"2511.07482", "2512.06812", "2601.10849", "2602.10161"})
BUNDLED_PAPER_IDS = frozenset(ARXIV_MAP[a] for a in BUNDLED_ARXIV_IDS)


def _load(name: str):
    return json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))


def unregistered_items(gold: list[dict]) -> list[tuple[int, object]]:
    """resolve_paper_key が ARXIV_MAP の値(登録済み paper_id)にならない item の (index, key)。"""
    registered = set(ARXIV_MAP.values())
    return [
        (i, resolve_paper_key(item))
        for i, item in enumerate(gold)
        if resolve_paper_key(item) not in registered
    ]


def duplicate_queries(gold: list[dict]) -> list[str]:
    """前後の空白を除いて重複している query (重複したもののみ、初出順)。"""
    seen: set[str] = set()
    dups: list[str] = []
    for item in gold:
        q = item["query"].strip()
        if q in seen and q not in dups:
            dups.append(q)
        seen.add(q)
    return dups


@pytest.mark.parametrize("name", GOLD_FILES)
def test_gold_file_passes_validate_gold(name):
    validate_gold(_load(name))


def test_bundled_chunks_pass_validate_chunks():
    chunks = json.loads((REPO_ROOT / "data" / "chunks_large.json").read_text(encoding="utf-8"))
    validate_chunks(chunks)


@pytest.mark.parametrize("name", GOLD_FILES)
def test_gold_file_all_items_resolve_to_registered_paper(name):
    assert unregistered_items(_load(name)) == []


@pytest.mark.parametrize("name", GOLD_FILES)
def test_gold_file_queries_are_unique(name):
    assert duplicate_queries(_load(name)) == []


@pytest.mark.parametrize("name", list(GOLD_BASELINES))
def test_gold_file_count_matches_baseline_n(name):
    baseline_path = EVAL_DIR / GOLD_BASELINES[name]
    if not baseline_path.is_file():
        if name == "gold_set_hard.json":
            pytest.fail(f"{baseline_path.name} が存在しない")
        pytest.skip(f"{baseline_path.name} 未コミット(baseline 照合は存在する場合のみ)")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert baseline["n"] == len(_load(name))


# ── 同梱データの出典 (再混入防止) ─────────────────────────────────────────────


def foreign_chunk_papers(chunks: list[dict]) -> list[object]:
    """同梱を許した論文に入らないチャンクのキー (初出順、重複なし)。

    `arxiv_id` と `paper_id` は、付いているものを両方とも見る。resolve_paper_key は
    `arxiv_id` を優先するので、それだけを見ると、許可した arxiv_id を付けた別論文の
    チャンク (paper_id は許可外) が素通りする。どちらも無いチャンクは None として返す。
    """
    found: list[object] = []

    def _add(key: object) -> None:
        if key not in found:
            found.append(key)

    for chunk in chunks:
        arxiv_id, paper_id = chunk.get("arxiv_id"), chunk.get("paper_id")
        if arxiv_id is None and paper_id is None:
            _add(None)
        if arxiv_id is not None and arxiv_id not in BUNDLED_ARXIV_IDS:
            _add(arxiv_id)
        if paper_id is not None and paper_id not in BUNDLED_PAPER_IDS:
            _add(paper_id)
    return found


def test_bundled_chunks_contain_only_allowed_papers():
    chunks = json.loads((REPO_ROOT / "data" / "chunks_large.json").read_text(encoding="utf-8"))
    assert chunks, "同梱チャンクが空"
    assert foreign_chunk_papers(chunks) == []


def test_foreign_chunk_papers_detects_unlisted_paper():
    """検査自体の確認 (合成データ): 許可外の paper_id が混ざると検出する。"""
    allowed_id = min(BUNDLED_PAPER_IDS)
    foreign_id = next(v for v in ARXIV_MAP.values() if v not in BUNDLED_PAPER_IDS)
    chunks = [{"paper_id": allowed_id}, {"paper_id": foreign_id}, {"paper_id": foreign_id}]
    assert foreign_chunk_papers(chunks) == [foreign_id]


def test_foreign_chunk_papers_checks_both_keys():
    """許可した arxiv_id を付けても、paper_id が許可外なら検出する (逆も同じ)。キー無しも検出する。"""
    allowed_arxiv = min(BUNDLED_ARXIV_IDS)
    foreign_arxiv = next(a for a in ARXIV_MAP if a not in BUNDLED_ARXIV_IDS)
    foreign_id = ARXIV_MAP[foreign_arxiv]
    assert foreign_chunk_papers([{"arxiv_id": allowed_arxiv, "paper_id": foreign_id}]) == [
        foreign_id
    ]
    assert foreign_chunk_papers(
        [{"arxiv_id": foreign_arxiv, "paper_id": ARXIV_MAP[allowed_arxiv]}]
    ) == [foreign_arxiv]
    assert foreign_chunk_papers([{"text": "no key"}]) == [None]
    assert (
        foreign_chunk_papers([{"arxiv_id": allowed_arxiv, "paper_id": ARXIV_MAP[allowed_arxiv]}])
        == []
    )


def test_ci_gold_is_verbatim_subset_of_gold_set_for_bundled_papers():
    full = _load("gold_set.json")
    ci = _load("gold_set_ci.json")
    assert ci, "gold_set_ci.json が空"
    assert {item["arxiv_id"] for item in ci} <= BUNDLED_ARXIV_IDS
    for item in ci:
        assert item in full, f"gold_set.json に同じ内容が無い: {item['query']!r}"


# ── 検査自体が不正を検出できること(合成データ。実ファイルは変更しない) ──────────


def _valid_gold() -> list[dict]:
    arxiv_id = next(iter(ARXIV_MAP))
    return [
        {"query": "q one", "arxiv_id": arxiv_id, "answer_spans": ["span a"]},
        {"query": "q two", "arxiv_id": arxiv_id, "answer_spans": ["span b"]},
    ]


def test_checks_accept_valid_synthetic_gold():
    gold = _valid_gold()
    validate_gold(gold)
    assert unregistered_items(gold) == []
    assert duplicate_queries(gold) == []


def test_checks_detect_mistyped_arxiv_id():
    gold = _valid_gold()
    gold[1]["arxiv_id"] = "2410.10070"  # 誤記 (登録は 2410.10071)
    validate_gold(gold)  # スキーマ上は通るので、レジストリ照合でのみ検出される
    assert unregistered_items(gold) == [(1, "2410.10070")]


def test_checks_detect_empty_span():
    gold = _valid_gold()
    gold[0]["answer_spans"] = []
    with pytest.raises(ValueError, match="answer_spans"):
        validate_gold(gold)


def test_checks_detect_duplicate_query():
    gold = _valid_gold()
    gold[1]["query"] = "  " + gold[0]["query"]
    validate_gold(gold)  # スキーマ上は通る
    assert duplicate_queries(gold) == [gold[0]["query"]]


def test_checks_detect_corruption_of_real_gold_copy():
    """実 gold のコピー(メモリ上)に不正を入れると各検査が落ちる。"""
    gold = copy.deepcopy(_load("gold_set_hard.json"))
    assert len(gold) >= 2
    gold[0]["arxiv_id"] = gold[0]["arxiv_id"][:-1] + "x"
    gold[1]["query"] = gold[0]["query"]
    gold[1]["answer_spans"] = []
    assert unregistered_items(gold) == [(0, gold[0]["arxiv_id"])]
    assert duplicate_queries(gold) == [gold[0]["query"]]
    with pytest.raises(ValueError, match="answer_spans"):
        validate_gold(gold)
