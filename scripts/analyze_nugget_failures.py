"""Why does nugget miss? Classify each gold item and sweep nuggets_per_chunk x window (#201).

For every gold item (searching only the gold paper's chunks, like evaluate.py):

  A retrieval miss   no top-k chunk contains the answer span (full-chunk misses too)
  B split miss       a top-k chunk contains the span but neither a single sentence nor the
                     selected sentences joined (as evaluate joins them) do
  C extraction miss  a sentence has the span but is not among the nugget sentences
  D hit              the selected sentences joined into the nugget text contain the span, so a
                     span across two adjacent selected sentences is D, as in evaluate

The sweep calls evaluate() with several nuggets_per_chunk / window values.
Selection logic and the recall / token counting come from nugget_rag and eval.evaluate
(retriever.select_nuggets, evaluate()), nothing is re-implemented here.

Usage:
    python scripts/analyze_nugget_failures.py --chunks pool.json --gold eval/gold_set_hard.json \\
        --match normalized --sweep

    --nugget-window N classifies with N neighbouring sentences added around each pick, as
    eval/evaluate.py --nugget-window does. The --sweep table always runs window 0 and 1.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable

from eval.cli_helpers import existing_file, non_negative_int, positive_int
from eval.evaluate import EvalConfig, evaluate, load_inputs
from eval.metrics import span_in
from eval.schema import check_gold_chunk_coverage
from nugget_rag.paper_registry import resolve_paper_key
from nugget_rag.retriever import select_nuggets

LABELS = {
    "A": "A 検索の失敗（根拠チャンクが上位に入らない）",
    "B": "B 文分割の失敗（根拠が文をまたぐ）",
    "C": "C 抽出の失敗（チャンクは入ったが根拠文が選ばれない）",
    "D": "D 成功",
}


def classify(
    chunks: list[dict],
    query: str,
    spans: list[str],
    top_k: int,
    per_chunk: int,
    normalize: bool,
    *,
    window: int = 0,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    embed_weight: float = 0.5,
) -> tuple[str, int | None]:
    """Return (class, best rank of a sentence holding the span, for C only).

    Every top-k chunk containing a span is examined, as evaluate's nugget hit does (#327).
    Priority: D if any holder is a hit, else C (smallest rank over holders), else B, else A.
    D is judged on the joined nugget text (``sel.text``, the string evaluate scores), so a span
    across two adjacent selected sentences is D as in evaluate; the seam between non-adjacent
    picks keeps a span from matching across it. C and B are judged per sentence.
    ``window`` / ``embed_fn`` / ``embed_weight`` go to ``select_nuggets`` as evaluate passes them:
    a neighbour pulled in by the window is selected (D), and the C rank is the position in the
    selection ranking (``sel.order``, BM25 or hybrid, before the window is applied) (#248).
    """
    best_rank: int | None = None
    found_span_chunk = False
    for sel in select_nuggets(
        chunks,
        query,
        top_k,
        per_chunk,
        embed_fn=embed_fn,
        embed_weight=embed_weight,
        window=window,
    ):
        if span_in(sel.text, spans, normalize):
            return "D", None  # before the raw-chunk check: the join can hold a span the chunk lacks
        if not span_in(sel.chunk["text"], spans, normalize):
            continue
        found_span_chunk = True
        sentences = sel.sentences
        holding = [i for i, s in enumerate(sentences) if span_in(s, spans, normalize)]
        if not holding:
            continue  # B in this chunk; a later holder may still be C or D
        rank = min(sel.order.index(i) for i in holding) + 1
        best_rank = rank if best_rank is None else min(best_rank, rank)
    if not found_span_chunk:
        return "A", None
    return ("B", None) if best_rank is None else ("C", best_rank)


def classify_all(
    by_paper: dict,
    gold: list[dict],
    top_k: int = 5,
    per_chunk: int = 3,
    normalize: bool = False,
    *,
    window: int = 0,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    embed_weight: float = 0.5,
) -> tuple[Counter, Counter]:
    """Counts per class, and for class C a count per rank bucket (<=5, <=8, >8)."""
    classes: Counter = Counter()
    c_rank: Counter = Counter()
    for item in gold:
        chunks = by_paper.get(resolve_paper_key(item), [])
        cls, rank = classify(
            chunks,
            item["query"],
            item["answer_spans"],
            top_k,
            per_chunk,
            normalize,
            window=window,
            embed_fn=embed_fn,
            embed_weight=embed_weight,
        )
        classes[cls] += 1
        if cls == "C":
            c_rank["<=5" if rank <= 5 else "<=8" if rank <= 8 else ">8"] += 1
    return classes, c_rank


def sweep(
    by_paper: dict,
    gold: list[dict],
    ks: tuple[int, ...] = (1, 3, 5, 8),
    windows: tuple[int, ...] = (0, 1),
    top_k: int = 5,
    normalize: bool = False,
) -> list[dict]:
    rows = []
    for k in ks:
        for w in windows:
            config = EvalConfig(
                top_k=top_k,
                match="normalized" if normalize else "exact",
                nugget_window=w,
                nuggets_per_chunk=k,
            )
            nugget = evaluate(by_paper, gold, config)["nugget"]
            rows.append(
                {
                    "k": k,
                    "window": w,
                    "recall": nugget["recall"],
                    "avg_tokens": nugget["avg_tokens"],
                }
            )
    return rows


def format_report(classes: Counter, c_rank: Counter, n: int, n_no_chunks: int = 0) -> str:
    lines = [f"n={n}"]
    if n_no_chunks:
        lines.append(f"  うち chunks なし（A に含まれる）: {n_no_chunks}")
    for key in "ABCD":
        lines.append(f"  {LABELS[key]}: {classes.get(key, 0)}")
        if key == "C" and classes.get("C"):
            lines.append(
                "    根拠文の順位: "
                + ", ".join(f"{b} {c_rank.get(b, 0)}" for b in ("<=5", "<=8", ">8"))
            )
    return "\n".join(lines)


def format_sweep(rows: list[dict]) -> str:
    out = ["k  window  Recall  avg_tokens/chunk"]
    out += [f"{r['k']:<3}{r['window']:<8}{r['recall']:<8}{r['avg_tokens']}" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--chunks", required=True, type=existing_file)
    ap.add_argument("--gold", required=True, type=existing_file)
    ap.add_argument("--top-k", type=positive_int, default=5)
    ap.add_argument("--nuggets-per-chunk", type=positive_int, default=3)
    ap.add_argument(
        "--nugget-window",
        type=non_negative_int,
        default=0,
        help="classify with N neighbouring sentences added around each pick (--sweep is unchanged)",
    )
    ap.add_argument("--match", choices=["exact", "normalized"], default="exact")
    ap.add_argument("--sweep", action="store_true", help="also sweep nuggets_per_chunk x window")
    args = ap.parse_args()

    by_paper, gold = load_inputs(args.chunks, args.gold)
    normalize = args.match == "normalized"
    try:
        n_no_chunks, warnings = check_gold_chunk_coverage(by_paper, gold)
    except ValueError as exc:
        sys.exit(f"[ERROR] {exc}")
    for warning in warnings:
        print(warning, file=sys.stderr)

    classes, c_rank = classify_all(
        by_paper, gold, args.top_k, args.nuggets_per_chunk, normalize, window=args.nugget_window
    )
    print(format_report(classes, c_rank, len(gold), n_no_chunks))
    if args.sweep:
        print("\n" + format_sweep(sweep(by_paper, gold, top_k=args.top_k, normalize=normalize)))


if __name__ == "__main__":
    main()
