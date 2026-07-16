"""
Retrieval eval: recall@k over the golden dataset.

For every in-scope case, retrieves top-k chunks and measures whether the
articles a correct answer must be grounded in were actually surfaced.
Out-of-scope cases are skipped — there is nothing correct to retrieve.

Metrics:
- recall@k    — |expected ∩ retrieved| / |expected|, averaged over cases
- hit_rate@k  — fraction of cases where at least one expected article surfaced
- full_recall — fraction of cases where ALL expected articles surfaced
                (the metric that matters for multi-hop questions)

Run:
  uv run python -m evals.run_retrieval [--k 6]
"""

import argparse
import json
import time
from pathlib import Path

from app.retriever import retrieve

GOLDEN_PATH = Path(__file__).parent / "golden.json"
RESULTS_PATH = Path(__file__).parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval recall@k eval")
    parser.add_argument("--k", type=int, default=6)
    args = parser.parse_args()

    cases = [
        c
        for c in json.loads(GOLDEN_PATH.read_text())["cases"]
        if c["category"] != "out_of_scope"
    ]

    rows = []
    for case in cases:
        chunks = retrieve(case["question"], k=args.k)
        retrieved = {c.article_number for c in chunks}
        expected = set(case["expected_articles"])
        found = expected & retrieved
        rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected": sorted(expected, key=int),
                "retrieved": sorted(
                    retrieved, key=lambda a: int(a) if a.isdigit() else 0
                ),
                "recall": len(found) / len(expected),
                "full_recall": found == expected,
                "hit": bool(found),
            }
        )
        status = "✓" if rows[-1]["full_recall"] else ("~" if rows[-1]["hit"] else "✗")
        missing = sorted(expected - found, key=int)
        print(
            f"{status} {case['id']:<12} recall={rows[-1]['recall']:.2f}"
            + (f"  missing: {missing}" if missing else "")
        )

    n = len(rows)
    summary = {
        "k": args.k,
        "cases": n,
        "recall_at_k": sum(r["recall"] for r in rows) / n,
        "hit_rate_at_k": sum(r["hit"] for r in rows) / n,
        "full_recall_rate": sum(r["full_recall"] for r in rows) / n,
    }
    print("\n" + "=" * 50)
    print(f"recall@{args.k}:        {summary['recall_at_k']:.3f}")
    print(f"hit_rate@{args.k}:      {summary['hit_rate_at_k']:.3f}")
    print(f"full_recall rate: {summary['full_recall_rate']:.3f}  ({n} cases)")

    RESULTS_PATH.mkdir(exist_ok=True)
    out = RESULTS_PATH / f"retrieval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    try:
        main()
    finally:
        from app.retriever import _get_clients

        _, qdrant = _get_clients()
        qdrant.close()
