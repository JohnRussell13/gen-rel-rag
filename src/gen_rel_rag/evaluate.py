"""grr-eval: retrieval metrics on the golden set, per search mode.

recall@k  share of questions with at least one gold chunk in the top k
MRR       mean of 1/rank of the first gold chunk (0 if not in the top 20)

Only in-scope questions count: out-of-scope ones have no gold chunks, so they
belong to the answer eval (does the model say "not in the notes"?), not here.
"""

import argparse
import json
from pathlib import Path

from . import db, search

DEPTH = 20  # how deep we look for MRR


def first_hit(ranked: list[str], gold: set[str]) -> int | None:
    """1-based rank of the first gold id, or None."""
    return next((i for i, id_ in enumerate(ranked, 1) if id_ in gold), None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("golden", nargs="?", default="data/golden.jsonl", type=Path)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("-v", "--verbose", action="store_true", help="per-question ranks")
    args = ap.parse_args()

    qs = [json.loads(line) for line in args.golden.open()]
    qs = [q for q in qs if q["in_scope"]]

    with db.connect() as conn:
        known = {r[0] for r in conn.execute("SELECT id FROM chunks")}
        missing = {g for q in qs for g in q["gold"]} - known
        if missing:
            raise SystemExit(f"gold ids not in the database: {sorted(missing)}")

        print(f"{len(qs)} in-scope questions, k={args.k}\n")
        print(f"{'mode':<8} recall@{args.k}   MRR")
        for mode, fn in search.MODES.items():
            ranks = [first_hit(fn(conn, q["question"])[:DEPTH], set(q["gold"])) for q in qs]
            recall = sum(r is not None and r <= args.k for r in ranks) / len(qs)
            mrr = sum(1 / r for r in ranks if r) / len(qs)
            print(f"{mode:<8} {recall:>8.2f}  {mrr:.2f}")
            if args.verbose:
                for q, r in zip(qs, ranks):
                    print(f"           Q{q['n']:<3} rank {r or '>' + str(DEPTH)}")


if __name__ == "__main__":
    main()
