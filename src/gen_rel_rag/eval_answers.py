"""grr-eval-answers: end-to-end answer eval on the golden set.

For each golden question: retrieve, generate, then score the answer.
  in scope      similarity   cosine(embed(answer), embed(golden answer)),
                             citations stripped first
                refused      wrongly said "Not in the notes."
                cites gold   cited at least one gold chunk id
  out of scope  refused      correctly said "Not in the notes."

Embedding similarity measures "same content", not "correct": a negated
claim scores almost the same. To read the numbers, compare with the floor:
the mean similarity between golden answers of *different* questions.

Each run is saved to data/runs/ so models and settings can be compared later.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from . import db, embed, generate

CITATION = re.compile(r"\[[^\[\]]*(?:\.tex#|#)[^\[\]]*\]")  # [file.tex#label]


def strip_citations(text: str) -> str:
    return " ".join(CITATION.sub("", text).split())


def cosine(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def floor(vectors: list) -> float:
    """Mean cosine between all pairs of different golden answers."""
    sims = [cosine(vectors[i], vectors[j])
            for i in range(len(vectors)) for j in range(i + 1, len(vectors))]
    return sum(sims) / len(sims)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("golden", nargs="?", default="data/golden.jsonl", type=Path)
    ap.add_argument("--model", default=generate.MODEL)
    ap.add_argument("-k", "--top-k", type=int, default=5)
    args = ap.parse_args()

    qs = [json.loads(line) for line in args.golden.open()]
    results = []
    with db.connect() as conn:
        for q in qs:
            r = generate.answer(conn, q["question"], args.top_k, args.model)
            r.update(n=q["n"], in_scope=q["in_scope"],
                     cites_gold=bool(set(r["cited"]) & set(q["gold"])))
            if q["in_scope"]:
                a, g = embed.embed_symmetric([strip_citations(r["answer"]), q["answer"]])
                r["similarity"] = round(cosine(a, g), 3)
            results.append(r)
            print(f"Q{q['n']:<3} done ({r['generate_s']:.0f}s)", flush=True)

    inq = [r for r in results if r["in_scope"]]
    outq = [r for r in results if not r["in_scope"]]
    gold_vecs = embed.embed_symmetric([q["answer"] for q in qs if q["in_scope"]])

    print(f"\nmodel {args.model}, top-k {args.top_k}\n")
    print(f"{'Q':<4} {'sim':>5}  refused  cites gold")
    for r in inq:
        print(f"Q{r['n']:<3} {r['similarity']:>5.2f}  {'YES' if r['not_found'] else 'no':<7}  "
              f"{'yes' if r['cites_gold'] else 'no'}")
    for r in outq:
        print(f"Q{r['n']:<3} {'—':>5}  {'yes' if r['not_found'] else 'NO':<7}  (out of scope)")

    print(f"\nin scope ({len(inq)}): mean similarity {np.mean([r['similarity'] for r in inq]):.2f}"
          f"  (floor {floor(gold_vecs):.2f}),"
          f" wrongly refused {sum(r['not_found'] for r in inq)},"
          f" cites gold {sum(r['cites_gold'] for r in inq)}")
    print(f"out of scope ({len(outq)}): correctly refused {sum(r['not_found'] for r in outq)}")
    print(f"mean generation time {np.mean([r['generate_s'] for r in results]):.1f}s")

    out = Path("data/runs") / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.model.replace(':', '_')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in results))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
