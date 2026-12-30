"""grr-ragas: score a saved grr-eval run with Ragas, next to our own metrics.

    uv run --group ragas grr-ragas [data/runs/<run>.json]

Reuses the run's answers and retrieved chunks (no new generation), and the
same local Ollama model as judge, reached through Ollama's OpenAI-compatible
API. For each answered in-scope question it prints:

  ours faith    judge.py faithfulness from the run (supported claims / claims)
  ragas faith   Ragas Faithfulness: the same recipe (statements, then a
                verdict per statement against the chunks), Ragas's own prompts
  ragas recall  Ragas ContextRecall: share of the reference answer's
                statements that the retrieved chunks support (LLM-judged)
  gold in top-k our id-based check: was a gold chunk retrieved at all?

So faithfulness checks our judge against Ragas, and context recall checks our
id-based retrieval metric against an LLM-judged one that needs no chunk labels.
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall, Faithfulness

from . import db, generate, judge

OLLAMA_V1 = "http://localhost:11434/v1"  # Ollama's OpenAI-compatible endpoint


def latest_judged_run() -> Path:
    """Newest run file that has our judge's faithfulness scores."""
    for p in sorted(Path("data/runs").glob("*.json"), reverse=True):
        if any(q.get("faithfulness") is not None for q in json.loads(p.read_text())["questions"]):
            return p
    raise SystemExit("no grr-eval run with judge scores in data/runs/; run grr-eval first")


async def score(run: dict, golden: dict[int, dict], model: str) -> list[dict]:
    llm = llm_factory(model, provider="openai",
                      client=AsyncOpenAI(base_url=OLLAMA_V1, api_key="ollama"))
    faith, recall = Faithfulness(llm=llm), ContextRecall(llm=llm)
    rows = []
    with db.connect() as conn:
        for r in run["questions"]:
            if not r["in_scope"] or r["refused"]:
                continue
            contexts = [c["text"] for c in generate.fetch(conn, r["retrieved"])]
            f = await faith.ascore(user_input=r["question"], response=r["answer"],
                                   retrieved_contexts=contexts)
            c = await recall.ascore(user_input=r["question"], retrieved_contexts=contexts,
                                    reference=golden[r["n"]]["answer"])
            rows.append({"n": r["n"], "ours_faith": r.get("faithfulness"),
                         "ragas_faith": f.value, "ragas_recall": c.value,
                         "gold_in_sources": r["gold_in_sources"]})
            print(f"  Q{r['n']} done", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", type=Path, help="grr-eval run file (default: newest judged)")
    ap.add_argument("--golden", default="data/golden.jsonl", type=Path)
    ap.add_argument("--judge-model", default=judge.JUDGE_MODEL)
    args = ap.parse_args()

    path = args.run or latest_judged_run()
    run = json.loads(path.read_text())
    golden = {q["n"]: q for q in map(json.loads, args.golden.open())}
    print(f"run {path}, judge {args.judge_model}\n")
    rows = asyncio.run(score(run, golden, args.judge_model))

    fmt = lambda v: f"{v:>6.2f}" if isinstance(v, (int, float)) else f"{'—':>6}"  # noqa: E731
    print(f"\n{'Q':<4} {'ours faith':>10} {'ragas faith':>11} {'ragas recall':>12} {'gold in top-k':>13}")
    for x in rows:
        print(f"Q{x['n']:<3} {fmt(x['ours_faith']):>10} {fmt(x['ragas_faith']):>11} "
              f"{fmt(x['ragas_recall']):>12} {'yes' if x['gold_in_sources'] else 'NO':>13}")
    mean = lambda k: float(np.mean([x[k] for x in rows if x[k] is not None]))  # noqa: E731
    both = [x for x in rows if x["ours_faith"] is not None and x["ragas_faith"] is not None]
    gap = float(np.mean([abs(x["ours_faith"] - x["ragas_faith"]) for x in both])) if both else None
    print(f"\nmean  {mean('ours_faith'):>10.2f} {mean('ragas_faith'):>11.2f} {mean('ragas_recall'):>12.2f}"
          f" {np.mean([x['gold_in_sources'] for x in rows]):>13.2f}")
    print(f"faithfulness, ours vs Ragas: mean |difference| {fmt(gap).strip()} over {len(both)} questions")

    out = path.with_name(path.stem + "-ragas.json")
    out.write_text(json.dumps({"run": str(path), "judge": args.judge_model, "questions": rows},
                              indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
