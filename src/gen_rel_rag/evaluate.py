"""grr-eval: every metric on the golden set. Formulas are in metrics.py.

Part 1, retrieval (no LLM, seconds): hit@k, recall@k, precision@k, MRR, nDCG@k
for each search mode, on the in-scope questions.

Part 2, answers (LLM, minutes): run the pipeline (plain retrieve+generate or the
agent) on every question, then score: similarity to the golden answer (+ floor),
faithfulness and correctness (LLM judge), refusals, citations, time and tokens.
"gold in sources" per question tells retrieval failures from generation failures.

Each run is saved to data/runs/ for later comparison.
"""

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import agent, db, embed, generate, judge, metrics, search, tracing

DEPTH = 20  # ranks looked at for MRR


def retrieval_report(conn, qs: list[dict], k: int) -> dict:
    report = {}
    print(f"RETRIEVAL  ({len(qs)} in-scope questions, k={k})\n")
    print(f"{'mode':<8} {'hit@k':>6} {'recall@k':>9} {'prec@k':>7} {'MRR':>6} {'nDCG@k':>7}")
    for mode, fn in search.MODES.items():
        rows = []
        for q in qs:
            ranked, gold = fn(conn, q["question"])[:DEPTH], set(q["gold"])
            rows.append([metrics.hit_at_k(ranked, gold, k), metrics.recall_at_k(ranked, gold, k),
                         metrics.precision_at_k(ranked, gold, k),
                         metrics.reciprocal_rank(ranked, gold), metrics.ndcg_at_k(ranked, gold, k)])
        m = np.mean(rows, axis=0)
        report[mode] = dict(zip(["hit", "recall", "precision", "mrr", "ndcg"], m.round(3).tolist()))
        print(f"{mode:<8} {m[0]:>6.2f} {m[1]:>9.2f} {m[2]:>7.2f} {m[3]:>6.2f} {m[4]:>7.2f}")
    return report


def run_pipeline(conn, graph, q: dict, run: str, k: int, model: str) -> tuple[str, list[str]]:
    if graph is None:
        ids = search.search(conn, q["question"], k)
        return generate.generate_answer(q["question"], generate.fetch(conn, ids), model), ids
    # The metadata lands on the run's root span in Phoenix, so the eval can find it again.
    s = graph.invoke({"question": q["question"]},
                     {"metadata": {"grr_run": run, "grr_q": q["n"]}})
    return s["answer"], s["chunk_ids"]


def component_report(records: dict[int, list[dict]], golden: dict[int, dict]) -> dict:
    """Agent components, from the node records (Phoenix spans) + gold labels.

    records: question n -> its nodes in order, as {node, ms, out}.

    grader: each grade call vs the truth "a gold chunk is among the graded
    chunks" (out-of-scope questions: never). rescue: first search had no gold,
    a later one did. unneeded retry: a rewrite although the first search had gold.
    """
    conf = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    rescued = failed_first = unneeded = retries = 0
    ms: dict[str, list[int]] = {}
    for n, nodes in records.items():
        gold = set(golden[n]["gold"])
        searches = [t["out"]["chunk_ids"] for t in nodes if t["node"] == "retrieve"]
        ids = []
        for t in nodes:
            ms.setdefault(t["node"], []).append(t["ms"])
            if t["node"] == "retrieve":
                ids = t["out"]["chunk_ids"]
            elif t["node"] == "grade":
                truth, said = bool(gold & set(ids)), t["out"]["relevant"]
                conf[("t" if truth == said else "f") + ("p" if said else "n")] += 1
        if gold and not gold & set(searches[0]):
            failed_first += 1
            rescued += any(gold & set(x) for x in searches[1:])
        retries += len(searches) - 1
        unneeded += len(searches) > 1 and bool(gold & set(searches[0]))
    print(f"""
AGENT COMPONENTS  (from Phoenix spans, {len(records)} runs)
  grader        TP {conf['tp']}  FP {conf['fp']}  FN {conf['fn']}  TN {conf['tn']}   """
          f"""(P = "relevant"; truth = gold chunk among graded chunks)
  retries       {retries}, unneeded {unneeded} (first search already had gold)
  rescue        {rescued}/{failed_first} first searches without gold fixed by rewrite
  time per node """ + ", ".join(f"{n} {np.mean(v) / 1000:.1f}s" for n, v in ms.items()))
    return {"grader": conf, "retries": retries, "unneeded_retries": unneeded,
            "rescued": rescued, "failed_first_search": failed_first,
            "node_seconds": {n: round(float(np.mean(v)) / 1000, 2) for n, v in ms.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("golden", nargs="?", default="data/golden.jsonl", type=Path)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--pipeline", choices=["plain", "agent"], default="plain")
    ap.add_argument("--model", default=generate.MODEL, help="answering model")
    ap.add_argument("--judge-model", default=judge.JUDGE_MODEL)
    ap.add_argument("--retrieval-only", action="store_true", help="part 1 only (fast)")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM-judge metrics")
    args = ap.parse_args()

    tracing.setup()
    qs = [json.loads(line) for line in args.golden.open()]
    inq = [q for q in qs if q["in_scope"]]
    run = {"settings": {k: str(v) for k, v in vars(args).items()}}

    with db.connect() as conn:
        known = {r[0] for r in conn.execute("SELECT id FROM chunks")}
        missing = {g for q in qs for g in q["gold"]} - known
        if missing:
            raise SystemExit(f"gold ids not in the database: {sorted(missing)}")

        run["retrieval"] = retrieval_report(conn, inq, args.k)
        if args.retrieval_only:
            return

        graph = agent.build(conn, args.model, args.k) if args.pipeline == "agent" else None
        print(f"\nANSWERS  (pipeline {args.pipeline}, model {args.model}, "
              f"judge {'off' if args.no_judge else args.judge_model})\n")
        results = []
        run_id, since = uuid.uuid4().hex, datetime.now(timezone.utc)  # to find our spans
        for q in qs:
            generate.USAGE.update(calls=0, prompt_tokens=0, output_tokens=0)
            t0 = time.perf_counter()
            answer, ids = run_pipeline(conn, graph, q, run_id, args.k, args.model)
            r = {"n": q["n"], "in_scope": q["in_scope"], "question": q["question"],
                 "answer": answer, "retrieved": ids, "seconds": round(time.perf_counter() - t0, 1),
                 **{f"answer_{k}": v for k, v in generate.USAGE.items()}}
            cited = metrics.citations(answer)
            r.update(refused=generate.is_refusal(answer), cited=cited,
                     invalid_citations=[c for c in cited if c not in ids],
                     gold_in_sources=bool(set(q["gold"]) & set(ids)),
                     cites_gold=bool(set(q["gold"]) & set(cited)))
            r["refusal_ok"] = r["refused"] != q["in_scope"]
            if q["in_scope"] and not r["refused"]:
                a, g = embed.embed_symmetric([metrics.strip_citations(answer), q["answer"]])
                r["similarity"] = round(metrics.cosine(a, g), 3)
                if not args.no_judge:
                    chunks = generate.fetch(conn, ids)
                    f = judge.faithfulness(answer, chunks, args.judge_model)
                    c = judge.correctness(q["question"], answer, q["answer"], args.judge_model)
                    r.update(faithfulness=f["score"], claims=f["claims"], supported=f["supported"],
                             correctness=metrics.CORRECTNESS_SCORE[c["verdict"]],
                             verdict=c["verdict"], verdict_reason=c["reason"])
            results.append(r)
            print(f"  Q{q['n']} done ({r['seconds']:.0f}s answer)", flush=True)

    floor = metrics.mean_pairwise_cosine(embed.embed_symmetric([q["answer"] for q in inq]))
    fmt = lambda v, w=5: f"{v:>{w}.2f}" if isinstance(v, float) else f"{'—':>{w}}"  # noqa: E731
    print(f"\n{'Q':<4} {'gold':>4} {'sim':>5} {'faith':>5} {'correct':>9} {'refusal':>7} "
          f"{'cites':>5} {'secs':>5}")
    for r in results:
        print(f"Q{r['n']:<3} {'yes' if r['gold_in_sources'] else ('—' if not r['in_scope'] else 'NO'):>4} "
              f"{fmt(r.get('similarity'))} {fmt(r.get('faithfulness'))} {r.get('verdict', '—'):>9} "
              f"{'ok' if r['refusal_ok'] else 'WRONG':>7} {len(r['cited']):>5} {r['seconds']:>5.0f}")

    answered = [r for r in results if r["in_scope"] and not r["refused"]]
    avg = lambda key: (float(np.mean(v)) if (v := [r[key] for r in answered if r.get(key) is not None])  # noqa: E731
                       else None)
    summary = {
        "similarity": avg("similarity"), "similarity_floor": round(floor, 3),
        "faithfulness": avg("faithfulness"), "correctness": avg("correctness"),
        "refusal_accuracy": float(np.mean([r["refusal_ok"] for r in results])),
        "cites_any": float(np.mean([bool(r["cited"]) for r in answered])) if answered else None,
        "cites_gold": float(np.mean([r["cites_gold"] for r in answered])) if answered else None,
        "invalid_citations": sum(len(r["invalid_citations"]) for r in results),
        "seconds_mean": float(np.mean([r["seconds"] for r in results])),
        "seconds_max": max(r["seconds"] for r in results),
        "answer_tokens_mean": float(np.mean([r["answer_prompt_tokens"] + r["answer_output_tokens"]
                                             for r in results])),
        "llm_calls_mean": float(np.mean([r["answer_calls"] for r in results])),
    }
    if graph is not None:
        if tracing.enabled():
            records = tracing.node_records(run_id, since, expected=len(qs))
            summary["components"] = component_report(records, {q["n"]: q for q in qs})
        else:
            print("\n(agent component metrics need Phoenix: start it and set GRR_TRACE=1)")
    run.update(summary=summary, questions=results)
    s = summary
    print(f"""
SUMMARY  (answered in-scope: {len(answered)}/{len(inq)}, all questions: {len(results)})
  similarity      {fmt(s['similarity'])}   (floor {s['similarity_floor']:.2f})
  faithfulness    {fmt(s['faithfulness'])}
  correctness     {fmt(s['correctness'])}
  refusal acc.    {s['refusal_accuracy']:>5.2f}
  cites any/gold  {fmt(s['cites_any'])} / {fmt(s['cites_gold'], 0)}   invalid citations: {s['invalid_citations']}
  time per answer {s['seconds_mean']:>5.1f}s mean, {s['seconds_max']:.0f}s max
  per answer      {s['llm_calls_mean']:.1f} LLM calls, {s['answer_tokens_mean']:.0f} tokens (cost $0, local)""")

    out = Path("data/runs") / (f"{time.strftime('%Y%m%d-%H%M%S')}-{args.pipeline}-"
                               f"{args.model.replace(':', '_')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
