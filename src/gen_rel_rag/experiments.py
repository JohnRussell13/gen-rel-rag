"""grr-exp: benchmark retrieval as Phoenix experiments (needs the Phoenix server).

The golden set is uploaded once as a Phoenix *dataset*, split into in_scope and
out_of_scope. Each run is one *experiment* on the in_scope split:

    task       question -> ranked chunk ids (one search mode)
    evaluators ranked ids vs gold ids -> hit@k, recall@k, precision@k, MRR, nDCG@k
               (formulas in metrics.py; Phoenix has no built-in ones for ids)

Phoenix stores every row and score and shows the experiments side by side:
http://localhost:6006 -> Datasets -> gen-rel-rag-golden -> Experiments.
"""

import argparse
import json
from pathlib import Path

from . import db, metrics, search, tracing

DATASET = "gen-rel-rag-golden"
K = 5  # the k in hit@k etc.: how many chunks the answering model sees
DEPTH = 20  # ranks kept for MRR


def examples(path: Path) -> list[dict]:
    """Golden set rows as Phoenix examples (plain JSON, so gold stays a list)."""
    rows = [json.loads(line) for line in path.open()]
    return [{"input": {"question": r["question"]},
             "output": {"gold": r["gold"], "answer": r["answer"]},
             "metadata": {"n": r["n"]},
             "splits": "in_scope" if r["in_scope"] else "out_of_scope"} for r in rows]


def dataset(client, path: Path):
    """The golden set's in-scope split; uploaded on first use."""
    if DATASET not in {d["name"] for d in client.datasets.list()}:
        client.datasets.create_dataset(
            name=DATASET, examples=examples(path),
            dataset_description="gen-rel-rag golden questions (gold chunk ids + answer)")
        print(f"uploaded {path} as dataset {DATASET!r}")
    return client.datasets.get_dataset(dataset=DATASET, splits=["in_scope"])


# Evaluators. Phoenix fills the arguments by name: output = what the task
# returned, expected = the example's output keys (gold ids, golden answer).
def hit(output, expected) -> float:
    return metrics.hit_at_k(output, set(expected["gold"]), K)


def recall(output, expected) -> float:
    return metrics.recall_at_k(output, set(expected["gold"]), K)


def precision(output, expected) -> float:
    return metrics.precision_at_k(output, set(expected["gold"]), K)


def mrr(output, expected) -> float:
    return metrics.reciprocal_rank(output, set(expected["gold"]))


def ndcg(output, expected) -> float:
    return metrics.ndcg_at_k(output, set(expected["gold"]), K)


EVALUATORS = {f"hit@{K}": hit, f"recall@{K}": recall, f"precision@{K}": precision,
              "mrr": mrr, f"ndcg@{K}": ndcg}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("golden", nargs="?", default="data/golden.jsonl", type=Path)
    ap.add_argument("-m", "--mode", choices=search.MODES, default="hybrid")
    ap.add_argument("-n", "--candidates", type=int, default=search.CANDIDATES,
                    help="chunks each retriever returns before fusion (and reranking)")
    args = ap.parse_args()

    from phoenix.client import Client  # lazy: only in the tracing uv group

    client = Client(base_url=tracing.BASE_URL)
    ds = dataset(client, args.golden)
    with db.connect() as conn:
        def task(input) -> list[str]:
            return search.MODES[args.mode](conn, input["question"], args.candidates)[:DEPTH]

        client.experiments.run_experiment(
            dataset=ds, task=task, evaluators=EVALUATORS, experiment_name=f"{args.mode}-n{args.candidates}",
            experiment_metadata={"mode": args.mode, "k": K, "candidates": args.candidates})


if __name__ == "__main__":
    main()
