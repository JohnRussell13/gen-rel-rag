"""Hybrid retrieval: dense (pgvector) + sparse (Postgres full-text), fused with RRF.

grr-search "question" prints the top chunks.
"""

import argparse

import numpy as np

from . import db, embed

RRF_K = 60  # from Cormack et al. 2009; rarely tuned
CANDIDATES = 20  # how many each retriever contributes to fusion

DENSE_SQL = """
SELECT id FROM chunks
ORDER BY embedding <=> %s      -- cosine distance, closest first
LIMIT %s
"""

# plainto_tsquery treats the question as plain words joined by AND (&).
# A full question almost never has all its words in one chunk, so we swap
# & for | (OR) and let ts_rank reward chunks that match more / better words.
SPARSE_SQL = """
SELECT id FROM chunks,
       (SELECT replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery AS q) t
WHERE tsv @@ q
ORDER BY ts_rank(tsv, q) DESC
LIMIT %s
"""


def dense(conn, question: str, n: int = CANDIDATES) -> list[str]:
    qvec = np.array(embed.embed_query(question), dtype=np.float32)
    return [r[0] for r in conn.execute(DENSE_SQL, (qvec, n))]


def sparse(conn, question: str, n: int = CANDIDATES) -> list[str]:
    return [r[0] for r in conn.execute(SPARSE_SQL, (question, n))]


def rrf(ranked_lists: list[list[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion: score(id) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, id_ in enumerate(ranked, start=1):
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def hybrid(conn, question: str, n: int = CANDIDATES) -> list[str]:
    return rrf([dense(conn, question, n), sparse(conn, question, n)])


MODES = {"hybrid": hybrid, "dense": dense, "sparse": sparse}


def search(conn, question: str, top_k: int = 5, mode: str = "hybrid") -> list[str]:
    return MODES[mode](conn, question)[:top_k]


def main() -> None:
    ap = argparse.ArgumentParser(description="Search the GR notes.")
    ap.add_argument("question")
    ap.add_argument("-k", "--top-k", type=int, default=5)
    ap.add_argument("-m", "--mode", choices=MODES, default="hybrid")
    args = ap.parse_args()

    with db.connect() as conn:
        ids = search(conn, args.question, args.top_k, args.mode)
        rows = dict(
            (r[0], r[1:])
            for r in conn.execute(
                "SELECT id, kind, left(text, 160) FROM chunks WHERE id = ANY(%s)",
                (ids,),
            )
        )
    for i, id_ in enumerate(ids, start=1):
        kind, preview = rows[id_]
        preview = " ".join(preview.split())
        print(f"{i}. [{kind}] {id_}\n   {preview}")


if __name__ == "__main__":
    main()
