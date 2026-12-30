"""grr-ingest: chunks.jsonl -> embeddings -> Postgres.

Re-running replaces everything (full rebuild): simplest correct behaviour,
and needed anyway when the embedding model changes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import db, embed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("chunks", nargs="?", default="data/chunks.jsonl", type=Path)
    args = ap.parse_args()

    chunks = [json.loads(line) for line in args.chunks.open()]
    t0 = time.perf_counter()
    vectors = embed.embed_docs(chunks)
    secs = time.perf_counter() - t0

    with db.connect() as conn:
        db.init_schema(conn)
        conn.execute("TRUNCATE chunks")
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (id, file, kind, chapter, section, title,
                                       labels, refs, text, latex, model, embedding)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                [
                    (c["id"], c["file"], c["kind"], c["chapter"], c["section"],
                     c["title"], c["labels"], c["refs"], c["text"], c["latex"],
                     embed.MODEL, np.array(v, dtype=np.float32))
                    for c, v in zip(chunks, vectors)
                ],
            )
        conn.commit()
    print(f"ingested {len(chunks)} chunks with {embed.MODEL} "
          f"(embedding took {secs:.0f}s)")


if __name__ == "__main__":
    main()
