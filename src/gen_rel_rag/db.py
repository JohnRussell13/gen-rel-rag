"""Postgres + pgvector: connection and schema.

One table holds the chunks. Two indexes serve the two halves of hybrid search:
- `embedding` (pgvector) for semantic search,
- `tsv` (generated tsvector + GIN) for keyword search.
"""

import os

import psycopg
from pgvector.psycopg import register_vector

DSN = os.environ.get("GRR_DSN", "postgresql://grr:grr@localhost:5432/grr")
DIM = 768  # nomic-embed-text output size

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id        text PRIMARY KEY,
    file      text NOT NULL,
    kind      text NOT NULL,
    chapter   text,
    section   text,
    title     text,
    labels    text[],
    refs      text[],
    text      text NOT NULL,
    latex     text,
    model     text NOT NULL,
    embedding vector({DIM}) NOT NULL,
    tsv       tsvector GENERATED ALWAYS AS (
                  setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                  setweight(to_tsvector('english', text), 'B')
              ) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
"""
# No ANN index (HNSW) on embedding: at ~700 rows an exact scan is instant and exact.


def connect() -> psycopg.Connection:
    conn = psycopg.connect(DSN)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    conn.commit()
