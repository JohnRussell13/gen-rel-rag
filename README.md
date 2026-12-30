# gen-rel-rag

A retrieval-augmented question-answering agent over LaTeX lecture notes on general relativity
and its mathematical foundations (manifolds, bundles, connections, spinors, field equations).

Work in progress. The plan:

1. **Ingest**: LaTeX-aware chunking. One chunk per definition, theorem, comment box and worked
   example, keeping its LaTeX labels and never splitting an equation.
2. **Index**: Postgres + pgvector, embeddings from a local open model (Ollama), hybrid search
   (full-text + vectors, reciprocal rank fusion).
3. **Agent**: LangGraph: retrieve, grade, rewrite and retry, answer with citations or say the
   notes don't cover it.
4. **API**: FastAPI (async).
5. **Evals**: a hand-written golden set (question, expected answer, the label of the item that
   answers it). Retrieval recall@k and MRR in code; correctness and faithfulness by an LLM judge,
   spot-checked by hand; cost and latency per answer; a small local model against hosted ones.

The notes themselves are a personal study pack and are not part of this repository; the code runs
on any LaTeX notes with the same structure.
