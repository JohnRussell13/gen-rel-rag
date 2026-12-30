"""Optional tracing to a local Arize Phoenix server (OpenTelemetry).

    uv run --group tracing phoenix serve          # UI at http://localhost:6006
    GRR_TRACE=1 uv run --group tracing grr-chat    # or grr-eval --pipeline agent

Two sources of spans:
- LangGraph: the OpenInference LangChain instrumentor records the graph run
  and one span per node (input = state, output = the node's update as JSON).
- LLM calls: generate.llm() opens its own span with the OpenInference "LLM"
  attributes (model, messages, output, token counts), because we call Ollama's
  own client, which no instrumentor covers.

The eval reads the spans back (node_records) to compute the agent's component
metrics. Without GRR_TRACE nothing here runs, and the opentelemetry API is a no-op.
"""

import json
import os
import time
from datetime import datetime

ENDPOINT = os.environ.get("GRR_TRACE_ENDPOINT", "http://localhost:6006/v1/traces")
BASE_URL = ENDPOINT.removesuffix("/v1/traces")
PROJECT = "gen-rel-rag"
NODES = {"condense", "retrieve", "grade", "rewrite", "generate"}

_provider = None


def enabled() -> bool:
    return os.environ.get("GRR_TRACE") == "1"


def setup() -> None:
    global _provider
    if not enabled() or _provider is not None:
        return
    from openinference.instrumentation.langchain import LangChainInstrumentor
    from phoenix.otel import register

    _provider = register(project_name=PROJECT, endpoint=ENDPOINT,
                         auto_instrument=False, batch=True, verbose=False)
    LangChainInstrumentor().instrument(tracer_provider=_provider)


def records_from_spans(spans: list[dict], run: str) -> dict[int, list[dict]]:
    """Per question n: its node spans in order, as {node, ms, out}.

    A question's graph run is the root span whose metadata has grr_run == run
    and grr_q == n (the eval passes these in the LangGraph config). Its node
    spans are the root's direct children; `out` is the node's JSON output.
    """
    roots = {}
    for s in spans:
        meta = s.get("metadata") or {}
        if isinstance(meta, str):  # Phoenix may return it as a JSON string
            meta = json.loads(meta)
        is_root = not isinstance(s["parent_id"], str)  # None, or NaN from pandas
        if is_root and meta.get("grr_run") == run:
            roots[s["span_id"]] = int(meta["grr_q"])
    out: dict[int, list[dict]] = {n: [] for n in roots.values()}
    for s in sorted(spans, key=lambda s: s["start_time"]):
        if s["parent_id"] in roots and s["name"] in NODES:
            out[roots[s["parent_id"]]].append({
                "node": s["name"],
                "ms": round((s["end_time"] - s["start_time"]).total_seconds() * 1000),
                "out": json.loads(s["output"] or "{}"),
            })
    return out


def node_records(run: str, since: datetime, expected: int, wait_s: int = 30) -> dict[int, list[dict]]:
    """Flush our spans, then read this run's node records back from Phoenix.

    Phoenix ingests asynchronously, so poll until all `expected` runs are there.
    """
    from phoenix.client import Client

    _provider.force_flush()
    client = Client(base_url=BASE_URL)
    deadline = time.monotonic() + wait_s
    while True:
        df = client.spans.get_spans_dataframe(project_identifier=PROJECT, start_time=since,
                                              limit=100_000)
        spans = [{"name": r["name"], "span_id": r["context.span_id"],
                  "parent_id": r["parent_id"], "start_time": r["start_time"],
                  "end_time": r["end_time"], "output": r.get("attributes.output.value"),
                  "metadata": r.get("attributes.metadata")}
                 for r in df.to_dict("records")] if len(df) else []
        records = records_from_spans(spans, run)
        if len(records) >= expected or time.monotonic() > deadline:
            return records
        time.sleep(2)
