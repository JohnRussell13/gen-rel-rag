"""Optional tracing to a local Arize Phoenix server (OpenTelemetry).

    uv run --group tracing phoenix serve          # UI at http://localhost:6006
    GRR_TRACE=1 uv run --group tracing grr-chat    # or grr-ask, grr-exp

Two sources of spans:
- LangGraph: the OpenInference LangChain instrumentor records the graph run
  and one span per node (input = state, output = the node's update as JSON).
- LLM calls: generate.llm() opens its own span with the OpenInference "LLM"
  attributes (model, messages, output, token counts), because we call Ollama's
  own client, which no instrumentor covers.

Without GRR_TRACE nothing here runs, and the opentelemetry API is a no-op.
"""

import os

ENDPOINT = os.environ.get("GRR_TRACE_ENDPOINT", "http://localhost:6006/v1/traces")
BASE_URL = ENDPOINT.removesuffix("/v1/traces")
PROJECT = "gen-rel-rag"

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
