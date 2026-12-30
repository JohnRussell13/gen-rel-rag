r"""LangGraph agent: condense -> retrieve -> grade -> (rewrite -> retrieve)* -> generate.

    START
      |
   condense        follow-up + chat history -> standalone question (skipped on turn 1)
      |
   retrieve  <-+   hybrid search, top k
      |        |
    grade      |   LLM: do these chunks answer the question? (JSON yes/no)
     /   \     |
   yes   no ---+-> rewrite: LLM rephrases it in the notes' terminology (max MAX_RETRIES)
    |          |
    |    no, out of retries
    |    /
  generate         answer with citations, or "Not in the notes."
      |
     END

The grader only decides whether to retry. It never refuses on its own: a small
model grades too strictly (false negatives), while the generator still sees the
chunks and can refuse by itself.

grr-chat runs it as a multi-turn chat. Each chat is a LangGraph "thread":
a checkpointer stores the state between turns, so history carries over.
"""

import argparse
import json
import operator
import time
import uuid
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from . import db, generate, search, tracing

MAX_RETRIES = 1  # rewrites after a failed grade; each retry costs 2 LLM calls


class State(TypedDict, total=False):
    question: str  # what the user typed this turn
    standalone: str  # question made self-contained using history
    query: str  # what we search with (standalone, or a rewrite)
    chunk_ids: list[str]
    relevant: bool
    attempts: int
    answer: str
    trace: list[dict]  # this turn, one record per node: {node, ms, out}
    history: Annotated[list[dict], operator.add]  # [{q, a}], appended each turn


CONDENSE = """Rewrite the follow-up question so it can be understood without the chat
history: replace pronouns and references ("it", "that tensor", "the previous one") with
what they refer to. If it is already self-contained, return it unchanged.
Output only the rewritten question."""

GRADE = """You check search results for a question about lecture notes on general
relativity. Decide whether the sources contain information that answers the question,
fully or in part. Respond in JSON: {"relevant": true} or {"relevant": false}."""

REWRITE = """A search of lecture notes on general relativity and differential geometry
found nothing relevant for the question below. Rewrite it as a short search query using
the precise mathematical and physics terms such notes would use.
Output only the query."""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {"relevant": {"type": "boolean"}},
    "required": ["relevant"],
}


def traced(name: str, fn):
    """Wrap a node: time it and append {node, ms, out} to state["trace"].

    `out` is what the node returned (minus history); a node's input is the
    output of the nodes before it, so the trace alone replays the whole turn.
    """
    def node(s: State) -> State:
        t0 = time.perf_counter()
        out = fn(s)
        rec = {"node": name, "ms": round((time.perf_counter() - t0) * 1000),
               "out": {k: v for k, v in out.items() if k != "history"}}
        prev = [] if name == "condense" else s.get("trace", [])  # condense starts a turn
        return {**out, "trace": prev + [rec]}
    return node


def build(conn, model: str = generate.MODEL, top_k: int = 5, checkpointer=None):
    def condense(s: State) -> State:
        base = {"attempts": 0}
        if not s.get("history"):
            return {**base, "standalone": s["question"], "query": s["question"]}
        past = "\n".join(f"Q: {t['q']}\nA: {t['a']}" for t in s["history"][-3:])
        standalone = generate.llm([
            {"role": "system", "content": CONDENSE},
            {"role": "user", "content": f"Chat history:\n{past}\n\nFollow-up: {s['question']}"},
        ], model)
        return {**base, "standalone": standalone, "query": standalone}

    def retrieve(s: State) -> State:
        ids = search.search(conn, s["query"], top_k)
        return {"chunk_ids": ids}

    def grade(s: State) -> State:
        chunks = generate.fetch(conn, s["chunk_ids"])
        verdict = json.loads(generate.llm([
            {"role": "system", "content": GRADE},
            {"role": "user", "content": generate.build_prompt(s["standalone"], chunks)},
        ], model, format=GRADE_SCHEMA))
        return {"relevant": bool(verdict.get("relevant"))}

    def rewrite(s: State) -> State:
        query = generate.llm([
            {"role": "system", "content": REWRITE},
            {"role": "user", "content": s["standalone"]},
        ], model)
        return {"query": query, "attempts": s["attempts"] + 1}

    def answer(s: State) -> State:
        text = generate.generate_answer(s["standalone"], generate.fetch(conn, s["chunk_ids"]), model)
        return {"answer": text, "history": [{"q": s["standalone"], "a": text}]}

    def after_grade(s: State) -> str:
        if s["relevant"]:
            return "generate"
        return "rewrite" if s["attempts"] < MAX_RETRIES else "generate"

    g = StateGraph(State)
    for name, fn in [("condense", condense), ("retrieve", retrieve), ("grade", grade),
                     ("rewrite", rewrite), ("generate", answer)]:
        g.add_node(name, traced(name, fn))
    g.add_edge(START, "condense")
    g.add_edge("condense", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    return g.compile(checkpointer=checkpointer)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with the GR notes (empty line or Ctrl-D quits).")
    ap.add_argument("--model", default=generate.MODEL)
    ap.add_argument("-k", "--top-k", type=int, default=5)
    args = ap.parse_args()

    tracing.setup()
    with db.connect() as conn:
        graph = build(conn, args.model, args.top_k, checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        while True:
            try:
                q = input("\nyou> ").strip()
            except EOFError:
                break
            if not q:
                break
            t0 = time.perf_counter()
            s = graph.invoke({"question": q}, config)
            print(f"\n{s['answer']}\n")
            if s["standalone"] != q:
                print(f"  (understood as: {s['standalone']})")
            steps = [f"{r['node']} ({r['ms'] / 1000:.0f}s)"
                     + (f" {r['out']['query']!r}" if r["node"] == "rewrite" else "")
                     + (f" {r['out']['relevant']}" if r["node"] == "grade" else "")
                     for r in s["trace"]]
            print(f"  steps: {' -> '.join(steps)}   [{time.perf_counter() - t0:.0f}s]")
            print("  sources:", ", ".join(s["chunk_ids"]))


if __name__ == "__main__":
    main()
