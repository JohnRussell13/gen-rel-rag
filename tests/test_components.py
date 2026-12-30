import json
from datetime import datetime, timedelta

from gen_rel_rag.evaluate import component_report
from gen_rel_rag.tracing import records_from_spans


def rec(node, **out):
    return {"node": node, "ms": 1000, "out": out}


def test_component_report_counts_grader_and_rescue():
    golden = {1: {"gold": ["g"]}, 2: {"gold": ["g"]}, 3: {"gold": []}}
    records = {
        # Q1: first search misses, grader right to say no, rewrite rescues it
        1: [rec("condense"), rec("retrieve", chunk_ids=["x"]), rec("grade", relevant=False),
            rec("rewrite", query="q"), rec("retrieve", chunk_ids=["g"]), rec("grade", relevant=True)],
        # Q2: first search has gold but grader says no (false negative) -> unneeded retry
        2: [rec("condense"), rec("retrieve", chunk_ids=["g"]), rec("grade", relevant=False),
            rec("rewrite", query="q"), rec("retrieve", chunk_ids=["g"]), rec("grade", relevant=True)],
        # Q3: out of scope, grader says relevant (false positive)
        3: [rec("condense"), rec("retrieve", chunk_ids=["x"]), rec("grade", relevant=True)],
    }
    r = component_report(records, golden)
    assert r["grader"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert (r["rescued"], r["failed_first_search"]) == (1, 1)
    assert (r["retries"], r["unneeded_retries"]) == (2, 1)


def span(name, sid, parent, t, out=None, meta=None):
    t0 = datetime(2026, 12, 30) + timedelta(seconds=t)
    return {"name": name, "span_id": sid, "parent_id": parent, "start_time": t0,
            "end_time": t0 + timedelta(milliseconds=500),
            "output": json.dumps(out) if out is not None else None, "metadata": meta}


def test_records_from_spans_groups_nodes_by_question():
    spans = [
        span("LangGraph", "r1", None, 0, meta={"grr_run": "A", "grr_q": 7}),
        span("grade", "g1", "r1", 2, out={"relevant": True}),
        span("retrieve", "s1", "r1", 1, out={"chunk_ids": ["c"]}),
        span("ollama.chat", "l1", "g1", 2),  # LLM span under a node: not a node itself
        span("after_grade", "e1", "g1", 3),  # conditional edge: not a node
        span("LangGraph", "r2", None, 5, meta=json.dumps({"grr_run": "OTHER", "grr_q": 7})),
        span("retrieve", "s2", "r2", 6, out={"chunk_ids": ["z"]}),  # other eval run
    ]
    assert records_from_spans(spans, "A") == {7: [
        {"node": "retrieve", "ms": 500, "out": {"chunk_ids": ["c"]}},
        {"node": "grade", "ms": 500, "out": {"relevant": True}},
    ]}
