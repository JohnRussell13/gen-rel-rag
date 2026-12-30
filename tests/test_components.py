from gen_rel_rag.evaluate import component_report


def rec(node, **out):
    return {"node": node, "ms": 1000, "out": out}


def test_component_report_counts_grader_and_rescue():
    golden = {1: {"gold": ["g"]}, 2: {"gold": ["g"]}, 3: {"gold": []}}
    results = [
        # Q1: first search misses, grader right to say no, rewrite rescues it
        {"n": 1, "trace": [rec("condense"), rec("retrieve", chunk_ids=["x"]),
                           rec("grade", relevant=False), rec("rewrite", query="q"),
                           rec("retrieve", chunk_ids=["g"]), rec("grade", relevant=True)]},
        # Q2: first search has gold but grader says no (false negative) -> unneeded retry
        {"n": 2, "trace": [rec("condense"), rec("retrieve", chunk_ids=["g"]),
                           rec("grade", relevant=False), rec("rewrite", query="q"),
                           rec("retrieve", chunk_ids=["g"]), rec("grade", relevant=True)]},
        # Q3: out of scope, grader says relevant (false positive)
        {"n": 3, "trace": [rec("condense"), rec("retrieve", chunk_ids=["x"]),
                           rec("grade", relevant=True)]},
    ]
    r = component_report(results, golden)
    assert r["grader"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert (r["rescued"], r["failed_first_search"]) == (1, 1)
    assert (r["retries"], r["unneeded_retries"]) == (2, 1)
