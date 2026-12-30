import json

from gen_rel_rag import experiments


def test_examples_keep_gold_as_list_and_split_by_scope(tmp_path):
    p = tmp_path / "golden.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"n": 1, "question": "q1", "answer": "a1", "gold": ["x#1", "x#2"], "in_scope": True},
        {"n": 2, "question": "q2", "answer": "a2", "gold": [], "in_scope": False}]))
    ex = experiments.examples(p)
    assert ex[0]["output"]["gold"] == ["x#1", "x#2"]
    assert [e["splits"] for e in ex] == ["in_scope", "out_of_scope"]


def test_evaluators_score_ranked_ids_against_gold():
    expected = {"gold": ["b"]}
    ranked = ["a", "b", "c", "d", "e"]
    assert experiments.hit(ranked, expected) == 1.0
    assert experiments.mrr(ranked, expected) == 0.5
