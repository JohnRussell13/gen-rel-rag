from gen_rel_rag.evaluate import first_hit
from gen_rel_rag.search import rrf


def test_rrf_rewards_agreement():
    # "b" is 2nd in both lists; "a" and "c" are 1st in only one each.
    fused = rrf([["a", "b"], ["c", "b"]], k=60)
    assert fused[0] == "b"  # 2/62 > 1/61
    assert set(fused) == {"a", "b", "c"}


def test_rrf_single_list_keeps_order():
    assert rrf([["x", "y", "z"]]) == ["x", "y", "z"]


def test_first_hit():
    assert first_hit(["a", "b", "c"], {"c", "z"}) == 3
    assert first_hit(["a"], {"z"}) is None
