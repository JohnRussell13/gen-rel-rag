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


def test_cited_ids_keeps_only_given_sources_in_order():
    from gen_rel_rag.generate import cited_ids

    answer = "A chart [b]. Also [a] and [b] again, plus [made-up] and $[X,Y]$."
    assert cited_ids(answer, ["a", "b"]) == ["b", "a"]
    assert cited_ids(answer, ["a"]) == ["a"]


def test_strip_citations_keeps_math_brackets():
    from gen_rel_rag.eval_answers import strip_citations

    text = "A chart [notes/ch02-manifolds.tex#def:chart] with $[X,Y]$ bracket."
    assert strip_citations(text) == "A chart with $[X,Y]$ bracket."
