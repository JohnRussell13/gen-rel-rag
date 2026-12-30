from gen_rel_rag.graph import graph_rows


def test_graph_rows_derive_term_edges_from_defining_chunks():
    chunks = [
        {"id": "a", "kind": "definition", "title": "", "chapter": "1", "section": "", "file": "notes/a.tex", "labels": [], "refs": [], "defines": ["chart"], "uses": ["open set"]},
        {"id": "b", "kind": "definition", "title": "", "chapter": "1", "section": "", "file": "notes/a.tex", "labels": [], "refs": [], "defines": ["open set"], "uses": []},
        {"id": "c", "kind": "intuition", "title": "", "chapter": "1", "section": "", "file": "notes/a.tex", "labels": [], "refs": [], "defines": [], "uses": ["chart"]},
        {"id": "d", "kind": "exm", "title": "", "chapter": "1", "section": "", "file": "notes/a.tex", "labels": [], "refs": [], "defines": [], "uses": []},
    ]
    rows = graph_rows(chunks)
    assert [r["id"] for r in rows["chunks"]] == ["a", "b", "c"]  # d has no terms
    assert rows["term_uses"] == [{"a": "chart", "b": "open set"}]  # c uses but defines nothing
    assert len(rows["uses"]) == 2 and len(rows["defines"]) == 2


def test_chunk_names_are_readable():
    from gen_rel_rag.graph import chunk_names
    base = {"chapter": "Topology", "section": "", "labels": [], "refs": [], "uses": [], "title": ""}
    chunks = [
        {**base, "id": "d", "kind": "definition", "labels": ["def:topology"], "defines": ["topology", "open set"]},
        {**base, "id": "t", "kind": "theorem", "title": "Cartan's formula", "defines": []},
        {**base, "id": "i", "kind": "intuition", "refs": ["def:topology"], "defines": [], "uses": ["open set"]},
        {**base, "id": "u", "kind": "theorem", "defines": [], "uses": ["Weyl tensor"]},
    ]
    assert chunk_names(chunks) == {"d": "Def: topology, open set", "t": "Cartan's formula",
                                   "i": "Comment: Def: topology, open set", "u": "Theorem (Weyl tensor)"}


def test_structure_puts_terms_under_their_section_or_chapter():
    from gen_rel_rag.graph import structure
    chunks = [
        {"file": "notes/ch01.tex", "chapter": "Topology", "section": "", "defines": ["set"]},
        {"file": "notes/ch01.tex", "chapter": "Topology", "section": "Spaces", "defines": ["open set"]},
        {"file": "examples/ex01.tex", "chapter": "Topology", "section": "X", "defines": ["ignored"]},
    ]
    s = structure(chunks)
    assert s["chapters"] == [{"name": "Topology", "order": 1}]
    assert s["sections"] == [{"chapter": "Topology", "name": "Spaces", "order": 1}]
    assert [p["term"] for p in s["term_parents"]] == ["set", "open set"]


def test_community_tree_skips_levels_that_split_nothing():
    from gen_rel_rag.graph import community_tree
    # ids are finest level first: a,b split at level 0; c alone all the way
    terms = [{"name": "a", "chapter": "X", "used": 3, "ids": [1, 5, 9]},
             {"name": "b", "chapter": "X", "used": 1, "ids": [2, 5, 9]},
             {"name": "c", "chapter": "Y", "used": 2, "ids": [3, 6, 8]}]
    tree = {n["key"]: n for n in community_tree(terms)}
    assert set(tree) == {"L2-9", "L2-8", "L2-9/L0-1", "L2-9/L0-2"}  # L1-5 (= L2-9) skipped
    assert tree["L2-9/L0-1"]["parent"] == "L2-9" and tree["L2-9/L0-1"]["terms"] == ["a"]
    assert tree["L2-8"]["terms"] == ["c"] and tree["L2-9"]["name"] == "X"
