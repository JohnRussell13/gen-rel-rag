from gen_rel_rag.graph import graph_rows


def test_graph_rows_derive_term_edges_from_defining_chunks():
    chunks = [
        {"id": "a", "kind": "definition", "title": "", "chapter": "1", "section": "", "labels": [], "refs": [], "defines": ["chart"], "uses": ["open set"]},
        {"id": "b", "kind": "definition", "title": "", "chapter": "1", "section": "", "labels": [], "refs": [], "defines": ["open set"], "uses": []},
        {"id": "c", "kind": "intuition", "title": "", "chapter": "1", "section": "", "labels": [], "refs": [], "defines": [], "uses": ["chart"]},
        {"id": "d", "kind": "exm", "title": "", "chapter": "1", "section": "", "labels": [], "refs": [], "defines": [], "uses": []},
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
