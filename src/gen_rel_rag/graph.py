"""grr-graph: the term graph of the notes in Neo4j.

    docker compose up -d graph          # Neo4j Browser at http://localhost:7474
    uv run grr-graph load               # data/chunks.jsonl -> Neo4j (full rebuild)
                                        # + Leiden communities (also: grr-graph communities)

Model (Cypher notation):

    (:Chunk {id, name, kind, title, chapter})-[:DEFINES]->(:Term {name, chapter})
    (:Chunk)-[:USES]->(:Term)
    (:Term)-[:USES]->(:Term)     derived: A uses B if the chunk defining A uses B

Two topic hierarchies, both drilled into with HAS (topic -> subtopic -> term):

    (:Chapter {name, order})-[:HAS]->(:Section {name})-[:HAS]->(:Term)
        the author's structure: each term under the section that defines it
    (:Community {level 0})-[:HAS]->(:Community {level 1})-[:HAS]->...->(:Term)
        Leiden's structure: groups of terms that use each other, coarse to fine
    (:Community {level 0})-[:USES {links}]->(:Community)   links between top groups

Terms come from the notes' own markup, \\defterm (definition) and \\useterm
(use), parsed by grr-chunk. Chunk text and vectors stay in Postgres; the chunk
id links the two databases. `name` is what Neo4j Browser shows on a node:
the term itself, or a readable chunk name (chunk_names).
"""

import argparse
import json
import os
from pathlib import Path

URI = os.environ.get("GRR_NEO4J_URI", "bolt://localhost:7687")
AUTH = ("neo4j", os.environ.get("GRR_NEO4J_PASSWORD", "grr-graph"))  # compose.yaml, local only


def driver():
    from neo4j import GraphDatabase

    return GraphDatabase.driver(URI, auth=AUTH)


KIND = {"intuition": "Comment", "physics": "Physics", "exm": "Example", "prose": "Text"}


def chunk_names(chunks: list[dict]) -> dict[str, str]:
    """Readable node captions: a titled item by its title, a definition by the terms
    it defines, a comment by the item it explains, anything else by kind + first term."""
    names, by_label = {}, {}
    for c in chunks:
        kind = KIND.get(c["kind"], c["kind"].capitalize())
        if c["kind"] == "why":
            name = f"Why: {c['chapter']}"
        elif c["title"] and c["title"] != "Aside":
            name = c["title"]
        elif c["defines"]:
            name = "Def: " + ", ".join(c["defines"])
        elif c["uses"]:
            name = f"{kind} ({c['uses'][0]})"
        else:
            name = f"{kind} ({c['section'] or c['chapter']})"
        names[c["id"]] = name
        for label in c["labels"]:
            by_label[label] = name
    for c in chunks:  # second pass: a comment box is named after the item it explains
        if c["kind"] == "intuition" and c["refs"] and c["refs"][0] in by_label:
            names[c["id"]] = f"Comment: {by_label[c['refs'][0]]}"
    return names


def graph_rows(chunks: list[dict]) -> dict[str, list[dict]]:
    """Nodes and edges to load, from chunks with defines/uses."""
    names = chunk_names(chunks)
    defined_in = {k: c for c in chunks for k in c["defines"]}
    term_uses = {(a, b) for c in chunks for a in c["defines"] for b in c["uses"]}
    return {
        "chunks": [{"id": c["id"], "name": names[c["id"]], "kind": c["kind"], "title": c["title"],
                    "chapter": c["chapter"]} for c in chunks if c["defines"] or c["uses"]],
        "terms": [{"name": k, "chapter": c["chapter"]} for k, c in defined_in.items()],
        "defines": [{"chunk": c["id"], "term": k} for c in chunks for k in c["defines"]],
        "uses": [{"chunk": c["id"], "term": k} for c in chunks for k in c["uses"]],
        "term_uses": [{"a": a, "b": b} for a, b in sorted(term_uses)],
        **structure(chunks),
    }


def structure(chunks: list[dict]) -> dict[str, list[dict]]:
    """Chapter -> section -> term, in the order of the notes. A term defined outside
    any section (a chapter intro) hangs directly under its chapter."""
    chapters, sections, has = {}, {}, []
    for c in chunks:
        if not c["defines"] or not c["file"].startswith("notes/"):
            continue
        chapters.setdefault(c["chapter"], len(chapters) + 1)
        parent = {"chapter": c["chapter"], "section": c["section"]}
        if c["section"]:
            sections.setdefault((c["chapter"], c["section"]), len(sections) + 1)
        has += [{**parent, "term": k} for k in c["defines"]]
    return {
        "chapters": [{"name": n, "order": o} for n, o in chapters.items()],
        "sections": [{"chapter": ch, "name": se, "order": o} for (ch, se), o in sections.items()],
        "term_parents": has,
    }


# (query, which rows it gets). Plain CREATE is fine: the first query wipes the graph.
LOAD = [
    ("MATCH (n) DETACH DELETE n", None),
    ("DROP CONSTRAINT term_key IF EXISTS", None),
    ("CREATE CONSTRAINT term_name IF NOT EXISTS FOR (t:Term) REQUIRE t.name IS UNIQUE", None),
    ("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE", None),
    ("UNWIND $rows AS r CREATE (:Chunk {id: r.id, name: r.name, kind: r.kind, title: r.title, "
     "chapter: r.chapter})", "chunks"),
    ("UNWIND $rows AS r CREATE (:Term {name: r.name, chapter: r.chapter})", "terms"),
    ("UNWIND $rows AS r MATCH (c:Chunk {id: r.chunk}), (t:Term {name: r.term}) "
     "CREATE (c)-[:DEFINES]->(t)", "defines"),
    ("UNWIND $rows AS r MATCH (c:Chunk {id: r.chunk}), (t:Term {name: r.term}) "
     "CREATE (c)-[:USES]->(t)", "uses"),
    ("UNWIND $rows AS r MATCH (a:Term {name: r.a}), (b:Term {name: r.b}) "
     "CREATE (a)-[:USES]->(b)", "term_uses"),
    ("UNWIND $rows AS r CREATE (:Chapter {name: r.name, order: r.order})", "chapters"),
    ("UNWIND $rows AS r MATCH (ch:Chapter {name: r.chapter}) "
     "CREATE (ch)-[:HAS]->(:Section {name: r.name, chapter: r.chapter, order: r.order})", "sections"),
    ("UNWIND $rows AS r MATCH (t:Term {name: r.term}) "
     "OPTIONAL MATCH (se:Section {chapter: r.chapter, name: r.section}) "
     "MATCH (ch:Chapter {name: r.chapter}) "
     "WITH t, coalesce(se, ch) AS parent CREATE (parent)-[:HAS]->(t)", "term_parents"),
]


def load(chunks_path: Path) -> None:
    rows = graph_rows([json.loads(line) for line in chunks_path.open()])
    with driver() as d:
        for query, key in LOAD:
            d.execute_query(query, {"rows": rows[key]} if key else {})
    print(f"loaded {len(rows['terms'])} terms, {len(rows['chunks'])} chunks, "
          f"{len(rows['defines'])} DEFINES, {len(rows['uses'])} chunk USES, "
          f"{len(rows['term_uses'])} term USES into {URI}")


# Leiden (GDS) on the term graph, USES edges taken as undirected. Fixed seed and a
# single thread, so the same graph always gives the same communities.
LEIDEN = {"randomSeed": 42, "concurrency": 1, "includeIntermediateCommunities": True}


def community_tree(terms: list[dict]) -> list[dict]:
    """Leiden's levels as a tree of communities, coarse (level 0) to fine.

    terms: [{name, chapter, used (in-degree), ids (Leiden ids, finest first)}].
    A community whose only child has the same members is skipped, so every click
    in the tree splits something. Names (an LLM replaces them later): a top group
    by its most common chapter, a subgroup by its two most used terms.
    """
    from collections import Counter

    top = len(terms[0]["ids"]) - 1

    def build(members: list[dict], level: int, depth: int, parent: str | None) -> list[dict]:
        if level < 0:
            return []
        groups: dict[int, list[dict]] = {}
        for t in members:
            groups.setdefault(t["ids"][level], []).append(t)
        if len(groups) == 1 and parent is not None:  # same members one level down: skip it
            return build(members, level - 1, depth, parent)
        out = []
        for gid, ms in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            # path key: Leiden's levels are not strictly nested, so a fine group that
            # straddles two coarse ones becomes two nodes, each with its own members
            key = f"{parent}/L{level}-{gid}" if parent else f"L{level}-{gid}"
            chapters = [c for c, _ in Counter(t["chapter"] for t in ms).most_common()]
            central = [t["name"] for t in sorted(ms, key=lambda t: -t["used"])[:2]]
            node = {"key": key, "depth": depth, "parent": parent, "size": len(ms),
                    "chapters": chapters, "name": chapters[0] if depth == 0 else ", ".join(central)}
            children = build(ms, level - 1, depth + 1, key)
            node["terms"] = [] if children else [t["name"] for t in ms]
            out += [node] + children
        return out

    tree = build(terms, top, 0, None)
    tops = [n for n in tree if n["depth"] == 0]
    dup = Counter(n["name"] for n in tops)
    for n in tops:  # two top groups led by the same chapter: add the second chapter
        if dup[n["name"]] > 1 and len(n["chapters"]) > 1:
            n["name"] += f" + {n['chapters'][1]}"
    return tree


def communities() -> list[dict]:
    """Leiden on the term graph -> Community tree in Neo4j (replaces the old one)."""
    with driver() as d:
        q = lambda query, **p: d.execute_query(query, p).records  # noqa: E731
        q("MATCH (c:Community) DETACH DELETE c")
        q("CALL gds.graph.drop('terms', false) YIELD graphName RETURN graphName")
        q("MATCH (a:Term)-[:USES]->(b:Term) "
          "WITH gds.graph.project('terms', a, b, {}, {undirectedRelationshipTypes: ['*']}) AS g "
          "RETURN g.graphName")
        stats = q("CALL gds.leiden.stats('terms', $cfg) YIELD modularity RETURN modularity",
                  cfg=LEIDEN)[0]
        terms = [dict(r) for r in q(
            "CALL gds.leiden.stream('terms', $cfg) YIELD nodeId, intermediateCommunityIds AS ids "
            "WITH gds.util.asNode(nodeId) AS t, ids "
            "RETURN t.name AS name, t.chapter AS chapter, ids, COUNT { (t)<-[:USES]-() } AS used",
            cfg=LEIDEN)]
        q("CALL gds.graph.drop('terms') YIELD graphName RETURN graphName")
        tree = community_tree(terms)
        q("UNWIND $rows AS r CREATE (:Community {key: r.key, name: r.name, depth: r.depth, "
          "size: r.size, chapters: r.chapters})", rows=tree)
        q("UNWIND $rows AS r MATCH (p:Community {key: r.parent}), (c:Community {key: r.key}) "
          "CREATE (p)-[:HAS]->(c)", rows=[n for n in tree if n["parent"]])
        q("UNWIND $rows AS r UNWIND r.terms AS name MATCH (c:Community {key: r.key}), "
          "(t:Term {name: name}) CREATE (c)-[:HAS]->(t)", rows=tree)
        # terms with no USES link were not in Leiden's graph: put each with a term
        # defined in the same chunk (e.g. "closed set" with "open set")
        q("MATCH (t:Term) WHERE NOT (t)<-[:HAS]-(:Community) "
          "MATCH (t)<-[:DEFINES]-(:Chunk)-[:DEFINES]->(:Term)<-[:HAS]-(c:Community) "
          "WITH t, head(collect(c)) AS c CREATE (c)-[:HAS]->(t)")
        q("MATCH (top:Community {depth: 0})-[:HAS*]->(t:Term) SET t.community = top.key")
        q("""MATCH (a:Term)-[:USES]->(b:Term) WHERE a.community <> b.community
             WITH a.community AS x, b.community AS y, count(*) AS n
             MATCH (cx:Community {key: x}), (cy:Community {key: y})
             CREATE (cx)-[:USES {links: n}]->(cy)""")
    depths = {}
    for n in tree:
        depths[n["depth"]] = depths.get(n["depth"], 0) + 1
    print(f"Leiden: modularity {stats['modularity']:.2f}; communities per depth "
          + ", ".join(f"{k}: {v}" for k, v in sorted(depths.items())))
    for n in tree:
        if n["depth"] == 0:
            print(f"  {n['name']}  ({n['size']} terms)")
    return tree


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("load", help="data/chunks.jsonl -> Neo4j (full rebuild)")
    p.add_argument("chunks", nargs="?", default="data/chunks.jsonl", type=Path)
    sub.add_parser("communities", help="(re)compute Leiden communities of the terms")
    args = ap.parse_args()
    if args.cmd == "load":
        load(args.chunks)
    communities()


if __name__ == "__main__":
    main()
