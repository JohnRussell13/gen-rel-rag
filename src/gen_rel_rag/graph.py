"""grr-graph: the term graph of the notes in Neo4j.

    docker compose up -d graph          # Neo4j Browser at http://localhost:7474
    uv run grr-graph load               # data/chunks.jsonl -> Neo4j (full rebuild)
    uv run grr-graph summarize          # LLM: chunk names, section and chapter summaries

Model (Cypher notation):

    (:Chunk {id, name, kind, title, chapter})-[:DEFINES]->(:Term {name, chapter})
    (:Chunk)-[:USES]->(:Term)
    (:Term)-[:USES]->(:Term)     derived: A uses B if the chunk defining A uses B

Topic hierarchy, drilled into with HAS (topic -> subtopic -> term):

    (:Chapter {name, order})-[:HAS]->(:Section {name, order})-[:HAS]->(:Term)
        each term under the section (or chapter intro) that defines it

LLM text (grr-graph summarize, cached in data/graph_llm.json by content hash, so
only new or changed items cost a call; load re-applies the cache):

    Chunk.name        a short title for items the author left untitled (comments,
                      unnamed theorems, ...); titled items and definitions keep the
                      author's title / "Def: <terms>" (chunk_names), which were better
    Section.summary   2-3 sentences from the section's chunks
    Chapter.summary   from its section summaries and its "why this chapter" box

Leiden communities (GraphRAG-style) were tried and dropped: on these notes they
mostly rediscovered the chapters, and their lower levels had no meaningful topic.

Terms come from the notes' own markup, \\defterm (definition) and \\useterm
(use), parsed by grr-chunk. Chunk text and vectors stay in Postgres; the chunk
id links the two databases. `name` is what Neo4j Browser shows on a node:
the term itself, or a readable chunk name (chunk_names).
"""

import argparse
import hashlib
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
    if CACHE.exists():
        apply_llm(json.loads(CACHE.read_text()))


# --- LLM names and summaries ---

CACHE = Path("data/graph_llm.json")

CHUNK_NAME = """You give titles to items from lecture notes on general relativity and
differential geometry. Write a short title for the item below: 2 to 6 words, plain
English, no LaTeX, no quotes, no item number. Output only the title."""

SECTION_SUMMARY = """You summarise lecture notes on general relativity and differential
geometry. Summarise the section below in 2 or 3 sentences: what it defines or proves and
what it is used for. Plain English, no LaTeX. Output only the summary."""

CHAPTER_SUMMARY = """You summarise lecture notes on general relativity and differential
geometry. From the chapter's motivation and its section summaries below, summarise the
chapter in 3 or 4 sentences: what it builds and why the notes need it. Plain English,
no LaTeX. Output only the summary."""


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _plain(text: str) -> str:
    """Drop inline-math dollar signs the model sometimes writes despite the prompt."""
    return text.replace("$", "").strip()


def _one_line(text: str, limit: int) -> str:
    text = text.strip().splitlines()[0].strip().strip('"*').strip()
    return text[:limit]


def _cached(cache: dict, key: str, source: str, make) -> str:
    """cache[key] if made from the same source text, else make() and remember it."""
    h = _hash(source)
    if cache.get(key, {}).get("hash") != h:
        cache[key] = {"hash": h, "text": make()}
    return cache[key]["text"]


def summarize(chunks_path: Path, model: str) -> dict:
    from . import generate

    chunks = [json.loads(line) for line in chunks_path.open()]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    names, sections, chapters = (cache.setdefault(k, {}) for k in ("chunks", "sections", "chapters"))
    ask = lambda system, text: generate.llm(  # noqa: E731
        [{"role": "system", "content": system}, {"role": "user", "content": text}], model)

    def save():
        CACHE.write_text(json.dumps(cache, indent=1, ensure_ascii=False))

    todo = [c for c in chunks if (c["defines"] or c["uses"])
            and not c["defines"] and not (c["title"] and c["title"] != "Aside")]
    for i, c in enumerate(todo, 1):
        source = c["text"][:2000]
        _cached(names, c["id"], source, lambda: _one_line(_plain(ask(CHUNK_NAME, source)), 80))
        if i % 20 == 0:
            save()
            print(f"  chunk names {i}/{len(todo)}", flush=True)

    notes = [c for c in chunks if c["file"].startswith("notes/")]
    by_section: dict[tuple[str, str], list[dict]] = {}
    for c in notes:
        if c["section"]:
            by_section.setdefault((c["chapter"], c["section"]), []).append(c)
    for (chapter, section), cs in by_section.items():
        source = f"Section: {section} (chapter: {chapter})\n\n" + "\n\n".join(
            c["text"][:600] for c in cs)[:10000]
        _cached(sections, f"{chapter} / {section}", source, lambda: _plain(ask(SECTION_SUMMARY, source)))
    save()
    print(f"  section summaries {len(by_section)}", flush=True)

    for chapter in dict.fromkeys(c["chapter"] for c in notes):
        why = next((c["text"] for c in notes if c["chapter"] == chapter and c["kind"] == "why"), "")
        parts = [f"- {se}: {sections[f'{ch} / {se}']['text']}" for ch, se in by_section if ch == chapter]
        if not parts and not why:
            continue
        source = f"Chapter: {chapter}\nMotivation: {why}\n\nSections:\n" + "\n".join(parts)
        _cached(chapters, chapter, source, lambda: _plain(ask(CHAPTER_SUMMARY, source)))
    save()
    print(f"  chapter summaries {len(chapters)}", flush=True)
    apply_llm(cache)
    return cache


def apply_llm(cache: dict) -> None:
    """Write cached LLM names and summaries onto the graph's nodes."""
    rows = lambda part: [{"key": k, "text": v["text"]} for k, v in cache.get(part, {}).items()]  # noqa: E731
    with driver() as d:
        d.execute_query("UNWIND $rows AS r MATCH (c:Chunk {id: r.key}) SET c.name = r.text",
                        {"rows": rows("chunks")})
        d.execute_query("UNWIND $rows AS r MATCH (s:Section) WHERE s.chapter + ' / ' + s.name = r.key "
                        "SET s.summary = r.text", {"rows": rows("sections")})
        d.execute_query("UNWIND $rows AS r MATCH (c:Chapter {name: r.key}) SET c.summary = r.text",
                        {"rows": rows("chapters")})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("load", help="data/chunks.jsonl -> Neo4j (full rebuild)")
    p.add_argument("chunks", nargs="?", default="data/chunks.jsonl", type=Path)
    p = sub.add_parser("summarize", help="LLM chunk names + section/chapter summaries (cached)")
    p.add_argument("chunks", nargs="?", default="data/chunks.jsonl", type=Path)
    p.add_argument("--model", default=os.environ.get("GRR_CHAT_MODEL", "qwen2.5:3b"))
    args = ap.parse_args()
    if args.cmd == "load":
        load(args.chunks)
    elif args.cmd == "summarize":
        summarize(args.chunks, args.model)


if __name__ == "__main__":
    main()
