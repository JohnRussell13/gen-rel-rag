"""The learning web app (step 1: knowledge map + term card, read-only).

    uv run grr-api                      # then http://localhost:8000/learn

Server-rendered HTML (Jinja2 templates) with htmx: clicking a term in the map
swaps only the card. Math is rendered in the browser by KaTeX, with the notes'
own macros (\\R, \\Vect, \\Cinf, ...) parsed from the LaTeX preamble.

Data: the tree, prerequisites ("needs") and what a term unlocks come from the
term graph in Neo4j; chunk text (definition, comment box, examples) from Postgres.
"""

import json
import re
from functools import cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from . import db, graph

HERE = Path(__file__).parent
PREAMBLE = Path("corpus/gr-notes/preamble.tex")
templates = Jinja2Templates(directory=HERE / "templates")
router = APIRouter()


def _braced(s: str, i: int) -> tuple[str, int]:
    """The {...} group starting at s[i] (nested braces allowed) and the index after it."""
    depth, j = 0, i
    while j < len(s):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


@cache
def macros(path: Path = PREAMBLE) -> dict[str, str]:
    """\\newcommand{\\name}[n]{body} from the preamble, as KaTeX macros (#1.. kept)."""
    if not path.exists():
        return {}
    tex, out = path.read_text(), {}
    for m in re.finditer(r"\\(?:re)?newcommand\{(\\[A-Za-z]+)\}(?:\[\d\])?(?=\{)", tex):
        try:
            body, _ = _braced(tex, m.end())
        except ValueError:
            continue
        if body.strip() and not re.search(r"@|\\(begin|gdef|par|label|hyperref|item|the|xappto|textbf)", body):
            out[m.group(1)] = body  # math macros only; layout/reference commands are skipped
    return out


def chapter_number(chunk_id: str) -> int | None:
    m = re.search(r"/ch(\d+)-", chunk_id)
    return int(m.group(1)) if m else None


def body(text: str) -> list[dict]:
    """Chunk text -> blocks for the template: paragraphs and bullet lists. The first
    line is the item's kind ("Definition", "Theorem: ..."), shown elsewhere."""
    lines = text.split("\n", 1)
    rest = lines[1] if len(lines) > 1 and re.match(r"^[A-Z][\w ]*(:.*)?$", lines[0]) else text
    blocks: list[dict] = []
    for para in re.split(r"\n\s*\n", rest.strip()):
        if para.lstrip().startswith("- "):
            item = para.lstrip()[2:].strip()
            if blocks and blocks[-1]["type"] == "list":
                blocks[-1]["items"].append(item)
            else:
                blocks.append({"type": "list", "items": [item]})
        else:
            blocks.append({"type": "p", "text": para.strip()})
    return blocks


# --- data ---

TREE = """
MATCH (ch:Chapter)
OPTIONAL MATCH (ch)-[:HAS]->(s:Section)
WITH ch, s ORDER BY s.order
WITH ch, collect(s) AS sections ORDER BY ch.order
RETURN ch.name AS chapter,
       [(ch)-[:HAS]->(t:Term) | t.name] AS intro,
       [s IN sections | {name: s.name, terms: [(s)-[:HAS]->(t:Term) | t.name]}] AS sections,
       [(ch)-[:HAS*1..2]->(:Term)<-[:DEFINES]-(c:Chunk) | c.id][0] AS some_chunk
"""

TERM = """
MATCH (t:Term {name: $name})
OPTIONAL MATCH (t)<-[:DEFINES]-(d:Chunk)
OPTIONAL MATCH (p)-[:HAS]->(t)
OPTIONAL MATCH (ch:Chapter)-[:HAS*1..2]->(t)
RETURN t.name AS name, d.id AS def_id, d.kind AS def_kind,
       CASE WHEN p:Section THEN p.name END AS section, ch.name AS chapter,
       [(t)-[:USES]->(n:Term) | n.name] AS needs,
       [(t)<-[:USES]-(u:Term) | u.name] AS unlocks
"""


def tree() -> list[dict]:
    rows = [dict(r) for r in graph.shared_driver().execute_query(TREE).records]
    for r in rows:
        r["num"] = chapter_number(r.pop("some_chunk") or "")
        r["intro"].sort(key=str.lower)
        for s in r["sections"]:
            s["terms"].sort(key=str.lower)
        r["size"] = len(r["intro"]) + sum(len(s["terms"]) for s in r["sections"])
    return rows


def term_card(conn, name: str) -> dict:
    recs = graph.shared_driver().execute_query(TERM, {"name": name}).records
    if not recs:
        raise HTTPException(404, f"no term {name!r}")
    t = dict(recs[0])
    t["needs"].sort(key=str.lower)
    t["unlocks"].sort(key=str.lower)
    t["num"] = chapter_number(t["def_id"] or "")
    definition = conn.execute("SELECT text, labels, title FROM chunks WHERE id = %s",
                              (t["def_id"],)).fetchone()
    labels = definition[1] if definition else []
    t["definition"] = body(definition[0]) if definition else []
    t["def_title"] = (definition[2] if definition else None) or (t["def_kind"] or "").capitalize()
    # comment boxes and examples point at the definition's labels (\ref in the notes)
    linked = conn.execute(
        "SELECT id, kind, title, text FROM chunks WHERE refs && %s AND kind IN ('intuition', 'exm') "
        "ORDER BY kind, id", (labels,)).fetchall()
    t["intuition"] = [body(r[3]) for r in linked if r[1] == "intuition"][:1]
    t["examples"] = [{"id": r[0], "title": (r[2] or "Example").removeprefix("Concept: ")}
                     for r in linked if r[1] == "exm"][:6]
    return t


# --- pages ---


def _first_term(rows: list[dict]) -> str:
    for r in rows:
        for name in r["intro"] + [n for s in r["sections"] for n in s["terms"]]:
            return name
    raise HTTPException(503, "the term graph is empty: run grr-graph load")


@router.get("/learn", response_class=HTMLResponse)
@router.get("/learn/term/{name}", response_class=HTMLResponse)
def learn(request: Request, name: str | None = None) -> HTMLResponse:
    rows = tree()
    name = name or _first_term(rows)
    with db.connect() as conn:
        card = term_card(conn, name)
    ctx = {"term": card, "tree": rows, "macros": json.dumps(macros())}
    if request.headers.get("HX-Request") and request.headers.get("HX-Target") == "card":
        return templates.TemplateResponse(request, "_card.html", ctx)
    return templates.TemplateResponse(request, "learn.html", ctx)
