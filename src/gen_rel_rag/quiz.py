"""Quiz questions for the learning app: multiple choice, written by the local model.

For one definition chunk the model writes QUESTIONS questions, each with 4 options
and exactly one right answer, plus a one-sentence reason (JSON, schema-constrained).
Questions are cached in data/quiz.json by the chunk's content hash, so each
definition costs one LLM call ever (until its text changes).

The model tends to put the right answer first, so the options are shuffled, with a
seed from the chunk id: the same definition always shows the same order.
"""

import hashlib
import json
import random
import re
from pathlib import Path

from . import generate

CACHE = Path("data/quiz.json")
QUESTIONS = 3
PASS = 2  # correct answers (of QUESTIONS) that mark the definition known

PROMPT = f"""You write quiz questions for a student learning from lecture notes on general
relativity and differential geometry. From the definition below, write {QUESTIONS}
multiple-choice questions that test whether the student understood it (what it says,
what it needs, what follows from it), not trivia about wording.

Each question has exactly 4 options and exactly one correct option; the 3 wrong options
must be plausible mistakes a student could make. Give "answer" as the index (0-3) of the
correct option and "explain" as one sentence saying why it is correct.
Keep LaTeX math in $...$, as in the definition."""

SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": {"type": "string"},
                       "options": {"type": "array", "items": {"type": "string"}},
                       "answer": {"type": "integer"},
                       "explain": {"type": "string"}},
        "required": ["question", "options", "answer", "explain"]}}},
    "required": ["questions"],
}


def valid(q: dict) -> bool:
    opts = q.get("options", [])
    return (bool(str(q.get("question", "")).strip()) and len(opts) == 4
            and len({o.strip() for o in opts}) == 4 and q.get("answer") in range(4))


def shuffled(q: dict, seed: str) -> dict:
    order = list(range(4))
    random.Random(seed).shuffle(order)
    return {**q, "options": [q["options"][i] for i in order], "answer": order.index(q["answer"])}


def parse(raw: str) -> dict:
    """json.loads, keeping LaTeX: the model writes \\textbf with one backslash, which JSON
    would read as a tab + "extbf" (\\b, \\n, \\f likewise). A lone backslash before a
    letter is doubled first (\\uXXXX escapes are left alone)."""
    return json.loads(re.sub(r"(?<!\\)\\(?=[A-Za-z])(?!u[0-9a-fA-F]{4})", r"\\\\", raw))


def write(def_id: str, text: str) -> list[dict]:
    """Ask the model (up to 2 tries) for QUESTIONS valid questions."""
    good: list[dict] = []
    for _ in range(2):
        out = parse(generate.llm([{"role": "system", "content": PROMPT},
                                   {"role": "user", "content": text}], format=SCHEMA))
        good = [q for q in out.get("questions", []) if valid(q)][:QUESTIONS]
        if len(good) == QUESTIONS:
            break
    return [shuffled(q, f"{def_id}#{i}") for i, q in enumerate(good)]


def questions(def_id: str, text: str, path: Path | None = None) -> list[dict]:
    path = path or CACHE
    cache = json.loads(path.read_text()) if path.exists() else {}
    h = hashlib.sha256(text.encode()).hexdigest()[:12]
    if cache.get(def_id, {}).get("hash") != h:
        cache[def_id] = {"hash": h, "questions": write(def_id, text)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
    return cache[def_id]["questions"]
