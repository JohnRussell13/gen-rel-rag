"""LLM-as-judge: faithfulness and correctness, with a local Ollama model.

Faithfulness follows the Ragas recipe in two calls:
  1. split the answer into atomic claims,
  2. check every claim against the retrieved chunks (supported or not).
Correctness is one call: compare the answer with the golden answer.

All calls use JSON schemas (Ollama structured output), so parsing never guesses.
Spot-check the judge by hand: a small model judges loosely, and a model judging
its own answers is biased towards them.
"""

import json
import os

from . import generate

JUDGE_MODEL = os.environ.get("GRR_JUDGE_MODEL", generate.MODEL)

CLAIMS = """Split the answer into short, self-contained factual claims. Ignore
citations in [brackets] and filler. Respond in JSON: {"claims": ["...", "..."]}."""

SUPPORT = """For each numbered claim, decide whether the sources state or directly
imply it. Use only the sources, not your own knowledge. Respond in JSON:
{"supported": [true, false, ...]} with one entry per claim, in order."""

CORRECT = """Compare a student's answer with the reference answer to the same
question. "correct": it states the key facts of the reference and nothing that
contradicts it. "partial": some key facts are right, others missing or wrong.
"incorrect": it misses or contradicts the key facts. Extra correct detail is fine.
Respond in JSON: {"verdict": "correct" | "partial" | "incorrect", "reason": "..."}."""


def _json(system: str, user: str, schema: dict, model: str) -> dict:
    return json.loads(generate.llm(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        model, format=schema))


def faithfulness(answer: str, chunks: list[dict], model: str = JUDGE_MODEL) -> dict:
    claims = _json(CLAIMS, answer, {
        "type": "object", "required": ["claims"],
        "properties": {"claims": {"type": "array", "items": {"type": "string"}}},
    }, model)["claims"]
    if not claims:
        return {"score": None, "claims": [], "supported": []}
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
    sources = "\n\n".join(f"[{c['id']}]\n{c['text']}" for c in chunks)
    supported = _json(SUPPORT, f"Sources:\n\n{sources}\n\nClaims:\n{numbered}", {
        "type": "object", "required": ["supported"],
        "properties": {"supported": {"type": "array", "items": {"type": "boolean"}}},
    }, model)["supported"]
    supported = (supported + [False] * len(claims))[: len(claims)]  # pad/trim if off
    return {"score": sum(supported) / len(claims), "claims": claims, "supported": supported}


def correctness(question: str, answer: str, reference: str, model: str = JUDGE_MODEL) -> dict:
    out = _json(CORRECT,
                f"Question: {question}\n\nReference answer: {reference}\n\nStudent answer: {answer}",
                {"type": "object", "required": ["verdict", "reason"],
                 "properties": {"verdict": {"enum": ["correct", "partial", "incorrect"]},
                                "reason": {"type": "string"}}},
                model)
    return {"verdict": out["verdict"], "reason": out["reason"]}
