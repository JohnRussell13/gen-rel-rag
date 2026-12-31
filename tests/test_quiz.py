from gen_rel_rag import quiz


def q(options, answer=0):
    return {"question": "Q?", "options": options, "answer": answer, "explain": "because"}


def test_valid_needs_four_distinct_options_and_an_answer_index():
    assert quiz.valid(q(["a", "b", "c", "d"]))
    assert not quiz.valid(q(["a", "b", "c"]))
    assert not quiz.valid(q(["a", "a", "c", "d"]))
    assert not quiz.valid(q(["a", "b", "c", "d"], answer=4))


def test_shuffle_keeps_the_right_answer_and_is_repeatable():
    item = q(["right", "w1", "w2", "w3"])
    s = quiz.shuffled(item, "seed")
    assert s["options"][s["answer"]] == "right"
    assert s == quiz.shuffled(item, "seed")


def test_questions_are_cached_by_text(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(quiz, "write", lambda i, t: calls.append(t) or [q(["a", "b", "c", "d"])])
    path = tmp_path / "quiz.json"
    quiz.questions("d", "text", path)
    quiz.questions("d", "text", path)
    quiz.questions("d", "new text", path)
    assert calls == ["text", "new text"]


def test_parse_keeps_latex_backslashes():
    raw = r'{"q": "Is $A \bigcup B$ in $\textbf{O}$, $a \notin b$?", "ok": "\\alpha"}'
    assert quiz.parse(raw) == {"q": r"Is $A \bigcup B$ in $\textbf{O}$, $a \notin b$?", "ok": r"\alpha"}
