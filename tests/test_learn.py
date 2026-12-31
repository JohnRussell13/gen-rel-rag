from gen_rel_rag import learn


def test_body_splits_paragraphs_and_bullets_and_drops_the_kind_line():
    blocks = learn.body("Definition\nLet $M$ be a manifold.\n\n- first;\n\n- second.\n\nDone.")
    assert blocks == [{"type": "p", "text": "Let $M$ be a manifold."},
                      {"type": "list", "items": ["first;", "second."]},
                      {"type": "p", "text": "Done."}]


def test_macros_keeps_math_commands_with_nested_braces(tmp_path):
    p = tmp_path / "preamble.tex"
    p.write_text(r"\newcommand{\R}{\mathbb{R}}" "\n"
                 r"\newcommand{\inner}[2]{\langle #1, #2\rangle}" "\n"
                 r"\newcommand{\why}[1]{\begin{whybox}#1\end{whybox}}" "\n")
    assert learn.macros.__wrapped__(p) == {r"\R": r"\mathbb{R}", r"\inner": r"\langle #1, #2\rangle"}


def test_chapter_number_from_chunk_id():
    assert learn.chapter_number("notes/ch09-connections.tex#def:gauge potential") == 9
    assert learn.chapter_number("examples/ex01.tex#exm4") is None
