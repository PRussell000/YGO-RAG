import csv

import pytest

from ygo_rag.answer_eval import (
    agreement,
    auto_checks,
    citations,
    is_gradeable,
    parse_verdict,
    run,
    summarize,
    write_hand_grading_csv,
)
from ygo_rag.retrieve import Retriever


@pytest.fixture(scope="module")
def retriever(built_index):
    return Retriever(built_index)


def test_citation_parsing_and_validity():
    hits = [{"kind": "card", "title": "Echo of the Void"}, {"kind": "rulebook", "title": "Chains > SPELL SPEED"}]
    gold = [{"kind": "rulebook", "section_contains": "Spell Speed"}]
    good = auto_checks("It negates Spells [1], and only Counter Traps can respond [2].", hits, gold)
    assert good["citations"] == [1, 2] and good["citations_valid"] and good["cites_gold"]
    bad = auto_checks("Yes [3].", hits, gold)
    assert not bad["citations_valid"] and bad["cites_gold"] is False
    assert citations("no citations") == []


def test_decline_detection():
    assert auto_checks("The sources I have don't settle this.", [], [])["looks_declined"]


def test_verdict_parsing_tolerates_extra_text():
    assert parse_verdict('Sure! {"verdict": "Partially Correct", "reason": "missed a condition"}') == {
        "verdict": "partially_correct", "reason": "missed a condition"}
    assert parse_verdict("no json here")["verdict"] == "unparsed"


def test_only_questions_with_real_gold_answers_are_graded():
    assert is_gradeable({"gold_answer": "Yes, it can."})
    assert not is_gradeable({"gold_answer": "TODO: write the ruling"})
    assert not is_gradeable({"gold_answer": ""})
    assert is_gradeable({"category": "unanswerable", "gold_answer": ""})


def test_run_end_to_end_with_fake_models(retriever):
    questions = [
        {"id": "a", "category": "card_lookup", "question": "What does Echo of the Void cost?",
         "gold_sources": [{"kind": "card", "title": "Echo of the Void"}], "gold_answer": "Half your LP."},
        {"id": "b", "category": "unanswerable", "question": "Best deck?", "gold_sources": [], "gold_answer": ""},
        {"id": "c", "category": "card_lookup", "question": "x", "gold_answer": "TODO"},
    ]

    def fake_answer(question, hits):
        return "Pay half your LP [1]." if "Echo" in question else "The sources I have don't settle this."

    def fake_judge(prompt):
        return '{"verdict": "declined", "reason": "no ruling"}' if "should decline" in prompt else \
            '{"verdict": "correct", "reason": "matches"}'

    rows = run(questions, retriever, fake_answer, fake_judge)
    assert [r["id"] for r in rows] == ["a", "b"]                       # TODO question skipped
    assert rows[0]["passed"] and rows[0]["cites_gold"] and rows[0]["citations_valid"]
    assert rows[1]["passed"] and rows[1]["looks_declined"]             # declining is right here
    s = summarize(rows)
    assert s["pass_rate"] == 1.0 and s["by_category"]["unanswerable"]["n"] == 1


def test_hand_grading_csv_and_agreement(tmp_path):
    rows = [{"id": i, "category": "x", "question": "q", "gold_answer": "g", "answer": "a", "judge_verdict": v}
            for i, v in enumerate(["correct", "correct", "incorrect", "partially_correct"])]
    path = tmp_path / "hand.csv"
    write_hand_grading_csv(rows, path)

    with path.open(encoding="utf-8-sig") as f:
        graded = list(csv.DictReader(f))
    for r, mine in zip(graded, ["correct", "incorrect", "incorrect", ""], strict=True):
        r["your_verdict"] = mine
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=graded[0].keys())
        w.writeheader()
        w.writerows(graded)

    rep = agreement(path)
    assert rep["n"] == 3                                               # the ungraded row is ignored
    assert rep["agreement"] == pytest.approx(2 / 3)
    assert rep["disagreements"] == {("correct", "incorrect"): 1}
    assert -1 <= rep["kappa"] <= 1


def test_an_answer_that_opens_by_declining_is_scored_declined():
    from ygo_rag.answer_eval import apply_decline_override

    row = {"category": "interaction", "answer": "The sources I have don't settle this. The key issue is ...",
           "judge_verdict": "correct", "judge_reason": "Sensible explanation."}
    out = apply_decline_override(dict(row))
    assert out["judge_verdict"] == "declined" and out["judge_raw_verdict"] == "correct" and not out["passed"]
    unanswerable = apply_decline_override(dict(row, category="unanswerable"))
    assert unanswerable["passed"]
    late = "Yes [1]. " + "x " * 80 + "A later aside: the sources can't answer timing."
    ruled = apply_decline_override(dict(row, answer=late))
    assert ruled["judge_verdict"] == "correct" and ruled["passed"]          # a decline late in the text doesn't count


def test_rescore_rewrites_an_answers_file(tmp_path, capsys):
    import json

    from ygo_rag.answer_eval import main

    f = tmp_path / "answers_x.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"id": "a", "category": "interaction", "answer": "The sources I have don't settle this.",
         "judge_verdict": "correct", "judge_reason": "", "citations_valid": True, "cites_gold": True},
        {"id": "b", "category": "interaction", "answer": "Yes [1].",
         "judge_verdict": "correct", "judge_reason": "", "citations_valid": True, "cites_gold": True},
    ]) + "\n")
    main(["--rescore", str(f)])
    rows = [json.loads(line) for line in (tmp_path / "answers_x_rescored.jsonl").read_text().splitlines()]
    assert [r["judge_verdict"] for r in rows] == ["declined", "correct"]
    assert "1 verdicts changed" in capsys.readouterr().out


def test_prompt_version_reaches_the_answer_model_but_not_the_judge(monkeypatch):
    import pytest

    from ygo_rag import answer_eval, generate

    seen = []
    monkeypatch.setattr(generate, "_ollama", lambda messages, system: seen.append(("answer", system)) or "Ruling: Yes")
    monkeypatch.setattr(answer_eval, "_ollama", lambda messages, system: seen.append(("judge", system)) or "{}")
    generate.answer("q?", [], backend="ollama", prompt="v2")
    answer_eval.make_judge("ollama")("grade this")
    assert seen == [("answer", generate.SYSTEM_PROMPT_V2), ("judge", generate.SYSTEM_PROMPT)]
    generate.answer("q?", [], backend="ollama")                         # default stays v1
    assert seen[-1] == ("answer", generate.SYSTEM_PROMPT)
    with pytest.raises(ValueError, match="v9"):
        generate.answer("q?", [], backend="ollama", prompt="v9")


def test_v2_ruling_line_decline_is_still_detected():
    from ygo_rag.answer_eval import opens_with_decline

    assert opens_with_decline("Ruling: The sources I have don't settle this.\n\nReasoning:\n1. ...")
    assert not opens_with_decline('Ruling: Yes.\n\nKey text:\n- "You can only use this effect once per turn" [1]')


def test_quotes_are_checked_against_the_cited_source():
    from ygo_rag.answer_eval import quote_checks

    hits = [{"text": "You can only use this effect of Foo once per turn."}, {"text": "Unrelated text."}]
    text = ('Ruling: No.\n\nKey text:\n- "you can only use this effect of Foo once per turn" [1]\n'
            '- “this card cannot be destroyed by battle” [2]\n- "quoting a source that isn\'t there" [9]')
    assert quote_checks(text, hits) == {"quotes": 3, "quotes_verified": 1 / 3}
    assert quote_checks("Yes [1].", hits) == {"quotes": 0, "quotes_verified": None}


def test_decline_is_read_from_the_ruling_line_wherever_it_sits():
    from ygo_rag.answer_eval import opens_with_decline

    v3_decline = ('Deciding text:\n- none\n\nReasoning:\n1. The card text doesn\'t cover banished monsters [1].\n\n'
                  "Ruling: The sources I have don't settle this. Missing: whether it keeps its summon status.")
    v3_ruling = ('Deciding text:\n- "You can only use this effect once per turn" [1]\n\nReasoning:\n'
                 "1. Other sources can't answer timing, but [1] decides it.\n\nRuling: **No**, only once per turn.")
    assert opens_with_decline(v3_decline)
    assert not opens_with_decline(v3_ruling)        # "can't answer" in reasoning, but the ruling rules


def test_v3_prompt_is_available():
    from ygo_rag.generate import SYSTEM_PROMPT_V3, system_prompt

    assert system_prompt("v3") == SYSTEM_PROMPT_V3 and "Deciding text" in SYSTEM_PROMPT_V3
