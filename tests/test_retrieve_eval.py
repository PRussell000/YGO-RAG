import json

import pytest

from ygo_rag.evaluate import evaluate, load_questions, score_question
from ygo_rag.generate import answer, build_messages, format_sources
from ygo_rag.retrieve import NameMatcher, Retriever


@pytest.fixture(scope="module")
def retriever(built_index):
    return Retriever(built_index)


def titles(hits):
    return [h.title for h in hits]


def test_index_holds_cards_and_rulebook(built_index):
    assert built_index.meta["by_kind"]["card"] == 8
    assert built_index.meta["by_kind"]["rulebook"] >= 5


def test_named_card_comes_first(retriever):
    hits = retriever.search("What does Echo of the Void cost to activate?", k=5)
    assert hits[0].title == "Echo of the Void" and hits[0].via[0] == "name"


def test_short_form_alias_matches(retriever):
    hits = retriever.search("Can Gale Sprite negate a Special Summon from the Deck?", k=3)
    assert hits[0].title == "Gale Sprite & Ember Wisp"


def test_longest_name_wins_on_overlap(built_index):
    m = NameMatcher(built_index.chunks)
    found = [built_index.chunks[i]["title"] for i in m.find("Can Iron Sentinel Prime attack twice?")]
    assert found == ["Iron Sentinel Prime"]


def test_named_cards_keep_question_order(built_index):
    m = NameMatcher(built_index.chunks)
    found = [built_index.chunks[i]["title"] for i in m.find("Can Lantern Archive be chained to Iron Sentinel Prime?")]
    assert found == ["Lantern Archive", "Iron Sentinel Prime"]


def test_one_word_card_name_needs_to_look_like_a_name(built_index):
    m = NameMatcher(built_index.chunks)

    def names(q):
        return [built_index.chunks[i]["title"] for i in m.find(q)]

    assert names("I have a question about chains") == []
    assert names("Question about chains") == []               # capitalized only because it starts the sentence
    assert names("Can I chain Question to a Normal Summon?") == ["Question"]
    assert names('What does "Question" do?') == ["Question"]


def test_quoted_name_with_typo_is_fuzzy_matched(built_index):
    m = NameMatcher(built_index.chunks)
    assert [built_index.chunks[i]["title"] for i in m.find('Is "Lantern Archiv" a Quick-Play?')] == [
        "Lantern Archive"]


def test_keyword_search_finds_rulebook_section(retriever):
    hits = retriever.search("which cards can be activated during the damage step", k=5)
    assert any("damage step" in t.lower() for t in titles(hits))


def test_score_question_ranks_and_metrics():
    hits = [{"kind": "card", "title": "A"}, {"kind": "rulebook", "title": "Chains > Spell Speed"}]
    gold = [{"kind": "rulebook", "section_contains": "spell speed"}, {"kind": "card", "title": "Z"}]
    s = score_question(hits, gold)
    assert s["ranks"] == [2, None] and s["rr"] == 0.5
    assert s["hit@1"] == 0 and s["hit@3"] == 1 and s["recall@3"] == 0.5


def test_rulebook_slots_guarantee_rules_in_results(retriever):
    q = "Can Iron Sentinel Prime and Echo of the Void and Gale Sprite all be used together?"
    without = retriever.search(q, k=5, rulebook_slots=0, ruling_slots=0)
    with_slots = retriever.search(q, k=5, rulebook_slots=2, ruling_slots=0)
    named = [h.title for h in without if "name" in h.via]
    assert len(named) == 3
    assert all(t in [h.title for h in with_slots] for t in named)      # named cards are never displaced
    assert sum(h.chunk["kind"] == "rulebook" for h in with_slots) >= 2
    assert len(with_slots) == 5


def test_any_of_gold_source_matches_either_alternative():
    from ygo_rag.evaluate import matches

    gold = {"any_of": [{"kind": "rulebook", "section_contains": "Order of resolution"},
                       {"kind": "rulebook", "section_contains": "How a Chain Works"}]}
    assert matches({"kind": "rulebook", "title": "Battles and Chains > SPELL SPEED > How a Chain Works"}, gold)
    assert not matches({"kind": "rulebook", "title": "Battles and Chains > WHAT IS A CHAIN?"}, gold)


def test_evaluate_runs_all_configs(retriever, tmp_path):
    qs = tmp_path / "q.jsonl"
    qs.write_text("\n".join(json.dumps(q) for q in [
        {"id": "a", "question": "What does Echo of the Void negate?",
         "gold_sources": [{"kind": "card", "title": "Echo of the Void"}]},
        {"id": "b", "question": "How do Spell Speeds work in a chain?",
         "gold_sources": [{"kind": "rulebook", "section_contains": "Spell Speed"}]},
        {"id": "c", "question": "Is this card good?", "category": "unanswerable"},
    ]))
    report = evaluate(load_questions(qs), retriever)
    assert report["n_questions"] == 2
    assert report["configs"]["hybrid + names"]["summary"]["hit@5"] == 1.0
    assert "+ rulebook slots" in report["configs"]


def test_prompt_numbers_and_labels_sources(retriever):
    hits = retriever.search("Echo of the Void", k=2)
    text = format_sources(hits)
    assert text.startswith("[1] Card: Echo of the Void")
    assert "Question: why?" in build_messages("why?", hits)[0]["content"]


def test_no_llm_backend_returns_sources_only(retriever):
    assert answer("x", retriever.search("Echo of the Void", k=1), backend="none") is None


def test_ollama_backend_request_shape(retriever, monkeypatch):
    sent = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "It negates Spell Cards [1]."}}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json)
        return Resp()

    monkeypatch.setattr("ygo_rag.generate.requests.post", fake_post)
    out = answer("What does it negate?", retriever.search("Echo of the Void", k=1), backend="ollama")
    assert out == "It negates Spell Cards [1]."
    assert sent["url"].endswith("/api/chat")
    assert sent["body"]["messages"][0]["role"] == "system"
    assert sent["body"]["options"]["temperature"] == 0


class KeywordReranker:
    """Stand-in cross-encoder: scores by shared words, so tests run offline."""
    name = "stub"

    def score(self, question, passages):
        q = set(question.lower().split())
        return [len(q & set(p.lower().split())) for p in passages]


def test_reranker_reorders_unpinned_candidates_only(built_index):
    r = Retriever(built_index, reranker=KeywordReranker())
    q = "Can Iron Sentinel Prime gain ATK during the damage step?"
    hits = r.search(q, k=6)
    assert hits[0].title == "Iron Sentinel Prime" and "rerank" not in hits[0].via   # pinned by name
    assert any("rerank" in h.via for h in hits[1:])
    assert not any("rerank" in h.via for h in r.search(q, k=6, rerank=False))       # switchable


def test_evaluate_adds_rerank_row_only_with_a_reranker(built_index, tmp_path):
    qs = tmp_path / "q.jsonl"
    qs.write_text(json.dumps({"id": "a", "question": "What does Echo of the Void negate?",
                              "gold_sources": [{"kind": "card", "title": "Echo of the Void"}]}))
    assert "+ re-ranking" not in evaluate(load_questions(qs), Retriever(built_index))["configs"]
    assert "+ re-ranking" in evaluate(load_questions(qs), Retriever(built_index, KeywordReranker()))["configs"]
