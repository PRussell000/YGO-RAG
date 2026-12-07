"""Precedents as sources: per-question exclusion, masked precedent search, slots."""

import copy
import dataclasses

import pytest

from ygo_rag.generate import format_sources
from ygo_rag.retrieve import PRECEDENT_TAG, Retriever


@pytest.fixture()
def retriever(built_index):
    chunks = copy.deepcopy(built_index.chunks)
    for c in chunks:
        if c["kind"] == "ruling" and c["meta"].get("source") == "qa":
            c["meta"]["tags"] = [*c["meta"].get("tags", []), PRECEDENT_TAG]
    return Retriever(dataclasses.replace(built_index, chunks=chunks))


def _qa_ids(hits):
    return {h.chunk["meta"].get("qa_id") for h in hits if h.chunk["kind"] == "ruling"}


def test_exclusions_cover_the_question_and_its_near_duplicates(retriever):
    assert {retriever.ix.chunks[i]["meta"]["qa_id"] for i in retriever.precedents} == {501, 502}
    # 502's cards are half of 501's, so it counts as the same situation
    assert retriever.exclusions_for({"holdout_qa_id": 501}) == {501, 502}
    assert retriever.exclusions_for({"holdout_qa_id": 999}) == {999}       # not in the index
    assert retriever.exclusions_for({"id": "q1"}) == set()


def test_excluded_qas_never_come_back(retriever):
    q = "My opponent activates Gale Sprite & Ember Wisp. Can I chain the effect of Echo of the Void to it?"
    assert 501 in _qa_ids(retriever.search(q, k=8))                     # found when allowed
    hits = retriever.search(q, k=8, exclude_qa={501, 502})
    assert not _qa_ids(hits) & {501, 502}


def test_precedent_slot_finds_the_same_situation_with_other_cards(retriever):
    q = "If a monster is discarded by a card effect, can its effect be activated?"
    hits = retriever.search(q, k=6, precedent_slots=1)
    picked = [h for h in hits if "precedent" in h.via]
    assert len(picked) == 1 and picked[0].chunk["meta"]["qa_id"] == 502
    assert not [h for h in retriever.search(q, k=6, precedent_slots=0) if "precedent" in h.via]


def test_masking_removes_card_names():
    assert Retriever._mask("Can Echo of the Void chain to echo of the void?", ["Echo of the Void"]) == \
        "Can a card chain to a card?"


def test_precedents_are_labelled_for_the_model(retriever):
    hits = retriever.search("discarded by a card effect, can its effect be activated?", k=6, precedent_slots=1)
    text = format_sources([h for h in hits if "precedent" in h.via])
    assert text.startswith("[1] Precedent ruling (OCG") and "applies to other cards" in text
