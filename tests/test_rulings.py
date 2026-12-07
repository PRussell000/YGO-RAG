import json

import pytest

from ygo_rag.chunks import konami_names, load_cards, ruling_chunks
from ygo_rag.evaluate import matches
from ygo_rag.generate import format_sources
from ygo_rag.retrieve import Hit, Retriever
from ygo_rag.rulings import RulingsClient, import_rulings, konami_ids_for, names_in_eval

from .conftest import FIXTURES

RULINGS = FIXTURES / "rulings"


@pytest.fixture(scope="module")
def chunks(cards_path):
    return {c.chunk_id: c for c in ruling_chunks(RULINGS, konami_names(load_cards(cards_path)))}


def test_qa_chunk_resolves_card_references_and_tags_ocg(chunks):
    c = chunks["qa:501"]
    assert c.kind == "ruling"
    assert '"Echo of the Void"' in c.text and '"Gale Sprite & Ember Wisp"' in c.text
    assert "<<" not in c.text
    assert c.meta["region"] == "OCG" and c.meta["translation_status"] == "unconfirmable"
    assert c.meta["cards"] == [99001, 99004] and c.title.startswith("Q&A #501:")


def test_japanese_only_entries_are_skipped(chunks):
    assert "qa:503" not in chunks                                  # no English translation
    faq = chunks["faq:99001:0"]
    assert "Discarding this card is a cost." in faq.text           # FAQ sections in numeric order
    assert "日本語" not in faq.text


def test_card_without_faq_has_no_faq_chunk(chunks):
    assert not any(cid.startswith("faq:99004") for cid in chunks)


def test_rulings_are_in_the_index(built_index):
    assert built_index.meta["by_kind"]["ruling"] == 3              # 2 Q&As + 1 FAQ


def test_ruling_about_all_named_cards_comes_first(built_index):
    r = Retriever(built_index)
    hits = r.search("Can I chain Gale Sprite to Echo of the Void?", k=6)
    linked = [h for h in hits if "linked" in h.via]
    assert linked[0].chunk["meta"].get("qa_id") == 501              # involves both named cards
    assert [h.title for h in hits[:2]] == ["Gale Sprite & Ember Wisp", "Echo of the Void"]


def test_linked_rulings_can_be_switched_off(built_index):
    hits = Retriever(built_index).search("Can I chain Gale Sprite to Echo of the Void?", k=6, ruling_slots=0)
    assert not any("linked" in h.via for h in hits)


def test_source_label_shows_region_and_translation(built_index):
    ruling = next(c for c in built_index.chunks if c["meta"].get("qa_id") == 501)
    assert "[1] Ruling (OCG, translation unconfirmable): Q&A #501" in format_sources([Hit(ruling, 1.0)])


class FakeResp:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code, self._data, self.headers = status, data, headers or {}

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_client_caches_and_never_refetches(tmp_path):
    calls = []

    def get(url, timeout, headers):
        calls.append(url)
        if url.endswith("/data/card/1"):
            return FakeResp(data={"cardId": 1, "qaIndex": [7, 8, 9]}, headers={"X-Cache-Revision": "42"})
        if url.endswith("/data/qa/404"):
            return FakeResp(status=404)
        return FakeResp(data={"cards": [1], "qaData": {}})

    client = RulingsClient(tmp_path, pause=0, http_get=get)
    stats = import_rulings([1, 1], client, max_qa_per_card=2)
    assert stats == {"cards": 1, "faq_cards": 0, "qa": 2, "requests": 3}
    assert calls[-2:] == ["https://db.ygoresources.com/data/qa/8", "https://db.ygoresources.com/data/qa/9"]
    import_rulings([1], client, max_qa_per_card=2)
    assert len(calls) == 3                                          # second run is fully cached
    assert (tmp_path / "revision.txt").read_text() == "42"
    assert client.qa(404) is None


def test_refresh_invalidates_changed_paths(tmp_path):
    (tmp_path / "card").mkdir()
    (tmp_path / "card" / "5.json").write_text("{}")
    (tmp_path / "card" / "6.json").write_text("{}")
    (tmp_path / "revision.txt").write_text("100")

    def get(url, timeout, headers):
        assert url.endswith("/manifest/100")
        return FakeResp(data={"data": {"card": ["/data/card/5"]}, "changed": ["/data/qa/77"]},
                        headers={"X-Cache-Revision": "101"})

    assert RulingsClient(tmp_path, pause=0, http_get=get).refresh() == 1
    assert not (tmp_path / "card" / "5.json").exists() and (tmp_path / "card" / "6.json").exists()
    assert (tmp_path / "revision.txt").read_text() == "101"


def test_card_names_from_eval_and_konami_ids(tmp_path, cards_path):
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"id": "a", "question": "x", "gold_sources": [
        {"kind": "card", "title": "Echo of the Void"},
        {"any_of": [{"kind": "card", "title": "Iron Sentinel"}, {"kind": "rulebook", "section_contains": "x"}]}]}))
    names = names_in_eval(q)
    assert names == ["Echo of the Void", "Iron Sentinel"]
    assert konami_ids_for(names + ["Nope"], load_cards(cards_path)) == {
        "Echo of the Void": 99004, "Iron Sentinel": 99002, "Nope": None}


def test_eval_gold_can_name_a_ruling_or_faq():
    qa = {"kind": "ruling", "title": "Q&A #501: x", "meta": {"qa_id": 501}}
    faq = {"kind": "ruling", "title": "x", "meta": {"source": "faq", "card_names": ["Gale Sprite & Ember Wisp"]}}
    assert matches(qa, {"kind": "ruling", "qa_id": 501}) and not matches(qa, {"kind": "ruling", "qa_id": 7})
    assert matches(faq, {"kind": "ruling", "faq_for": "gale sprite & ember wisp"})


# ---- Important Precedent Q&As as eval cases ---------------------------------

def _offline_client(tmp_path):
    import shutil

    cache = tmp_path / "rulings"
    shutil.copytree(RULINGS, cache)

    def no_network(url, **kw):
        class R:
            status_code = 404
        return R()
    return RulingsClient(cache_dir=cache, pause=0, http_get=no_network)


def test_precedent_candidates_from_tag_index(tmp_path, cards_path):
    from ygo_rag.precedents import build_candidates, tag_key

    client = _offline_client(tmp_path)
    assert tag_key(client.qa_tag_index(), "important precedent") == "o:Important Precedent"
    rows, stats = build_candidates(client, konami_names(load_cards(cards_path)))
    assert stats["tagged"] == 4 and stats["no_english"] == 1 and stats["missing"] == 1
    row = next(r for r in rows if r["id"] == "p501")
    assert row["holdout_qa_id"] == 501 and row["review"] == "todo"
    assert row["category"] == "interaction"                       # two cards
    assert {g["title"] for g in row["gold_sources"]} == {"Echo of the Void", "Gale Sprite & Ember Wisp"}
    assert "<<" not in row["question"] + row["gold_answer"]
    assert "OCG" in row["notes"] and "unconfirmable" in row["notes"]


def test_precedent_skips_qas_already_in_eval(tmp_path, cards_path):
    from ygo_rag.precedents import already_used, build_candidates

    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "questions.jsonl").write_text(
        json.dumps({"id": "q1", "question": "x", "gold_sources": [{"kind": "ruling", "qa_id": 501}]}) + "\n")
    rows, _ = build_candidates(_offline_client(tmp_path), konami_names(load_cards(cards_path)),
                               skip=already_used(tmp_path / "eval"))
    assert "p501" not in {r["id"] for r in rows}


def test_holdout_qas_are_left_out_of_the_index(tmp_path, cards_path):
    from ygo_rag.index import holdout_qa_ids

    (tmp_path / "candidates.jsonl").write_text(json.dumps({"id": "p501", "question": "x", "holdout_qa_id": 501}) + "\n")
    held = holdout_qa_ids(tmp_path)
    assert held == {501}
    kept = {c.chunk_id for c in ruling_chunks(RULINGS, konami_names(load_cards(cards_path)), exclude_qa=held)}
    assert "qa:501" not in kept and "faq:99001:0" in kept


def test_client_retries_dropped_connections(tmp_path):
    import requests

    calls = []

    def flaky(url, **kw):
        calls.append(url)
        if len(calls) < 3:
            raise requests.ConnectionError("Remote end closed connection without response")

        class R:
            status_code = 200
            headers = {}

            def raise_for_status(self):
                pass

            def json(self):
                return {"qaData": {}}
        return R()

    client = RulingsClient(cache_dir=tmp_path, pause=0, http_get=flaky, backoff=0)
    assert client.qa(7) == {"qaData": {}} and len(calls) == 3
    assert (tmp_path / "qa" / "7.json").exists()


def test_precedents_skip_a_qa_that_keeps_failing(tmp_path, cards_path):
    import requests

    from ygo_rag.precedents import build_candidates

    client = _offline_client(tmp_path)
    (client.cache / "qa" / "502.json").unlink()

    def down(url, **kw):
        raise requests.ConnectionError("down")
    client.http_get, client.backoff = down, 0
    rows, stats = build_candidates(client, konami_names(load_cards(cards_path)))
    assert stats["failed"] == 2 and "p501" in {r["id"] for r in rows}    # 502 and 999 fail; cached 501 still works


def test_precedent_with_no_cards_is_a_game_mechanic_question():
    from ygo_rag.precedents import guess_category

    assert guess_category([], []) == "game_mechanic"
    assert guess_category([1], []) == "card_lookup"
    assert guess_category([1], ["k:Chain"]) == "game_mechanic"
    assert guess_category([1, 2], []) == "interaction"
