from ygo_rag.chunks import _fix_text, card_chunks, load_cards, rulebook_sections
from ygo_rag.psct import parse_card_text, parse_effect, split_segments


def test_condition_cost_and_resolution_are_split():
    e = parse_effect("When your opponent activates a Spell Card: Pay half your LP; negate the activation.")
    assert e.kind == "activated"
    assert e.condition == "When your opponent activates a Spell Card"
    assert e.cost == "Pay half your LP"
    assert e.resolution == "negate the activation."


def test_no_cost_when_there_is_no_semicolon():
    e = parse_effect("If this card is Special Summoned: destroy 1 card on the field.")
    assert e.cost == "" and e.resolution == "destroy 1 card on the field."


def test_quick_effect_flag_and_condition_cleanup():
    e = parse_effect("During the Damage Step (Quick Effect): You can pay 1000 LP; this card gains 1000 ATK.")
    assert e.quick_effect and e.condition == "During the Damage Step"


def test_ignition_effect_with_cost_but_no_condition():
    e = parse_effect("You can discard 1 card; draw 1 card.")
    assert e.kind == "activated" and e.condition == "" and e.cost == "You can discard 1 card"


def test_colon_inside_a_quoted_card_name_is_not_structure():
    e = parse_effect('Add 1 "Code: Zero" from your Deck to your hand.')
    assert e.kind == "continuous"


def test_numbered_effects_and_bullets_are_segmented():
    desc = ('You can only use each of the following effects of "X" once per turn.\n'
            "(1): You can discard 1 card; draw 1 card.\n(2): If this card is sent to the GY: "
            "You can target 1 monster; Special Summon it.\n● It cannot attack this turn.")
    segs = split_segments(desc)
    assert len(segs) == 3
    assert segs[2].endswith("● It cannot attack this turn.")
    kinds = [e.kind for e in parse_card_text(desc)]
    assert kinds == ["continuous", "activated", "activated"]


def test_card_chunks_carry_stats_and_parsed_effects(cards_path):
    chunks = {c.title: c for c in card_chunks(load_cards(cards_path))}
    prime = chunks["Iron Sentinel Prime"]
    assert "ATK 2800 / DEF 2500" in prime.text
    assert prime.meta["konami_id"] == 99003
    assert prime.meta["has_quick_effect"]
    assert any(e["cost"] == "You can pay 1000 LP" for e in prime.meta["effects"])


def test_rulebook_sections_follow_headings(rulebook_path):
    titles = [t for t, _, _ in rulebook_sections(rulebook_path)]
    assert titles == [
        "How to Play > Turn Structure",
        "How to Play > Turn Structure > Draw Phase",
        "How to Play > Turn Structure > Battle Phase",
        "Battles and Chains > DAMAGE STEP RULES",
        "Battles and Chains > DAMAGE STEP RULES > Limitations on Activating Cards",
        "Battles and Chains > Flow of the Battle Phase",
        "Battles and Chains > SPELL SPEED",
        "Battles and Chains > SPELL SPEED > Spell Speed 2",
        "Battles and Chains > SPELL SPEED > Resolving a Chain",
        "Other Rules > Glossary",
    ]


def test_rulebook_text_keeps_fragments_and_drops_noise(rulebook_path):
    sections = {t: text for t, _, text in rulebook_sections(rulebook_path)}
    battle = sections["How to Play > Turn Structure > Battle Phase"]
    assert "Xyz Monster whenever you have two monsters" in battle        # fragment stays body text
    all_text = " ".join(sections.values())
    assert "........" not in all_text and " 3 " not in f" {battle} "
    assert "Turn Structure Turn Structure" not in all_text                # shadow duplicate removed
    assert "WIN: Attacker wins." in all_text                               # tiny diagram section folded in


def test_ligatures_become_plain_letters():
    assert _fix_text("speci\ufb01c") == "specific"            # the "fi" ligature character
    assert _fix_text("con\ufb02ict") == "conflict"            # "fl"
    assert _fix_text("speci\ufffdc") == "specific"            # an unmapped glyph between letters


def test_heading_report_shows_levels_and_banners(rulebook_path):
    from ygo_rag.chunks import heading_report

    report = heading_report(rulebook_path)
    assert "body text size: 8.0" in report
    assert "L1  size  10.0          How to Play" in report
    assert "L2  size   9.0  banner  Glossary" in report
    assert "L3  size   8.0          Spell Speed 2" in report
    for junk in ("Chain Link", "Deck!", "www.", "Xyz Monster whenever"):
        assert junk not in report, junk
