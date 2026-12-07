"""Shared fixtures: invented cards in YGOPRODeck's format, a generated rulebook
PDF with real heading structure, and a built index using the hashing embedder
(no model download, so tests and CI run offline)."""

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"

# (font size, bold, text) lines per page, modeled on the v10 rulebook's heading
# report: 8pt body, 10pt chapters listed in the contents, shadow-printed banner
# headings, bold 8pt subheadings, plus the noise the real PDF contains.
B = "Body text that explains the rule in enough words to count as a real section of the rulebook."
RULEBOOK_PAGES = [
    [(15, True, "OFFICIAL RULEBOOK")],
    [(10, True, "How to Play"), (10, True, "Battles and Chains"), (10, True, "Other Rules"),
     (8, False, "Turn Structure ........................ 3")],
    [(10, True, "How to Play"),
     (9, True, "Turn Structure"), (9, True, "Turn Structure"),
     (8, False, "Each turn is divided into six phases, which happen in a fixed order every turn."),
     (8, True, "Draw Phase"),
     (8, False, "The turn player draws one card from the top of their Deck at the start of this phase."),
     (8, True, "Battle Phase"),
     (8, False, "The turn player may attack with monsters in Attack Position during this phase. " + "x" * 0),
     (8, True, "Xyz Monster whenever you"),
     (8, False, "have two monsters of the same Level you can overlay them for an Xyz Summon this turn."),
     (8, False, B), (8, False, "3")],
    [(10, True, "Battles and Chains"),
     (10, True, "DAMAGE STEP RULES"),
     (8, False, "The Damage Step has special rules about which cards can be activated during it."),
     (8, True, "Limitations on Activating Cards"),
     (8, False, "Only cards that modify ATK or DEF and Counter Traps can be activated unless a card says so."),
     (12, True, "Flow of the"), (12, True, "Battle Phase"),
     (8, False, "The Battle Phase is divided into steps: Start Step, Battle Step, Damage Step and End Step."),
     (16, True, "="),
     (10, True, "SPELL SPEED"),
     (8, False, "Every effect has a Spell Speed from 1 to 3 that limits what it can respond to in a Chain."),
     (8, True, "Spell Speed 2"),
     (8, False, "Quick-Play Spells, Trap Cards and Quick Effects are Spell Speed 2 and can respond freely."),
     (8, True, "[Chain Link 1]"), (8, False, "The first card activated."),
     (8, True, "Deck!"),
     (12, True, "www.yugioh-card.com/en/gameplay/"),
     (8, True, "<<< Resolving a Chain"),
     (8, False, "Chains resolve in reverse order, starting with the last effect activated in the Chain."),
     (9, True, "WIN"), (8, False, "Attacker wins."),
     (8, False, "4")],
    [(10, True, "Other Rules"),
     (9, True, "Glossary"), (9, True, "Glossary"),
     (8, False, "Activate: to use a card or effect. Banish: to remove a card from play face-up."),
     (8, False, B)],
]


def make_rulebook_pdf(path: Path) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for lines in RULEBOOK_PAGES:
        page = doc.new_page()
        y = 72
        for size, bold, text in lines:
            page.insert_text((72, y), text, fontsize=size, fontname="hebo" if bold else "helv")
            y += size * 1.8
    doc.save(path)
    return path


@pytest.fixture(scope="session")
def cards_path() -> Path:
    return FIXTURES / "cards_sample.json"


@pytest.fixture(scope="session")
def rulebook_path(tmp_path_factory) -> Path:
    return make_rulebook_pdf(tmp_path_factory.mktemp("rb") / "rulebook.pdf")


@pytest.fixture(scope="session")
def built_index(tmp_path_factory, cards_path, rulebook_path):
    from ygo_rag.index import build_index, load_index

    index_dir = tmp_path_factory.mktemp("index")
    build_index(cards_path, rulebook_path, index_dir, embedder_name="hashing",
                rulings_path=FIXTURES / "rulings")
    return load_index(index_dir)
