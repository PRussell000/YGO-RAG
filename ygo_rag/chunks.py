"""Turn raw sources into retrieval chunks. Structure-aware, not fixed-size:

* Cards: one chunk per card (stats + full text), with each effect split into
  condition / cost / resolution as metadata.
* Rulebook: one chunk per section, found from the PDF's layout, with the
  section path (e.g. "Chains > Spell Speed") kept as the title.
  Long sections are split into overlapping windows.
* Rulings: one chunk per Q&A ruling, and one per card's FAQ notes, from the
  cached db.ygoresources.com data. Card references like <<8982>> become names.

    python -m ygo_rag.chunks --inspect-rulebook   # print detected headings to check the parse
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ygo_rag import config
from ygo_rag.psct import parse_card_text

MAX_WORDS = 260
OVERLAP_WORDS = 40
MIN_SECTION_WORDS = 8

_TOC_LINE = re.compile(r"\.{4,}\s*\d+\s*$")
_PAGE_NUM = re.compile(r"^\d{1,3}$")


@dataclass
class Chunk:
    chunk_id: str
    kind: str                 # "card" | "rulebook" | "ruling"
    title: str                # card name or section path
    text: str                 # what gets embedded and shown to the LLM
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


# --- cards -------------------------------------------------------------------

def _stat_line(c: dict) -> str:
    parts = [c.get("type", "")]
    for key, label in (("race", ""), ("attribute", ""), ("level", "Level "), ("linkval", "Link-")):
        if c.get(key) not in (None, ""):
            parts.append(f"{label}{c[key]}")
    if c.get("atk") is not None:
        parts.append(f"ATK {c['atk']}" + (f" / DEF {c['def']}" if c.get("def") is not None else ""))
    if c.get("scale") is not None:
        parts.append(f"Scale {c['scale']}")
    return " | ".join(p for p in parts if p)


def card_chunks(cards: list[dict]) -> list[Chunk]:
    out = []
    for c in cards:
        desc = c.get("desc", "")
        effects = parse_card_text(desc)
        misc = (c.get("misc_info") or [{}])[0]
        lines = [f"Card: {c['name']}", _stat_line(c)]
        if c.get("archetype"):
            lines.append(f"Archetype: {c['archetype']}")
        lines.append(f"Text: {desc}")
        out.append(Chunk(
            chunk_id=f"card:{c['id']}",
            kind="card",
            title=c["name"],
            text="\n".join(lines),
            meta={
                "card_id": c["id"],
                "konami_id": misc.get("konami_id"),
                "type": c.get("type"),
                "archetype": c.get("archetype"),
                "url": c.get("ygoprodeck_url"),
                "effects": [e.as_dict() for e in effects],
                "has_quick_effect": any(e.quick_effect for e in effects),
            },
        ))
    return out


def load_cards(path: Path | None = None) -> list[dict]:
    path = path or config.CARDS_RAW
    return json.loads(path.read_text(encoding="utf-8"))["data"]


# --- rulebook ----------------------------------------------------------------
#
# Heading levels come from several signals, calibrated on the v10 rulebook
# (python -m ygo_rag.chunks --inspect-rulebook --headings shows them):
#
#   level 1  chapter: a title-case heading of 9.5pt+ that recurs on 2+ pages
#            (it's in the table of contents and starts its chapter)
#   level 2  section: printed twice in a row (shadow/outline styling), or 10pt+
#   level 3  subsection: bold text at body size
#
# Lines that look like headings but continue a sentence (the next line starts
# in lowercase), labels from diagrams, URLs and decorative glyphs are rejected.
# Sections too short to stand alone are folded into the section before them.

@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    page: int


_DECORATION = re.compile(r"^[^A-Za-z0-9\"“]+")
_FUNCTION_END = re.compile(r"\b(the|of|on|to|a|an|for|and|or|you|can|visit|at|in|with|your)$", re.IGNORECASE)


def clean_heading(text: str) -> str:
    """Strip decorative prefixes such as '<<< ' or '= ' from a heading."""
    return _DECORATION.sub("", text).strip()


def _fix_text(text: str) -> str:
    # Ligatures (ﬁ, ﬂ) -> plain letters; an unmapped glyph between letters is almost always "fi".
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"(?<=[a-z])\ufffd(?=[a-z])", "fi", text)


def _pdf_lines(pdf_path: Path) -> list[_Line]:
    import pymupdf

    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_LIGATURES
    lines = []
    with pymupdf.open(pdf_path) as doc:
        for page_no, page in enumerate(doc, start=1):
            for block in page.get_text("dict", flags=flags)["blocks"]:
                for line in block.get("lines", []):
                    spans = [s for s in line["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    text = _fix_text(" ".join(s["text"].strip() for s in spans))
                    size = max(s["size"] for s in spans)
                    bold = all(s["flags"] & 16 or "Bold" in s.get("font", "") for s in spans)
                    lines.append(_Line(text=text, size=round(size, 1), bold=bold, page=page_no))
    return lines


def _body_size(lines: list[_Line]) -> float:
    weight = Counter()
    for ln in lines:
        weight[ln.size] += len(ln.text)
    return weight.most_common(1)[0][0]


def _could_be_heading(ln: _Line, body: float) -> bool:
    text = clean_heading(ln.text)
    raw = ln.text.strip()
    if _TOC_LINE.search(raw) or _PAGE_NUM.match(raw) or len(text) > 70 or text.endswith((".", ",", ";")):
        return False
    if len(re.findall(r"[A-Za-z]", text)) < 3:          # decorative glyphs ("=", bullets, icons)
        return False
    if text[:1].islower() or raw[:1] in "[\"“‘'":       # fragments, [Chain Link 1], “Card Name”
        return False
    if "www." in text or "http" in text or "/" in text or "@" in text:
        return False
    if text.count("(") != text.count(")") or re.search(r"[.!?)] [A-Za-z]", text):  # mid-sentence text
        return False
    if " " not in text and text.endswith("!"):          # one-word callouts: "Deck!"
        return False
    big = ln.size >= body + 1.5
    return big or (ln.bold and ln.size >= body and len(text.split()) <= 8)


@dataclass
class _Heading:
    index: int            # position in the line list
    text: str
    size: float
    page: int
    banner: bool = False  # printed twice in a row
    level: int = 3


def _find_headings(lines: list[_Line], body: float) -> tuple[list[_Heading], set[int]]:
    """Returns the headings and the line indices they consumed (second line of a
    wrapped heading, shadow duplicates). Rejected candidates stay body text."""
    cands = [i for i, ln in enumerate(lines) if _could_be_heading(ln, body)]
    is_cand = set(cands)
    heads: list[_Heading] = []
    skip: set[int] = set()
    for i in cands:
        if i in skip:
            continue
        ln = lines[i]
        text = clean_heading(ln.text)
        # A heading wrapped over two lines: "Flow of the" + "Battle Phase".
        if _FUNCTION_END.search(text) and i + 1 in is_cand and lines[i + 1].page == ln.page:
            text = f"{text} {clean_heading(lines[i + 1].text)}"
            skip.add(i + 1)
        # A sentence fragment: the next ordinary line carries on in lowercase.
        nxt = next((lines[j] for j in range(i + 1, len(lines)) if j not in is_cand), None)
        if nxt and nxt.page == ln.page and nxt.text[:1].islower():
            continue
        if _FUNCTION_END.search(text):                  # still ends mid-phrase
            continue
        # Shadow-styled headings are printed twice: keep one, remember it was a banner.
        if heads and heads[-1].text == text and heads[-1].page == ln.page and \
                all(j in is_cand or j in skip for j in range(heads[-1].index + 1, i)):
            heads[-1].banner = True
            skip.add(i)
            continue
        heads.append(_Heading(index=i, text=text, size=ln.size, page=ln.page))

    pages_by_text: dict[str, set[int]] = {}
    for h in heads:
        if h.size >= 9.5 and not h.text.isupper():
            pages_by_text.setdefault(h.text, set()).add(h.page)
    chapters = {t for t, pages in pages_by_text.items() if len(pages) >= 2}
    for h in heads:
        h.level = 1 if h.text in chapters else 2 if (h.banner or h.size >= 10) else 3
    return heads, skip


def heading_report(pdf_path: Path | None = None) -> str:
    """Every accepted heading with page, font size, banner flag and level -
    for calibrating the parser against a new rulebook edition."""
    lines = _pdf_lines(pdf_path or config.RULEBOOK_PDF)
    body = _body_size(lines)
    out = [f"body text size: {body}", ""]
    for h in _find_headings(lines, body)[0]:
        out.append(f"p{h.page:>3}  L{h.level}  size {h.size:>5}  {'banner' if h.banner else '      '}  {h.text}")
    return "\n".join(out)


def _windows(words: list[str]) -> list[str]:
    if len(words) <= MAX_WORDS:
        return [" ".join(words)]
    step = MAX_WORDS - OVERLAP_WORDS
    return [" ".join(words[i:i + MAX_WORDS]) for i in range(0, len(words) - OVERLAP_WORDS, step)]


def rulebook_sections(pdf_path: Path | None = None) -> list[tuple[str, int, str]]:
    """(section path, first page, text) for every section."""
    lines = _pdf_lines(pdf_path or config.RULEBOOK_PDF)
    body = _body_size(lines)
    found, consumed = _find_headings(lines, body)
    heads = {h.index: h for h in found}

    path: list[tuple[int, str]] = []
    sections: list[list] = []            # [title, page, [texts]]
    for i, ln in enumerate(lines):
        if i in heads:
            h = heads[i]
            while path and path[-1][0] >= h.level:
                path.pop()
            path.append((h.level, h.text))
            sections.append([" > ".join(t for _, t in path), h.page, []])
        elif i in consumed or _TOC_LINE.search(ln.text) or _PAGE_NUM.match(ln.text.strip()):
            continue                     # shadow duplicates, second lines of wrapped headings, TOC, page numbers
        elif sections:
            sections[-1][2].append(ln.text)

    out: list[tuple[str, int, str]] = []
    for title, page, texts in sections:
        text = re.sub(r"-\s+(?=[a-z])", "", " ".join(texts)).strip()   # re-join hyphenated line breaks
        if not text:
            continue                                                       # e.g. a chapter title page
        if len(text.split()) >= MIN_SECTION_WORDS or not out:
            out.append((title, page, text))
        else:
            prev_title, prev_page, prev_text = out[-1]                    # too short: fold into the previous section
            out[-1] = (prev_title, prev_page, f"{prev_text} {title.split(' > ')[-1]}: {text}".strip())
    return out


def rulebook_chunks(pdf_path: Path | None = None) -> list[Chunk]:
    out = []
    for i, (title, page, text) in enumerate(rulebook_sections(pdf_path)):
        for j, window in enumerate(_windows(text.split())):
            out.append(Chunk(
                chunk_id=f"rulebook:{i}:{j}",
                kind="rulebook",
                title=title,
                text=f"Rulebook > {title}\n{window}",
                meta={"section": title, "page": page},
            ))
    return out


# --- rulings ------------------------------------------------------------------

_CARD_REF = re.compile(r"<<(\d+)>>")


def konami_names(cards: list[dict]) -> dict[int, str]:
    """Konami database ID -> English card name, from YGOPRODeck's misc_info."""
    out = {}
    for c in cards:
        kid = (c.get("misc_info") or [{}])[0].get("konami_id")
        if kid:
            out[int(kid)] = c["name"]
    return out


def _resolve_refs(text: str, names: dict[int, str]) -> str:
    return _CARD_REF.sub(lambda m: f'"{names.get(int(m.group(1)), "card #" + m.group(1))}"', text or "")


def ruling_chunks(rulings_path: Path, names: dict[int, str],
                  exclude_qa: set[int] | None = None) -> list[Chunk]:
    """FAQ chunks (card/<id>.json) and Q&A chunks (qa/<id>.json). Entries with
    no English translation are skipped and counted. Q&As in exclude_qa are held
    out: they are eval cases, so the index must not contain their answers."""
    exclude_qa = exclude_qa or set()
    out: list[Chunk] = []
    names = dict(names)
    card_files = sorted((rulings_path / "card").glob("*.json"))
    for f in card_files:                                   # card files also teach us names
        data = json.loads(f.read_text(encoding="utf-8"))
        en = (data.get("cardData") or {}).get("en") or {}
        if en.get("name"):
            names.setdefault(int(data.get("cardId", f.stem)), en["name"])

    skipped_ja_only = 0
    for f in card_files:
        data = json.loads(f.read_text(encoding="utf-8"))
        kid = int(data.get("cardId", f.stem))
        name = names.get(kid, f"card #{kid}")
        entries = (data.get("faqData") or {}).get("entries") or {}
        lines = []
        for key in sorted(entries, key=lambda k: float(k) if k.replace(".", "", 1).isdigit() else 1e9):
            for item in entries[key]:
                if item.get("en"):
                    lines.append(_resolve_refs(item["en"], names))
                else:
                    skipped_ja_only += 1
        if not lines:
            continue
        for j, window in enumerate(_windows(" ".join(lines).split())):
            out.append(Chunk(
                chunk_id=f"faq:{kid}:{j}", kind="ruling", title=f"{name}: official FAQ",
                text=f"Official FAQ (OCG) for {name}:\n{window}",
                meta={"source": "faq", "cards": [kid], "card_names": [name], "region": "OCG"},
            ))

    for f in sorted((rulings_path / "qa").glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        en = (data.get("qaData") or {}).get("en")
        if int((en or {}).get("id", f.stem)) in exclude_qa:
            continue
        if not en or not en.get("question") or not en.get("answer"):
            skipped_ja_only += 1
            continue
        cards = [int(c) for c in data.get("cards") or []]
        card_names = [names.get(c, f"card #{c}") for c in cards]
        ja = (data.get("qaData") or {}).get("ja") or {}
        out.append(Chunk(
            chunk_id=f"qa:{en.get('id', f.stem)}", kind="ruling",
            title=f"Q&A #{en.get('id', f.stem)}: " + " / ".join(card_names[:3]) + (" ..." if len(cards) > 3 else ""),
            text=f"Q: {_resolve_refs(en['question'], names)}\nA: {_resolve_refs(en['answer'], names)}",
            meta={"source": "qa", "qa_id": int(en.get("id", f.stem)), "cards": cards, "card_names": card_names,
                  "region": "OCG", "translation_status": en.get("translationStatus"),
                  "date": (ja.get("thisSrc") or en.get("thisSrc") or {}).get("date"),
                  "tags": data.get("tags") or []},
        ))
    if skipped_ja_only:
        logging.getLogger(__name__).info("Skipped %s ruling entries with no English text", skipped_ja_only)
    return out


def main(argv: list[str] | None = None) -> None:
    # Card names include symbols (☆, Ω) that a Windows console code page can't print.
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Inspect how sources are chunked.")
    parser.add_argument("--inspect-rulebook", action="store_true")
    parser.add_argument("--headings", action="store_true",
                        help="With --inspect-rulebook: list every heading with its font size and level")
    parser.add_argument("--card", help="Show the parsed effects of one card by exact name")
    args = parser.parse_args(argv)
    if args.inspect_rulebook and args.headings:
        print(heading_report())
    elif args.inspect_rulebook:
        for title, page, text in rulebook_sections():
            print(f"p{page:>3}  {title}  ({len(text.split())} words)")
    if args.card:
        match = [c for c in card_chunks(load_cards()) if c.title.lower() == args.card.lower()]
        print(json.dumps(match[0].as_dict() if match else {"error": "not found"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
