"""Split Yu-Gi-Oh! card text into its parts using Problem-Solving Card Text
(PSCT) punctuation:

    <activation condition> : <cost> ; <effect>

* Text before a colon is the condition or timing for activating the effect
  ("If this card is Normal Summoned:", "When your opponent activates a card (Quick Effect):").
* Text between the colon and a semicolon is the cost, paid on activation
  ("You can discard this card;").
* Text after the semicolon (or after the colon when there's no cost) is what
  happens on resolution.
* An ignition effect has no condition, so no colon - but it may still have a
  cost before a semicolon ("You can discard 1 card; draw 1 card.").
* A sentence with neither is a continuous effect, a summoning condition or a
  restriction ("You can only use this effect of ... once per turn.").

Storing these separately lets retrieval match a question about costs or timing
to the right part of the right card.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

_NUMBERED = re.compile(r"\(\d+\):\s*")
_SENTENCE_END = re.compile(r"(?<=[.!])\s+(?=[A-Z●\"])")
# Colons inside quotes ("...") belong to card names, not PSCT structure.
_QUOTED = re.compile(r'"[^"]*"')


@dataclass
class Effect:
    text: str
    kind: str                 # "activated" or "continuous"
    condition: str = ""
    cost: str = ""
    resolution: str = ""
    quick_effect: bool = False
    targets: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def _mask_quotes(s: str) -> tuple[str, list[str]]:
    found = _QUOTED.findall(s)
    masked = s
    for i, q in enumerate(found):
        masked = masked.replace(q, f"\x00{i}\x00", 1)
    return masked, found


def _unmask(s: str, found: list[str]) -> str:
    for i, q in enumerate(found):
        s = s.replace(f"\x00{i}\x00", q)
    return s


def split_segments(desc: str) -> list[str]:
    """Break card text into effect-sized segments: numbered effects, lines,
    then sentences. Bulleted options (●) stay attached to their effect."""
    text = (desc or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    parts: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("●") and parts:          # an option of the previous effect
            parts[-1] = f"{parts[-1]} {line}"
            continue
        for chunk in _NUMBERED.split(line):
            chunk = chunk.strip()
            if chunk:
                parts.append(chunk)
    segments: list[str] = []
    for p in parts:
        masked, found = _mask_quotes(p)
        # A segment containing a colon is one effect even if it has several
        # sentences (e.g. options); otherwise split restrictions per sentence.
        pieces = [masked] if ":" in masked else _SENTENCE_END.split(masked)
        segments.extend(_unmask(x.strip(), found) for x in pieces if x.strip())
    return segments


def parse_effect(segment: str) -> Effect:
    masked, found = _mask_quotes(segment)
    quick = "(Quick Effect)" in segment
    targets = bool(re.search(r"\btarget", segment, re.IGNORECASE))
    if ":" not in masked:
        if ";" in masked:                                  # ignition effect with a cost
            cost, resolution = masked.split(";", 1)
            return Effect(text=segment, kind="activated", cost=_unmask(cost.strip(), found),
                          resolution=_unmask(resolution.strip(), found), quick_effect=quick, targets=targets)
        return Effect(text=segment, kind="continuous", quick_effect=quick, targets=targets)

    condition, rest = masked.split(":", 1)
    cost, resolution = ("", rest)
    if ";" in rest:
        cost, resolution = rest.split(";", 1)
    return Effect(
        text=segment,
        kind="activated",
        condition=_unmask(condition.replace("(Quick Effect)", "").strip(), found),
        cost=_unmask(cost.strip(), found),
        resolution=_unmask(resolution.strip(), found),
        quick_effect=quick,
        targets=targets,
    )


def parse_card_text(desc: str) -> list[Effect]:
    return [parse_effect(s) for s in split_segments(desc)]
