"""Turn db.ygoresources.com Q&As tagged "Important Precedent" (or any other tag)
into draft eval cases.

The site's tag index (/data/idx/qa/tags) maps each tag to Q&A IDs, so this
costs one request for the index plus one per Q&A, cached like other rulings.

    python -m ygo_rag.precedents                          # all Important Precedent Q&As
    python -m ygo_rag.precedents --limit 40               # newest 40 only
    python -m ygo_rag.precedents --tag "Negating a Chain Link's Effect"
    python -m ygo_rag.precedents --list-tags              # every tag with its count

Output goes to eval/candidates_precedent.jsonl, not questions.jsonl. Every row
has "review": "todo". Read each one, fix the category or answer if needed, set
"review" to "ok", then move it into questions.jsonl (or evaluate the candidates
file directly with --questions).

Each row carries holdout_qa_id. At search time each eval question excludes its
own Q&A and near duplicates of it (precedents sharing most of its cards), so it
can't be answered by retrieving its own ruling word for word. Every other
precedent stays available as a source, as it would for a real user. Rebuild the
index after generating candidates so the precedents are in it.

These are OCG rulings. Most match the TCG, but check any row whose answer
surprises you, and the rows tagged "Reader beware".
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import requests

from ygo_rag import config
from ygo_rag.chunks import _resolve_refs, konami_names, load_cards
from ygo_rag.rulings import RulingsClient

log = logging.getLogger(__name__)

DEFAULT_TAG = "Important Precedent"
DEFAULT_OUT = config.PROJECT_ROOT / "eval" / "candidates_precedent.jsonl"

# Tags that describe a general mechanic rather than one card's text. A single-card
# Q&A with one of these is most likely testing the rule, not the card.
MECHANIC_TAGS = {
    "k:Basic Rules", "k:Chain", "k:Damage Step", "k:Link", "k:Pendulum", "k:Xyz", "k:Synchro",
    "k:Fusion", "k:Ritual", "k:Replay", "o:Damage Step", "o:Activation Legality",
    "o:Activation Procedure", "o:Activation Condition", "o:Costs", "o:Targeting", "o:Forgetting",
    "o:Simultaneous Effects Go On Chain", "o:Immediately After Chain Link", "o:Battle Replay",
    "o:Mandatory Effect", "o:Trigger Effect", "o:Quick Effect", "o:Continuous Effect",
    "o:No Available Zones", "o:(Not) Properly Summoned", "o:Phase Change by Effect",
    "o:Skipping a Phase", "o:Sending Cards After Chain Resolution", "o:Exact Application Order",
}


def guess_category(cards: list[int], tags: list[str]) -> str:
    if len(cards) >= 2:
        return "interaction"
    if not cards:                                   # a pure rules question: no card to look up
        return "game_mechanic"
    if MECHANIC_TAGS.intersection(tags):
        return "game_mechanic"
    return "card_lookup"


def tag_key(index: dict[str, list[int]], tag: str) -> str:
    """Accept "Important Precedent", "o:Important Precedent" or any case."""
    for key in index:
        if key.lower() in (tag.lower(), f"o:{tag}".lower(), f"k:{tag}".lower()):
            return key
    raise KeyError(f"No tag {tag!r}. See python -m ygo_rag.precedents --list-tags")


def already_used(eval_dir: Path) -> set[int]:
    """Q&A IDs already in an eval file, as a gold source or a holdout."""
    used: set[int] = set()
    for f in sorted(eval_dir.glob("*.jsonl")) if eval_dir.exists() else []:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("holdout_qa_id") is not None:
                used.add(int(row["holdout_qa_id"]))
            for g in row.get("gold_sources", []):
                for src in g.get("any_of", [g]):
                    if src.get("qa_id") is not None:
                        used.add(int(src["qa_id"]))
    return used


def candidate(data: dict, names: dict[int, str], tag: str) -> tuple[dict | None, str]:
    """One eval row from a /data/qa/<id> response, or (None, reason skipped)."""
    en = (data.get("qaData") or {}).get("en") or {}
    if not en.get("question") or not en.get("answer"):
        return None, "no_english"
    qid = int(en["id"])
    cards = [int(c) for c in data.get("cards") or []]
    missing = [c for c in cards if c not in names]
    if missing:
        return None, "unknown_card"            # not in the card cache, so no gold source title
    tags = data.get("tags") or []
    ja_src = ((data.get("qaData") or {}).get("ja") or {}).get("thisSrc") or {}
    status = en.get("translationStatus") or "unknown"
    notes = [f"db.ygoresources Q&A #{qid} ({tag}, OCG, {ja_src.get('date') or 'undated'})",
             f"translation: {status}"]
    if "o:Reader beware" in tags:
        notes.append("tagged Reader beware: check the answer carefully")
    return {
        "id": f"p{qid}",
        "category": guess_category(cards, tags),
        "question": _resolve_refs(en["question"], names).replace('"', ""),
        "gold_sources": [{"kind": "card", "title": names[c]} for c in dict.fromkeys(cards)],
        "gold_answer": _resolve_refs(en["answer"], names),
        "notes": "; ".join(notes),
        "holdout_qa_id": qid,
        "tags": tags,
        "review": "todo",
    }, "ok"


def build_candidates(client: RulingsClient, names: dict[int, str], tag: str = DEFAULT_TAG,
                     limit: int | None = None, skip: set[int] | None = None) -> tuple[list[dict], dict]:
    index = client.qa_tag_index()
    key = tag_key(index, tag)
    ids = [i for i in index[key] if i not in (skip or set())]
    if limit is not None:
        ids = sorted(ids)[-limit:]              # higher IDs are newer Q&As
    rows, stats = [], {"tagged": len(index[key]), "considered": len(ids), "ok": 0,
                       "no_english": 0, "unknown_card": 0, "missing": 0, "failed": 0}
    for qid in ids:
        try:
            data = client.qa(qid)
        except requests.RequestException as e:      # retries exhausted: skip it, rerun later
            log.warning("Giving up on Q&A %s for now: %s", qid, e)
            stats["failed"] += 1
            continue
        if not data:
            stats["missing"] += 1
            continue
        row, reason = candidate(data, names, key.split(":", 1)[1])
        stats[reason] += 1
        if row:
            rows.append(row)
    return rows, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draft eval cases from tagged official Q&As.")
    parser.add_argument("--tag", default=DEFAULT_TAG)
    parser.add_argument("--limit", type=int, default=None, help="Only the newest N tagged Q&As")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pause", type=float, default=1.0, help="Seconds between requests (default 1)")
    parser.add_argument("--list-tags", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    client = RulingsClient(pause=args.pause)
    if args.list_tags:
        for key, ids in sorted(client.qa_tag_index().items(), key=lambda kv: -len(kv[1])):
            print(f"{len(ids):6}  {key}")
        return

    eval_dir = args.out.parent
    skip = already_used(eval_dir) - already_used_in(args.out)    # regenerating keeps its own rows
    rows, stats = build_candidates(client, konami_names(load_cards()), args.tag, args.limit, skip)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_cat = {c: sum(r["category"] == c for r in rows) for c in ("interaction", "game_mechanic", "card_lookup")}
    print(f"{stats}\nWrote {len(rows)} candidates to {args.out} {by_cat}")
    if stats["failed"]:
        print(f"{stats['failed']} Q&As failed after retries. Run the same command again later; "
              "everything fetched so far is cached.")
    print("Review them, then rebuild the index to include them:  python -m ygo_rag.index --offline")


def already_used_in(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {int(json.loads(line)["holdout_qa_id"]) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and "holdout_qa_id" in json.loads(line)}


if __name__ == "__main__":
    main()
