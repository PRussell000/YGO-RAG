"""Official rulings from db.ygoresources.com: Konami's OCG FAQ notes and Q&A
rulings, with English translations.

The maintainers ask API users to request only what they need and to cache it,
and offer the full dataset as a file on request. So this importer:

* fetches rulings only for the cards you choose (by name, or every card in your
  evaluation set), one request at a time with a pause;
* caches every response under data/rulings/ (card/<id>.json, qa/<id>.json) and
  never requests a cached path again;
* can refresh only what changed, using the API's revision manifest;
* also works offline: put a full dataset in the same folder layout and skip fetching.

    python -m ygo_rag.rulings --from-eval
    python -m ygo_rag.rulings --cards "Ash Blossom & Joyous Spring" "Branded Lost"
    python -m ygo_rag.rulings --from-eval --max-per-card 40   # cap Q&As per card
    python -m ygo_rag.rulings --refresh                       # invalidate changed files

All of these are OCG rulings (from Konami's Japanese database). TCG rulings can
differ, so every ruling chunk is tagged region=OCG and the assistant says so.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import requests

from ygo_rag import config

log = logging.getLogger(__name__)

BASE_URL = "https://db.ygoresources.com"
RETRY_STATUS = {429, 500, 502, 503, 504}


def rulings_dir() -> Path:
    return config.DATA_DIR / "rulings"


class RulingsClient:
    def __init__(self, cache_dir: Path | None = None, pause: float = 1.0,
                 http_get: Callable[..., requests.Response] | None = None,
                 retries: int = 3, backoff: float = 5.0):
        self.retries = retries
        self.backoff = backoff
        self.cache = cache_dir or rulings_dir()
        self.pause = pause
        self.http_get = http_get or requests.get
        self.requests_made = 0

    def _path(self, kind: str, ident: int) -> Path:
        return self.cache / kind / f"{ident}.json"

    def _get(self, kind: str, ident: int) -> dict | None:
        return self._fetch(f"/data/{kind}/{ident}", self._path(kind, ident), f"{kind} {ident}")

    def _fetch(self, url_path: str, path: Path, label: str) -> dict | None:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        resp = self._request(f"{BASE_URL}{url_path}")
        if resp.status_code == 404:
            log.info("No data for %s", label)
            return None
        resp.raise_for_status()
        data = resp.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        revision = resp.headers.get("X-Cache-Revision")
        if revision is not None:
            (self.cache / "revision.txt").write_text(revision)
        return data

    def _request(self, url: str) -> requests.Response:
        """GET with retries. The server sometimes drops a connection or answers
        429/5xx under load; wait 5s, 15s, 45s and try again before giving up."""
        for attempt in range(self.retries + 1):
            try:
                resp = self.http_get(url, timeout=30, headers={"User-Agent": config.USER_AGENT})
                self.requests_made += 1
                if resp.status_code not in RETRY_STATUS or attempt == self.retries:
                    if self.pause:
                        time.sleep(self.pause)
                    return resp
                reason = f"HTTP {resp.status_code}"
            except (requests.ConnectionError, requests.Timeout) as e:
                if attempt == self.retries:
                    raise
                reason = type(e).__name__
            wait = self.backoff * 3 ** attempt
            log.warning("%s for %s; retrying in %.0fs (%s/%s)", reason, url, wait, attempt + 1, self.retries)
            time.sleep(wait)
        raise AssertionError("unreachable")

    def card(self, konami_id: int) -> dict | None:
        return self._get("card", konami_id)

    def qa(self, qa_id: int) -> dict | None:
        return self._get("qa", qa_id)

    def qa_tag_index(self) -> dict[str, list[int]]:
        """Tag -> Q&A IDs ("k:Chain", "o:Important Precedent", ...). One request, cached
        at idx/qa_tags.json; --refresh or deleting the file fetches a new copy."""
        return self._fetch("/data/idx/qa/tags", self.cache / "idx" / "qa_tags.json", "Q&A tag index") or {}

    def refresh(self) -> int:
        """Delete cached files that changed since the last revision we saw."""
        rev_file = self.cache / "revision.txt"
        if not rev_file.exists():
            log.info("No revision recorded yet; nothing to refresh")
            return 0
        resp = self._request(f"{BASE_URL}/manifest/{rev_file.read_text().strip()}")
        resp.raise_for_status()
        removed = 0
        for path in _paths_in(resp.json()):
            parts = path.strip("/").split("/")          # data/<kind>/<id>
            if parts[:3] == ["data", "idx", "qa"]:
                tags = self.cache / "idx" / "qa_tags.json"
                if tags.exists():
                    tags.unlink()
                    removed += 1
            elif len(parts) == 3 and parts[0] == "data" and parts[1] in ("card", "qa"):
                cached = self._path(parts[1], int(parts[2])) if parts[2].isdigit() else None
                if cached and cached.exists():
                    cached.unlink()
                    removed += 1
        if resp.headers.get("X-Cache-Revision"):
            rev_file.write_text(resp.headers["X-Cache-Revision"])
        log.info("Refresh: %s cached files invalidated", removed)
        return removed


def _paths_in(obj) -> Iterable[str]:
    """The manifest lists changed paths; collect every '/data/...' string in it."""
    if isinstance(obj, str):
        if obj.startswith("/data/") or obj.startswith("data/"):
            yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _paths_in(k)
            yield from _paths_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _paths_in(v)


def import_rulings(konami_ids: Iterable[int], client: RulingsClient,
                   max_qa_per_card: int | None = None) -> dict[str, int]:
    stats = {"cards": 0, "faq_cards": 0, "qa": 0, "requests": 0}
    for kid in dict.fromkeys(k for k in konami_ids if k):
        card = client.card(kid)
        if not card:
            continue
        stats["cards"] += 1
        if (card.get("faqData") or {}).get("entries"):
            stats["faq_cards"] += 1
        qa_ids = card.get("qaIndex") or []
        if max_qa_per_card is not None:
            qa_ids = qa_ids[-max_qa_per_card:]          # newest IDs last; keep the most recent
        for qid in qa_ids:
            if client.qa(qid):
                stats["qa"] += 1
    stats["requests"] = client.requests_made
    log.info("Rulings import: %s", stats)
    return stats


def konami_ids_for(names: Iterable[str], cards: list[dict]) -> dict[str, int | None]:
    by_name = {c["name"].lower(): (c.get("misc_info") or [{}])[0].get("konami_id") for c in cards}
    return {n: by_name.get(n.lower()) for n in names}


def names_in_eval(path: Path) -> list[str]:
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for g in json.loads(line).get("gold_sources", []):
            for src in g.get("any_of", [g]):
                if src.get("kind") == "card" and src.get("title"):
                    names.append(src["title"])
    return list(dict.fromkeys(names))


def main(argv: list[str] | None = None) -> None:
    from ygo_rag.chunks import load_cards

    parser = argparse.ArgumentParser(description="Import official rulings for chosen cards.")
    parser.add_argument("--cards", nargs="*", default=[], help="Exact card names")
    parser.add_argument("--from-eval", nargs="?", const=str(config.PROJECT_ROOT / "eval" / "questions.jsonl"),
                        help="Every card named in the eval set's gold sources")
    parser.add_argument("--max-per-card", type=int, default=None, help="Cap Q&A rulings per card")
    parser.add_argument("--pause", type=float, default=1.0, help="Seconds between requests (default 1)")
    parser.add_argument("--refresh", action="store_true", help="Invalidate cached files that changed upstream")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    client = RulingsClient(pause=args.pause)
    if args.refresh:
        client.refresh()
    names = list(args.cards) + (names_in_eval(Path(args.from_eval)) if args.from_eval else [])
    if not names:
        if not args.refresh:
            parser.error("give --cards and/or --from-eval")
        return
    ids = konami_ids_for(names, load_cards())
    for name, kid in ids.items():
        if kid is None:
            log.warning("No Konami ID for %r (check the exact name with python -m ygo_rag.chunks --card)", name)
    import_rulings([k for k in ids.values() if k], client, args.max_per_card)
    print("Rebuild the index to include them:  python -m ygo_rag.index --offline")


if __name__ == "__main__":
    main()
