"""Download the source data once and keep it locally.

    python -m ygo_rag.ingest            # download anything missing
    python -m ygo_rag.ingest --refresh  # re-download card data

* Cards: one request to YGOPRODeck for every card (they ask API users to store
  the data locally rather than query repeatedly). misc=yes adds each card's
  Konami database ID, which the rulings source uses.
* Rulebook: the official Konami PDF.

Rulings (Week 2) come from db.ygoresources.com.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import requests

from ygo_rag import config

log = logging.getLogger(__name__)


def _download(url: str, target: Path, params: dict | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, params=params, timeout=120, headers={"User-Agent": config.USER_AGENT})
    resp.raise_for_status()
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(target)
    log.info("Saved %s (%.1f MB)", target, target.stat().st_size / 1e6)


def download_cards(refresh: bool = False) -> Path:
    if config.CARDS_RAW.exists() and not refresh:
        log.info("Card data already downloaded: %s", config.CARDS_RAW)
        return config.CARDS_RAW
    _download(config.YGOPRODECK_URL, config.CARDS_RAW, params={"misc": "yes"})
    n = len(json.loads(config.CARDS_RAW.read_text(encoding="utf-8"))["data"])
    log.info("Downloaded %s cards", f"{n:,}")
    return config.CARDS_RAW


def download_rulebook(refresh: bool = False) -> Path:
    if config.RULEBOOK_PDF.exists() and not refresh:
        log.info("Rulebook already downloaded: %s", config.RULEBOOK_PDF)
        return config.RULEBOOK_PDF
    _download(config.RULEBOOK_URL, config.RULEBOOK_PDF)
    return config.RULEBOOK_PDF


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download card data and the rulebook.")
    parser.add_argument("--refresh", action="store_true", help="Re-download even if present")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    download_cards(args.refresh)
    download_rulebook(args.refresh)


if __name__ == "__main__":
    main()
