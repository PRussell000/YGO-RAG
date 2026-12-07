"""Build and load the search index.

    python -m ygo_rag.index                      # download if needed, chunk, embed, index
    python -m ygo_rag.index --embedder hashing   # no model download (tests / quick checks)

Writes to index/:
    chunks.jsonl   every chunk with its metadata
    dense.faiss    embedding index (exact inner product; ~15k vectors is small)
    meta.json      embedder name, counts, build time - checked at load time so a
                   query is never embedded with a different model than the index
BM25 is rebuilt in memory at load (a second or two), so nothing goes stale.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from ygo_rag import config
from ygo_rag.chunks import Chunk, card_chunks, konami_names, load_cards, rulebook_chunks, ruling_chunks
from ygo_rag.embed import get_embedder

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def holdout_qa_ids(eval_dir: Path) -> set[int]:
    """Every holdout_qa_id in eval/*.jsonl. Those rulings stay out of the index."""
    ids: set[int] = set()
    for f in sorted(Path(eval_dir).glob("*.jsonl")) if Path(eval_dir).exists() else []:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                qid = json.loads(line).get("holdout_qa_id")
                if qid is not None:
                    ids.add(int(qid))
    return ids


def build_index(
    cards_path: Path | None = None,
    rulebook_path: Path | None = None,
    index_dir: Path | None = None,
    embedder_name: str | None = None,
    rulings_path: Path | None = None,
    eval_dir: Path | None = None,
    global_holdout: bool = False,
) -> dict:
    """Precedent Q&As used as eval cases stay in the index: each eval question
    excludes its own at search time (Retriever.exclusions_for), so every other
    precedent can still serve as a source. global_holdout=True leaves all of them
    out instead, as earlier runs did."""
    import faiss

    index_dir = index_dir or config.INDEX_DIR
    index_dir.mkdir(parents=True, exist_ok=True)

    cards = load_cards(cards_path)
    chunks: list[Chunk] = card_chunks(cards)
    rp = Path(rulings_path or config.DATA_DIR / "rulings")
    if rp.exists():
        held_out = holdout_qa_ids(eval_dir or config.PROJECT_ROOT / "eval") if global_holdout else set()
        if held_out:
            log.info("Holding out %s Q&A rulings used as eval cases", len(held_out))
        chunks += ruling_chunks(rp, konami_names(cards), exclude_qa=held_out)
    else:
        log.info("No rulings at %s (run python -m ygo_rag.rulings to add them)", rp)
    rb = Path(rulebook_path or config.RULEBOOK_PDF)
    if rb.exists():
        chunks += rulebook_chunks(rb)
    else:
        log.warning("No rulebook at %s; indexing cards only", rb)

    embedder = get_embedder(embedder_name)
    t0 = time.time()
    vecs = embedder.encode([c.text for c in chunks])
    log.info("Embedded %s chunks with %s in %.0fs", f"{len(chunks):,}", embedder.name, time.time() - t0)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(index_dir / "dense.faiss"))

    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.as_dict(), ensure_ascii=False) + "\n")

    counts = {k: sum(1 for c in chunks if c.kind == k) for k in ("card", "rulebook", "ruling")}
    meta = {"embedder": embedder.name, "dim": int(vecs.shape[1]), "chunks": len(chunks),
            "by_kind": counts, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Index built: %s", meta)
    return meta


@dataclass
class LoadedIndex:
    chunks: list[dict]
    dense: object          # faiss index
    bm25: object           # rank_bm25.BM25Okapi
    embedder: object
    meta: dict


def load_index(index_dir: Path | None = None, embedder=None) -> LoadedIndex:
    import faiss
    from rank_bm25 import BM25Okapi

    index_dir = index_dir or config.INDEX_DIR
    meta = json.loads((index_dir / "meta.json").read_text())
    chunks = [json.loads(line) for line in (index_dir / "chunks.jsonl").open(encoding="utf-8")]
    embedder = embedder or get_embedder(meta["embedder"])
    if embedder.name != meta["embedder"]:
        raise ValueError(f"Index was built with {meta['embedder']} but query embedder is {embedder.name}")
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    return LoadedIndex(chunks, faiss.read_index(str(index_dir / "dense.faiss")), bm25, embedder, meta)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the search index.")
    parser.add_argument("--embedder", default=None, help='Model name, or "hashing" for a no-download stand-in')
    parser.add_argument("--offline", action="store_true", help="Don't download missing sources")
    parser.add_argument("--holdout-global", action="store_true",
                        help="Leave every eval Q&A out of the index (the old behaviour)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.offline:
        from ygo_rag.ingest import download_cards, download_rulebook

        download_cards()
        download_rulebook()
    build_index(embedder_name=args.embedder, global_holdout=args.holdout_global)


if __name__ == "__main__":
    main()
