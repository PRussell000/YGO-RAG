"""Retrieval evaluation and ablation.

For every question in eval/questions.jsonl that lists gold sources, check where
those sources rank in what the retriever returns, under several configurations:

    bm25 only | dense only | hybrid (bm25 + dense) | hybrid + card-name detection

Metrics (higher is better):
    hit@k     share of questions with at least one gold source in the top k
    recall@k  share of all gold sources found in the top k
    MRR       mean of 1 / rank of the first gold source (0 if not in the top 10)

    python -m ygo_rag.evaluate                       # prints a table, saves eval/results/*.json
    python -m ygo_rag.evaluate --questions my.jsonl

Question format (one JSON object per line):
    {"id": "q001", "question": "...", "category": "card_lookup",
     "gold_sources": [{"kind": "card", "title": "Exact Card Name"},
                      {"kind": "rulebook", "section_contains": "Damage Step"},
                      {"any_of": [{"kind": "rulebook", "section_contains": "Order of resolution"},
                                  {"kind": "rulebook", "section_contains": "How a Chain Works"}]},
                      {"kind": "ruling", "qa_id": 38},
                      {"kind": "ruling", "faq_for": "Solemn Judgment"}],
     "gold_answer": "...", "notes": "..."}
Questions with no gold_sources (e.g. category "unanswerable") are skipped here;
they matter for answer evaluation, which checks the assistant declines.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ygo_rag import config
from ygo_rag.index import load_index
from ygo_rag.retrieve import Retriever

_OFF = dict(rulebook_slots=0, ruling_slots=0, precedent_slots=0)
CONFIGS = {
    "bm25 only": dict(use_dense=False, use_bm25=True, use_names=False, **_OFF),
    "dense only": dict(use_dense=True, use_bm25=False, use_names=False, **_OFF),
    "hybrid": dict(use_dense=True, use_bm25=True, use_names=False, **_OFF),
    "hybrid + names": dict(use_dense=True, use_bm25=True, use_names=True, **_OFF),
    "+ rulebook slots": dict(use_dense=True, use_bm25=True, use_names=True, rulebook_slots=2, ruling_slots=0,
                             precedent_slots=0),
    "+ linked rulings": dict(use_dense=True, use_bm25=True, use_names=True, rulebook_slots=2, ruling_slots=2,
                             precedent_slots=0),
    "+ precedent slots": dict(use_dense=True, use_bm25=True, use_names=True, rulebook_slots=2, ruling_slots=2,
                              precedent_slots=2),
}
_NO_RERANK = dict(rerank=False)
RERANK_CONFIG = ("+ re-ranking", dict(use_dense=True, use_bm25=True, use_names=True,
                                      rulebook_slots=2, ruling_slots=2, precedent_slots=2, rerank=True))
# Rulebook slots are applied within the top K_SLOTS results, the number of
# sources the assistant actually passes to the LLM.
K_SLOTS = 6
KS = (1, 3, 5, 10)


def load_questions(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        for key in ("id", "question"):
            if key not in r:
                raise ValueError(f"Question missing '{key}': {r}")
    return rows


def matches(chunk: dict, gold: dict) -> bool:
    """A gold source is one card, one rulebook section, or "any_of" a list of
    acceptable alternatives (several sections can each answer the question)."""
    if "any_of" in gold:
        return any(matches(chunk, g) for g in gold["any_of"])
    if chunk["kind"] != gold.get("kind"):
        return False
    if "qa_id" in gold:                                   # a specific official Q&A ruling
        return chunk.get("meta", {}).get("qa_id") == int(gold["qa_id"])
    if "faq_for" in gold:                                 # a card's official FAQ notes
        return chunk.get("meta", {}).get("source") == "faq" and \
            gold["faq_for"].lower() in [n.lower() for n in chunk["meta"].get("card_names", [])]
    if "title" in gold:
        return chunk["title"].lower() == gold["title"].lower()
    if "section_contains" in gold:
        return gold["section_contains"].lower() in chunk["title"].lower()
    return False


def score_question(hits: list[dict], gold: list[dict]) -> dict:
    ranks = []
    for g in gold:
        rank = next((i + 1 for i, h in enumerate(hits) if matches(h, g)), None)
        ranks.append(rank)
    first = min((r for r in ranks if r), default=None)
    out = {"ranks": ranks, "rr": 1.0 / first if first else 0.0}
    for k in KS:
        out[f"hit@{k}"] = float(any(r and r <= k for r in ranks))
        out[f"recall@{k}"] = sum(1 for r in ranks if r and r <= k) / len(ranks)
    return out


def evaluate(questions: list[dict], retriever: Retriever) -> dict:
    scored_qs = [q for q in questions if q.get("gold_sources")]
    results = {}
    configs = {n: {**o, **_NO_RERANK} for n, o in CONFIGS.items()}
    if retriever.reranker is not None:
        configs[RERANK_CONFIG[0]] = RERANK_CONFIG[1]
    for name, opts in configs.items():
        per_q = []
        for q in scored_qs:
            ex = retriever.exclusions_for(q)
            hits = [h.chunk for h in retriever.search(q["question"], k=max(KS), exclude_qa=ex, **opts)]
            if opts.get("rulebook_slots") or opts.get("ruling_slots") or opts.get("precedent_slots"):
                # Apply the slots at the size the assistant really uses, then rank the rest after.
                top = [h.chunk for h in retriever.search(q["question"], k=K_SLOTS, exclude_qa=ex, **opts)]
                hits = top + [h for h in hits if h not in top][: max(KS) - len(top)]
            s = score_question(hits, q["gold_sources"])
            s.update(id=q["id"], category=q.get("category", ""), retrieved=[h["title"] for h in hits[:5]])
            per_q.append(s)
        n = len(per_q) or 1
        summary = {"MRR": sum(s["rr"] for s in per_q) / n}
        for k in KS:
            summary[f"hit@{k}"] = sum(s[f"hit@{k}"] for s in per_q) / n
            summary[f"recall@{k}"] = sum(s[f"recall@{k}"] for s in per_q) / n
        results[name] = {"summary": summary, "questions": per_q}
    return {"n_questions": len(scored_qs), "configs": results}


def print_table(report: dict) -> None:
    cols = ["hit@1", "hit@5", "recall@5", "recall@10", "MRR"]
    print(f"\nRetrieval evaluation on {report['n_questions']} questions\n")
    print(f"{'config':<18}" + "".join(f"{c:>11}" for c in cols))
    for name, r in report["configs"].items():
        print(f"{name:<18}" + "".join(f"{r['summary'][c]:>11.3f}" for c in cols))
    best = max(report["configs"], key=lambda n: report["configs"][n]["summary"]["MRR"])
    misses = [q for q in report["configs"][best]["questions"] if not q["hit@5"]]
    if misses:
        print(f"\nMissed in the top 5 by '{best}':")
        for q in misses:
            print(f"  {q['id']}: got {q['retrieved'][:3]}")


def main(argv: list[str] | None = None) -> None:
    # Card names include symbols (☆, Ω) that a Windows console code page can't print.
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument("--questions", type=Path, default=config.PROJECT_ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--out-dir", type=Path, default=config.PROJECT_ROOT / "eval" / "results")
    parser.add_argument("--rerank", action="store_true",
                        help="Also evaluate cross-encoder re-ranking (downloads ~90 MB)")
    args = parser.parse_args(argv)

    index = load_index()
    reranker = None
    if args.rerank:
        from ygo_rag.retrieve import CrossEncoderReranker

        reranker = CrossEncoderReranker()
    report = evaluate(load_questions(args.questions), Retriever(index, reranker))
    report["index"] = index.meta
    print_table(report)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"retrieval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
