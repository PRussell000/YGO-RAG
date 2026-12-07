"""Answer evaluation: are the written answers right, and grounded?

    python -m ygo_rag.answer_eval                     # answer + judge every question with a gold answer
    python -m ygo_rag.answer_eval --judge anthropic   # a stronger judge than the answer model
    python -m ygo_rag.answer_eval --agreement eval/results/hand_grading_<ts>.csv
    python -m ygo_rag.answer_eval --rescore eval/results/answers_<ts>.jsonl   # rescore, no model calls
    python -m ygo_rag.answer_eval --prompt v2                                # try the structured prompt

For each question with a written gold answer (and every "unanswerable" one):

1. Retrieve sources and generate an answer, exactly as `ask` does.
2. Automatic checks, no LLM involved:
     citations_valid  every [n] refers to a source that was actually provided
     cites_gold       at least one cited source is one of the question's gold sources
3. An LLM judge compares the answer with your gold answer:
     correct | partially_correct | incorrect | declined
   For unanswerable questions the right outcome is "declined".
4. Writes answers_<ts>.jsonl (everything) and hand_grading_<ts>.csv. Grade a sample
   yourself in the your_verdict column, then run --agreement to see how often the
   judge agrees with you. A judge you haven't checked against a human isn't evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from ygo_rag import config
from ygo_rag.evaluate import load_questions, matches
from ygo_rag.generate import SYSTEM_PROMPT, _anthropic, _ollama, answer, system_prompt
from ygo_rag.retrieve import Retriever

VERDICTS = ("correct", "partially_correct", "incorrect", "declined")
K = 6

JUDGE_PROMPT = """You are grading a Yu-Gi-Oh! rules assistant against a reference answer written by an expert.

Question: {question}

Reference answer (treat as correct): {gold}

Assistant's answer: {answer}

Grade the assistant's answer:
- "correct": reaches the same ruling as the reference; extra correct detail is fine.
- "partially_correct": the right ruling but missing or garbling an important condition, or hedged.
- "incorrect": a different ruling from the reference, or a wrong key claim.
- "declined": it says the sources don't settle the question and gives no ruling.

Reply with JSON only: {{"verdict": "<one of the four>", "reason": "<one sentence>"}}"""

UNANSWERABLE_GOLD = "The assistant should decline: this is not a rules question the sources can settle."

_CITE = re.compile(r"\[(\d+)\]")
_DECLINE = re.compile(r"(sources (i have )?don.?t settle|not (a )?rules question|can.?t answer|cannot answer)",
                      re.IGNORECASE)


def ruling_line(text: str) -> str | None:
    """The text after the last "Ruling:" label (v2 puts it first, v3 last), or None."""
    hits = re.findall(r"^\W*ruling\W*:\W*(.+)$", text or "", re.IGNORECASE | re.MULTILINE)
    return hits[-1] if hits else None


def opens_with_decline(text: str) -> bool:
    """True when the answer's ruling is a decline, whatever explanation surrounds it.
    Small judges sometimes grade such answers "correct" because the explanation
    sounds reasonable, so this overrides the judge. With a "Ruling:" line, that line
    decides; without one, the first 120 characters do."""
    line = ruling_line(text)
    return bool(_DECLINE.search(line if line is not None else (text or "")[:120]))


def apply_decline_override(row: dict) -> dict:
    if opens_with_decline(row["answer"]) and row["judge_verdict"] != "declined":
        row["judge_raw_verdict"] = row["judge_verdict"]
        row["judge_verdict"] = "declined"
        note = f"Answer opens by declining (judge said {row['judge_raw_verdict']}). "
        row["judge_reason"] = note + row["judge_reason"]
    expected = "declined" if row.get("category") == "unanswerable" else "correct"
    row["passed"] = row["judge_verdict"] == expected
    return row


def citations(text: str) -> list[int]:
    return [int(n) for n in _CITE.findall(text or "")]


_QUOTE = re.compile(r'["\u201c]([^"\u201d]{8,})["\u201d]\s*\[(\d+)\]')


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def quote_checks(text: str, hits: list[dict]) -> dict:
    """Quotes written as "exact words" [n]: how many really appear in source n.
    None when the answer quotes nothing (v1 answers usually don't)."""
    quotes = [(q, int(n)) for q, n in _QUOTE.findall(text or "")]
    if not quotes:
        return {"quotes": 0, "quotes_verified": None}
    ok = sum(1 <= n <= len(hits) and _norm(q) in _norm(hits[n - 1].get("text", "")) for q, n in quotes)
    return {"quotes": len(quotes), "quotes_verified": ok / len(quotes)}


def auto_checks(text: str, hits: list[dict], gold_sources: list[dict]) -> dict:
    cited = citations(text)
    valid = all(1 <= n <= len(hits) for n in cited)
    cited_chunks = [hits[n - 1] for n in set(cited) if 1 <= n <= len(hits)]
    cites_gold = any(matches(c, g) for c in cited_chunks for g in gold_sources) if gold_sources else None
    return {"citations": sorted(set(cited)), "citations_valid": valid, "cites_gold": cites_gold,
            "looks_declined": bool(_DECLINE.search(text or "")), **quote_checks(text, hits)}


def parse_verdict(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    verdict = str(data.get("verdict", "")).strip().lower().replace(" ", "_")
    return {"verdict": verdict if verdict in VERDICTS else "unparsed", "reason": data.get("reason", raw)}


def make_judge(backend: str) -> Callable[[str], str]:
    if backend == "anthropic":
        # The judge keeps the v1 system prompt it was calibrated with, whatever
        # prompt the answers use, so scores stay comparable with earlier runs.
        return lambda prompt: _anthropic([{"role": "user", "content": prompt}], SYSTEM_PROMPT)
    if backend == "ollama":
        return lambda prompt: _ollama([{"role": "user", "content": prompt}], SYSTEM_PROMPT)
    raise ValueError(f"Unknown judge backend: {backend}")


def is_gradeable(q: dict) -> bool:
    gold = (q.get("gold_answer") or "").strip()
    return q.get("category") == "unanswerable" or (bool(gold) and not gold.startswith("TODO"))


def run(questions: list[dict], retriever: Retriever, answer_fn: Callable[[str, list], str],
        judge_fn: Callable[[str], str]) -> list[dict]:
    rows = []
    for q in questions:
        if not is_gradeable(q):
            continue
        hits = retriever.search(q["question"], k=K, exclude_qa=retriever.exclusions_for(q))
        text = answer_fn(q["question"], hits) or ""
        chunks = [h.chunk for h in hits]
        gold = q.get("gold_answer") or UNANSWERABLE_GOLD
        if q.get("category") == "unanswerable":
            gold = UNANSWERABLE_GOLD
        judged = parse_verdict(judge_fn(JUDGE_PROMPT.format(question=q["question"], gold=gold, answer=text)))
        rows.append(apply_decline_override({
            "id": q["id"], "category": q.get("category", ""), "question": q["question"],
            "gold_answer": gold, "answer": text, "sources": [c["title"] for c in chunks],
            **auto_checks(text, chunks, q.get("gold_sources") or []),
            "judge_verdict": judged["verdict"], "judge_reason": judged["reason"],
        }))
    return rows


def summarize(rows: list[dict]) -> dict:
    out: dict = {"n": len(rows), "by_category": {}}
    if not rows:
        return out
    out["pass_rate"] = sum(r["passed"] for r in rows) / len(rows)
    out["verdicts"] = dict(Counter(r["judge_verdict"] for r in rows))
    out["citations_valid_rate"] = sum(r["citations_valid"] for r in rows) / len(rows)
    with_gold = [r for r in rows if r["cites_gold"] is not None]
    out["cites_gold_rate"] = sum(r["cites_gold"] for r in with_gold) / len(with_gold) if with_gold else None
    quoted = [r for r in rows if r.get("quotes_verified") is not None]
    out["answers_with_quotes"] = len(quoted)
    out["quotes_verified_rate"] = (sum(r["quotes_verified"] * r["quotes"] for r in quoted)
                                   / sum(r["quotes"] for r in quoted)) if quoted else None
    for cat in sorted({r["category"] for r in rows}):
        rs = [r for r in rows if r["category"] == cat]
        out["by_category"][cat] = {"n": len(rs), "pass_rate": sum(r["passed"] for r in rs) / len(rs)}
    return out


def write_hand_grading_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig opens cleanly in Excel
        w = csv.writer(f)
        w.writerow(["id", "category", "question", "gold_answer", "answer", "judge_verdict", "your_verdict"])
        for r in rows:
            w.writerow([r["id"], r["category"], r["question"], r["gold_answer"], r["answer"], r["judge_verdict"], ""])


def agreement(csv_path: Path) -> dict:
    """Judge vs. human on the rows you graded: raw agreement and Cohen's kappa
    (agreement corrected for chance; above ~0.6 is usually called substantial)."""
    with csv_path.open(encoding="utf-8-sig") as f:
        pairs = [(r["judge_verdict"].strip().lower(), r["your_verdict"].strip().lower())
                 for r in csv.DictReader(f) if r.get("your_verdict", "").strip()]
    n = len(pairs)
    if not n:
        return {"n": 0}
    observed = sum(a == b for a, b in pairs) / n
    judge, human = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(judge[c] * human[c] for c in set(judge) | set(human)) / (n * n)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    disagreements = [(a, b) for a, b in pairs if a != b]
    return {"n": n, "agreement": observed, "kappa": kappa, "disagreements": dict(Counter(disagreements))}


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate written answers with an LLM judge.")
    parser.add_argument("--questions", type=Path, default=config.PROJECT_ROOT / "eval" / "questions.jsonl")
    parser.add_argument("--out-dir", type=Path, default=config.PROJECT_ROOT / "eval" / "results")
    parser.add_argument("--llm", default=None, help="Answer model backend: ollama | anthropic")
    parser.add_argument("--judge", default=None, help="Judge backend (default: same as --llm)")
    parser.add_argument("--agreement", type=Path, help="Hand-graded CSV: report judge/human agreement and exit")
    parser.add_argument("--prompt", default=None, help="Answer prompt: v1 | v2 | v3 (default: YGO_PROMPT or v1)")
    parser.add_argument("--rescore", type=Path,
                        help="An answers_*.jsonl file: reapply scoring rules without rerunning the models")
    args = parser.parse_args(argv)

    if args.rescore:
        rows = [apply_decline_override(json.loads(line))
                for line in args.rescore.read_text(encoding="utf-8").splitlines() if line.strip()]
        changed = sum("judge_raw_verdict" in r for r in rows)
        print(f"\nRescored {args.rescore.name}: {changed} verdicts changed to declined")
        summary = print_summary(rows, show_failures=False)
        out = args.rescore.with_name(args.rescore.stem + "_rescored.jsonl")
        write_rows(rows, out)
        out.with_name(out.stem + "_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Saved {out.name}")
        return

    if args.agreement:
        rep = agreement(args.agreement)
        if not rep["n"]:
            print("No rows have your_verdict filled in yet.")
            return
        print(f"Graded rows: {rep['n']}   agreement: {rep['agreement']:.0%}   Cohen's kappa: {rep['kappa']:.2f}")
        for (j, h), c in rep["disagreements"].items():
            print(f"  judge said {j}, you said {h}: {c}")
        return

    from ygo_rag.index import load_index

    backend = args.llm or config.LLM_BACKEND
    prompt = (args.prompt or config.PROMPT_VERSION).lower()
    system_prompt(prompt)                                    # fail fast on a bad version
    retriever = Retriever(load_index())
    rows = run(load_questions(args.questions), retriever,
               lambda q, hits: answer(q, hits, backend=backend, prompt=prompt), make_judge(args.judge or backend))
    for r in rows:
        r["prompt"] = prompt
    print(f"\nAnswer evaluation (answers: {backend}, prompt: {prompt}, judge: {args.judge or backend})")
    summary = print_summary(rows)
    summary["prompt"] = prompt

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    write_rows(rows, args.out_dir / f"answers_{stamp}.jsonl")
    (args.out_dir / f"answers_{stamp}_summary.json").write_text(json.dumps(summary, indent=2))
    write_hand_grading_csv(rows, args.out_dir / f"hand_grading_{stamp}.csv")
    print(f"\nSaved answers_{stamp}.jsonl and hand_grading_{stamp}.csv in {args.out_dir}")


def write_rows(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def print_summary(rows: list[dict], show_failures: bool = True) -> dict:
    summary = summarize(rows)
    print(f"  {summary['n']} questions")
    if summary["n"]:
        print(f"  pass rate {summary['pass_rate']:.0%}   verdicts {summary['verdicts']}")
        line = f"  citations valid {summary['citations_valid_rate']:.0%}"
        if summary["cites_gold_rate"] is not None:
            line += f"   cites a gold source {summary['cites_gold_rate']:.0%}"
        print(line)
        if summary.get("quotes_verified_rate") is not None:
            print(f"  quotes found word for word in the cited source: {summary['quotes_verified_rate']:.0%}"
                  f" ({summary['answers_with_quotes']} answers quote)")
        for cat, s in summary["by_category"].items():
            print(f"  {cat:<14} {s['pass_rate']:.0%} of {s['n']}")
        for r in rows if show_failures else []:
            if not r["passed"]:
                print(f"  - {r['id']}: {r['judge_verdict']} ({r['judge_reason']})")
    return summary


if __name__ == "__main__":
    main()
