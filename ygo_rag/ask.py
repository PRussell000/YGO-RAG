"""Ask a rules question from the command line.

    python -m ygo_rag.ask "Can I chain Ash Blossom to a card that adds from the Deck?"
    python -m ygo_rag.ask --sources-only "What happens in the Damage Step?"
"""

from __future__ import annotations

import argparse
import sys

from ygo_rag.generate import answer
from ygo_rag.index import load_index
from ygo_rag.retrieve import Retriever


def main(argv: list[str] | None = None) -> None:
    # Card names include symbols (☆, Ω) that a Windows console code page can't print.
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Ask a Yu-Gi-Oh! rules question.")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=6, help="Sources to retrieve (default 6)")
    parser.add_argument("--sources-only", action="store_true", help="Show retrieved sources, no LLM")
    parser.add_argument("--llm", default=None, help="ollama | anthropic | none")
    parser.add_argument("--rerank", action="store_true", help="Re-order candidates with a cross-encoder")
    args = parser.parse_args(argv)

    reranker = None
    if args.rerank:
        from ygo_rag.retrieve import CrossEncoderReranker

        reranker = CrossEncoderReranker()
    retriever = Retriever(load_index(), reranker)
    hits = retriever.search(args.question, k=args.k)

    print("\nSources:")
    for i, h in enumerate(hits, start=1):
        print(f"  [{i}] {h.chunk['kind']:<8} {h.title}   (via {', '.join(h.via)})")

    if args.sources_only:
        return
    text = answer(args.question, hits, backend=args.llm)
    if text:
        print(f"\nAnswer:\n{text}\n")


if __name__ == "__main__":
    main()
