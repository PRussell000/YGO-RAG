"""Hybrid retrieval.

1. Card-name detection: cards named in the question are always retrieved.
   Matches full names, quoted names (fuzzy), and unambiguous short forms
   players use ("Ash Blossom" for "Ash Blossom & Joyous Spring").
2. BM25 keyword search: exact terms such as "Damage Step" or "Spell Speed 2".
3. Dense search: meaning ("can I respond to that?").
4. Reciprocal rank fusion (RRF) merges 2 and 3 without tuning score scales.
5. Linked rulings: official rulings that involve the named cards are pulled in
   directly - those involving the most named cards first (a ruling about Ash
   Blossom AND Branded Fusion beats one about Ash Blossom alone).
6. Optional re-ranking: a cross-encoder reads the question together with each
   of the top candidates and re-orders them (pinned names and rulings stay put).
7. Rulebook slots: the best-ranked rulebook sections are guaranteed a place in
   the results, so named cards and their look-alikes can't crowd out the rule
   that actually settles an interaction.
8. Precedent slots: official Q&As tagged "Important Precedent" set principles
   that apply beyond the cards they name. They get their own search, with card
   names masked on both sides, so a precedent about different cards in the same
   situation can be found.

Eval questions built from a precedent must not see that precedent or its near
duplicates. exclusions_for(question) gives those Q&A IDs; pass them as exclude_qa.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ygo_rag.index import LoadedIndex, tokenize

RRF_K = 60
CANDIDATES = 50
MIN_NAME_LEN = 6
RULEBOOK_SLOTS = 2   # interaction questions need a rule, not just the cards involved
RULING_SLOTS = 2     # official rulings about the named cards
RERANK_TOP = 30      # candidates the cross-encoder re-orders
PRECEDENT_TAG = "o:Important Precedent"
PRECEDENT_SLOTS = 2  # precedents that share the question's situation, whatever cards they name
DUPLICATE_OVERLAP = 0.5  # precedents sharing at least this share of cards with a held-out one are excluded too


class CrossEncoderReranker:
    """Scores (question, passage) pairs jointly. ~90 MB model, fine on a CPU."""

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder

        from ygo_rag import config

        self.name = model_name or config.RERANK_MODEL
        self.model = CrossEncoder(self.name)

    def score(self, question: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(question, p) for p in passages])]


@dataclass
class Hit:
    chunk: dict
    score: float
    via: list[str] = field(default_factory=list)   # "name", "bm25", "dense"

    @property
    def title(self) -> str:
        return self.chunk["title"]


class NameMatcher:
    def __init__(self, chunks: list[dict]):
        self.by_name: dict[str, int] = {}
        alias_owner: dict[str, set[int]] = {}
        for i, c in enumerate(chunks):
            if c["kind"] != "card":
                continue
            name = c["title"].lower()
            self.by_name[name] = i
            for sep in (" & ", " - ", ", ", ": "):
                if sep in name:
                    alias = name.split(sep)[0].strip()
                    if len(alias) >= 8:
                        alias_owner.setdefault(alias, set()).add(i)
        # Keep only aliases that point at exactly one card and aren't a real card name.
        self.aliases = {a: next(iter(ids)) for a, ids in alias_owner.items()
                        if len(ids) == 1 and a not in self.by_name}
        self._choices = list(self.by_name)

    @staticmethod
    def _looks_like_a_name(question: str, start: int, end: int) -> bool:
        """One-word card names are often ordinary words ("Question", "Reasoning").
        Count them only when capitalized mid-sentence, as a name would be."""
        word = question[start:end]
        before = question[:start].rstrip()
        sentence_start = not before or before[-1] in ".?!:\""
        return word[:1].isupper() and not sentence_start

    def find(self, question: str) -> list[int]:
        q = question.lower()
        found: list[tuple[int, int, int]] = []        # (start, end, chunk index)

        for quoted in re.findall(r'"([^"]+)"', question):
            from rapidfuzz import fuzz, process

            m = process.extractOne(quoted.lower(), self._choices, scorer=fuzz.WRatio, score_cutoff=90)
            if m:
                start = q.find(quoted.lower())
                found.append((start, start + len(quoted), self.by_name[m[0]]))

        for table in (self.by_name, self.aliases):
            for name, idx in table.items():
                if len(name) < MIN_NAME_LEN or name not in q:
                    continue
                for m in re.finditer(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", q):
                    if " " not in name and not self._looks_like_a_name(question, m.start(), m.end()):
                        continue
                    found.append((m.start(), m.end(), idx))

        # Longest match wins where matches overlap ("Dark Magician Girl" beats "Dark Magician").
        found.sort(key=lambda t: (-(t[1] - t[0]), t[0]))
        kept: list[tuple[int, int, int]] = []
        for start, end, idx in found:
            if not any(start < e and end > s for s, e, _ in kept):
                kept.append((start, end, idx))
        result: list[int] = []
        for _, _, idx in sorted(kept):                    # back to the order the question names them
            if idx not in result:
                result.append(idx)
        return result


class Retriever:
    def __init__(self, index: LoadedIndex, reranker=None):
        self.ix = index
        self.reranker = reranker
        self.names = NameMatcher(index.chunks)
        self.kid_of: dict[int, int] = {}                 # card chunk index -> Konami ID
        self.rulings_for: dict[int, list[int]] = {}      # Konami ID -> ruling chunk indices
        self.qa_chunk: dict[int, int] = {}               # Q&A ID -> chunk index
        self.precedents: list[int] = []                  # chunk indices of Important Precedent Q&As
        for i, c in enumerate(index.chunks):
            meta = c.get("meta", {})
            if c["kind"] == "card" and meta.get("konami_id"):
                self.kid_of[i] = int(meta["konami_id"])
            elif c["kind"] == "ruling":
                for kid in meta.get("cards", []):
                    self.rulings_for.setdefault(int(kid), []).append(i)
                if meta.get("qa_id") is not None:
                    self.qa_chunk[int(meta["qa_id"])] = i
                if PRECEDENT_TAG in meta.get("tags", []):
                    self.precedents.append(i)
        self._precedent_vecs: np.ndarray | None = None

    def dense(self, question: str, k: int = CANDIDATES) -> list[int]:
        q = self.ix.embedder.encode([question], is_query=True)
        _, ids = self.ix.dense.search(q, k)
        return [int(i) for i in ids[0] if i >= 0]

    def keyword(self, question: str, k: int = CANDIDATES) -> list[int]:
        scores = self.ix.bm25.get_scores(tokenize(question))
        top = np.argsort(scores)[::-1][:k]
        return [int(i) for i in top if scores[i] > 0]

    def _excluded(self, idx: int, exclude_qa: set[int]) -> bool:
        meta = self.ix.chunks[idx].get("meta", {})
        return bool(exclude_qa) and meta.get("qa_id") is not None and int(meta["qa_id"]) in exclude_qa

    def exclusions_for(self, question: dict) -> set[int]:
        """Q&A IDs an eval question must not see: its own source Q&A, plus precedents
        that share most of its cards (Konami often answers the same situation twice,
        once per side, and either would give the answer away)."""
        own = question.get("holdout_qa_id")
        if own is None:
            return set()
        out = {int(own)}
        if int(own) in self.qa_chunk:
            mine = set(self.ix.chunks[self.qa_chunk[int(own)]]["meta"].get("cards", []))
            for i in self.precedents:
                theirs = set(self.ix.chunks[i]["meta"].get("cards", []))
                if mine and theirs and len(mine & theirs) / len(mine | theirs) >= DUPLICATE_OVERLAP:
                    out.add(int(self.ix.chunks[i]["meta"]["qa_id"]))
        return out

    @staticmethod
    def _mask(text: str, names: list[str]) -> str:
        """Replace card names with a placeholder, longest first, so similarity rests
        on the situation (banished, face-down, negated...) rather than on which cards."""
        for name in sorted({n for n in names if len(n) >= 3}, key=len, reverse=True):
            text = re.sub(re.escape(name), "a card", text, flags=re.IGNORECASE)
        return text

    def precedent_search(self, question: str, named: list[int], n: int,
                         exclude_qa: set[int] | None = None) -> list[int]:
        if n <= 0 or not self.precedents:
            return []
        if self._precedent_vecs is None:
            texts = [self._mask(self.ix.chunks[i]["text"], self.ix.chunks[i]["meta"].get("card_names", []))
                     for i in self.precedents]
            self._precedent_vecs = self.ix.embedder.encode(texts)
        query = self._mask(question, [self.ix.chunks[i]["title"] for i in named])
        sims = self._precedent_vecs @ self.ix.embedder.encode([query], is_query=True)[0]
        ranked = [self.precedents[j] for j in np.argsort(-sims)]
        return [i for i in ranked if not self._excluded(i, exclude_qa or set())][:n]

    def linked_rulings(self, question: str, named: list[int], fused: dict[int, Hit], n: int) -> list[int]:
        """Rulings involving the named cards: most named cards involved first,
        then the fused search score, then keyword relevance."""
        named_kids = {self.kid_of[i] for i in named if i in self.kid_of}
        candidates = {r for kid in named_kids for r in self.rulings_for.get(kid, [])}
        if not candidates or n <= 0:
            return []
        bm25 = self.ix.bm25.get_scores(tokenize(question))

        def key(i: int):
            overlap = len(named_kids & {int(k) for k in self.ix.chunks[i]["meta"].get("cards", [])})
            return (overlap, fused[i].score if i in fused else 0.0, bm25[i])

        return sorted(candidates, key=key, reverse=True)[:n]

    def search(self, question: str, k: int = 8, use_dense: bool = True, use_bm25: bool = True,
               use_names: bool = True, rulebook_slots: int = RULEBOOK_SLOTS,
               ruling_slots: int = RULING_SLOTS, rerank: bool = True,
               precedent_slots: int = PRECEDENT_SLOTS, exclude_qa: set[int] | None = None) -> list[Hit]:
        exclude_qa = exclude_qa or set()
        fused: dict[int, Hit] = {}
        for source, ranked in (("bm25", self.keyword(question) if use_bm25 else []),
                               ("dense", self.dense(question) if use_dense else [])):
            ranked = [i for i in ranked if not self._excluded(i, exclude_qa)]
            for rank, idx in enumerate(ranked):
                hit = fused.setdefault(idx, Hit(self.ix.chunks[idx], 0.0))
                hit.score += 1.0 / (RRF_K + rank + 1)
                hit.via.append(source)

        named = self.names.find(question) if use_names else []
        linked = [i for i in (self.linked_rulings(question, named, fused, ruling_slots + len(exclude_qa))
                              if named else []) if not self._excluded(i, exclude_qa)][:ruling_slots]
        ordered = sorted(fused.items(), key=lambda kv: -kv[1].score)
        hits = []
        for idx in named:                                  # named cards first, in question order
            hit = fused.get(idx) or Hit(self.ix.chunks[idx], 0.0)
            hit.via.insert(0, "name")
            hits.append(hit)
        for idx in linked:                                 # then rulings about those cards
            hit = fused.get(idx) or Hit(self.ix.chunks[idx], 0.0)
            hit.via.insert(0, "linked")
            hits.append(hit)
        pinned = set(named) | set(linked)
        rest = [h for idx, h in ordered if idx not in pinned]
        if rerank and self.reranker is not None and rest:
            head, tail = rest[:RERANK_TOP], rest[RERANK_TOP:]
            scores = self.reranker.score(question, [h.chunk["text"] for h in head])
            for h, sc in zip(head, scores, strict=True):
                h.via.append("rerank")
                h.score = sc
            rest = sorted(head, key=lambda h: -h.score) + tail
        hits += rest
        top = _reserve_rulebook(hits, k, rulebook_slots)
        picks = self.precedent_search(question, named, precedent_slots, exclude_qa)
        return _reserve_precedents(top, [fused.get(i) or Hit(self.ix.chunks[i], 0.0) for i in picks],
                                   precedent_slots)


def _reserve_rulebook(hits: list[Hit], k: int, slots: int) -> list[Hit]:
    """Make sure the top k includes the best `slots` rulebook sections, replacing
    the lowest-ranked hits that weren't pinned by a name match or a linked ruling."""
    top = hits[:k]
    have = sum(1 for h in top if h.chunk["kind"] == "rulebook")
    extra = [h for h in hits[k:] if h.chunk["kind"] == "rulebook"][: max(0, slots - have)]
    for h in extra:
        drop = next((i for i in range(len(top) - 1, -1, -1)
                     if top[i].chunk["kind"] != "rulebook"
                     and "name" not in top[i].via and "linked" not in top[i].via), None)
        if drop is None:
            break
        top.pop(drop)
        top.append(h)
    return top


def _reserve_precedents(top: list[Hit], picks: list[Hit], slots: int) -> list[Hit]:
    """Give the best `slots` precedents a place, replacing the lowest-ranked hits that
    aren't named cards, linked rulings, rulebook sections or precedents."""
    have = {id(h.chunk) for h in top}
    count = sum(1 for h in top if "precedent" in h.via)
    for h in picks:
        if count >= slots:
            break
        if id(h.chunk) in have:                          # already retrieved: just mark it
            h.via.append("precedent")
            count += 1
            continue
        drop = next((i for i in range(len(top) - 1, -1, -1)
                     if top[i].chunk["kind"] != "rulebook" and "precedent" not in top[i].via
                     and "name" not in top[i].via and "linked" not in top[i].via), None)
        if drop is None:
            break
        top.pop(drop)
        h.via.insert(0, "precedent")
        top.append(h)
        count += 1
    return top
