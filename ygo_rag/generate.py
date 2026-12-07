"""Answer generation: grounded in retrieved sources, with citations.

Backends (set YGO_LLM):
    ollama     free and local (default). Install Ollama, then `ollama pull llama3.1:8b`.
    anthropic  Claude via API; set ANTHROPIC_API_KEY. A few cents per hundred questions.
    none       retrieval only: prints the sources, no answer.
"""

from __future__ import annotations

import os

import requests

from ygo_rag import config
from ygo_rag.retrieve import Hit

SYSTEM_PROMPT = """You are a Yu-Gi-Oh! TCG rules assistant.
Answer ONLY from the numbered sources provided. Rules:
- Cite every claim with its source number in brackets, like [2].
- Card text in PSCT: text before a colon is the activation condition, text between
  the colon and a semicolon is the cost, and text after the semicolon is the effect.
- Rulings marked OCG come from Konami's Japanese database and were translated; say
  so when you rely on one, because TCG rulings can occasionally differ.
- If the sources don't settle the question, say "The sources I have don't settle this"
  and explain what is missing. Never guess a ruling.
Keep answers short: the ruling first, then the reasoning."""

# v2 targets what the precedent eval showed: right conclusions reached by invented
# rules, and steps applied in the wrong order. It changes the answer's structure only.
# It adds no game-rule hints, because hints written after reading eval failures
# would teach to the test.
SYSTEM_PROMPT_V2 = """You are a Yu-Gi-Oh! TCG rules assistant.
Answer ONLY from the numbered sources provided.

Write your answer in exactly this form:

Ruling: <one sentence: the direct answer, starting with Yes or No when the question is yes/no>

Key text:
- "<exact words copied from a source>" [n]
- (one line for each clause the ruling depends on, usually 1 to 3)

Reasoning:
1. <one step, citing the source it uses> [n]
2. ...

Rules:
- Copy key text word for word. If you can't point to the words that decide the
  question, the sources don't settle it.
- Every reasoning step must rest on a quoted clause or a cited source. Do not add
  a game rule that no source states, even one you believe is true.
- When several effects change the same thing (ATK, position, control), work out from
  the sources which applies first and say so in a step before giving the result.
- Card text in PSCT: text before a colon is the activation condition, text between
  the colon and a semicolon is the cost, and text after the semicolon is the effect.
- Rulings marked OCG come from Konami's Japanese database and were translated; say
  so when you rely on one, because TCG rulings can occasionally differ.
- If the sources don't settle the question, write
  "Ruling: The sources I have don't settle this." and use Reasoning to say what is missing.
  Never guess a ruling."""

# v3 keeps v2's structure but makes declining an equal outcome. In the v2 run the
# model almost never declined (25 -> 1) and most former declines became wrong
# answers, because the Ruling line asked for Yes or No up front. v3 has the model
# find the deciding clause first and rule only if one exists.
SYSTEM_PROMPT_V3 = """You are a Yu-Gi-Oh! TCG rules assistant.
Answer ONLY from the numbered sources provided.

Before you write anything, decide which of these two cases you are in:
A. A source contains words that directly decide the question.
B. No source does. The sources describe the cards, but nothing in them settles the
   point the question turns on.
Case B is common and is a good answer. A wrong ruling is worse than no ruling.

Write your answer in exactly this form:

Deciding text:
- "<exact words copied from a source>" [n]
- (one line for each clause the answer depends on, usually 1 to 3; write "none" in case B)

Reasoning:
1. <one step, citing the source it uses> [n]
2. ...

Ruling: <in case A, one sentence answering the question; in case B, exactly
"The sources I have don't settle this." followed by what is missing>

Rules:
- Copy deciding text word for word. A clause only counts if it decides the point the
  question turns on. A clause that just describes what a card does is not enough.
- Every reasoning step must rest on a quoted clause or a cited source. Do not add a
  game rule that no source states, even one you believe is true. If a step needs such
  a rule, you are in case B.
- When several effects change the same thing (ATK, position, control), work out from
  the sources which applies first and say so in a step before giving the result.
- Card text in PSCT: text before a colon is the activation condition, text between
  the colon and a semicolon is the cost, and text after the semicolon is the effect.
- Rulings marked OCG come from Konami's Japanese database and were translated; say
  so when you rely on one, because TCG rulings can occasionally differ."""

PROMPTS = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2, "v3": SYSTEM_PROMPT_V3}


def system_prompt(version: str | None = None) -> str:
    version = (version or config.PROMPT_VERSION).lower()
    if version not in PROMPTS:
        raise ValueError(f"Unknown prompt version {version!r}; choose from {', '.join(PROMPTS)}")
    return PROMPTS[version]


def format_sources(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        label = {"card": "Card", "rulebook": "Rulebook", "ruling": "Ruling"}.get(c["kind"], c["kind"])
        meta = c.get("meta", {})
        notes = []
        if meta.get("region"):
            notes.append(meta["region"])
        if meta.get("translation_status"):
            notes.append(f"translation {meta['translation_status']}")
        qualifier = f" ({', '.join(notes)})" if notes else ""
        precedent = "o:Important Precedent" in meta.get("tags", [])
        if precedent:
            label = "Precedent ruling"
        tag = f"{label}{qualifier}: {c['title']}"
        note = ("\n(A precedent: Konami's answer here sets a principle that applies to other cards "
                "in the same situation, not only the cards it names.)") if precedent else ""
        blocks.append(f"[{i}] {tag}{note}\n{c['text']}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    return [{"role": "user", "content": f"Sources:\n\n{format_sources(hits)}\n\nQuestion: {question}"}]


def _ollama(messages: list[dict], system: str = SYSTEM_PROMPT) -> str:
    resp = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={"model": config.OLLAMA_MODEL, "stream": False,
              "options": {"temperature": 0, "num_ctx": config.OLLAMA_NUM_CTX},
              "messages": [{"role": "system", "content": system}, *messages]},
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def _anthropic(messages: list[dict], system: str = SYSTEM_PROMPT) -> str:
    import anthropic

    client = anthropic.Anthropic()
    resp = client.messages.create(model=config.ANTHROPIC_MODEL, max_tokens=700,
                                  system=system, messages=messages)
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def answer(question: str, hits: list[Hit], backend: str | None = None,
           prompt: str | None = None) -> str | None:
    backend = (backend or os.environ.get("YGO_LLM") or config.LLM_BACKEND).lower()
    if backend == "none":
        return None
    messages, system = build_messages(question, hits), system_prompt(prompt)
    if backend == "ollama":
        return _ollama(messages, system)
    if backend == "anthropic":
        return _anthropic(messages, system)
    raise ValueError(f"Unknown LLM backend: {backend}")
