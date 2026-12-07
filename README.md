# Yu-Gi-Oh! Rules Assistant

A retrieval-augmented (RAG) assistant that answers Yu-Gi-Oh! rules questions from official card text, the official rulebook and official rulings, citing every source it uses. Retrieval and answers are both **measured** on a hand-written evaluation set rather than eyeballed.

```
 YGOPRODeck API (all cards) ──────┐                                      ┌─ card names in the question ──▶ rulings linked to those cards
 Konami rulebook PDF ─────────────┼─▶ structure-aware chunks ─▶ index ───┼─ BM25 keyword search ─┐
 Official rulings (OCG FAQ, Q&A) ─┘   (card / section / ruling) (FAISS)  └─ dense search ────────┴─ RRF ─▶ [re-rank] ─▶ rulebook slots ─▶ LLM answer with [citations]
```

**Status:** Weeks 1–2 of 3: ingest, PSCT parsing, official rulings, hybrid retrieval with linked rulings and optional re-ranking, cited answers, retrieval and answer evaluation. Next: web app.

## Quickstart

Requires Python 3.10–3.12.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m ygo_rag.rulings --from-eval   # official rulings for every card in the eval set (cached; ~1 request/second)
python -m ygo_rag.index           # downloads cards + rulebook once, then builds the index (a few minutes on CPU)
python -m ygo_rag.ask --sources-only "Which cards can be activated during the Damage Step?"
python -m ygo_rag.evaluate        # retrieval metrics on eval/questions.jsonl
```

To get written answers, pick one model:

- **Free and local:** install [Ollama](https://ollama.com), run `ollama pull llama3.1:8b`, then `python -m ygo_rag.ask "your question"`.
- **Claude API:** set `YGO_LLM=anthropic` and `ANTHROPIC_API_KEY`, then ask the same way.

Useful checks:

```bash
python -m ygo_rag.chunks --inspect-rulebook          # every detected rulebook section and its size
python -m ygo_rag.chunks --card "Effect Veiler"      # one card's chunk and its parsed effects
```

## How it works

| Step | What it does | Why |
| --- | --- | --- |
| Ingest | One request for every card (YGOPRODeck, `misc=yes` for Konami IDs) and the official rulebook PDF, stored locally | YGOPRODeck asks users to cache rather than re-query; local files make builds reproducible |
| Card chunks | One chunk per card: stats line + full text | A card is the natural unit; splitting one would separate a cost from its effect |
| PSCT parsing | Each effect split into **activation condition** (before `:`), **cost** (between `:` and `;`) and **resolution** (after `;`), plus Quick Effect / targeting flags | Many rules questions are really PSCT questions ("is discarding a cost?") |
| Rulebook chunks | Sections found from layout signals calibrated on the v10 PDF (chapters that recur in the contents, shadow-printed section banners, bold subheadings), kept as paths like `Battles and Chains > SPELL SPEED > Spell Speed 2`; sentence fragments, diagram labels and URLs rejected; ligatures fixed; long sections split into overlapping windows | Retrieval returns a whole rule with its context, and citations name the section |
| Rulings | Konami's OCG FAQ notes and Q&A rulings with English translations, from [db.ygoresources.com](https://db.ygoresources.com/about/api). Fetched only for chosen cards, cached, refreshed via the revision manifest; `<<id>>` card references resolved to names; each tagged OCG with its translation status | Rulings settle interactions that card text alone doesn't; OCG and TCG can differ, so the answer says which it relied on |
| Card-name detection | Names in the question (full names, fuzzy-matched quotes, unambiguous nicknames like "Ash Blossom") are always retrieved first | Embeddings are weak at exact names; a question about a card must see that card |
| Linked rulings | Rulings involving the named cards are pulled in directly, those involving the most named cards first | A ruling about Ash Blossom *and* Branded Fusion is usually the exact answer |
| Hybrid search | BM25 + dense embeddings merged with reciprocal rank fusion | Keywords catch exact terms ("Damage Step"); embeddings catch paraphrases |
| Re-ranking (optional) | A cross-encoder reads the question with each of the top 30 candidates and re-orders them; off by default until the evaluation shows it helps | More precise than comparing embeddings, but too slow for the whole index |
| Rulebook slots | The two best rulebook sections always reach the model | Named cards and look-alikes can't crowd out the rule that settles an interaction |
| Answer | Temperature-0 prompt: answer only from numbered sources, cite each claim, flag OCG rulings, say so when the sources don't settle it | Grounded, checkable answers; refusals instead of guessed rulings |

## Evaluation

`eval/questions.jsonl` holds hand-written questions across four categories (card lookup, card interaction, game mechanic, unanswerable), each with the sources that should be retrieved (cards, rulebook sections, specific rulings, or `any_of` alternatives) and the correct ruling in the author's words.

**Retrieval** (`python -m ygo_rag.evaluate`, add `--rerank` for the re-ranking row) compares each technique added on top of the last. First run, 11 questions:

| Config | hit@1 | hit@5 | recall@5 | MRR |
| --- | --- | --- | --- | --- |
| BM25 only | 0.545 | 0.818 | 0.742 | 0.659 |
| Dense only | 0.727 | 1.000 | 0.939 | 0.821 |
| Hybrid | 0.545 | 1.000 | 0.939 | 0.730 |
| Hybrid + card names | 0.909 | 1.000 | 0.970 | 0.927 |

The headline metric is **recall@5**: whether the gold sources are among what the model actually reads. Rank metrics (hit@1, MRR) are secondary, since named cards are deliberately placed first and a ruling at rank 3 still reaches the model.

**Answers** (`python -m ygo_rag.answer_eval`) generate an answer for every question with a written gold answer, check that citations point at real sources and include a gold source, and have an LLM judge grade each answer against the gold answer (correct / partially correct / incorrect / declined; declining is the right outcome for unanswerable questions). The judge is only trusted after checking it against hand grading: fill in `your_verdict` in the generated CSV and run `--agreement` for raw agreement and Cohen's kappa.

Target: 100–150 questions. With 11, one question moves every score by about 9 points.

### Eval cases from official precedents

db.ygoresources.com tags about 180 Q&As as "Important Precedent". This drafts eval cases from them:

```bash
python -m ygo_rag.precedents            # writes eval/candidates_precedent.jsonl ("review": "todo" on every row)
python -m ygo_rag.index --offline       # rebuild so the precedents are searchable
python -m ygo_rag.evaluate --questions eval/candidates_precedent.jsonl
```

Each question excludes its own precedent, and any precedent sharing most of its cards, at
search time. The other precedents stay searchable: the retriever gives up to 2 slots to
precedents found with card names masked, so a ruling about different cards in the same
situation can settle the question. `python -m ygo_rag.index --holdout-global` restores the
old setup, with every eval Q&A left out. These are OCG rulings: review each answer before
moving a row into `questions.jsonl`.

Two answer prompts are kept side by side so changes can be measured on the same questions:
`--prompt v1` (the baseline) and `--prompt v2`, which requires a one-line ruling, the exact
clauses it rests on, and numbered reasoning steps. The judge always uses the same prompt,
so scores stay comparable. For v2 the eval also reports how many quoted clauses appear
word for word in the source they cite.

## Tests

`pytest` runs offline in under a second: invented cards and rulings in the exact YGOPRODeck and db.ygoresources.com formats (no real card or ruling text in the repo), a generated rulebook PDF modeled on the real one's layout, a hashing embedder in place of the model, and stub re-ranker, answer model and judge. CI runs lint and tests on every push.

## Roadmap

- [x] **Week 1:** ingest, PSCT parsing, structure-aware chunks, hybrid retrieval with name detection, cited answers (Ollama or Claude), retrieval evaluation + ablation
- [x] **Week 2:** official rulings (OCG-tagged, cached, linked to named cards), cross-encoder re-ranking, answer evaluation with an LLM judge checked against hand grading
- [ ] 100+ question evaluation set (in progress)
- [ ] **Week 3:** FastAPI endpoint + Streamlit UI in Docker, deployed to Hugging Face Spaces; query logging and feedback

## Data sources

Card data from the [YGOPRODeck API](https://ygoprodeck.com/api-guide/); rules from Konami's official rulebook; rulings and translations from [db.ygoresources.com](https://db.ygoresources.com/), fetched sparingly and cached as its maintainers ask. Yu-Gi-Oh! and its card text are © Konami. This is a non-commercial fan project; downloaded data is not redistributed in this repository.
