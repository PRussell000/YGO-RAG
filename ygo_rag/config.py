"""Paths and settings. Override with environment variables.

    YGO_DATA_DIR      downloaded source data (default ./data)
    YGO_INDEX_DIR     built search index (default ./index)
    YGO_EMBED_MODEL   sentence-transformers model (default BAAI/bge-small-en-v1.5)
    YGO_RERANK_MODEL  cross-encoder for re-ranking (default cross-encoder/ms-marco-MiniLM-L-6-v2)
    YGO_LLM           "ollama" (default, free, local) or "anthropic"
    OLLAMA_MODEL      default llama3.1:8b
    OLLAMA_URL        default http://localhost:11434
    OLLAMA_NUM_CTX    default 8192 (context window sent to Ollama)
    YGO_PROMPT        answer prompt version: v1 (default) | v2 | v3
    ANTHROPIC_MODEL   default claude-haiku-5-5 (needs ANTHROPIC_API_KEY)
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("YGO_DATA_DIR", PROJECT_ROOT / "data"))
INDEX_DIR = Path(os.environ.get("YGO_INDEX_DIR", PROJECT_ROOT / "index"))

CARDS_RAW = DATA_DIR / "cards" / "cardinfo.json"
RULEBOOK_PDF = DATA_DIR / "rulebook" / "rulebook.pdf"

YGOPRODECK_URL = "https://db.ygoprodeck.com/api/v7/cardinfo.php"
RULEBOOK_URL = "https://img.yugioh-card.com/en/downloads/rulebook/SD_RuleBook_EN_10.pdf"

EMBED_MODEL = os.environ.get("YGO_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("YGO_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

LLM_BACKEND = os.environ.get("YGO_LLM", "ollama")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
# Ollama truncates prompts longer than its context window without an error, cutting
# off the system prompt and the first sources. 8192 fits 6 sources with room to spare.
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
# Answer prompt version (see generate.PROMPTS). v1 is the one the baselines used.
PROMPT_VERSION = os.environ.get("YGO_PROMPT", "v1")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")

USER_AGENT = "ygo-rules-assistant/0.1 (portfolio project; caches all data locally)"
