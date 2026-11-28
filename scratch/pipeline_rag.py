"""Thin shim exposing the submission pipeline (03_submission/main.py) to the
local harness. Retrieval/chunking/prompt logic lives in main.py (single source
of truth); this module just re-exports it so the harness can drive it on CPU.

The harness calls answer(question, corpus_dir, model_id). For CPU-local testing
we do NOT load a real HF LLM here — use bedrock_adapter.py for end-to-end runs.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "03_submission"))

from main import (  # noqa: E402,F401
    answer, _build_context, _build_index, _load_index, _rank,
    SYSTEM_PROMPT, CHUNK_SIZE, CHUNK_OVERLAP, MAX_CONTEXT_TOKENS, TOP_K,
    DENSE_WEIGHT, USE_DENSE, USE_BM25, EMBED_MODEL_PATH,
)
