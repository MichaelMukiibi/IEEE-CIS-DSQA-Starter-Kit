"""Hybrid-RAG submission — IEEE-CIS Technical Challenge on Domain-Specific QA.

This module is the single source of truth for both the submission and local
iteration. It is written to run on CPU as well as GPU:
  * CPU  -> the local harness drives it with a generation shim (bedrock_adapter)
  * GPU  -> the Codabench eval env runs it with real OLMo 3.1 32B + flash-attn

Innovation over the 02_rag baseline:
  1. Hybrid retrieval: dense (MiniLM) + lexical (BM25) fused by normalized
     score. Dense retrieval misses exact technical terms ("Be-7", "ICS branch");
     BM25 misses paraphrases. Additive fusion over min-max-normalized scores
     captures both.
  2. Doc-aware chunking: every chunk carries its source filename, so retrieved
     fragments keep provenance (helps both the LLM judge and the expert Q score).
  3. Tunable context budget (default 6000 tokens) sized for the 1-hour budget;
     flash-attention-2 makes prefill cheap, but we cap context to keep total
     inference time low (the tiebreak).

Config is read from environment variables so the harness can sweep it without
code edits. All have sensible defaults.

Runtime notes for the eval environment:
  * No internet: MiniLM + Docling layout weights are bundled by build.sh.
  * Index is cached to a writable dir (default /tmp) so the corpus is parsed and
    embedded once across all answer() calls in a run.
"""

import os
import re
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # torch is present in the eval env; only optional locally
    torch = None

# ---- Config (env-overridable) ----------------------------------------------
SYSTEM_PROMPT = os.environ.get(
    "PROMPT_SYSTEM",
    "You are a scientific expert. Answer the question accurately and concisely. "
    "Lead with the direct answer, then give the supporting technical detail. "
    "Cite specific numbers with units, figure/table references, and physical "
    "mechanisms when the context provides them. If the context does not contain "
    "the answer, say so rather than guessing.",
)
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "320"))
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "150"))
MAX_CONTEXT_TOKENS = int(os.environ.get("MAX_CONTEXT_TOKENS", "6000"))
TOP_K = int(os.environ.get("TOP_K", "6"))
DENSE_WEIGHT = float(os.environ.get("DENSE_WEIGHT", "0.5"))
USE_DENSE = os.environ.get("USE_DENSE", "1") == "1"
USE_BM25 = os.environ.get("USE_BM25", "1") == "1"
EMBED_MODEL_PATH = os.environ.get(
    "EMBED_MODEL_PATH", str(Path(__file__).parent / "embed_model")
)
INDEX_CACHE = Path(os.environ.get("INDEX_CACHE", "/tmp/dsqa_index.npz"))

_cache = {}


# ---- Chunking ---------------------------------------------------------------
def _chunk_markdown(text: str, source: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Paragraph-aware chunks, each prefixed with its source filename so the
    retrieved fragment keeps provenance."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > chunk_size:
            chunks.append(f"[{source}]\n{current}")
            current = current[-overlap:] + "\n\n" + para if overlap else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(f"[{source}]\n{current}")
    return chunks


# ---- Index ------------------------------------------------------------------
def _build_index(corpus_dir: str):
    """Parse + chunk + embed every PDF. Runs once; result cached to INDEX_CACHE."""
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions(
        artifacts_path=str(Path(__file__).parent / "docling_models"),
        do_ocr=False,              # corpus is born-digital text, not scans
        do_table_structure=False,  # avoids needing cv2/libGL in the eval image
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )

    embedder = SentenceTransformer(EMBED_MODEL_PATH, device="cpu") if USE_DENSE else None
    all_chunks = []
    pdfs = sorted(Path(corpus_dir).glob("*.pdf"))
    for pdf_path in pdfs:
        try:
            text = converter.convert(str(pdf_path)).document.export_to_markdown()
        except Exception as e:
            print(f"[rag] skipping {pdf_path.name}: {e}")
            continue
        all_chunks.extend(_chunk_markdown(text, pdf_path.name))

    print(f"[rag] {len(pdfs)} PDFs -> {len(all_chunks)} chunks")
    dense_emb = None
    if embedder:
        dense_emb = np.asarray(
            embedder.encode(all_chunks, normalize_embeddings=True,
                            show_progress_bar=False, batch_size=64),
            dtype=np.float32,
        )
    tokenized = [c.lower().split() for c in all_chunks]
    bm25 = BM25Okapi(tokenized) if USE_BM25 else None

    try:
        INDEX_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            INDEX_CACHE,
            chunks=np.array(all_chunks, dtype=object),
            dense_emb=dense_emb if dense_emb is not None else np.array([]),
            tokenized=np.array(tokenized, dtype=object),
        )
    except Exception as e:
        print(f"[rag] index cache write failed (ok): {e}")
    return all_chunks, dense_emb, bm25, embedder


def _load_index(corpus_dir: str):
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    if INDEX_CACHE.exists():
        try:
            data = np.load(INDEX_CACHE, allow_pickle=True)
            all_chunks = data["chunks"].tolist()
            dense_emb = data["dense_emb"]
            dense_emb = dense_emb if dense_emb.size else None
            tokenized = data["tokenized"].tolist()
            bm25 = BM25Okapi(tokenized) if USE_BM25 else None
            embedder = SentenceTransformer(EMBED_MODEL_PATH, device="cpu") if USE_DENSE else None
            print(f"[rag] loaded cached index: {len(all_chunks)} chunks")
            return all_chunks, dense_emb, bm25, embedder
        except Exception as e:
            print(f"[rag] index cache read failed (rebuilding): {e}")
    return _build_index(corpus_dir)


def _load_index_only(corpus_dir: str):
    """Load/build just the retrieval index (no LLM). Used by local harness."""
    return _load_index(corpus_dir)


def _load(model_id: str, corpus_dir: str):
    """Load index + LLM for the real eval (GPU). Cached across answer() calls."""
    if model_id not in _cache:
        chunks, dense_emb, bm25, embedder = _load_index(corpus_dir)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda",
            attn_implementation="flash_attention_2",
        )
        model.eval()
        _cache[model_id] = (tokenizer, model, chunks, dense_emb, bm25, embedder)
    return _cache[model_id]


# ---- Retrieval ----------------------------------------------------------------
def _rank(question, chunks, dense_emb, bm25, embedder, top_k=TOP_K):
    n = len(chunks)
    scores = np.zeros(n)
    if USE_DENSE and dense_emb is not None and embedder is not None:
        q = embedder.encode([question], normalize_embeddings=True,
                            show_progress_bar=False)[0]
        d = dense_emb @ q
        scores += DENSE_WEIGHT * (d - d.min()) / (np.ptp(d) + 1e-9)
    if USE_BM25 and bm25 is not None:
        b = np.asarray(bm25.get_scores(question.lower().split()))
        scores += (1 - DENSE_WEIGHT) * (b - b.min()) / (np.ptp(b) + 1e-9)
    return np.argsort(-scores)[:top_k]


def _build_context(question, chunks, dense_emb, bm25, embedder, tokenizer,
                   max_tokens=MAX_CONTEXT_TOKENS):
    if not chunks:
        return ""
    order = _rank(question, chunks, dense_emb, bm25, embedder)
    selected, used = [], 0
    for i in order:
        n = len(tokenizer.encode(chunks[i]))
        if used + n > max_tokens:
            if not selected and n > 0:
                selected.append(chunks[i][: int(len(chunks[i]) * max_tokens / n)])
            break
        selected.append(chunks[i])
        used += n
    if not selected:
        return ""
    body = "\n\n".join(f"[Fragment {i}]\n{c}" for i, c in enumerate(selected, 1))
    return f"Context retrieved from the corpus:\n\n{body}\n\n---\n\n"


# ---- Answer (real submission path: loads a local HF model) -------------------
def answer(question: str, corpus_dir: str, model_id: str) -> str:
    tokenizer, model, chunks, dense_emb, bm25, embedder = _load(model_id, corpus_dir)
    context = _build_context(question, chunks, dense_emb, bm25, embedder, tokenizer)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": context + question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    input_len = inputs["input_ids"].shape[-1]
    return tokenizer.decode(output[0][input_len:], skip_special_tokens=True).strip()
