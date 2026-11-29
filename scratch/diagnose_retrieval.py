"""Diagnose retrieval: does hybrid (BM25+dense) rank better than pure dense
(the baseline approach) on the sample questions? Compares top-6 sources per
mode per question."""
import json
import os
import importlib
from pathlib import Path

import scratch.pipeline_rag as p

qa = json.loads(Path("sample/sample_qa.json").read_text())
chunks, dense_emb, bm25, embedder = p._load_index("scratch/corpus")
print("chunks:", len(chunks))


import numpy as np


def rank_with(dense_w, bm25_w):
    """Rank all questions with the given channel weights, reusing the ALREADY-
    built index (no re-parse). dense_w/bm25_w: 1.0/0.0 = dense only, etc."""
    qembs = np.asarray(
        embedder.encode([q["question"] for q in qa], normalize_embeddings=True,
                        show_progress_bar=False), dtype=np.float32)
    out = []
    for qi, q in enumerate(qa):
        scores = np.zeros(len(chunks))
        if dense_w and dense_emb is not None:
            d = dense_emb @ qembs[qi]
            scores += dense_w * (d - d.min()) / (np.ptp(d) + 1e-9)
        if bm25_w and bm25 is not None:
            b = np.asarray(bm25.get_scores(q["question"].lower().split()))
            scores += bm25_w * (b - b.min()) / (np.ptp(b) + 1e-9)
        idx = np.argsort(-scores)[:6]
        out.append(sorted({chunks[i].split("\n")[0].strip("[]") for i in idx}))
    return out


dense = rank_with(1.0, 0.0)
hybrid = rank_with(0.5, 0.5)
bm = rank_with(0.0, 1.0)

for i, q in enumerate(qa):
    print(f"{q['id']:>2} {q['domain']:<6}")
    print(f"    dense : {dense[i][:3]}")
    print(f"    hybrid: {hybrid[i][:3]}")
    print(f"    bm25  : {bm[i][:3]}")
