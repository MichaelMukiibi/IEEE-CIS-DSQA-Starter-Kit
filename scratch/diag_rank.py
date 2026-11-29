"""Compare retrieval ranking modes on the SAME cached index (no re-parse).
Tells us whether hybrid (BM25+dense) ranks differently than pure dense."""
import json
import numpy as np
from pathlib import Path

import scratch.pipeline_rag as p

qa = json.loads(Path("sample/sample_qa.json").read_text())
chunks, dense_emb, bm25, embedder = p._load_index("scratch/corpus")
print("index chunks:", len(chunks))

qembs = np.asarray(
    embedder.encode([q["question"] for q in qa], normalize_embeddings=True,
                    show_progress_bar=False), dtype=np.float32)


def rank_with(dw, bw):
    out = []
    for qi, q in enumerate(qa):
        s = np.zeros(len(chunks))
        if dw and dense_emb is not None:
            d = dense_emb @ qembs[qi]
            s += dw * (d - d.min()) / (np.ptp(d) + 1e-9)
        if bw and bm25 is not None:
            b = np.asarray(bm25.get_scores(q["question"].lower().split()))
            s += bw * (b - b.min()) / (np.ptp(b) + 1e-9)
        idx = np.argsort(-s)[:6]
        out.append(sorted({chunks[i].split("\n")[0].strip("[]") for i in idx}))
    return out


dense = rank_with(1.0, 0.0)
hybrid = rank_with(0.5, 0.5)
bm = rank_with(0.0, 1.0)
for i, q in enumerate(qa):
    print(f"{q['id']:>2} {q['domain']:<6} dense={dense[i][:2]} hybrid={hybrid[i][:2]} bm25={bm[i][:2]}")
