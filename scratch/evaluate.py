"""Local evaluation harness. See scratch/README.md for usage."""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_QA = ROOT / "sample" / "sample_qa.json"
DEFAULT_CORPUS = ROOT / "scratch" / "corpus"
# CPU-friendly stand-in for the real OLMo 3.1 32B; only used for local testing
# of the plumbing. The real eval uses OLMo 3.1 32B on H100.
LOCAL_MODEL_ID = "hf-internal-testing/tiny-random-gpt2"


def _score(results, use_bert=False):
    """ROUGE-L (+ optional BERTScore). LOCAL PROXIES only — the real scoring is an
    LLM-as-judge. BERTScore downloads roberta-large (~350MB) on first use, so it's
    off by default; enable with --bert."""
    from rouge_score import rouge_scorer

    preds = [r["prediction"] for r in results]
    refs = [r["reference"] for r in results]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_vals = [scorer.score(ref, pred)["rougeL"].fmeasure for pred, ref in zip(preds, refs)]
    out = {"rougeL": sum(rouge_vals) / len(rouge_vals)}

    if use_bert:
        from bert_score import score as bert_score
        _, _, f1 = bert_score(preds, refs, lang="en", verbose=False)
        out["bertscore_f1"] = float(f1.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pipeline", help="module path exposing answer()")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=None,
                    help="generation model id (default: pipeline's own, e.g. Bedrock model)")
    ap.add_argument("--bert", action="store_true",
                    help="also compute BERTScore (downloads roberta-large once)")
    args = ap.parse_args()

    qa = json.loads(SAMPLE_QA.read_text())
    if args.limit:
        qa = qa[: args.limit]
    if not Path(args.corpus).is_dir():
        sys.exit(f"corpus dir not found: {args.corpus}\n"
                 f"put proxy PDFs there first (see scratch/README.md)")

    pipe = importlib.import_module(args.pipeline)
    model = args.model or getattr(pipe, "DEFAULT_MODEL", LOCAL_MODEL_ID)
    print(f"pipeline={args.pipeline}  model={model}  corpus={args.corpus}")
    results = []
    for item in qa:
        t0 = time.time()
        pred = pipe.answer(item["question"], args.corpus, model)
        results.append({
            "id": item["id"], "domain": item["domain"],
            "question": item["question"], "prediction": pred,
            "reference": item["answer"], "seconds": round(time.time() - t0, 1),
        })
        print(f"[{item['id']:>2}] {results[-1]['seconds']:>5}s  {item['question'][:60]}")

    def fmt(s):
        line = f"rougeL={s['rougeL']:.3f}"
        if "bertscore_f1" in s:
            line += f"  bertF1={s['bertscore_f1']:.3f}"
        return line

    scores = _score(results, args.bert)
    by_domain = {}
    for r in results:
        by_domain.setdefault(r["domain"], []).append(r)
    print("\n=== Scores (local proxy only — real scoring is LLM-as-judge) ===")
    for d, rs in by_domain.items():
        s = _score(rs, args.bert)
        print(f"  {d:<10} {fmt(s)}  (n={len(rs)})")
    s = _score(results, args.bert)
    print(f"  {'ALL':<10} {fmt(s)}  (n={len(results)})")

    out = ROOT / "scratch" / "logs" / f"eval_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scores": scores, "results": results}, indent=2))
    print(f"\nlog -> {out}")


if __name__ == "__main__":
    main()
