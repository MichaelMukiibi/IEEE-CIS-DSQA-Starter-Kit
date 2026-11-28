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


def _score(results):
    import evaluate
    preds = [r["prediction"] for r in results]
    refs = [r["reference"] for r in results]
    rouge = evaluate.load("rouge").compute(predictions=preds, references=refs)
    bert = evaluate.load("bertscore").compute(predictions=preds, references=refs)
    n = len(results)
    return {
        "rougeL": rouge["rougeL"],
        "bertscore_f1": sum(bert["f1"]) / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pipeline", help="module path exposing answer()")
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=None,
                    help="generation model id (default: pipeline's own, e.g. Bedrock model)")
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

    scores = _score(results)
    by_domain = {}
    for r in results:
        by_domain.setdefault(r["domain"], []).append(r)
    print("\n=== Scores (local proxy only — real scoring is LLM-as-judge) ===")
    for d, rs in by_domain.items():
        s = _score(rs)
        print(f"  {d:<10} rougeL={s['rougeL']:.3f}  bertF1={s['bertscore_f1']:.3f}  (n={len(rs)})")
    s = _score(results)
    print(f"  {'ALL':<10} rougeL={s['rougeL']:.3f}  bertF1={s['bertscore_f1']:.3f}  (n={len(results)})")

    out = ROOT / "scratch" / "logs" / f"eval_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"scores": scores, "results": results}, indent=2))
    print(f"\nlog -> {out}")


if __name__ == "__main__":
    main()
