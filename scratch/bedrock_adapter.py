"""Bedrock-backed generation adapter for the local harness.

The competition runs OLMo 3.1 32B on an H100 with plain transformers (no vLLM,
no internet). Locally we can't run a 32B, so the harness calls AWS Bedrock's
Qwen3-32B (on-demand) as a size-matched proxy to test the full pipeline
(retrieval -> prompt -> generation -> scored answer).

Retrieval/chunking/prompt logic lives in 03_submission/main.py (single source
of truth, imported via scratch.pipeline_rag). This module only supplies the
generation step via Bedrock. The submission itself stays transformers-based.

Auth: default AWS credential chain (env vars / ~/.aws/credentials).
Region: AWS_REGION (default us-east-1). Cost: billed per-token to Bedrock.
"""

import os

import boto3

import scratch.pipeline_rag as pipeline

REGION = os.environ.get("AWS_REGION", "us-east-1")
DEFAULT_MODEL = os.environ.get("BEDROCK_MODEL", "qwen.qwen3-32b-v1:0")
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "320"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0"))

_rt = boto3.client("bedrock-runtime", region_name=REGION)


class _ApproxTokenizer:
    """Approximate token counter for context packing only (~0.75 words/token for
    English technical text). Avoids downloading an HF tokenizer just to measure
    context length; the real submission uses the model's actual tokenizer."""

    def encode(self, text):
        return [0] * max(1, int(len(text.split()) / 0.75))


def answer(question: str, corpus_dir: str, model_id: str = DEFAULT_MODEL) -> str:
    # Retrieval runs locally via the shared pipeline (CPU embedder + BM25).
    chunks, dense_emb, bm25, embedder = pipeline._load_index(corpus_dir)
    context = pipeline._build_context(question, chunks, dense_emb, bm25, embedder,
                                      _ApproxTokenizer())

    resp = _rt.converse(
        modelId=model_id,
        system=[{"text": pipeline.SYSTEM_PROMPT}],
        messages=[{"role": "user", "content": [{"text": context + question}]}],
        inferenceConfig={"maxTokens": MAX_NEW_TOKENS, "temperature": TEMPERATURE},
    )
    return resp["output"]["message"]["content"][0]["text"].strip()
