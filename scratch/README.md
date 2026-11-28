# Scratch — local iteration area

Everything in `scratch/` is dev-only: it is **not** part of any submission and is
git-ignored. Use it to iterate on retrieval and answer shaping locally against
the 25 sample QAs before spending a Codabench submission.

## Layout

- `corpus/` — place proxy PDFs here (e.g. downloaded from `sample/sites.txt`,
  or any relevant arXiv / IFMIF-DONES papers). Ignored by git.
- `logs/` — experiment logs and eval results. Ignored by git.
- `venv/` — optional extra venv. Ignored by git.

## Harness

Run from the repo root with the local venv:

```powershell
.\.venv\Scripts\python.exe -m scratch.evaluate <pipeline_module> [--limit N]
```

where `<pipeline_module>` is a Python module path under `scratch/` exposing an
`answer(question, corpus_dir, model_id) -> str` function, e.g.:

```powershell
.\.venv\Scripts\python.exe -m scratch.evaluate scratch.pipeline_rag --limit 5
```

The harness loads `sample/sample_qa.json`, runs the pipeline on each question,
and reports per-domain ROUGE-L + BERTScore against the reference answers. These
metrics are only a *local proxy* — the real scoring is an LLM-as-judge.
