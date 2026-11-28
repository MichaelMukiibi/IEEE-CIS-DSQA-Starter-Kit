#!/bin/bash
# Builds 03_submission.zip, ready to upload to Codabench.
#
# Bundles the two model weights the evaluation environment does not pre-download
# (Docling layout model + MiniLM embedder), since there is no internet there.
# Needs `docling-tools` and `sentence-transformers` available (see
# requirements-participant.txt for pinned versions), plus `zip`.
set -euo pipefail
cd "$(dirname "$0")"

echo "-> downloading Docling layout model"
rm -rf docling_models
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 docling-tools models download layout -o ./docling_models

echo "-> downloading MiniLM embedder"
rm -rf embed_model
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python3 -c "
from sentence_transformers import SentenceTransformer
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('embed_model')
"

rm -f ../03_submission.zip
zip -q -r ../03_submission.zip main.py docling_models embed_model -x '__pycache__/*' '*.pyc'

echo "-> zip size:"
du -h ../03_submission.zip
echo "-> ../03_submission.zip"
