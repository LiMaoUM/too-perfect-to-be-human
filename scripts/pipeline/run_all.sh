#!/usr/bin/env bash
# End-to-end reproduction of the first pipeline steps (needs the access-restricted human corpus). Picks the freest GPU for the heavy steps. Local-only.
set -euo pipefail
cd "$(dirname "$0")/../.."

freest_gpu() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
  | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' '; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "== 1. build human corpus =="
uv run scripts/pipeline/01_build_corpus.py --data "${SURVEY_DATA:?set SURVEY_DATA to the folder with the access-restricted survey files}" --out data/human_corpus.parquet --languages en

echo "== 2. generate LLM pairs (recent local pool) =="
CUDA_VISIBLE_DEVICES=$(freest_gpu) uv run --extra gen scripts/pipeline/02_generate_pairs.py \
  --human data/human_corpus.parquet --out data/paired_corpus.parquet \
  --config configs/generators.yaml --per-item-cap 120

echo "== 3. defender LOGO eval + bake-off =="
uv run scripts/pipeline/03_train_defender.py --paired data/paired_corpus.parquet --backends stylometric tfidf

echo "== 4. core analysis tables =="
uv run scripts/pipeline/06_analyze.py --paired data/paired_corpus.parquet --out results --edges 20,40

echo "== 5. one adversarial GRPO round (offender vs defender) =="
CUDA_VISIBLE_DEVICES=$(freest_gpu) uv run --extra offender scripts/pipeline/08_adversarial_round.py \
  --paired data/paired_corpus.parquet --steps 120 --held-out-detector stylometric

echo "DONE"
