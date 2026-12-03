#!/usr/bin/env bash
# R2: independent multilingual co-evolution trajectories for a valid frontier CI
# + cross-family generality. Reproduces the k20 protocol (steps=300, group=8,
# kl-beta=0.3, ensemble XLM-R+stylo+tfidf, reward gamma/delta/zeta/beta) with a
# parameterized offender family, seed, round count, and pinned GPU. Local-only.
#
# Usage: r2_coevolve.sh <GPU> <OFFENDER_HF_ID> <SEED> <ROUNDS> <OUT_DIR> [extra args...]
set -euo pipefail
cd "$(dirname "$0")/../.."

GPU="$1"; OFFENDER="$2"; SEED="$3"; ROUNDS="$4"; OUT="$5"; shift 5

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

echo "[r2] GPU=$GPU offender=$OFFENDER seed=$SEED rounds=$ROUNDS out=$OUT"
uv run --extra offender scripts/pipeline/10_coevolve.py \
  --paired data/paired_multi.parquet \
  --offender "$OFFENDER" \
  --defender-backbone xlm-roberta-base \
  --ensemble --held-out-detector stylometric \
  --rounds "$ROUNDS" --steps 300 --batch-prompts 1 --kl-beta 0.3 \
  --gamma "${GAMMA:?set GAMMA, DELTA and ZETA: the guard weights are withheld}" --delta "$DELTA" --zeta "$ZETA" --beta 0.1 \
  --n-train 1500 --n-eval 300 \
  --seed "$SEED" --out "$OUT" "$@"
