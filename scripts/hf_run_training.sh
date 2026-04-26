#!/usr/bin/env bash
# Run full SFT → GRPO → eval on a Hugging Face GPU Space, then keep the
# Space alive with a tiny HTTP server (HF requires a listening process).
#
# Set these in the Space **Secrets** (not plain env vars for tokens):
#   HF_TOKEN          — write token for `huggingface-cli login`
#
# Optional **Variables**:
#   HF_MODEL_REPO     — e.g. "YourUsername/salespath-grpo" (upload adapters after GRPO)
#   HF_UPLOAD_SFT     — set to "1" to also upload ./sft_checkpoint
#   SFT_CHECKPOINT    — default ./sft_checkpoint
#   OUTPUT_DIR        — default ./grpo_checkpoint (must match train_grpo.py)
#
set -euo pipefail
cd /app

export PORT="${PORT:-7860}"
export SFT_CHECKPOINT="${SFT_CHECKPOINT:-./sft_checkpoint}"
export OUTPUT_DIR="${OUTPUT_DIR:-./grpo_checkpoint}"

if [[ -n "${HF_TOKEN:-}" ]]; then
  huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential
fi

echo "=== 1/3 SFT ==="
python training/train_sft.py

echo "=== 2/3 GRPO ==="
python training/train_grpo.py

echo "=== 3/3 Eval ==="
python training/eval_baseline_vs_trained.py \
  --base "$SFT_CHECKPOINT" \
  --trained "$OUTPUT_DIR" \
  --episodes-per-level "${EVAL_EPISODES_PER_LEVEL:-4}"

if [[ -n "${HF_MODEL_REPO:-}" && -n "${HF_TOKEN:-}" ]]; then
  echo "=== Upload GRPO adapters to $HF_MODEL_REPO ==="
  huggingface-cli upload "$HF_MODEL_REPO" "$OUTPUT_DIR" . --repo-type model || true
fi

if [[ "${HF_UPLOAD_SFT:-0}" == "1" && -n "${HF_TOKEN:-}" && -n "${HF_SFT_REPO:-}" ]]; then
  echo "=== Upload SFT adapters to $HF_SFT_REPO ==="
  huggingface-cli upload "$HF_SFT_REPO" "$SFT_CHECKPOINT" . --repo-type model || true
fi

echo "=== Starting keepalive server on port $PORT ==="
exec uvicorn training.hf_keepalive_app:app --host 0.0.0.0 --port "$PORT"
