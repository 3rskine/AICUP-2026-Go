#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/aicup/t011"
mkdir -p logs models contract
STATUS="$HOME/aicup/t011/status.json"
LOG="$HOME/aicup/t011/logs/remote.log"
start_epoch=$(date +%s)
write_status() {
  local stage="$1" error="${2:-null}" elapsed
  elapsed=$(( ($(date +%s) - start_epoch) / 3600 ))
  printf '{"stage":"%s","epoch":0,"last_loss":null,"elapsed_h":%s,"eta_h":null,"error":%s}\n' \
    "$stage" "$elapsed" "$error" > "$STATUS"
}
fail() {
  local message="$1"
  printf '%s\n' "$message" | tee -a "$LOG"
  write_status FAILED "\"$message\""
  touch FAILED
  exit 1
}
write_status starting

# The exact official PyTorch checkpoint and digest must be verified before any GPU time is spent.
[[ -n "${KATAGO_CKPT_URL:-}" ]] || fail 'No verified official PyTorch checkpoint URL configured; stop before GPU run.'
[[ "${KATAGO_CKPT_SHA256:-}" =~ ^[a-fA-F0-9]{64}$ ]] || fail 'KATAGO_CKPT_SHA256 must be a verified 64-character SHA-256.'

write_status install_sklearn
python -m pip install scikit-learn >> "$LOG" 2>&1
write_status clone_katago
if [[ ! -d vendor/KataGo/.git ]]; then
  git clone --depth 1 --branch v1.15.0 https://github.com/lightvector/KataGo.git vendor/KataGo >> "$LOG" 2>&1
fi
write_status download_checkpoint
ckpt=models/b18c384nbt-humanv0.ckpt
curl -fL "$KATAGO_CKPT_URL" -o "$ckpt.part"
echo "$KATAGO_CKPT_SHA256  $ckpt.part" | sha256sum -c - || fail 'Checkpoint SHA-256 mismatch.'
mv "$ckpt.part" "$ckpt"
write_status train
python train_remote.py --checkpoint "$ckpt" --train-data prep/train_sub.jsonl.gz \
  --output-dir "$HOME/aicup/t011" 2>&1 | tee -a "$LOG"
write_status export
[[ -d contract ]] || fail 'Training did not export contract.'
python tools/check_contract.py contract 2>&1 | tee -a "$LOG"
write_status score
if [[ -f tools/score_t2_gpu.py ]]; then
  python tools/score_t2_gpu.py contract 2>&1 | tee -a "$LOG"
  python tools/score_t2_gpu.py --pool shared/t2_pool --add contract 2>&1 | tee -a "$LOG"
else
  fail 'GPU scorer is missing from the bundle; copy the approved score_t2_gpu.py before launch.'
fi
write_status DONE
touch DONE
