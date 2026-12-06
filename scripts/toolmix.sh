#!/usr/bin/env bash
# Tool-call SFT again, with 25% general chat rows mixed in (data/sft/toolmix_*), so the model keeps chatting.
# Starts from the general-SFT model, then runs the tool-call eval and the chat samples.
# Safe to re-run: resumes from last.pt, skips finished steps.
#
#     bash scripts/toolmix.sh [PID to wait for]

set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/nano-toolmix
log() { echo "[$(date '+%a %H:%M')] $*" | tee -a runs/pipeline.log; }

if [ -n "${1:-}" ]; then  # wait for another GPU job to finish first
  log "toolmix: waiting for PID $1"
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi

mkdir -p $OUT
if [ ! -f $OUT/final.pt ]; then
  extra=(); [ -f $OUT/last.pt ] && extra=(--resume)
  log "start $OUT"
  $PY train/sft.py --init runs/nano-sft/final.pt --data data/sft/toolmix --out $OUT --epochs 1.5 --lr 1e-4 \
    ${extra[@]+"${extra[@]}"} 2>&1 | grep --line-buffered -v "^W11" | tee -a $OUT/train.log
  if [ "${PIPESTATUS[0]}" -ne 0 ] || [ ! -f $OUT/final.pt ]; then log "FAILED $OUT"; exit 1; fi
  log "done $OUT"
fi

if [ ! -f $OUT/eval_summary.json ]; then
  log "start tool-call eval (toolmix)"
  if ! $PY train/toolcall_eval.py --ckpt $OUT/final.pt --n 1000 --out $OUT/eval.jsonl \
      2>&1 | grep --line-buffered -v "^W11" | tee $OUT/eval.log; then
    log "FAILED tool-call eval (toolmix)"; exit 1
  fi
  tail -1 $OUT/eval.log > $OUT/eval_summary.json
  log "done tool-call eval (toolmix): $(cat $OUT/eval_summary.json)"
fi

$PY scripts/chat_samples.py $OUT/final.pt 2>&1 | grep -v "^W11" > $OUT/chat_samples.txt
log "toolmix finished"
