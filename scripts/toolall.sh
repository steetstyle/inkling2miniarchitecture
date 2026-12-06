#!/usr/bin/env bash
# Tool-call SFT on all tool data (apigen + ToolACE + Hermes + Glaive: data/sft/toolall), then the tool-call eval
# free and constrained, and chat samples. The argument-value loss weight is chosen from the arg-weight experiment:
# 3 if runs/nano-toolcall-argw beat runs/nano-toolcall on the constrained eval, else 1.
# Safe to re-run: resumes, skips finished steps.
#
#     bash scripts/toolall.sh [PID to wait for]

set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/nano-toolall
log() { echo "[$(date '+%a %H:%M')] $*" | tee -a runs/pipeline.log; }

if [ -n "${1:-}" ]; then
  log "toolall: waiting for PID $1"
  while kill -0 "$1" 2>/dev/null; do sleep 60; done
fi

if [ -f $OUT/arg_weight ]; then
  W=$(cat $OUT/arg_weight)
else
  W=$($PY -c "
import json
try:
    new = json.loads(open('runs/nano-toolcall-argw/eval_constrained_summary.json').read())['exact']
    old = json.loads(open('runs/nano-toolcall/eval_constrained_summary.json').read())['exact']
    print(3 if new >= old else 1)
except Exception:
    print(1)")
  mkdir -p $OUT && echo "$W" > $OUT/arg_weight
fi
log "toolall: arg weight $W"

if [ ! -f $OUT/final.pt ]; then
  extra=(); [ -f $OUT/last.pt ] && extra=(--resume)
  log "start $OUT"
  $PY train/sft.py --init runs/nano-sft/final.pt --data data/sft/toolall --out $OUT --epochs 2 --lr 1e-4 \
    --arg-weight "$W" ${extra[@]+"${extra[@]}"} 2>&1 | grep --line-buffered -v "^W11" | tee -a $OUT/train.log
  if [ "${PIPESTATUS[0]}" -ne 0 ] || [ ! -f $OUT/final.pt ]; then log "FAILED $OUT"; exit 1; fi
  log "done $OUT"
fi

for mode in none full; do
  sfx=$([ $mode = none ] && echo "" || echo "_constrained")
  [ -f $OUT/eval${sfx}_summary.json ] && continue
  log "start tool-call eval ($OUT, constrained=$mode)"
  if ! $PY train/toolcall_eval.py --ckpt $OUT/final.pt --n 1000 --constrained $mode --out $OUT/eval$sfx.jsonl \
      --show 0 2>&1 | grep --line-buffered -v "^W11" | tee $OUT/eval$sfx.log; then
    log "FAILED eval ($OUT, $mode)"; exit 1
  fi
  tail -1 $OUT/eval$sfx.log > $OUT/eval${sfx}_summary.json
  log "done tool-call eval ($OUT, constrained=$mode): $(cat $OUT/eval${sfx}_summary.json)"
done
$PY scripts/chat_samples.py $OUT/final.pt 2>&1 | grep -v "^W11" > $OUT/chat_samples.txt
log "toolall finished"
