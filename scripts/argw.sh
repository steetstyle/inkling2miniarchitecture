#!/usr/bin/env bash
# Tool-call SFT with 3x loss weight on argument-value tokens (train/argflag_data.py), same recipe as nano-toolcall
# otherwise, then the tool-call eval free and constrained. Safe to re-run: resumes, skips finished steps.
#
#     bash scripts/argw.sh

set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=runs/nano-toolcall-argw
log() { echo "[$(date '+%a %H:%M')] $*" | tee -a runs/pipeline.log; }

[ -f data/sft/toolcall_train_argflag.npy ] || $PY train/argflag_data.py data/sft/toolcall
mkdir -p $OUT
if [ ! -f $OUT/final.pt ]; then
  extra=(); [ -f $OUT/last.pt ] && extra=(--resume)
  log "start $OUT"
  $PY train/sft.py --init runs/nano-sft/final.pt --data data/sft/toolcall --out $OUT --epochs 2 --lr 1e-4 \
    --arg-weight 3 ${extra[@]+"${extra[@]}"} 2>&1 | grep --line-buffered -v "^W11" | tee -a $OUT/train.log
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
log "argw finished"
