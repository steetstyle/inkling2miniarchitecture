#!/usr/bin/env bash
# Run the stages after pruning, in order: heal -> general SFT -> tool-call SFT -> tool-call eval -> 26B reference eval.
# Safe to re-run after any interruption: a stage with final.pt (or eval summary) is skipped, and a stage with
# last.pt continues from it with --resume.
#
#     bash scripts/pipeline.sh            (from the project folder)

set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
log() { echo "[$(date '+%a %H:%M')] $*" | tee -a runs/pipeline.log; }

# stage <out dir> <command...>: skip if done, add --resume if a checkpoint exists, stop the pipeline on failure
stage() {
  local out=$1; shift
  if [ -f "$out/final.pt" ]; then log "skip $out (final.pt exists)"; return 0; fi
  mkdir -p "$out"
  local extra=()
  if [ -f "$out/last.pt" ]; then extra=(--resume); log "resume $out"; else log "start $out"; fi
  "$@" ${extra[@]+"${extra[@]}"} 2>&1 | grep --line-buffered -v "^W11" | tee -a "$out/train.log"
  if [ "${PIPESTATUS[0]}" -ne 0 ] || [ ! -f "$out/final.pt" ]; then log "FAILED $out"; exit 1; fi
  log "done $out"
}

stage runs/nano-heal $PY train/distill.py --student runs/nano-pruned/pruned.pt --teacher runs/nano-midtrain/final.pt \
  --out runs/nano-heal --tokens 100e6

stage runs/nano-sft $PY train/sft.py --init runs/nano-heal/final.pt --data data/sft/smoltalk --out runs/nano-sft \
  --epochs 0.1

stage runs/nano-toolcall $PY train/sft.py --init runs/nano-sft/final.pt --data data/sft/toolcall \
  --out runs/nano-toolcall --epochs 2 --lr 1e-4

if [ ! -f runs/nano-toolcall/eval_summary.json ]; then
  log "start tool-call eval (nano)"
  if ! $PY train/toolcall_eval.py --ckpt runs/nano-toolcall/final.pt --n 1000 --out runs/nano-toolcall/eval.jsonl \
      2>&1 | grep --line-buffered -v "^W11" | tee runs/nano-toolcall/eval.log; then
    log "FAILED tool-call eval (nano)"; exit 1
  fi
  tail -1 runs/nano-toolcall/eval.log > runs/nano-toolcall/eval_summary.json
  log "done tool-call eval (nano): $(cat runs/nano-toolcall/eval_summary.json)"
fi

# Reference: the official 26B model on the first 200 of the same test examples (~53 GB in bf16; optional)
if [ ! -f runs/reference-26b/eval_summary.json ]; then
  mkdir -p runs/reference-26b
  log "start tool-call eval (official 26B)"
  if $PY train/toolcall_eval.py --ckpt weights/Inkling-2-Mini --n 200 --out runs/reference-26b/eval.jsonl \
      2>&1 | grep --line-buffered -v "^W11" | tee runs/reference-26b/eval.log; then
    tail -1 runs/reference-26b/eval.log > runs/reference-26b/eval_summary.json
    log "done tool-call eval (official 26B): $(cat runs/reference-26b/eval_summary.json)"
  else
    log "official 26B eval failed (optional, see runs/reference-26b/eval.log)"
  fi
fi

log "pipeline finished"
