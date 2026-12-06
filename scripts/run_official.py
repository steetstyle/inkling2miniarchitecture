"""Run the official Inkling 2 Mini weights through our implementation.

    python scripts/run_official.py [--max-new 200] [--effort 0.1] [--save-logits out.pt]
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.generate import generate  # noqa: E402
from inkling.load_original import load_original  # noqa: E402

PROMPTS = [
    "What is the capital of Australia? Answer in one word.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "If I have 3 apples and buy 5 more, then eat 2, how many do I have?",
    "Explain in one sentence why the sky is blue.",
    "Translate 'good morning' into French and Spanish.",
]

ap = argparse.ArgumentParser()
ap.add_argument("--path", default="weights/Inkling-2-Mini")
ap.add_argument("--max-new", type=int, default=200)
ap.add_argument("--effort", type=float, default=0.1, help="reasoning_effort for the chat template, 0.0-0.99")
ap.add_argument("--save-logits", default=None, help="save prefill logits of a fixed text for cross-checking")
args = ap.parse_args()

dev = "mps" if torch.backends.mps.is_available() else "cpu"
t0 = time.time()
model = load_original(args.path, vision=False).lm.eval()
print(f"loaded in {time.time() - t0:.0f}s; moving to {dev}", flush=True)
model.to(dev)
tok = AutoTokenizer.from_pretrained(args.path)

if args.save_logits:
    ids = tok("The quick brown fox jumps over the lazy dog. Paris is the capital of", return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids.to(dev)).float().cpu()
    torch.save({"ids": ids, "logits": logits}, args.save_logits)
    print("saved", args.save_logits, "next token:", repr(tok.decode(logits[0, -1].argmax())))

for p in PROMPTS:
    ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                  return_tensors="pt", reasoning_effort=args.effort)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    t0 = time.time()
    out = generate(model, ids.to(dev), max_new_tokens=args.max_new, eos_token_id=model.cfg.eos_token_id)
    dt = time.time() - t0
    print(f"\n=== {p}\n{tok.decode(out, skip_special_tokens=False)}\n--- {len(out)} tokens, {len(out) / dt:.1f} tok/s",
          flush=True)
