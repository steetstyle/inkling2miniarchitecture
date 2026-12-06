"""Measure training throughput (forward + backward + AdamW step) of a config on this machine.

    python train/bench.py configs/nano.json --batch 8 --seq 2048
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.config import InklingConfig  # noqa: E402
from inkling.model import Inkling  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--seq", type=int, default=2048)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--no-ckpt", action="store_true")
ap.add_argument("--compile", action="store_true")
args = ap.parse_args()

dev = "mps"
cfg = InklingConfig.from_file(args.config)
model = Inkling(cfg)
model.init_weights()
model.to(dev).train()
model.grad_checkpoint = not args.no_ckpt
if args.compile:
    for layer in model.layers:
        layer.compile(dynamic=True)
n = model.num_params()
print(f"params total {n['total'] / 1e6:.0f}M | active (no embed, 1 pass) {n['active_no_embed'] / 1e6:.0f}M")
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=False)
ids = torch.randint(0, cfg.unpadded_vocab_size, (args.batch, args.seq + 1), device=dev)

for step in range(args.steps):
    if step == 2:
        torch.mps.synchronize()
        t0 = time.time()
    with torch.autocast("mps", dtype=torch.bfloat16):
        loss = model.loss(ids[:, :-1], ids[:, 1:])
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.mps.synchronize(); print(f"step {step} done {time.time():.1f}", flush=True)
torch.mps.synchronize()
dt = (time.time() - t0) / (args.steps - 2)
tok = args.batch * args.seq
print(f"batch {args.batch} x seq {args.seq}: {dt:.2f}s/step, {tok / dt:,.0f} tok/s, "
      f"peak mem {torch.mps.driver_allocated_memory() / 1e9:.1f} GB, loss {loss.item():.2f}")
