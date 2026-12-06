"""Expert pruning, the nano version of Inkling's 384 -> 128 step in midtraining.

    python train/prune.py --ckpt runs/nano-midtrain/final.pt --out runs/nano-pruned/pruned.pt --keep 32

Each MoE layer keeps its `--keep` most important experts and drops the rest (router rows, selection bias and
expert weights are sliced, so the remaining experts and the router are unchanged).

Importance (`--by`):
  mass   (default) summed routing weight each expert received on calibration tokens: how much of the layer's
         output it actually produces.
  count  how many calibration tokens chose it.
  usage  lifetime token counts stored in the checkpoint (no calibration pass). With aux-loss-free balancing
         these are nearly uniform by design, so they say little about which experts matter.

The script also reports validation loss before and after pruning: the "pruning bump" that healing removes.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.config import InklingConfig  # noqa: E402
from train.data import TokenStream  # noqa: E402
from train.pretrain import save  # noqa: E402
from train.trainer import autocast, load_checkpoint  # noqa: E402


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="output checkpoint path (.pt)")
    ap.add_argument("--keep", type=int, default=32)
    ap.add_argument("--by", choices=["mass", "count", "usage"], default="mass")
    ap.add_argument("--calib", default="data/tok/fineweb_train.bin")
    ap.add_argument("--calib-batches", type=int, default=32)
    ap.add_argument("--val", default="data/tok/fineweb_val.bin")
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="mps")
    return ap.parse_args(argv)


@torch.no_grad()
def val_loss(model, a):
    if not a.eval_batches:
        return float("nan")
    val = TokenStream(a.val, a.seq, a.batch)
    losses = []
    for b in val.fixed_batches(a.eval_batches):
        b = b.to(a.device)
        with autocast(a.device):
            losses.append(model.loss(b[:, :-1], b[:, 1:]).item())
    return sum(losses) / len(losses)


@torch.no_grad()
def calibrate(model, a):
    """Run calibration tokens through the model and record, per layer and expert, the token count and the
    summed routing weight. Routes are observed by wrapping each MoE's `route` on the instance."""
    moes = model.moe_layers()
    counts = [torch.zeros(m.cfg.n_experts, device=a.device) for m in moes]
    mass = [torch.zeros(m.cfg.n_experts, device=a.device) for m in moes]
    for i, m in enumerate(moes):
        orig = m.route

        def route(x, i=i, orig=orig):
            idx, w = orig(x)
            counts[i].index_add_(0, idx.flatten(), torch.ones_like(w.flatten(), dtype=torch.float32))
            mass[i].index_add_(0, idx.flatten(), w.flatten().float())
            return idx, w

        m.route = route
    stream = TokenStream(a.calib, a.seq, a.batch, seed=1234)
    for _ in range(a.calib_batches):
        b = stream.next().to(a.device)
        with autocast(a.device):
            model.hidden(b[:, :-1])
    for m in moes:
        del m.route  # back to the class method
    return [c.cpu() for c in counts], [w.cpu() for w in mass]


def main(argv=None):
    a = get_args(argv)
    model, state = load_checkpoint(a.ckpt, a.device)
    model.eval()
    cfg = model.cfg
    if not cfg.top_k <= a.keep < cfg.n_experts:
        sys.exit(f"--keep must be in [top_k={cfg.top_k}, n_experts={cfg.n_experts})")

    before = val_loss(model, a)
    print(f"{a.ckpt}: {cfg.n_experts} experts/layer, val loss {before:.4f}", flush=True)

    if a.by == "usage":
        if state.get("usage") is None:
            sys.exit("checkpoint has no usage counts; use --by mass")
        counts = mass = [u.float() for u in state["usage"]]
    else:
        counts, mass = calibrate(model, a)
    score = {"mass": mass, "count": counts, "usage": counts}[a.by]

    kept = []
    for i, m in enumerate(model.moe_layers()):
        keep = score[i].topk(a.keep).indices.sort().values
        kept.append(keep.tolist())
        share = mass[i][keep].sum() / mass[i].sum().clamp(min=1e-9)
        tok_share = counts[i][keep].sum() / counts[i].sum().clamp(min=1e-9)
        print(f"layer {i}: kept routing mass {share:.1%}, token picks {tok_share:.1%}", flush=True)
        m.prune(keep.to(a.device))

    model.cfg = InklingConfig(**{**cfg.__dict__, "n_experts": a.keep})
    after = val_loss(model, a)
    n = model.num_params()
    print(f"pruned to {a.keep} experts/layer: {n['total'] / 1e6:.0f}M total params, "
          f"val loss {before:.4f} -> {after:.4f} (+{after - before:.4f})", flush=True)

    usage = None if state.get("usage") is None else [u[k] for u, k in zip(state["usage"], kept)]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save(a.out, model, None, 0, usage, a, model.cfg,
         {"stage": "pruned", "parent": a.ckpt, "kept": kept, "val_before": before, "val_after": after})
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
