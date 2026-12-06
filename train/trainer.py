"""Shared training loop for the stages after pretraining (distillation healing, SFT).

Same recipe as pretrain.py: AdamW (0.9, 0.95), warmup -> constant -> linear decay, gradient accumulation,
bf16 autocast, aux-loss-free router balancing after every step, resumable `last.pt` checkpoints.
"""

import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.config import InklingConfig  # noqa: E402
from inkling.model import Inkling  # noqa: E402
from train.pretrain import lr_at, param_groups, save  # noqa: E402


def add_common_args(ap, **defaults):
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--decay-frac", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--bias-rate", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps")
    ap.set_defaults(**defaults)


def load_checkpoint(path, device="cpu"):
    """Build an Inkling from a checkpoint written by any stage. Returns (model, raw state dict)."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = Inkling(InklingConfig(**state["config"]))
    model.load_state_dict(state["model"])
    return model.to(device), state


def autocast(device):
    return torch.autocast(device.split(":")[0], dtype=torch.bfloat16)


def run(a, model, total, next_batch, loss_fn, eval_fn=None, resume_state=None, meta=None):
    """Train `model` for `total` optimizer steps.

    next_batch() -> batch on the device; loss_fn(batch) -> (scalar loss, {name: float} to log);
    eval_fn() -> {name: float}, run under no_grad/eval mode. `meta` is stored in every checkpoint.
    """
    os.makedirs(a.out, exist_ok=True)
    model.train()
    model.grad_checkpoint = a.grad_ckpt
    moes = model.moe_layers()
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    step = 0
    usage = [torch.zeros(m.cfg.n_experts) for m in moes]
    if resume_state is not None and resume_state.get("opt") is not None:
        opt.load_state_dict(resume_state["opt"])
        step, usage = resume_state["step"], resume_state["usage"]

    last = os.path.join(a.out, "last.pt")
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    def evaluate():
        model.eval()
        with torch.no_grad(), autocast(a.device):
            out = eval_fn()
        model.train()
        return {k: round(v, 4) for k, v in out.items()}

    if eval_fn is not None and step == 0:
        rec = {"step": 0, **evaluate()}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")

    t_last, tok_since = time.time(), 0
    while step < total:
        lr = lr_at(step, total, a)
        for g in opt.param_groups:
            g["lr"] = lr
        sums = {}
        for _ in range(a.accum):
            batch = next_batch()
            with autocast(a.device):
                loss, stats = loss_fn(batch)
            (loss / a.accum).backward()
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v / a.accum
            tok_since += batch.numel() if torch.is_tensor(batch) else batch[0].numel()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)

        imbalance = []
        with torch.no_grad():
            for i, m in enumerate(moes):
                load = m.load_acc
                m.bias += a.bias_rate * torch.sign(load.mean() - load)
                usage[i] += load.cpu()
                imbalance.append((load.max() / load.mean().clamp(min=1)).item())
                m.load_acc.zero_()
        step += 1

        if step % 10 == 0 or step == total:
            dt = time.time() - t_last
            rec = {"step": step, **{k: round(v, 4) for k, v in sums.items()}, "lr": lr, "gnorm": round(gnorm, 3),
                   "tok_s": round(tok_since / dt), "max_load_ratio": round(max(imbalance), 2)}
            t_last, tok_since = time.time(), 0
            if eval_fn is not None and (step % a.eval_every == 0 or step == total):
                rec.update(evaluate())
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % a.save_every == 0 or step == total:
            save(last, model, opt, step, usage, a, model.cfg, meta)
    save(os.path.join(a.out, "final.pt"), model, None, step, usage, a, model.cfg, meta)
    print("done", flush=True)
    return model
