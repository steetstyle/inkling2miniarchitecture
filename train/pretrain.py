"""Pretrain (or continue training) an Inkling model on packed token files.

    python train/pretrain.py --config configs/nano.json --out runs/nano --tokens 500e6
    python train/pretrain.py --out runs/nano --resume            # continue from runs/nano/last.pt

Schedule: linear warmup -> constant -> linear decay over the last `--decay-frac` of steps (WSD).
Router balancing (aux-loss-free): after each optimizer step every MoE layer nudges its selection bias by
`--bias-rate * sign(mean_load - load)`, so overloaded experts get picked less. Lifetime expert usage is kept
in the checkpoint for pruning.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.config import InklingConfig  # noqa: E402
from inkling.model import Inkling  # noqa: E402
from train.data import TokenStream  # noqa: E402


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nano.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="data/tok/fineweb_train.bin")
    ap.add_argument("--val", default="data/tok/fineweb_val.bin")
    ap.add_argument("--init", default=None, help="start from these weights (checkpoint .pt) instead of random init")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tokens", type=float, default=500e6)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--decay-frac", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--bias-rate", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def lr_at(step, total, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    decay_start = int(total * (1 - a.decay_frac))
    if step < decay_start:
        return a.lr
    frac = (step - decay_start) / max(1, total - decay_start)
    return a.lr * (1 - frac * (1 - a.min_lr_frac))


def param_groups(model, wd):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        # matrices decay; norms, scales, depth/message queries, conv taps, embeddings and the relative bank do not
        if p.ndim >= 2 and not any(s in name for s in ("embed", "query", "conv", "bank", "scale", "msg_query")):
            decay.append(p)
        else:
            no_decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, val: TokenStream, n: int, dev):
    model.eval()
    losses = []
    for batch in val.fixed_batches(n):
        batch = batch.to(dev)
        with torch.autocast("mps", dtype=torch.bfloat16):
            losses.append(model.loss(batch[:, :-1], batch[:, 1:]).item())
    model.train()
    return sum(losses) / len(losses)


def save(path, model, opt, step, usage, args, cfg, extra=None):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt else None, "step": step,
                "usage": usage, "args": vars(args), "config": cfg.__dict__, **(extra or {})}, tmp)
    os.replace(tmp, path)


def main(argv=None):
    a = get_args(argv)
    dev = "mps"
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last.pt")

    state = None
    if a.resume:
        state = torch.load(last, map_location="cpu", weights_only=False)
        cfg = InklingConfig(**state["config"])
    elif a.init:
        state = torch.load(a.init, map_location="cpu", weights_only=False)
        cfg = InklingConfig(**state["config"])
    else:
        cfg = InklingConfig.from_file(a.config)

    model = Inkling(cfg)
    if state is not None:
        model.load_state_dict(state["model"])
    else:
        model.init_weights()
    model.to(dev).train()
    model.grad_checkpoint = a.grad_ckpt
    moes = model.moe_layers()

    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    step = 0
    usage = [torch.zeros(cfg.n_experts) for _ in moes]
    if a.resume:
        opt.load_state_dict(state["opt"])
        step, usage = state["step"], state["usage"]
    elif a.init and state.get("usage") is not None:
        usage = state["usage"]
    del state

    tok_per_step = a.seq * a.micro_batch * a.accum
    total = math.ceil(a.tokens / tok_per_step)
    train = TokenStream(a.train, a.seq, a.micro_batch, seed=a.seed + step)
    val = TokenStream(a.val, a.seq, a.micro_batch)
    n = model.num_params()
    print(f"params {n['total'] / 1e6:.0f}M total, {n['active_no_embed'] / 1e6:.0f}M active/pass | "
          f"{total} steps x {tok_per_step:,} tokens = {total * tok_per_step / 1e6:.0f}M tokens | from step {step}",
          flush=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    t_last, tok_since = time.time(), 0
    while step < total:
        lr = lr_at(step, total, a)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for _ in range(a.accum):
            batch = train.next().to(dev, non_blocking=True)
            with torch.autocast("mps", dtype=torch.bfloat16):
                loss = model.loss(batch[:, :-1], batch[:, 1:]) / a.accum
            loss.backward()
            loss_sum += loss.item()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)

        # aux-loss-free balancing + lifetime usage
        imbalance = []
        with torch.no_grad():
            for i, m in enumerate(moes):
                load = m.load_acc
                m.bias += a.bias_rate * torch.sign(load.mean() - load)
                usage[i] += load.cpu()
                imbalance.append((load.max() / load.mean().clamp(min=1)).item())
                m.load_acc.zero_()
        step += 1
        tok_since += tok_per_step

        if step % 10 == 0 or step == total:
            dt = time.time() - t_last
            rec = {"step": step, "loss": round(loss_sum, 4), "lr": lr, "gnorm": round(gnorm, 3),
                   "tok_s": round(tok_since / dt), "max_load_ratio": round(max(imbalance), 2),
                   "tokens": step * tok_per_step}
            t_last, tok_since = time.time(), 0
            if step % a.eval_every == 0 or step == total:
                rec["val_loss"] = round(evaluate(model, val, a.eval_batches, dev), 4)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % a.save_every == 0 or step == total:
            save(last, model, opt, step, usage, a, cfg)
    save(os.path.join(a.out, "final.pt"), model, None, step, usage, a, cfg)
    print("done", flush=True)


if __name__ == "__main__":
    main()
