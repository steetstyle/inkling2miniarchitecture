"""Distillation "healing" after expert pruning.

    python train/distill.py --student runs/nano-pruned/pruned.pt --teacher runs/nano-midtrain/final.pt \
        --out runs/nano-heal --tokens 100e6

Inkling 2 Mini was healed with ~1T tokens of distillation from a larger internal Inkling. Here the teacher is
the checkpoint from just before pruning (all experts), and the student is the pruned model. The loss is the
full-vocabulary forward KL(teacher || student) at temperature T, optionally mixed with next-token cross-entropy:

    loss = alpha * T^2 * KL(softmax(t/T) || softmax(s/T)) + (1 - alpha) * CE(s, next token)

Teacher and student logits are formed chunk by chunk inside a checkpoint (the 200k vocabulary makes full
logits the biggest tensors), so memory stays flat in sequence length.
"""

import argparse
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.layers import softcap  # noqa: E402
from train.data import TokenStream  # noqa: E402
from train.trainer import add_common_args, load_checkpoint, run  # noqa: E402


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", help="pruned checkpoint to heal (ignored with --resume)")
    ap.add_argument("--teacher", required=True, help="checkpoint from before pruning")
    ap.add_argument("--train", default="data/tok/fineweb_train.bin")
    ap.add_argument("--val", default="data/tok/fineweb_val.bin")
    ap.add_argument("--tokens", type=float, default=100e6)
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the KD term (1 = pure distillation)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--kd-chunk", type=int, default=1024)
    add_common_args(ap, lr=5e-4, warmup=100, decay_frac=0.3, bias_rate=1e-2)
    return ap.parse_args(argv)


def kd_loss(student, teacher, ids, targets, alpha=1.0, T=1.0, chunk=1024):
    """Returns (loss, kl, ce), each a mean over tokens."""
    with torch.no_grad():
        ht = teacher.hidden(ids).flatten(0, 1)
    hs = student.hidden(ids).flatten(0, 1)
    tgt = targets.flatten()
    cap = student.cfg.logit_softcap

    def piece(hs_c, ht_c, t_c):
        s = softcap(student.lm_head(hs_c).float(), cap)
        with torch.no_grad():
            t = softcap(teacher.lm_head(ht_c).float(), cap)
            lp_t = F.log_softmax(t / T, dim=-1)
        lp_s = F.log_softmax(s / T, dim=-1)
        kl = (lp_t.exp() * (lp_t - lp_s)).sum() * T * T
        ce = F.cross_entropy(s, t_c, reduction="sum")
        return torch.stack([kl, ce])

    tot = hs.new_zeros(2, dtype=torch.float32)
    for i in range(0, hs.shape[0], chunk):
        tot = tot + checkpoint(piece, hs[i:i + chunk], ht[i:i + chunk], tgt[i:i + chunk], use_reentrant=False)
    kl, ce = tot / tgt.numel()
    return alpha * kl + (1 - alpha) * ce, kl, ce


def main(argv=None):
    a = get_args(argv)
    dev = a.device
    torch.manual_seed(a.seed)
    resume_state = None
    if a.resume:
        student, resume_state = load_checkpoint(os.path.join(a.out, "last.pt"), dev)
    elif a.student:
        student, _ = load_checkpoint(a.student, dev)
    else:
        sys.exit("give --student (or --resume)")
    teacher, _ = load_checkpoint(a.teacher, dev)
    teacher.eval().requires_grad_(False)
    print(f"teacher {teacher.cfg.n_experts} experts/layer, student {student.cfg.n_experts}", flush=True)

    tok_per_step = a.seq * a.micro_batch * a.accum
    total = math.ceil(a.tokens / tok_per_step)
    start = 0 if resume_state is None else resume_state["step"]
    train = TokenStream(a.train, a.seq, a.micro_batch, seed=a.seed + start)
    val = TokenStream(a.val, a.seq, a.micro_batch)
    print(f"{total} steps x {tok_per_step:,} tokens | from step {start}", flush=True)

    def next_batch():
        return train.next().to(dev, non_blocking=True)

    def loss_fn(b):
        loss, kl, ce = kd_loss(student, teacher, b[:, :-1], b[:, 1:], a.alpha, a.temperature, a.kd_chunk)
        return loss, {"loss": loss.item(), "kl": kl.item(), "ce": ce.item()}

    teacher_val = None

    def eval_fn():
        nonlocal teacher_val
        kls, ces, tces = [], [], []
        for b in val.fixed_batches(a.eval_batches):
            b = b.to(dev)
            _, kl, ce = kd_loss(student, teacher, b[:, :-1], b[:, 1:], chunk=a.kd_chunk)
            kls.append(kl.item())
            ces.append(ce.item())
            if teacher_val is None:
                tces.append(teacher.loss(b[:, :-1], b[:, 1:]).item())
        if teacher_val is None:
            teacher_val = sum(tces) / len(tces)
        return {"val_loss": sum(ces) / len(ces), "val_kl": sum(kls) / len(kls), "teacher_val_loss": teacher_val}

    run(a, student, total, next_batch, loss_fn, eval_fn, resume_state,
        meta={"stage": "healed", "teacher": a.teacher})


if __name__ == "__main__":
    main()
