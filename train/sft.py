"""Supervised fine-tuning on packed chat rows from train/sft_data.py. Loss only on assistant tokens.

    python train/sft.py --init runs/nano-heal/final.pt --data data/sft/smoltalk --out runs/nano-sft --epochs 2
    python train/sft.py --init runs/nano-sft/final.pt --out runs/nano-sft --sample-only     # just chat samples
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.generate import generate  # noqa: E402
from train.trainer import add_common_args, load_checkpoint, run  # noqa: E402

EOS = 200006  # <|content_model_end_sampling|>
PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about the ocean.",
    "Give me three tips for learning to cook.",
    "What is 12 times 7?",
]


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", help="checkpoint to fine-tune (ignored with --resume)")
    ap.add_argument("--data", default="data/sft/smoltalk")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--tokenizer", default="weights/Inkling-2-Mini")
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--arg-weight", type=float, default=1.0,
                    help="loss weight for tokens that carry tool-call argument values (marked by train/argflag_data.py "
                         "in <data>_train_argflag.npy); other trained tokens weigh 1. Val loss stays unweighted.")
    add_common_args(ap, lr=2e-4, warmup=50, decay_frac=1.0, bias_rate=1e-3, eval_every=100, save_every=200)
    return ap.parse_args(argv)


class Rows:
    """Shuffled epochs over packed rows. next() -> (ids [B, seq+1], loss mask [B, seq+1])."""

    def __init__(self, prefix, batch, seed=0):
        self.tok = np.load(prefix + "_tokens.npy", mmap_mode="r")
        self.mask = np.load(prefix + "_mask.npy", mmap_mode="r")
        self.batch, self.seed, self.epoch, self.pos = batch, seed, 0, 0
        self.perm = self._perm()

    def __len__(self):
        return len(self.tok)

    def _perm(self):
        return np.random.default_rng(self.seed + self.epoch).permutation(len(self.tok))

    def _advance(self):
        if self.pos + self.batch > len(self.perm):
            self.epoch, self.pos = self.epoch + 1, 0
            self.perm = self._perm()
        idx = np.sort(self.perm[self.pos:self.pos + self.batch])
        self.pos += self.batch
        return idx

    def skip(self, n):
        for _ in range(n):
            self._advance()

    def get(self, idx):
        return (torch.from_numpy(self.tok[idx].astype(np.int64)), torch.from_numpy(self.mask[idx].astype(bool)))

    def next(self):
        return self.get(self._advance())

    def in_order(self, n):
        for i in range(0, min(n * self.batch, len(self)), self.batch):
            yield self.get(np.arange(i, min(i + self.batch, len(self))))


def to_inputs(batch, dev):
    ids, mask = batch
    labels = ids[:, 1:].masked_fill(~mask[:, 1:], -100)
    return ids[:, :-1].to(dev), labels.to(dev)



@torch.no_grad()
def sample(model, tok_dir, dev, max_new_tokens):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    model.eval()
    for p in PROMPTS:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True, return_dict=True,
                                      reasoning_effort=0)["input_ids"]
        out = generate(model, torch.tensor([ids], device=dev), max_new_tokens=max_new_tokens, eos_token_id=EOS)
        print(f"\n### {p}\n{tok.decode(out.tolist(), skip_special_tokens=True).strip()}", flush=True)


def main(argv=None):
    a = get_args(argv)
    dev = a.device
    torch.manual_seed(a.seed)
    resume_state = None
    if a.resume:
        model, resume_state = load_checkpoint(os.path.join(a.out, "last.pt"), dev)
    elif a.init:
        model, _ = load_checkpoint(a.init, dev)
    else:
        sys.exit("give --init (or --resume)")
    if a.sample_only:
        sample(model, a.tokenizer, dev, a.max_new_tokens)
        return

    train = Rows(a.data + "_train", a.micro_batch, seed=a.seed)
    val = Rows(a.data + "_val", a.micro_batch)
    total = math.ceil(a.epochs * len(train) / (a.micro_batch * a.accum))
    start = 0 if resume_state is None else resume_state["step"]
    train.skip(start * a.accum)
    print(f"{len(train):,} rows x {train.tok.shape[1] - 1} tokens, {a.epochs} epochs = {total} steps | "
          f"from step {start}", flush=True)

    flags = None
    if a.arg_weight != 1.0:
        flags = np.load(a.data + "_train_argflag.npy", mmap_mode="r")
        assert flags.shape == train.tok.shape, "argflag file does not match the training rows"
        print(f"arg weight {a.arg_weight} on {int(flags[:2000].sum()) / max(int(train.mask[:2000].sum()), 1):.0%} "
              f"of trained tokens (argument values)", flush=True)

    def next_batch():
        idx = train._advance()
        x, y = to_inputs(train.get(idx), dev)
        if flags is None:
            return x, y
        w = 1.0 + (a.arg_weight - 1.0) * torch.from_numpy(flags[idx][:, 1:].astype(np.float32))
        return x, y, w.to(dev)

    def loss_fn(b):
        loss = model.loss(b[0], b[1], weights=b[2] if len(b) > 2 else None)
        return loss, {"loss": loss.item()}

    def eval_fn():
        losses = [model.loss(*to_inputs(b, dev)).item() for b in val.in_order(a.eval_batches)]
        return {"val_loss": sum(losses) / len(losses)}

    run(a, model, total, next_batch, loss_fn, eval_fn, resume_state, meta={"stage": "sft"})
    sample(model, a.tokenizer, dev, a.max_new_tokens)


if __name__ == "__main__":
    main()
