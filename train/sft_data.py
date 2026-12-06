"""Render chat conversations with the official Inkling chat template and pack them into SFT rows.

    python train/sft_data.py --out data/sft/smoltalk data/smoltalk/data/all/*.parquet

Input: parquet or .jsonl files with a `messages` column (list of {"role", "content"}), e.g. HuggingFaceTB/smoltalk.
Each conversation is rendered with `reasoning_effort=0` (the data has no thinking traces). The template marks
assistant turns with {% generation %}, so the tokenizer gives the loss mask directly: assistant role token,
content, <|end_message|> and <|content_model_end_sampling|> are trained; system/user turns are not.

Whole conversations are packed greedily into rows of `--seq + 1` tokens (padded with <|endoftext|>, mask 0);
longer ones are truncated. Writes <out>_{train,val}_tokens.npy (uint32) and <out>_{train,val}_mask.npy (uint8).
"""

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

PAD = 199999  # <|endoftext|>
_tok = None


def _init(tok_dir):
    global _tok
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(tok_dir)


def render(messages):
    try:
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        out = _tok.apply_chat_template(msgs, tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                                       reasoning_effort=0)
    except Exception:  # unknown roles, bad content: skip the conversation
        return None
    if not any(out["assistant_masks"]):
        return None
    return out["input_ids"], out["assistant_masks"]


def read_conversations(files, limit):
    n = 0
    for path in files:
        if path.endswith(".jsonl"):
            with open(path) as f:
                for line in f:
                    yield json.loads(line)["messages"]
                    n += 1
                    if limit and n >= limit:
                        return
        else:
            for rb in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["messages"]):
                for msgs in rb.column(0).to_pylist():
                    yield msgs
                    n += 1
                    if limit and n >= limit:
                        return


class Packer:
    def __init__(self, row_len, truncate=True):
        self.row_len, self.truncate, self.rows, self.masks = row_len, truncate, [], []
        self.cur_t, self.cur_m = [], []
        self.n_conv = self.n_trunc = self.n_train_tok = 0

    def add(self, ids, mask):
        if len(ids) > self.row_len:  # too long: keep the start, or drop it (truncate=False)
            self.n_trunc += 1
            if not self.truncate:
                return
            ids, mask = ids[:self.row_len], mask[:self.row_len]
            if not any(mask[1:]):
                return
        if len(self.cur_t) + len(ids) > self.row_len:
            self.flush()
        self.cur_t += ids
        self.cur_m += mask
        self.n_conv += 1
        self.n_train_tok += sum(mask[1:])

    def flush(self):
        if self.cur_t:
            pad = self.row_len - len(self.cur_t)
            self.rows.append(np.asarray(self.cur_t + [PAD] * pad, dtype=np.uint32))
            self.masks.append(np.asarray(self.cur_m + [0] * pad, dtype=np.uint8))
            self.cur_t, self.cur_m = [], []

    def save(self, prefix):
        self.flush()
        np.save(prefix + "_tokens.npy", np.stack(self.rows))
        np.save(prefix + "_mask.npy", np.stack(self.masks))
        fill = sum(int((m > 0).sum()) for m in self.masks)
        long = "truncated" if self.truncate else "too long, dropped"
        print(f"{prefix}: {self.n_conv:,} conversations ({self.n_trunc:,} {long}) -> {len(self.rows):,} rows, "
              f"{self.n_train_tok / 1e6:.1f}M trained tokens ({fill / (len(self.rows) * self.row_len):.0%} of row "
              f"positions)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="weights/Inkling-2-Mini")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--val-convs", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N conversations (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    val, train = Packer(a.seq + 1), Packer(a.seq + 1)
    seen = 0
    with Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) as pool:
        for r in pool.imap(render, read_conversations(a.files, a.limit), chunksize=64):
            seen += 1
            if r is not None:
                (val if seen <= a.val_convs else train).add(*r)
            if seen % 50000 == 0:
                print(f"{seen:,} conversations", flush=True)
    val.save(a.out + "_val")
    train.save(a.out + "_train")


if __name__ == "__main__":
    main()
