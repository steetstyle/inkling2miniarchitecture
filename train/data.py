"""Tokenize parquet text files with the official Inkling tokenizer and pack them into flat uint32 token files.

    python train/data.py --out data/tok/fineweb data/fineweb-edu/sample/10BT/*.parquet

Writes <out>_train.bin and <out>_val.bin (first `--val-docs` documents). Documents are separated by <|endoftext|>.
`TokenStream` samples random [batch, seq+1] windows from a .bin file for training.
"""

import argparse
import os
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

DOC_SEP = 199999  # <|endoftext|>


class TokenStream:
    def __init__(self, path: str, seq: int, batch: int, seed: int = 0):
        self.data = np.memmap(path, dtype=np.uint32, mode="r")
        self.seq, self.batch = seq, batch
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.data)

    def next(self) -> torch.Tensor:
        starts = self.rng.integers(0, len(self.data) - self.seq - 1, self.batch)
        return torch.from_numpy(np.stack([self.data[s:s + self.seq + 1] for s in starts]).astype(np.int64))

    def fixed_batches(self, n: int):
        """Deterministic, non-overlapping batches from the start of the file (for evaluation)."""
        span = self.seq + 1
        for i in range(n):
            base = i * self.batch * span
            rows = [self.data[base + j * span: base + (j + 1) * span] for j in range(self.batch)]
            yield torch.from_numpy(np.stack(rows).astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="weights/Inkling-2-Mini/tokenizer.json")
    ap.add_argument("--val-docs", type=int, default=5000)
    ap.add_argument("--batch-docs", type=int, default=4096)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fval, ftrain = open(args.out + "_val.bin", "wb"), open(args.out + "_train.bin", "wb")
    seen_docs, n_tok, t0 = 0, 0, time.time()
    for path in args.files:
        pf = pq.ParquetFile(path)
        for rb in pf.iter_batches(batch_size=args.batch_docs, columns=["text"]):
            texts = rb.column(0).to_pylist()
            enc = tok.encode_batch_fast(texts, add_special_tokens=False)
            for e in enc:
                arr = np.asarray(e.ids + [DOC_SEP], dtype=np.uint32)
                (fval if seen_docs < args.val_docs else ftrain).write(arr.tobytes())
                seen_docs += 1
                n_tok += len(arr)
            print(f"{path.split('/')[-1]}: {seen_docs:,} docs, {n_tok / 1e6:,.0f}M tokens, "
                  f"{n_tok / (time.time() - t0) / 1e6:.2f}M tok/s", flush=True)
    fval.close()
    ftrain.close()
    print(f"done: {seen_docs:,} docs, {n_tok:,} tokens")


if __name__ == "__main__":
    main()
