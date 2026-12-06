"""Mark the tokens that carry tool-call argument values, for train/sft.py --arg-weight.

    python train/argflag_data.py data/sft/toolcall          # writes data/sft/toolcall_{train,val}_argflag.npy

For every packed row (from train/toolcall_data.py) and every tool-call body between <|content_invoke_tool_json|> and
<|end_message|>, the body bytes are scanned as JSON. A token is flagged (1) when at least one of its bytes belongs to
a value inside "args" (string contents with their quotes, numbers, true/false/null, nested arrays/objects).
Keys, the {"name":..,"args":..} scaffolding and everything outside bodies stay 0.
"""

import argparse
import sys
from multiprocessing import Pool

import numpy as np

_tok = None
_dec = None  # byte-level BPE: token string char -> byte
INVOKE = END_MSG = None


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def _init(tok_dir):
    global _tok, _dec, INVOKE, END_MSG
    from transformers import AutoTokenizer
    _tok = AutoTokenizer.from_pretrained(tok_dir)
    _dec = {c: b for b, c in _bytes_to_unicode().items()}
    INVOKE, END_MSG = (_tok.convert_tokens_to_ids(x) for x in ("<|content_invoke_tool_json|>", "<|end_message|>"))


def value_bytes(body: bytes):
    """-> bytearray of 0/1 per byte: 1 where the byte is part of a value inside the top-level "args" object."""
    flag = bytearray(len(body))
    i = body.find(b'"args"')
    if i < 0:
        return flag
    i = body.find(b"{", i)
    if i < 0:
        return flag
    i += 1
    depth, in_str, esc, expect_key, val_start = 1, False, False, True, None
    # walk the args object; nested values are covered by depth > 1
    while i < len(body) and depth > 0:
        c = body[i]
        if in_str:
            if esc:
                esc = False
            elif c == 0x5C:  # backslash
                esc = True
            elif c == 0x22:  # quote
                in_str = False
            if not (depth == 1 and expect_key):
                flag[i] = 1
            i += 1
            continue
        if c == 0x22:
            in_str = True
            if not (depth == 1 and expect_key):
                flag[i] = 1
        elif c in b"{[":
            depth += 1
            flag[i] = 1
        elif c in b"}]":
            depth -= 1
            if depth >= 1:
                flag[i] = 1
        elif depth == 1 and c == 0x3A:  # ':' -> a value follows
            expect_key = False
        elif depth == 1 and c == 0x2C:  # ',' -> a key follows
            expect_key = True
        elif not (depth == 1 and expect_key) and c not in b" \n\t":
            flag[i] = 1  # numbers, literals, nested punctuation
        i += 1
    return flag


def flag_row(row):
    row = np.asarray(row)
    out = np.zeros(len(row), dtype=np.uint8)
    starts = np.nonzero(row == INVOKE)[0]
    for s in starts:
        ends = np.nonzero(row[s + 1:] == END_MSG)[0]
        e = s + 1 + (ends[0] if len(ends) else len(row) - s - 1)
        toks = _tok.convert_ids_to_tokens(row[s + 1:e].tolist())
        pieces = [bytes(_dec.get(ch, 0) for ch in t) for t in toks]
        flags = value_bytes(b"".join(pieces))
        p = 0
        for k, b in enumerate(pieces):
            if any(flags[p:p + len(b)]):
                out[s + 1 + k] = 1
            p += len(b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="e.g. data/sft/toolcall (reads <prefix>_{train,val}_tokens.npy)")
    ap.add_argument("--tokenizer", default="weights/Inkling-2-Mini")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    for split in ("val", "train"):
        tok = np.load(f"{a.prefix}_{split}_tokens.npy", mmap_mode="r")
        mask = np.load(f"{a.prefix}_{split}_mask.npy", mmap_mode="r")
        with Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) as pool:
            flags = np.stack(pool.map(flag_row, (tok[i] for i in range(len(tok))), chunksize=256))
        flags &= mask[:].astype(np.uint8)  # only tokens that are trained anyway
        np.save(f"{a.prefix}_{split}_argflag.npy", flags)
        print(f"{split}: {len(flags):,} rows, {int(flags.sum()):,} value tokens = "
              f"{flags.sum() / max(int(mask[:].sum()), 1):.0%} of trained tokens", flush=True)


if __name__ == "__main__":
    sys.exit(main())
