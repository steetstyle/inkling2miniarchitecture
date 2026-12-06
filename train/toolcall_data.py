"""Build the tool-calling task from smoltalk's apigen-80k subset, in Inkling's native tool format.

    python train/toolcall_data.py --out data/sft/toolcall

apigen-80k puts the tool list as JSON inside a long system prompt and answers with
`<tool_call>[{"name": ..., "arguments": {...}}]</tool_call>` (or a plain-text refusal). Each example is converted to
what the official chat template expects: `tools=[...]` (rendered as a tool_declare system message) and an assistant
message with `tool_calls` (rendered as <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":..}).
The long system prompt is dropped: the tool declaration replaces it.

Writes
  <out>_test.jsonl   held-out examples for train/toolcall_eval.py (never trained on)
  <out>_{train,val}_{tokens,mask}.npy   packed rows for train/sft.py (examples that don't fit are dropped, not cut)
"""

import argparse
import glob
import json
import os
import random
import re
from multiprocessing import Pool

import pyarrow.compute as pc
import pyarrow.parquet as pq

import sft_data
from sft_data import Packer

TOOLS_RE = re.compile(r"<tools>(.*?)</tools>", re.S)
CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def convert(msgs):
    """apigen messages -> {"tools", "messages": [user, assistant], "calls": [[name, args]...] or None}."""
    try:
        system, user, assistant = msgs
        tools = json.loads(TOOLS_RE.search(system["content"]).group(1))
        m = CALL_RE.search(assistant["content"])
        if m is None:  # refusal / missing-parameter answer
            reply, calls = {"role": "assistant", "content": assistant["content"].strip()}, None
        else:
            calls = [[c["name"], c["arguments"]] for c in json.loads(m.group(1))]
            if not calls or not all(isinstance(n, str) and isinstance(a, dict) for n, a in calls):
                return None
            reply = {"role": "assistant", "content": "",
                     "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}
    except (ValueError, AttributeError, KeyError, TypeError):
        return None
    return {"tools": tools, "messages": [{"role": "user", "content": user["content"]}, reply], "calls": calls}


def render(ex):
    try:
        out = sft_data._tok.apply_chat_template(ex["messages"], tools=ex["tools"], tokenize=True, return_dict=True,
                                                return_assistant_tokens_mask=True, reasoning_effort=0)
    except Exception:
        return None
    return out["input_ids"], out["assistant_masks"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/smoltalk/data/all/train-*.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="weights/Inkling-2-Mini")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--val", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    raw = []
    for p in sorted(glob.glob(a.src)):
        t = pq.read_table(p, columns=["messages", "source"])
        raw += t.filter(pc.equal(t["source"], "apigen-80k")).column("messages").to_pylist()
    examples = [e for e in map(convert, raw) if e is not None]
    random.Random(0).shuffle(examples)
    if a.limit:
        examples = examples[:a.limit]
    n_ref = sum(e["calls"] is None for e in examples)
    print(f"{len(raw):,} apigen examples -> {len(examples):,} converted ({n_ref:,} refusals)", flush=True)

    test, val, train = examples[:a.test], examples[a.test:a.test + a.val], examples[a.test + a.val:]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + "_test.jsonl", "w") as f:
        for e in test:
            f.write(json.dumps(e) + "\n")
    print(f"{a.out}_test.jsonl: {len(test):,} held-out examples", flush=True)

    with Pool(a.workers, initializer=sft_data._init, initargs=(a.tokenizer,)) as pool:
        for name, split in (("val", val), ("train", train)):
            packer = Packer(a.seq + 1, truncate=False)
            for r in pool.imap(render, split, chunksize=64):
                if r is not None:
                    packer.add(*r)
            packer.save(f"{a.out}_{name}")


if __name__ == "__main__":
    main()
