"""Score a model on held-out tool-calling examples (from train/toolcall_data.py) by exact match.

    python train/toolcall_eval.py --ckpt runs/nano-toolcall/final.pt
    python train/toolcall_eval.py --ckpt weights/Inkling-2-Mini --n 200      # official 26B model as a reference

The prompt is the official chat template with `tools=[...]` and the user turn; the model generates greedily until
<|content_model_end_sampling|>. Tool calls are read from its native format:
    <|message_model|>NAME<|content_invoke_tool_json|>{"name": NAME, "args": {...}}<|end_message|>

Metrics (all in %):
  exact       same multiset of (function, arguments) as the reference; for refusal examples: no call made
  names       same multiset of function names (arguments may differ)
  valid_json  outputs whose every tool-call body parses as JSON (over outputs that made at least one call)
  calls / refusals   exact match split by whether the reference makes calls or declines
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.constrained import ToolCallGrammar, generate_constrained  # noqa: E402
from inkling.generate import generate  # noqa: E402
from train.trainer import load_checkpoint  # noqa: E402

EOS = 200006
CALL_RE = re.compile(r"<\|message_model\|>([^<]*)<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", re.S)


def parse_calls(text):
    """-> (list of (name, canonical args json), all_valid)."""
    calls, valid = [], True
    for _, body in CALL_RE.findall(text):
        try:
            obj = json.loads(body)
            calls.append((obj["name"], json.dumps(obj.get("args", {}), sort_keys=True)))
        except (ValueError, KeyError, TypeError):
            valid = False
    return calls, valid


def score(ex, text):
    pred, valid = parse_calls(text)
    if ex["calls"] is None:
        ok = not pred and valid
        return {"exact": ok, "names": ok, "valid": valid, "made_call": bool(pred) or not valid}
    gold = sorted((n, json.dumps(a, sort_keys=True)) for n, a in ex["calls"])
    return {"exact": sorted(pred) == gold, "names": sorted(n for n, _ in pred) == sorted(n for n, _ in gold),
            "valid": valid, "made_call": bool(pred) or not valid}


def load_model(path, dev):
    if os.path.isdir(path):  # official checkpoint directory
        from inkling.load_original import load_original
        return load_original(path, vision=False, verbose=False).lm.to(dev)
    model, _ = load_checkpoint(path, dev)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="our .pt checkpoint, or the official weights directory")
    ap.add_argument("--test", default="data/sft/toolcall_test.jsonl")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--tokenizer", default="weights/Inkling-2-Mini")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default=None, help="write per-example results here (.jsonl)")
    ap.add_argument("--show", type=int, default=3, help="print this many examples")
    ap.add_argument("--constrained", choices=["none", "schema", "full"], default="none",
                    help="grammar-constrained decoding (inkling/constrained.py): schema = valid function/params/"
                         "types/required; full = schema + copy rule for strings taken from the user message")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    examples = [json.loads(line) for line in open(a.test)][:a.n]
    model = load_model(a.ckpt, a.device).eval()

    results, t0 = [], time.time()
    out_f = open(a.out, "w") if a.out else None
    for i, ex in enumerate(examples):
        ids = tok.apply_chat_template(ex["messages"][:1], tools=ex["tools"], tokenize=True, return_dict=True,
                                      reasoning_effort=0)["input_ids"]
        with torch.no_grad():
            if a.constrained == "none":
                new = generate(model, torch.tensor([ids], device=a.device), max_new_tokens=a.max_new_tokens,
                               eos_token_id=EOS)
            else:
                g = ToolCallGrammar(ex["tools"], ex["messages"][0]["content"], copy=a.constrained == "full")
                new = generate_constrained(model, torch.tensor([ids], device=a.device), tok, g,
                                           max_new_tokens=a.max_new_tokens, eos_token_id=EOS)
        text = tok.decode(new.tolist(), skip_special_tokens=False)
        r = score(ex, text)
        results.append((ex["calls"] is None, r))
        if out_f:
            out_f.write(json.dumps({"i": i, "user": ex["messages"][0]["content"], "reference": ex["calls"],
                                    "output": text, **r}) + "\n")
            out_f.flush()  # keep finished results if the run is killed
        if i < a.show:
            print(f"\n[{i}] {ex['messages'][0]['content'][:200]}\n  reference: {ex['calls']}\n  output:    {text[:300]}"
                  f"\n  exact={r['exact']}", flush=True)
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(examples)} done, exact so far {sum(r['exact'] for _, r in results) / len(results):.1%}"
                  f" ({(time.time() - t0) / (i + 1):.1f}s/example)", flush=True)

    def pct(rs, key):
        return round(100 * sum(r[key] for r in rs) / len(rs), 1) if rs else None

    all_r = [r for _, r in results]
    called = [r for r in all_r if r["made_call"]]
    summary = {"ckpt": a.ckpt, "constrained": a.constrained, "n": len(all_r), "exact": pct(all_r, "exact"), "names": pct(all_r, "names"),
               "valid_json": pct(called, "valid"), "calls": pct([r for ref, r in results if not ref], "exact"),
               "refusals": pct([r for ref, r in results if ref], "exact"),
               "n_refusals": sum(ref for ref, _ in results)}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
