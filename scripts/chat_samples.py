"""Print a model's answers to a few fixed prompts: general chat (no tools) and tool use.

    python scripts/chat_samples.py runs/nano-toolmix/final.pt [--device cpu]
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inkling.generate import generate  # noqa: E402
from train.trainer import load_checkpoint  # noqa: E402

WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                   "required": ["city"]}}}]
PROMPTS = [
    ("What is the capital of France?", None),
    ("Write a haiku about autumn.", None),
    ("What is 12 times 7?", None),
    ("Give me three tips for better sleep.", None),
    ("What's the weather like in Istanbul right now, in celsius?", WEATHER),
    ("Book me a flight to Paris tomorrow.", WEATHER),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tokenizer", default="weights/Inkling-2-Mini")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    model, _ = load_checkpoint(a.ckpt, a.device)
    model.eval()
    for prompt, tools in PROMPTS:
        kw = {"tools": tools} if tools else {}
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, return_dict=True,
                                      reasoning_effort=0, **kw)["input_ids"]
        with torch.no_grad():
            out = generate(model, torch.tensor([ids], device=a.device), max_new_tokens=a.max_new_tokens,
                           eos_token_id=200006)
        text = tok.decode(out.tolist(), skip_special_tokens=False).replace("<|content_model_end_sampling|>", "")
        print(f"USER: {prompt}{'  [tool: get_weather]' if tools else ''}\nMODEL: {text.strip()}\n", flush=True)


if __name__ == "__main__":
    main()
