"""Extra tool-calling data (ToolACE, Hermes function-calling, Glaive v2) in Inkling's native tool format.

    python train/toolcall_extra_data.py --out data/sft/toolextra

Each conversation is cut to its first user message and the first assistant reply, like the apigen task built by
train/toolcall_data.py: the reply is either tool calls (-> `tool_calls`) or text (a refusal, or a question for a
missing parameter; `calls` None). Sources (downloaded once into data/raw/):
  toolace  Team-ACE/ToolACE data.json: tools as JSON in the system prompt, calls as `[Func(a="x"), G()]`
  hermes   NousResearch/hermes-function-calling-v1 func-calling-singleturn.json: <tools>..</tools>, <tool_call>{..}
  glaive   glaiveai/glaive-function-calling-v2: function JSON objects in the system prompt,
           `<functioncall> {"name": .., "arguments": '{..}'}`; conversations without functions are skipped
Writes <out>_{train,val}_{tokens,mask}.npy (packed rows for train/sft.py). Nothing is held out for testing: the
tool-call test set stays apigen's.
"""

import argparse
import ast
import json
import os
import random
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
import sft_data  # noqa: E402
from sft_data import Packer  # noqa: E402
from toolcall_data import render  # noqa: E402

TOOLS_RE = re.compile(r"<tools>(.*?)</tools>", re.S)
CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def example(tools, user, calls=None, text=None):
    if calls is not None:
        if not calls or not all(isinstance(n, str) and isinstance(a, dict) for n, a in calls):
            return None
        reply = {"role": "assistant", "content": "",
                 "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}
    else:
        if not text:
            return None
        reply = {"role": "assistant", "content": text.strip()}
    return {"tools": tools, "messages": [{"role": "user", "content": user.strip()}, reply], "calls": calls}


# --- ToolACE ------------------------------------------------------------------------------------------------------
def _toolace_tool(t):
    p = dict(t.get("parameters") or {})
    if p.get("type") == "dict":
        p["type"] = "object"
    return {"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                             "parameters": p}}


def _pycalls(text, names):
    """'[A B(x="1", y=2), C()]' -> [["A B", {"x": "1", "y": 2}], ["C", {}]], tool names may contain spaces."""
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    alias = {}
    for k, n in enumerate(sorted(names, key=len, reverse=True)):
        a = f"__f{k}__"
        if n + "(" in text:
            text = text.replace(n + "(", a + "(")
            alias[a] = n
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.List):
        return None
    calls = []
    for c in node.elts:
        if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and not c.args):
            return None
        name = alias.get(c.func.id, c.func.id)
        if name not in names:
            return None
        try:
            calls.append([name, {kw.arg: ast.literal_eval(kw.value) for kw in c.keywords}])
        except (ValueError, SyntaxError):
            return None
    return calls


def toolace(path):
    for e in json.load(open(path)):
        try:
            tools = json.JSONDecoder().raw_decode(e["system"].split("invoke:\n", 1)[1].lstrip())[0]  # text follows
            conv = e["conversations"]
            if conv[0]["from"] != "user" or conv[1]["from"] != "assistant":
                continue
            names = {t["name"] for t in tools}
            reply = conv[1]["value"]
            calls = _pycalls(reply, names)
            if calls is None and reply.strip().startswith("["):
                continue  # looked like calls but did not parse
            yield example([_toolace_tool(t) for t in tools], conv[0]["value"], calls, None if calls else reply)
        except (ValueError, KeyError, IndexError, TypeError):
            continue


# --- Hermes -------------------------------------------------------------------------------------------------------
def hermes(path):
    for e in json.load(open(path)):
        try:
            conv = e["conversations"]
            sys_, user, gpt = conv[0], conv[1], conv[2]
            if (sys_["from"], user["from"], gpt["from"]) != ("system", "human", "gpt"):
                continue
            tools = json.loads(TOOLS_RE.findall(sys_["value"])[-1])  # the prompt mentions "<tools> </tools>" first
            bodies = CALL_RE.findall(gpt["value"])
            if bodies:
                calls = []
                for b in bodies:
                    c = json.loads(b)
                    calls.append([c["name"], c.get("arguments", {})])
                yield example(tools, user["value"], calls)
            else:
                yield example(tools, user["value"], None, gpt["value"])
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            continue


# --- Glaive -------------------------------------------------------------------------------------------------------
TURN_RE = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s*(.*?)(?=\n\n\n(?:USER|ASSISTANT|FUNCTION RESPONSE):|\Z)",
                     re.S)
GCALL_RE = re.compile(r"""<functioncall>\s*\{"name":\s*"([^"]+)",\s*"arguments":\s*'(.*)'\s*\}""", re.S)


def _glaive_tools(system):
    i = system.find("{")
    if i < 0:
        return []
    dec, tools, s = json.JSONDecoder(), [], system[i:]
    while s.strip():
        s = s.lstrip()
        obj, k = dec.raw_decode(s)
        tools.append({"type": "function", "function": obj})
        s = s[k:]
    return tools


def glaive(path):
    for e in json.load(open(path)):
        try:
            tools = _glaive_tools(e["system"])
            if not tools:
                continue
            turns = TURN_RE.findall(e["chat"])
            if len(turns) < 2 or turns[0][0] != "USER" or turns[1][0] != "ASSISTANT":
                continue
            user, reply = turns[0][1].strip(), turns[1][1].replace("<|endoftext|>", "").strip()
            m = GCALL_RE.search(reply)
            if m:
                names = {t["function"]["name"] for t in tools}
                if m.group(1) not in names:
                    continue
                yield example(tools, user, [[m.group(1), json.loads(m.group(2))]])
            elif "<functioncall>" not in reply:
                yield example(tools, user, None, reply)
        except (ValueError, KeyError, IndexError, TypeError):
            continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default="weights/Inkling-2-Mini")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--text-frac", type=float, default=0.15,
                    help="keep text (no-call) replies to at most this fraction of each source's call examples")
    a = ap.parse_args()

    rng = random.Random(0)
    examples = []
    for name, fn, path in (("toolace", toolace, "toolace/data.json"),
                           ("hermes", hermes, "hermes/func-calling-singleturn.json"),
                           ("glaive", glaive, "glaive/glaive-function-calling-v2.json")):
        ex = [x for x in fn(os.path.join(a.raw, path)) if x is not None]
        calls, text = [x for x in ex if x["calls"]], [x for x in ex if not x["calls"]]
        rng.shuffle(text)
        text = text[:int(a.text_frac * len(calls))]  # glaive alone has more text replies than calls
        print(f"{name}: {len(calls):,} with calls + {len(text):,} text replies (of {len(ex):,})", flush=True)
        examples += calls + text
    rng.shuffle(examples)
    val, train = examples[:a.val], examples[a.val:]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + "_sample.jsonl", "w") as f:  # a few converted examples, for checking by eye
        for e in examples[:20]:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with Pool(a.workers, initializer=sft_data._init, initargs=(a.tokenizer,)) as pool:
        for name, split in (("val", val), ("train", train)):
            packer = Packer(a.seq + 1, truncate=False)
            for r in pool.imap(render, split, chunksize=64):
                if r is not None:
                    packer.add(*r)
            packer.save(f"{a.out}_{name}")


if __name__ == "__main__":
    main()
