"""Cascade router: keep the nano answer when it passes cheap checks, else use the 26B answer.

    python scripts/cascade.py NANO.jsonl [BIG.jsonl|-] [TEST.jsonl] [--numbers]

Checks on the nano output (no model needed):
  - generation finished and every tool-call body is valid JSON
  - at least one call made (a no-call answer is escalated: we cannot tell refusal from failure)
  - every called function exists in the offered tools
  - every required parameter present, no unknown parameters
  - every string argument (> 3 chars) appears in the user message (catches copy errors such as names, IDs)
  - --numbers: every number argument appears in the user message too (catches guessed values: coordinates,
    defaults the user never asked for)
"""

import json
import re
import sys

CALL_RE = re.compile(r"<\|message_model\|>([^<]*)<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", re.S)


def schemas(tools):
    out = {}
    for t in tools:
        f = t.get("function", t)
        p = f.get("parameters") or {}
        if "properties" in p:
            props, req = set(p["properties"]), set(p.get("required", []))
        else:  # flat format: {param: {description, type, default?}}
            props = set(p)
            req = {k for k, v in p.items() if isinstance(v, dict) and "default" not in v and "optional" not in str(v.get("type", ""))}
        out[f.get("name")] = (props, req)
    return out


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)


def numbers(v):
    if isinstance(v, bool):
        return
    if isinstance(v, (int, float)):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from numbers(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from numbers(x)


def number_in(x, text):
    forms = {str(x)}
    if isinstance(x, float) and x.is_integer():
        forms.add(str(int(x)))
    return any(re.search(r"(?<![\d.])" + re.escape(f) + r"(?![\d])", text.replace(",", "")) for f in forms)


CHECK_NUMBERS = False


def passes(rec, ex):
    text = rec["output"]
    if "<|content_model_end_sampling|>" not in text:
        return False, "unfinished"
    bodies = CALL_RE.findall(text)
    if not bodies:
        return False, "no call"
    sch, user = schemas(ex["tools"]), ex["messages"][0]["content"].lower()
    for _, body in bodies:
        try:
            obj = json.loads(body)
            name, args = obj["name"], obj.get("args", {})
        except (ValueError, KeyError, TypeError):
            return False, "bad json"
        if name not in sch:
            return False, "unknown function"
        props, req = sch[name]
        if not isinstance(args, dict) or (req - set(args)) or (props and set(args) - props):
            return False, "params"
        for s in strings(args):
            if len(s) > 3 and s.lower() not in user:
                return False, "string not in prompt"
        if CHECK_NUMBERS:
            for x in numbers(args):
                if not number_in(x, user):
                    return False, "number not in prompt"
    return True, "ok"


def main():
    global CHECK_NUMBERS
    if "--numbers" in sys.argv:
        CHECK_NUMBERS = True
        sys.argv.remove("--numbers")
    nano = [json.loads(line) for line in open(sys.argv[1])]
    big = [json.loads(line) for line in open(sys.argv[2])] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    tests = [json.loads(line) for line in open(sys.argv[3] if len(sys.argv) > 3 else "data/sft/toolcall_test.jsonl")]
    n = len(big) if big else len(nano)
    kept, reasons, cascade = 0, {}, 0
    kept_ok = esc_nano_ok = 0
    for i in range(n):
        ok, why = passes(nano[i], tests[i])
        reasons[why] = reasons.get(why, 0) + 1
        if ok:
            kept += 1
            kept_ok += nano[i]["exact"]
            cascade += nano[i]["exact"]
        else:
            esc_nano_ok += nano[i]["exact"]
            if big:
                cascade += big[i]["exact"]
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"  # noqa: E731
    print(f"tests: {n}")
    print(f"nano alone:  {pct(sum(r['exact'] for r in nano[:n]), n)}")
    if big:
        print(f"26B alone:   {pct(sum(r['exact'] for r in big), n)}")
    print(f"kept by nano: {kept} ({pct(kept, n)}), correct among kept: {pct(kept_ok, kept)}")
    print(f"escalated:    {n - kept} ({pct(n - kept, n)}), nano would have been right on {esc_nano_ok}")
    print(f"escalation reasons: {reasons}")
    if big:
        print(f"cascade:     {pct(cascade, n)}  (26B used on {n - kept}/{n} = {pct(n - kept, n)} of requests)")


if __name__ == "__main__":
    main()
