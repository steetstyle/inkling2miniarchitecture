"""Grammar-constrained decoding for tool calls in the native Inkling format.

The model's output is a sequence of messages, each one of
    <|message_model|><|content_text|> free text <|end_message|>
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
followed by <|content_model_end_sampling|>.

At each step we try the model's top-k tokens in order and keep the first one that leaves the output a valid
prefix of that grammar, checked character by character against the offered tools:
  - NAME must be one of the offered functions; the JSON scaffolding around args is fixed
  - args keys must be parameters of that function (each at most once); with require=True the object can only
    close once every required parameter is present
  - str parameters get a JSON string, int/float parameters a JSON number, bool a JSON boolean; other types
    (arrays, objects, unions) take any JSON value
  - copy=True: while a string value is a 5+ character span of the user message (with a letter in it) that is
    cut mid-word wherever it occurs there, it must keep copying and may not close (catches truncated IDs and
    garbled names; values may still be composed from copied words at word boundaries). A value whose first
    2+ characters start a quoted span of the message ('abc123', "Shape of You") must copy that whole span.
If no top-k token passes, the copy rule is dropped for that step; if still none passes, decoding stops
constraining and continues greedily.
"""

import re

import torch

from .model import Cache

SPECIAL = {"<|message_model|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|end_message|>",
           "<|content_model_end_sampling|>"}
NUM_PREFIX = re.compile(r"-?(0|[1-9]\d*)?(\.\d*)?([eE][+-]?\d*)?")
NUM_FULL = re.compile(r"-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?")


def _schema(tools):
    """-> {name: {param: kind}}, {name: required set}. kind in str/num/bool/any."""
    params, required = {}, {}
    for t in tools:
        f = t.get("function", t)
        p = f.get("parameters") or {}
        if "properties" in p:  # JSON schema
            props, req = p["properties"], set(p.get("required", []))
            kinds = {k: {"string": "str", "boolean": "bool"}.get(v.get("type") if isinstance(v, dict) and
                                                                  isinstance(v.get("type"), str) else None, "any")
                     for k, v in props.items()}
        else:  # flat {param: {"type": "int, optional", "default": ...}}
            props, kinds, req = p, {}, set()
            for k, v in p.items():
                ty = str(v.get("type", "")) if isinstance(v, dict) else ""
                base = ty.split(",")[0].strip()
                kinds[k] = {"str": "str", "int": "num", "float": "num", "bool": "bool"}.get(base, "any")
                if "optional" not in ty and not (isinstance(v, dict) and "default" in v):
                    req.add(k)
        params[f.get("name")], required[f.get("name")] = kinds, req
    return params, required


class State:
    """Parser position. Plain fields only, so clone() is a cheap shallow copy."""
    __slots__ = ("mode", "nmsg", "name", "fixed", "obj", "key", "used", "kind", "val", "depth", "in_str", "esc",
                 "copy_ok")

    def __init__(self):
        self.mode, self.nmsg, self.name, self.fixed = "start", 0, "", ""
        self.obj, self.key, self.used, self.kind, self.val = "", "", (), "", ""
        self.depth, self.in_str, self.esc, self.copy_ok = 0, False, False, True

    def clone(self):
        s = State.__new__(State)
        for f in State.__slots__:
            setattr(s, f, getattr(self, f))
        return s


class ToolCallGrammar:
    def __init__(self, tools, user_text, copy=True, require=True, types=True):
        self.params, self.required = _schema(tools)
        self.names = list(self.params)
        self.user, self.copy, self.require, self.types = user_text, copy, require, types
        # quoted spans of the message: 'abc123' or "Shape of You" (an apostrophe inside a word does not open one)
        self.quoted = [a or b for a, b in re.findall(r"(?<!\w)'([^'\n]{2,}?)'(?!\w)|\"([^\"\n]{2,}?)\"", user_text)]

    # --- top level -------------------------------------------------------------------------------------------
    def feed(self, st, piece, special, strict=True):
        """Advance a clone of `st` by one token (`special`: the token is one of SPECIAL). -> new state or None."""
        s = st.clone()
        if special:
            return self._symbol(s, piece)
        for ch in piece:
            if not self._char(s, ch, strict):
                return None
        return s

    def _symbol(self, s, sym):
        m = s.mode
        if m == "start":
            if sym == "<|message_model|>":
                s.mode, s.name = "after_mm", ""
                return s
            if sym == "<|content_model_end_sampling|>" and s.nmsg > 0:
                s.mode = "done"
                return s
        elif m == "after_mm" and sym == "<|content_text|>":
            s.mode = "text"
            return s
        elif m == "text" and sym == "<|end_message|>":
            s.mode, s.nmsg = "start", s.nmsg + 1
            return s
        elif m == "name" and sym == "<|content_invoke_tool_json|>" and s.name in self.params:
            s.mode, s.fixed = "fixed", '{"name":"%s","args":' % s.name
            return s
        elif m == "end_json" and sym == "<|end_message|>":
            s.mode, s.nmsg = "start", s.nmsg + 1
            return s
        return None

    def _char(self, s, ch, strict):
        m = s.mode
        if m == "text":
            return True
        if m in ("after_mm", "name"):
            s.mode, s.name = "name", s.name + ch
            return any(n.startswith(s.name) for n in self.names)
        if m == "fixed":
            if ch != s.fixed[0]:
                return False
            s.fixed = s.fixed[1:]
            if not s.fixed:
                s.mode, s.obj, s.used = "args", "open", ()
            return True
        if m == "args":
            return self._args(s, ch, strict)
        if m == "after_args":
            if ch == "}":
                s.mode = "end_json"
                return True
            return ch in " \n"
        return False

    # --- the args object -------------------------------------------------------------------------------------
    def _args(self, s, ch, strict):
        o, kinds = s.obj, self.params[s.name]
        if o == "open":
            if ch == "{":
                s.obj = "key_or_close"
                return True
            return ch in " \n"
        if o in ("key_or_close", "comma_or_close"):
            if ch in " \n":
                return True
            if ch == "}":
                if self.require and not self.required[s.name] <= set(s.used):
                    return False
                s.mode = "after_args"
                return True
            if o == "key_or_close" and ch == '"':
                s.obj, s.key = "key", ""
                return True
            if o == "comma_or_close" and ch == ",":
                s.obj = "key_start"
                return True
            return False
        if o == "key_start":
            if ch == '"':
                s.obj, s.key = "key", ""
                return True
            return ch in " \n"
        if o == "key":
            if ch == '"':
                if s.key not in kinds or s.key in s.used:
                    return False
                s.obj, s.used = "colon", s.used + (s.key,)
                return True
            s.key += ch
            return any(k.startswith(s.key) and k not in s.used for k in kinds)
        if o == "colon":
            if ch == ":":
                s.obj, s.kind, s.val, s.depth, s.in_str, s.esc, s.copy_ok = "value", "", "", 0, False, False, True
                return True
            return ch in " \n"
        if o == "value":
            return self._value(s, ch, strict, kinds[s.key] if self.types else "any")
        return False

    def _end_value(self, s, ch):
        """A scalar ended on `ch` (',' or '}'): hand `ch` to the object."""
        s.obj = "comma_or_close"
        return self._args(s, ch, True)

    def _value(self, s, ch, strict, want):
        if not s.kind:  # first character decides the value's shape
            if ch in " \n":
                return True
            if ch == '"':
                if want not in ("str", "any"):
                    return False
                s.kind, s.in_str = "str", True
                return True
            if ch in "-0123456789":
                if want not in ("num", "any"):
                    return False
                s.kind, s.val = "num", ch
                return bool(NUM_PREFIX.fullmatch(s.val))
            if ch in "tf":
                if want not in ("bool", "any"):
                    return False
                s.kind, s.val = "lit", ch
                return True
            if ch == "n":
                if want != "any":
                    return False
                s.kind, s.val = "lit", ch
                return True
            if ch in "[{":
                if want != "any":
                    return False
                s.kind, s.depth = "nest", 1
                return True
            return False
        if s.kind == "str":
            return self._string(s, ch, strict)
        if s.kind == "num":
            if ch in ",}":
                return bool(NUM_FULL.fullmatch(s.val)) and self._end_value(s, ch)
            s.val += ch
            return bool(NUM_PREFIX.fullmatch(s.val))
        if s.kind == "lit":
            if ch in ",}":
                return s.val in ("true", "false", "null") and self._end_value(s, ch)
            s.val += ch
            return any(w.startswith(s.val) for w in ("true", "false", "null"))
        if s.kind == "nest":
            if s.in_str:
                if s.esc:
                    s.esc = False
                elif ch == "\\":
                    s.esc = True
                elif ch == '"':
                    s.in_str = False
                return ord(ch) >= 0x20
            if ch == '"':
                s.in_str = True
            elif ch in "[{":
                s.depth += 1
            elif ch in "]}":
                s.depth -= 1
                if s.depth == 0:
                    s.kind = "done"
            return True
        if s.kind == "done":  # after a string or nested value
            if ch in " \n":
                return True
            return ch in ",}" and self._end_value(s, ch)
        return False

    def _string(self, s, ch, strict):
        if ord(ch) < 0x20:  # raw control characters are invalid JSON
            return False
        if s.esc:
            s.esc, s.val = False, s.val + "\\" + ch
            return ch in '"\\/bfnrtu'
        rule = strict and self.copy and s.copy_ok
        quoted = [q for q in self.quoted if q.startswith(s.val)] \
            if rule and len(s.val) >= 2 and s.val not in self.quoted else []
        if quoted:  # the value so far starts a quoted span of the message: copy at least one whole span
            if ch == '"' or not any(q.startswith(s.val + ch) for q in quoted):
                return False
            s.val += ch
            return True
        copying = rule and len(s.val) >= 5 and re.search(r"[A-Za-z]", s.val) \
            and s.val in self.user and not self._boundary(s.val)
        if ch == "\\":
            if copying:
                return False
            s.esc = True
            return True
        if ch == '"':
            if copying:
                return False
            s.kind = "done"
            return True
        if copying and s.val + ch not in self.user:
            return False
        s.val += ch
        if not strict:
            s.copy_ok = False  # we left the prompt once; stop enforcing copy for this value
        return True

    def _boundary(self, v):
        """Does `v` occur in the user message ending at a word boundary (its last character or the next one in
        the message is not a word character)? Only spans cut mid-word everywhere are forced to keep copying."""
        if not _word(v[-1]):
            return True
        i = self.user.find(v)
        while i >= 0:
            j = i + len(v)
            if j == len(self.user) or not _word(self.user[j]):
                return True
            i = self.user.find(v, i + 1)
        return False


def _word(c):
    return c.isalnum() or c in "_-"


@torch.no_grad()
def generate_constrained(model, input_ids, tok, grammar, max_new_tokens=256, eos_token_id=None, topk=64):
    """Greedy decoding under `grammar` (see module docstring). input_ids: [1, T]. -> tensor of new ids."""
    special_ids = {tok.convert_tokens_to_ids(t): t for t in SPECIAL}
    cache = Cache()
    logits = model(input_ids, cache=cache, last_only=True)[:, -1]
    out, text, st = [], "", State()
    for _ in range(max_new_tokens):
        cand = logits[0].float().topk(topk).indices.tolist()
        nxt = None
        if st is not None:
            for strict in (True, False):
                for c in cand:
                    if c in special_ids:
                        piece, sp = special_ids[c], True
                    else:
                        piece, sp = tok.decode(out + [c], skip_special_tokens=False)[len(text):], False
                    ns = grammar.feed(st, piece, sp, strict)
                    if ns is not None:
                        nxt, st = c, ns
                        break
                if nxt is not None:
                    break
            if nxt is None:
                st = None  # nothing in the top-k fits: give up constraining
        if nxt is None:
            nxt = cand[0]
        out.append(nxt)
        text = tok.decode(out, skip_special_tokens=False)
        if eos_token_id is not None and nxt == eos_token_id:
            break
        logits = model(torch.tensor([[nxt]], device=input_ids.device), cache=cache)[:, -1]
    return torch.tensor(out)
