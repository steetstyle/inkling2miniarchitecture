"""Cached sampling."""

import torch

from .model import Cache


@torch.no_grad()
def generate(model, input_ids: torch.Tensor, max_new_tokens: int = 64, temperature: float = 0.0,
             top_p: float = 1.0, eos_token_id: int | None = None, stream=None) -> torch.Tensor:
    """input_ids: [1, T]. temperature 0 = greedy. `stream(token_id)` is called for each new token."""
    cache = Cache()
    logits = model(input_ids, cache=cache, last_only=True)[:, -1]
    out = []
    for _ in range(max_new_tokens):
        if temperature == 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temperature, -1)
            if top_p < 1.0:
                sp, si = probs.sort(-1, descending=True)
                sp[(sp.cumsum(-1) - sp) > top_p] = 0
                probs = torch.zeros_like(probs).scatter(-1, si, sp)
            nxt = torch.multinomial(probs / probs.sum(-1, keepdim=True), 1)
        tok = int(nxt)
        out.append(tok)
        if stream:
            stream(tok)
        if eos_token_id is not None and tok == eos_token_id:
            break
        logits = model(nxt, cache=cache)[:, -1]
    return torch.tensor(out)
