"""Hybrid local/global attention with sinks, output gate, short convs on K/V and relative position bias."""

import torch
import torch.nn as nn

from .config import InklingConfig
from .layers import DynamicShortConv, Linear, RelativePositionBias, ShortConv, l2_clip, log_length_scale, rms


class Attention(nn.Module):
    def __init__(self, cfg: InklingConfig, is_global: bool):
        super().__init__()
        self.is_global = is_global
        if is_global:
            H, KV, D, self.window, extent = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, None, cfg.rel_extent
        else:
            H, KV, D, self.window, extent = cfg.swa_n_heads, cfg.swa_n_kv_heads, cfg.swa_head_dim, cfg.window, cfg.window
        self.H, self.KV, self.D = H, KV, D
        self.cfg = cfg
        C = cfg.hidden_size
        self.wq = Linear(C, H * D)
        self.q_scale = nn.Parameter(torch.ones(H, D))
        self.wk = Linear(C, KV * D)
        self.wv = Linear(C, KV * D)
        if is_global:
            self.k_conv = DynamicShortConv(KV * D, C, KV, cfg.conv_kernel)
            self.v_conv = DynamicShortConv(KV * D, C, KV, cfg.conv_kernel)
        else:
            self.k_conv = ShortConv(KV * D, cfg.conv_kernel)
            self.v_conv = ShortConv(KV * D, cfg.conv_kernel)
        self.w_gate = Linear(C, H * D)
        self.wo = Linear(H * D, C)
        self.w_sink = Linear(C, H)
        self.rel = RelativePositionBias(C, H, cfg.d_rel, extent, cfg.rel_clip)

    def _conv(self, conv, x, cond, slot, i):
        state = None if slot is None else slot["conv"].get(i)
        y, new_state = conv(x, cond, state) if self.is_global else conv(x, state)
        if slot is not None:
            slot["conv"][i] = new_state
        return y

    def forward(self, xq, xk, xv, pos: torch.Tensor, slot: dict | None):
        """xq/xk/xv: [B, T, C] inputs of the Q/K/V projections. pos: [T] absolute positions.
        slot: this layer-visit's cache entry (dict) or None."""
        cfg, B, T = self.cfg, xq.shape[0], xq.shape[1]
        H, KV, D = self.H, self.KV, self.D
        tau = log_length_scale(pos, cfg.log_n_floor, cfg.log_alpha) if self.is_global else None

        q = l2_clip(self.wq(xq).view(B, T, H, D).float() * self.q_scale.float(), cfg.qk_clip)
        if tau is not None:
            q = q * tau[:, None, None]
        k = self._conv(self.k_conv, self.wk(xk), xk, slot, 0)
        v = self._conv(self.v_conv, self.wv(xv), xv, slot, 1)
        k = l2_clip(k.view(B, T, KV, D), cfg.qk_clip).transpose(1, 2)  # [B, KV, T, D]
        v = rms(v.view(B, T, KV, D), cfg.eps).transpose(1, 2)
        q = q.to(xq.dtype).transpose(1, 2)
        k, v = k.to(xq.dtype), v.to(xq.dtype)

        kpos = pos
        square = slot is None or "k" not in slot  # keys == queries: no earlier tokens cached
        if slot is not None:
            if "k" in slot:
                k = torch.cat([slot["k"], k], dim=2)
                v = torch.cat([slot["v"], v], dim=2)
                kpos = torch.cat([slot["kpos"], pos])
            keep = slice(None) if self.window is None else slice(-(self.window - 1), None)
            slot["k"], slot["v"], slot["kpos"] = k[:, :, keep], v[:, :, keep], kpos[keep]

        dist = pos[:, None] - kpos[None, :]  # [T, S]
        allowed = dist >= 0
        if self.window is not None:
            allowed &= dist < self.window

        rep = H // KV
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        logits = (q @ k.transpose(-1, -2)).float() * D**-0.5
        logits = logits + self.rel(xq, dist, tau, square=square)
        logits = logits.masked_fill(~allowed, float("-inf"))
        sink = self.w_sink(xq).float().transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
        p = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]
        out = (p.to(v.dtype) @ v).transpose(1, 2).reshape(B, T, H * D)
        out = (out.float() * torch.sigmoid(self.w_gate(xq).float())).to(xq.dtype)
        return self.wo(out)
