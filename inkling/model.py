"""Inkling 2 Mini text model: prelude -> looped core (N passes, shared weights) -> coda,
with block attention residuals instead of a plain residual stream."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .attention import Attention
from .config import InklingConfig
from .layers import DynamicShortConv, Linear, RelativePositionBias, RMSNorm, ShortConv, rms, softcap
from .moe import MoE


class DepthAttention(nn.Module):
    """Attention across depth at one position: learned queries over RMS-normed
    [finished block summaries..., current partial sum]. Zero-init queries = uniform average."""

    def __init__(self, dim: int, n_queries: int = 1):
        super().__init__()
        # n_queries=0: the caller always passes its own query
        self.query = nn.Parameter(torch.zeros(n_queries, dim, dtype=torch.float32)) if n_queries else None

    def forward(self, blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor | None = None):
        # blocks: [B, T, N, C], partial: [B, T, C] -> [B, T, nq, C] (fp32)
        src = rms(torch.cat([blocks, partial.unsqueeze(-2)], dim=-2))
        q = (self.query if query is None else query).float()
        w = torch.softmax(torch.einsum("btnc,qc->btqn", src, q) * src.shape[-1] ** -0.5, dim=-1)
        return torch.einsum("btqn,btnc->btqc", w, src)


class MessageGate(nn.Module):
    """Mix a message from the previous loop pass into a stream: (1 - tanh f) * h + tanh(m) * msg,
    with f, m from a rank-r projection of [rms(h), rms(msg)]."""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.down = Linear(2 * dim, rank)
        self.forget = Linear(rank, dim, dtype=torch.float32)
        self.message = Linear(rank, dim, dtype=torch.float32)

    def forward(self, h, msg):
        h, msg = h.float(), msg.float()
        g = self.down(torch.cat([rms(h), rms(msg)], dim=-1)).float()
        return (1 - torch.tanh(self.forget(g))) * h + torch.tanh(self.message(g)) * msg


class DecoderLayer(nn.Module):
    def __init__(self, cfg: InklingConfig, idx: int):
        super().__init__()
        C = cfg.hidden_size
        self.idx = idx
        self.is_global = cfg.is_global(idx)
        self.is_loop = cfg.is_loop(idx)
        self.is_boundary = idx % cfg.layers_per_block == 0  # input becomes a finished block summary
        self.attn_in = DepthAttention(C, 3 if self.is_global else 1) if idx > 0 else None
        self.mlp_in = DepthAttention(C)
        if self.is_global:
            self.norm_q, self.norm_k, self.norm_v = RMSNorm(C, cfg.eps), RMSNorm(C, cfg.eps), RMSNorm(C, cfg.eps)
        else:
            self.norm_in = RMSNorm(C, cfg.eps)
        self.norm_mlp = RMSNorm(C, cfg.eps)
        self.attn = Attention(cfg, self.is_global)
        self.conv_attn = ShortConv(C, cfg.conv_kernel)
        self.moe = MoE(cfg)
        self.conv_mlp = ShortConv(C, cfg.conv_kernel)
        if self.is_loop:
            self.gate_q, self.gate_k, self.gate_v, self.gate_mlp = (
                MessageGate(C, cfg.loop_gate_rank) for _ in range(4)
            )

    def forward(self, h, blocks, msgs, pos, slot):
        dtype = h.dtype
        if self.attn_in is None:
            xq = xk = xv = h
        else:
            a = self.attn_in(blocks, h)
            xq, xk, xv = a.unbind(-2) if self.is_global else (a[..., 0, :],) * 3
        if msgs is not None:
            mq, mk, mv, mm = msgs.unbind(-2)
            xq, xk, xv = self.gate_q(xq, mq), self.gate_k(xk, mk), self.gate_v(xv, mv)
        if self.is_global:
            xq, xk, xv = self.norm_q(xq), self.norm_k(xk), self.norm_v(xv)
        else:
            xq, xk, xv = self.norm_in(xq), self.norm_in(xk), self.norm_in(xv)

        a = self.attn(xq.to(dtype), xk.to(dtype), xv.to(dtype), pos, slot)
        a, s = self.conv_attn(a, None if slot is None else slot["conv"].get(2))
        if slot is not None:
            slot["conv"][2] = s

        if self.is_boundary:  # the incoming stream closes a block; the new partial sum starts here
            blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
            partial = a
        else:
            partial = h.float() + a

        m = self.mlp_in(blocks, partial)[..., 0, :]
        if msgs is not None:
            m = self.gate_mlp(m, mm)
        m = self.moe(self.norm_mlp(m).to(dtype))
        m, s = self.conv_mlp(m, None if slot is None else slot["conv"].get(3))
        if slot is not None:
            slot["conv"][3] = s
        return (partial + m).to(dtype)


class Cache:
    """Per layer-visit state: one slot per (layer, pass). Holds K/V (sliding layers keep only the last
    window-1 tokens) and the 4 short-conv states. Each loop pass has its own slots."""

    def __init__(self):
        self.slots: dict[tuple[int, int], dict] = {}
        self.seen = 0

    def slot(self, layer: int, pass_idx: int) -> dict:
        return self.slots.setdefault((layer, pass_idx), {"conv": {}})


class Inkling(nn.Module):
    def __init__(self, cfg: InklingConfig):
        super().__init__()
        self.cfg = cfg
        C = cfg.hidden_size
        self.embed = nn.Embedding(cfg.vocab_size, C)
        self.embed_norm = RMSNorm(C, cfg.eps)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_layers))
        # one query per (loop layer, Q/K/V/MLP) reading the previous pass's states
        self.msg_query = nn.Parameter(torch.zeros(cfg.n_loop_layers, 4, C, dtype=torch.float32))
        self.msg_attn = DepthAttention(C, n_queries=0)
        self.final_in = DepthAttention(C)
        self.norm = RMSNorm(C, cfg.eps)
        self.lm_head = Linear(C, cfg.unpadded_vocab_size)
        self.grad_checkpoint = False

    # ---- forward ----------------------------------------------------------
    def _run(self, layer, h, blocks, msgs, pos, cache, pass_idx):
        slot = None if cache is None else cache.slot(layer.idx, pass_idx)
        if self.grad_checkpoint and self.training:
            out = checkpoint(layer, h, blocks, msgs, pos, slot, use_reentrant=False)
        else:
            out = layer(h, blocks, msgs, pos, slot)
        if layer.is_boundary:
            blocks = torch.cat([blocks, h.unsqueeze(-2)], dim=-2)
        return out, blocks

    def hidden(self, input_ids=None, inputs_embeds=None, cache: Cache | None = None, loop_passes: int | None = None):
        cfg = self.cfg
        passes = cfg.loop_passes if loop_passes is None else loop_passes
        h = self.embed_norm(self.embed(input_ids)) if inputs_embeds is None else inputs_embeds
        B, T, C = h.shape
        start = 0 if cache is None else cache.seen
        pos = torch.arange(start, start + T, device=h.device)
        blocks = h.new_zeros(B, T, 0, C)
        L0, L1 = cfg.loop_start, cfg.loop_end

        for layer in self.layers[:L0]:
            h, blocks = self._run(layer, h, blocks, None, pos, cache, 0)
        pre_h, pre_blocks = h, blocks
        n_pre = blocks.shape[-2]

        for p in range(passes):
            if p == 0:
                msgs_src = None
            else:
                # previous pass: its block summaries (minus the first, which equals the prelude output)
                # plus its final stream
                msgs_src = (blocks[..., n_pre + 1:, :], h)
                h, blocks = pre_h, pre_blocks
            for j, layer in enumerate(self.layers[L0:L1]):
                msgs = None if msgs_src is None else self.msg_attn(*msgs_src, query=self.msg_query[j])
                h, blocks = self._run(layer, h, blocks, msgs, pos, cache, p)

        for layer in self.layers[L1:]:
            h, blocks = self._run(layer, h, blocks, None, pos, cache, 0)

        if cache is not None:
            cache.seen += T
        h = self.final_in(blocks, h)[..., 0, :]
        return self.norm(h).to(blocks.dtype)

    def forward(self, input_ids=None, inputs_embeds=None, cache=None, loop_passes=None, last_only=False):
        h = self.hidden(input_ids, inputs_embeds, cache, loop_passes)
        if last_only:
            h = h[:, -1:]
        return softcap(self.lm_head(h).float(), self.cfg.logit_softcap)

    def loss(self, input_ids, targets, chunk: int = 2048, loop_passes=None, ignore_index: int = -100,
             weights=None):
        """Mean next-token cross-entropy without materialising all logits: the lm_head + softmax run in
        checkpointed chunks of `chunk` positions (the 200k vocab makes full logits the biggest tensor).
        `weights` (same shape as targets, optional): per-token weights; the result is then the weighted mean."""
        h = self.hidden(input_ids, loop_passes=loop_passes).flatten(0, 1)
        t = targets.flatten()
        w = None if weights is None else weights.flatten().float()

        def piece(hc, tc, wc=None):
            logits = softcap(self.lm_head(hc).float(), self.cfg.logit_softcap)
            if wc is None:
                return F.cross_entropy(logits, tc, ignore_index=ignore_index, reduction="sum")
            return (F.cross_entropy(logits, tc, ignore_index=ignore_index, reduction="none") * wc).sum()

        total = h.new_zeros((), dtype=torch.float32)
        for s in range(0, h.shape[0], chunk):
            args = (h[s:s + chunk], t[s:s + chunk]) + (() if w is None else (w[s:s + chunk],))
            total = total + checkpoint(piece, *args, use_reentrant=False)
        valid = t != ignore_index
        if w is None:
            return total / valid.sum().clamp(min=1)
        return total / (w * valid).sum().clamp(min=1e-6)

    # ---- training helpers -----------------------------------------------------
    def moe_layers(self):
        return [layer.moe for layer in self.layers]

    @torch.no_grad()
    def init_weights(self, std: float | None = None):
        """Fresh-training init (our choice; the official recipe is not published)."""
        std = self.cfg.init_std if std is None else std
        for m in self.modules():
            if isinstance(m, Linear):
                nn.init.normal_(m.weight, std=std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=1.0)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)
            elif isinstance(m, ShortConv):  # unit-scale taps: (conv + x)/sqrt(k+1) keeps variance ~1
                nn.init.normal_(m.weight, std=1.0 / math.sqrt(m.k))
            elif isinstance(m, DynamicShortConv):
                nn.init.normal_(m.static, std=1.0 / math.sqrt(m.k))
            elif isinstance(m, RelativePositionBias):
                nn.init.normal_(m.bank, std=std)
                nn.init.ones_(m.scale)
            elif isinstance(m, Attention):
                nn.init.ones_(m.q_scale)
                nn.init.normal_(m.wo.weight, std=std / math.sqrt(2 * self.cfg.num_layers))
            elif isinstance(m, MoE):
                nn.init.normal_(m.router, std=std)
                nn.init.normal_(m.w_gate_up, std=std)
                nn.init.normal_(m.w_down, std=std / math.sqrt(2 * self.cfg.num_layers))
                m.bias.zero_()
            elif isinstance(m, MessageGate):  # starts fully closed: pass 2+ begins as a copy of pass 1
                nn.init.zeros_(m.forget.weight)
                nn.init.zeros_(m.message.weight)
            elif isinstance(m, DepthAttention) and m.query is not None:
                nn.init.zeros_(m.query)
        nn.init.zeros_(self.msg_query)

    def num_params(self):
        total = sum(p.numel() for p in self.parameters())
        E, k = self.cfg.n_experts, self.cfg.top_k
        expert = sum(m.w_gate_up.numel() + m.w_down.numel() for m in self.moe_layers())
        active = total - expert + expert * k / E - self.embed.weight.numel()
        return {"total": total, "active_no_embed": int(active)}
