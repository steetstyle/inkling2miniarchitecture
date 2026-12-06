"""Sparse MoE: sigmoid router with a selection-only bias (aux-loss-free balancing) + softcapped SwiGLU experts."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import InklingConfig
from .layers import softcap


class MoE(nn.Module):
    def __init__(self, cfg: InklingConfig):
        super().__init__()
        E, C, Fd = cfg.n_experts, cfg.hidden_size, cfg.moe_ffn
        self.cfg = cfg
        self.router = nn.Parameter(torch.empty(E, C, dtype=torch.float32))
        # added to scores only when choosing experts; nudged during training to balance load
        self.register_buffer("bias", torch.zeros(E, dtype=torch.float32))
        self.w_gate_up = nn.Parameter(torch.empty(E, 2 * Fd, C))
        self.w_down = nn.Parameter(torch.empty(E, C, Fd))
        # tokens routed to each expert in the last forward (for balancing and pruning)
        self.register_buffer("load", torch.zeros(E, dtype=torch.float32), persistent=False)
        # summed over every training forward until the trainer reads and resets it
        self.register_buffer("load_acc", torch.zeros(E, dtype=torch.float32), persistent=False)

    def route(self, x: torch.Tensor):
        scores = torch.sigmoid(F.linear(x.float(), self.router.float()))
        idx = torch.topk(scores + self.bias, self.cfg.top_k, dim=-1, sorted=False).indices
        w = scores.gather(-1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * self.cfg.route_scale
        return idx, w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        x = x.reshape(-1, C)
        idx, w = self.route(x)
        E = self.cfg.n_experts
        flat_e = idx.flatten()  # [N*k]
        counts = torch.bincount(flat_e, minlength=E)
        self.load = counts.float().detach()
        if self.training and torch.is_grad_enabled():  # skip the recompute pass of checkpointing
            self.load_acc += self.load
        # Block-grouped matmul: sort assignments by expert, pad each expert's rows to a multiple of BLOCK,
        # and run every BLOCK-row block against its own expert's weights in one bmm. Waste is < BLOCK rows per
        # expert however skewed the routing is, and the total is rounded so MPS sees only a few shapes.
        BLOCK = self.BLOCK
        order = flat_e.argsort(stable=True)
        e_sorted = flat_e[order]
        tok = order // self.cfg.top_k
        padded = (counts + BLOCK - 1) // BLOCK * BLOCK
        start_p = padded.cumsum(0) - padded
        rows = start_p[e_sorted] + torch.arange(len(order), device=x.device) - (counts.cumsum(0) - counts)[e_sorted]
        n_rows = int(padded.sum())
        n_alloc = -(-n_rows // 1024) * 1024
        n_blocks = n_alloc // BLOCK
        block_e = torch.repeat_interleave(torch.arange(E, device=x.device), padded // BLOCK, output_size=n_rows // BLOCK)
        block_e = torch.cat([block_e, block_e.new_zeros(n_blocks - len(block_e))])  # spare blocks: zero rows
        buf = x.new_zeros(n_alloc, C)
        buf[rows] = x[tok]
        buf = buf.view(n_blocks, BLOCK, C)
        g, u = torch.bmm(buf, self.w_gate_up[block_e].to(x.dtype).transpose(1, 2)).float().chunk(2, dim=-1)
        h = softcap(g, self.cfg.gate_softcap) * torch.sigmoid(g) * softcap(u, self.cfg.up_softcap)
        y = torch.bmm(h.to(x.dtype), self.w_down[block_e].to(x.dtype).transpose(1, 2)).view(n_alloc, C)[rows].float()
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        out.index_add_(0, tok, y * w.flatten()[order, None])
        return out.to(x.dtype).view(B, T, C)

    BLOCK = 64

    @torch.no_grad()
    def prune(self, keep: torch.Tensor):
        """Keep only the experts in `keep` (1-D index tensor). Mirrors 384 -> 128 pruning in midtraining."""
        self.router = nn.Parameter(self.router[keep].clone())
        self.bias = self.bias[keep].clone()
        self.w_gate_up = nn.Parameter(self.w_gate_up[keep].clone())
        self.w_down = nn.Parameter(self.w_down[keep].clone())
        self.load = self.load[keep].clone()
        self.load_acc = self.load_acc[keep].clone()
        self.cfg = type(self.cfg)(**{**self.cfg.__dict__, "n_experts": len(keep)})
