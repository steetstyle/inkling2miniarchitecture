"""Small building blocks. Precision-sensitive math runs in fp32 whatever the weight dtype."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Linear(nn.Linear):
    """nn.Linear without bias that casts its input to the weight dtype (lets fp32 and bf16 modules mix)."""

    def __init__(self, d_in: int, d_out: int, dtype=None):
        super().__init__(d_in, d_out, bias=False, dtype=dtype)

    def forward(self, x):
        return F.linear(x.to(self.weight.dtype), self.weight)


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Unweighted RMS normalisation over the last dim, in fp32."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return (self.weight.float() * rms(x, self.eps)).to(x.dtype)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Shrink vectors whose L2 norm exceeds `threshold`; shorter ones are untouched (fp32)."""
    x = x.float()
    n = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (n + 1e-6)).clamp(max=1.0)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def log_length_scale(pos: torch.Tensor, n_floor: int, alpha: float) -> torch.Tensor:
    """tau(pos) = 1 + alpha * log(max((pos+1)/n_floor, 1)). Grows logits slowly past n_floor tokens."""
    return 1.0 + alpha * torch.log(((pos + 1).float() / n_floor).clamp(min=1.0))


class ShortConv(nn.Module):
    """Causal depthwise conv with a residual: (conv(x) + x) / sqrt(k + 1).

    `weight[:, j]` multiplies the token k-1-j steps back (so the last tap is the current token).
    `state` holds the previous k-1 inputs for incremental decoding (zeros at the start).
    """

    def __init__(self, dim: int, k: int):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(dim, k))

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None):
        x = x.float()
        B, T, C = x.shape
        if state is None:
            state = x.new_zeros(B, self.k - 1, C)
        ctx = torch.cat([state.float(), x], dim=1)  # [B, k-1+T, C]
        if T <= 64 or x.device.type == "cpu":  # decode / CPU: k shifted multiply-adds (depthwise conv1d is slow there)
            w = self.weight.float()
            y = sum(ctx[:, j:j + T] * w[:, j] for j in range(self.k))
        else:
            y = F.conv1d(ctx.transpose(1, 2), self.weight.float().unsqueeze(1), groups=C).transpose(1, 2)
        return (y + x) / math.sqrt(self.k + 1), ctx[:, -(self.k - 1):]


class DynamicShortConv(nn.Module):
    """Causal conv whose taps are static per-channel weights plus per-token weights projected from `cond`,
    shared inside each head. Output (conv(x) + x) / sqrt(2k + 1). Used on K and V of global layers.

    `static[j]` multiplies the token j steps back (lag order).
    """

    def __init__(self, dim: int, cond_dim: int, n_heads: int, k: int):
        super().__init__()
        self.k, self.n_heads = k, n_heads
        self.static = nn.Parameter(torch.zeros(k, dim))
        self.proj = Linear(cond_dim, n_heads * k)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, state: torch.Tensor | None = None):
        x = x.float()
        B, T, C = x.shape
        H, k = self.n_heads, self.k
        taps = self.static.float().T.reshape(H, C // H, k) + self.proj(cond).float().view(B, T, H, 1, k)
        if state is None:
            state = x.new_zeros(B, k - 1, C)
        ctx = torch.cat([state.float(), x], dim=1)
        win = ctx.unfold(1, k, 1).flip(-1)  # [B, T, C, k], index = lag
        y = (win.view(B, T, H, C // H, k) * taps).sum(-1).reshape(B, T, C)
        return (y + x) / math.sqrt(2 * k + 1), ctx[:, -(k - 1):]


class RelativePositionBias(nn.Module):
    """bias[b,h,q,key] = r[b,q,h] . bank[:, q-key] for 0 <= q-key < extent, else 0.

    r is a per-token, per-head d_rel vector from the query input: a learned scale, an L2 clip and
    (global layers) the log length scale.
    """

    def __init__(self, dim: int, n_heads: int, d_rel: int, extent: int, clip: float):
        super().__init__()
        self.n_heads, self.d_rel, self.extent, self.clip = n_heads, d_rel, extent, clip
        self.w = Linear(dim, n_heads * d_rel)
        self.scale = nn.Parameter(torch.ones(n_heads, d_rel))
        self.bank = nn.Parameter(torch.empty(d_rel, extent))

    def forward(self, x: torch.Tensor, dist: torch.Tensor, tau: torch.Tensor | None, square: bool = False):
        """square=True: keys are exactly the query positions (no cache). Then entries above the diagonal
        are garbage (the caller masks them) and we skip the slow gather."""
        B, T, _ = x.shape
        H = self.n_heads
        r = l2_clip(self.w(x).view(B, T, H, self.d_rel).float() * self.scale.float(), self.clip)
        if tau is not None:
            r = r * tau[:, None, None]
        prof = (r @ self.bank.float()).transpose(1, 2)  # [B, H, T, extent], last index = distance
        if square:
            # Transformer-XL relative shift: distance-indexed rows -> [query, key] by pad + reshape
            prof = F.pad(prof, (0, T - self.extent)) if self.extent < T else prof[..., :T]
            y = F.pad(prof.flip(-1), (1, 0)).view(B, H, T + 1, T)[:, :, 1:]
            return y.reshape(B, H, T, T)
        idx = dist.clamp(0, self.extent - 1).expand(B, H, -1, -1)
        bias = prof.gather(-1, idx)
        return bias.masked_fill((dist < 0) | (dist >= self.extent), 0.0)
