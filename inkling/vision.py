"""Vision tower (ViT with CLS token, 2-D axial RoPE, interpolated learned position grid, layer scale)
and the image+text wrapper that splices projected image features into the token stream."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import InklingConfig
from .model import Cache, Inkling


@dataclass
class VisionConfig:
    hidden_size: int = 1024
    num_layers: int = 23
    n_heads: int = 16
    mlp_ratio: float = 4.0
    patch: int = 20  # pixels per native patch side
    merge: int = 2  # m x m native patches -> one language-model token
    grid: int = 32  # learned position grid side
    proj_hidden: int = 4096
    text_hidden: int = 2304
    channels: int = 3
    eps: float = 1e-5
    rope_theta: float = 10000.0
    layer_scale_init: float = 0.1

    @classmethod
    def from_hf(cls, v: dict) -> "VisionConfig":
        rope = v.get("rope_parameters") or {}
        return cls(
            hidden_size=v.get("hidden_size", 1024), num_layers=v.get("num_hidden_layers", 23),
            n_heads=v.get("num_attention_heads", 16), mlp_ratio=v.get("mlp_ratio", 4.0),
            patch=v.get("patch_size", v.get("native_patch_size", 20)),
            merge=v.get("spatial_merge_size", v.get("adapter_merge_size", 2)),
            grid=v.get("posemb_grid_size", 32), proj_hidden=v.get("projection_hidden_dim", 4096),
            text_hidden=v.get("text_hidden_size", 2304), channels=v.get("num_channels", 3),
            eps=v.get("layer_norm_eps", 1e-5), rope_theta=rope.get("rope_theta", 10000.0),
        )


def _rotate_pairs(x):
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((-b, a), dim=-1).flatten(-2)


class VisionBlock(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        C = c.hidden_size
        self.n_heads = c.n_heads
        self.norm1, self.norm2 = nn.LayerNorm(C, eps=c.eps), nn.LayerNorm(C, eps=c.eps)
        self.q, self.k, self.v, self.o = (nn.Linear(C, C) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(C, int(C * c.mlp_ratio)), nn.Linear(int(C * c.mlp_ratio), C)
        self.scale1 = nn.Parameter(torch.full((C,), c.layer_scale_init))
        self.scale2 = nn.Parameter(torch.full((C,), c.layer_scale_init))

    def forward(self, x, cos, sin, lengths):
        N, C = x.shape
        H = self.n_heads
        h = self.norm1(x)
        q, k, v = (proj(h).view(N, H, C // H) for proj in (self.q, self.k, self.v))
        q = (q.float() * cos + _rotate_pairs(q.float()) * sin).to(x.dtype)
        k = (k.float() * cos + _rotate_pairs(k.float()) * sin).to(x.dtype)
        outs = []  # attention stays inside each image
        for qi, ki, vi in zip(q.split(lengths), k.split(lengths), v.split(lengths)):
            a = torch.softmax((qi.transpose(0, 1) @ ki.permute(1, 2, 0)).float() * (C // H) ** -0.5, -1)
            outs.append((a.to(vi.dtype) @ vi.transpose(0, 1)).transpose(0, 1).reshape(-1, C))
        x = x + self.scale1 * self.o(torch.cat(outs))
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class VisionTower(nn.Module):
    def __init__(self, c: VisionConfig):
        super().__init__()
        self.c = c
        C = c.hidden_size
        self.patch_embed = nn.Linear(c.channels * c.patch**2, C, bias=False)
        self.pos_grid = nn.Parameter(torch.zeros(c.grid * c.grid, C))
        self.cls = nn.Parameter(torch.zeros(C))
        self.cls_pos = nn.Parameter(torch.zeros(C))
        self.pre_norm = nn.LayerNorm(C, eps=c.eps)
        self.blocks = nn.ModuleList(VisionBlock(c) for _ in range(c.num_layers))
        self.proj1 = nn.Linear(c.merge**2 * C, c.proj_hidden, bias=False)
        self.proj2 = nn.Linear(c.proj_hidden, c.text_hidden, bias=False)
        hd = C // c.n_heads // 2  # half the head dim per spatial axis
        self.register_buffer("inv_freq", 1.0 / c.rope_theta ** (torch.arange(0, hd, 2).float() / hd), persistent=False)

    def _block_order(self, h, w):
        """(row, col) of each patch in merge-block order: block row, block col, in-block row, in-block col."""
        m = self.c.merge
        r, c = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        f = lambda t: t.reshape(h // m, m, w // m, m).transpose(1, 2).flatten()  # noqa: E731
        return f(r), f(c)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """pixel_values: [n_tokens, m*patch, m*patch, channels] in [-1, 1], one entry per language-model image
        token (raster order of tokens). grid_thw: [n_images, 3] in language-model tokens.
        Returns [n_tokens, text_hidden]."""
        c, dev = self.c, pixel_values.device
        m, p, C = c.merge, c.patch, c.hidden_size
        x = pixel_values.to(self.patch_embed.weight.dtype)
        x = x.reshape(-1, m, p, m, p, x.shape[-1]).transpose(2, 3).reshape(-1, p * p * x.shape[-1])
        x = self.patch_embed(x)

        seqs, rows, cols = [], [], []
        grid = self.pos_grid.T.reshape(1, C, c.grid, c.grid).float()
        n = 0
        for t, gh, gw in grid_thw.tolist():
            h, w = gh * m, gw * m
            r, col = self._block_order(h, w)
            pos = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)[0]  # [C, h, w]
            pos = pos[:, r, col].T.repeat(t, 1)
            patches = x[n:n + t * h * w] + pos.to(x.dtype)
            n += t * h * w
            seqs.append(torch.cat([(self.cls + self.cls_pos).to(x.dtype)[None], patches]))
            rows.append(torch.cat([torch.zeros(1), r.repeat(t) + 1.0]))
            cols.append(torch.cat([torch.zeros(1), col.repeat(t) + 1.0]))
        lengths = [s.shape[0] for s in seqs]
        x = self.pre_norm(torch.cat(seqs))

        fr = torch.cat(rows).to(dev)[:, None] * self.inv_freq
        fc = torch.cat(cols).to(dev)[:, None] * self.inv_freq
        ang = torch.cat([fc, fr], dim=-1).repeat_interleave(2, dim=-1)[:, None]  # width freqs, then height
        cos, sin = ang.cos(), ang.sin()
        for blk in self.blocks:
            x = blk(x, cos, sin, lengths)

        keep = torch.ones(x.shape[0], dtype=torch.bool, device=dev)
        keep[torch.tensor([0] + lengths[:-1]).cumsum(0)] = False  # drop each image's CLS token
        x = x[keep].reshape(-1, m * m * C)
        return self.proj2(F.gelu(self.proj1(x)))


class InklingVL(nn.Module):
    """Image + text in, text out."""

    def __init__(self, cfg: InklingConfig, vcfg: VisionConfig, image_token_id: int = 200054):
        super().__init__()
        self.lm = Inkling(cfg)
        self.vision = VisionTower(vcfg)
        self.image_token_id = image_token_id

    def forward(self, input_ids, pixel_values=None, grid_thw=None, cache: Cache | None = None, **kw):
        emb = self.lm.embed_norm(self.lm.embed(input_ids))
        if pixel_values is not None:
            feats = self.vision(pixel_values, grid_thw).to(emb.dtype)
            mask = input_ids == self.image_token_id
            assert int(mask.sum()) == feats.shape[0], "image tokens and image features differ in count"
            emb = emb.masked_scatter(mask[..., None], feats)
        return self.lm(inputs_embeds=emb, cache=cache, **kw)
