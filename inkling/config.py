"""Inkling 2 Mini configuration. Defaults are the released model's values."""

import json
import math
from dataclasses import dataclass, field, fields


@dataclass
class InklingConfig:
    # vocabulary
    vocab_size: int = 201024  # embedding rows (padded)
    unpadded_vocab_size: int = 200058  # lm_head rows
    # width
    hidden_size: int = 2304
    num_layers: int = 24
    # global (full) attention layers
    n_heads: int = 24
    n_kv_heads: int = 8
    head_dim: int = 128
    # sliding-window attention layers
    swa_n_heads: int = 24
    swa_n_kv_heads: int = 8
    swa_head_dim: int = 128
    window: int = 1024
    global_layers: list[int] | None = None  # default: last layer of every 6
    # position: hidden-state-conditioned relative bias + log length scaling (no RoPE)
    d_rel: int = 16
    rel_extent: int = 1024
    log_n_floor: int = 8192
    log_alpha: float = 0.1
    qk_clip: float = math.sqrt(512)
    rel_clip: float = 8.0
    conv_kernel: int = 4
    # block attention residuals
    layers_per_block: int = 6
    # mixture of experts
    n_experts: int = 128
    top_k: int = 8
    moe_ffn: int = 1152
    route_scale: float = 8.0
    gate_softcap: float = 4.0
    up_softcap: float = 25.0
    logit_softcap: float = 30.0
    # loop
    loop_start: int = 6
    loop_end: int = 18
    loop_passes: int = 3
    loop_gate_rank: int = 64
    # misc
    eps: float = 1e-6
    init_std: float = 0.02
    eos_token_id: int = 200006

    def __post_init__(self):
        if self.global_layers is None:
            self.global_layers = [i for i in range(self.num_layers) if (i + 1) % 6 == 0]
        assert 0 < self.loop_start <= self.loop_end <= self.num_layers
        assert self.loop_start % self.layers_per_block == 0 and self.loop_end % self.layers_per_block == 0

    def is_global(self, i: int) -> bool:
        return i in self.global_layers

    def is_loop(self, i: int) -> bool:
        return self.loop_start <= i < self.loop_end

    @property
    def n_loop_layers(self) -> int:
        return self.loop_end - self.loop_start

    # ---- io -------------------------------------------------------------
    @classmethod
    def from_hf(cls, cfg: dict) -> "InklingConfig":
        """Build from a Hugging Face `config.json` dict (top level or `text_config`)."""
        t = cfg.get("text_config", cfg)
        n = t.get("num_hidden_layers", 24)
        if "local_layer_ids" in t:
            global_layers = [i for i in range(n) if i not in set(t["local_layer_ids"])]
        elif t.get("layer_types"):
            global_layers = [i for i, k in enumerate(t["layer_types"]) if k != "hybrid_sliding"]
        else:
            global_layers = None
        loop = t.get("loop_config") or {}
        g = lambda *keys, d=None: next((t[k] for k in keys if k in t), d)  # noqa: E731
        return cls(
            vocab_size=g("vocab_size", d=201024),
            unpadded_vocab_size=g("unpadded_vocab_size", d=200058),
            hidden_size=g("hidden_size", d=2304),
            num_layers=n,
            n_heads=g("num_attention_heads", d=24),
            n_kv_heads=g("num_key_value_heads", d=8),
            head_dim=g("head_dim", d=128),
            swa_n_heads=g("swa_num_attention_heads", d=24),
            swa_n_kv_heads=g("swa_num_key_value_heads", d=8),
            swa_head_dim=g("swa_head_dim", d=128),
            window=g("sliding_window_size", "sliding_window", d=1024),
            global_layers=global_layers,
            d_rel=g("d_rel", d=16),
            rel_extent=g("rel_extent", d=1024),
            log_n_floor=g("log_scaling_n_floor", d=8192),
            log_alpha=g("log_scaling_alpha", d=0.1),
            qk_clip=g("qk_l2_clip_threshold", d=math.sqrt(512)),
            rel_clip=g("rel_l2_clip_threshold", d=8.0),
            conv_kernel=g("sconv_kernel_size", "conv_kernel_size", d=4),
            layers_per_block=g("n_layers_per_attn_res_block", d=6),
            n_experts=g("n_routed_experts", d=128),
            top_k=g("num_experts_per_tok", d=8),
            moe_ffn=g("moe_intermediate_size", "intermediate_size", d=1152),
            route_scale=g("route_scale", "routed_scaling_factor", d=8.0),
            gate_softcap=g("mlp_gate_softcap", d=4.0),
            up_softcap=g("mlp_up_softcap", d=25.0),
            logit_softcap=g("final_logit_softcapping", d=30.0),
            loop_start=loop.get("core_start", g("loop_layer_index_start", d=6)),
            loop_end=loop.get("core_end", g("loop_layer_index_end", d=18)),
            loop_passes=loop.get("num_passes", g("loop_num_passes", d=3)),
            loop_gate_rank=loop.get("gate_rank", g("loop_gate_rank", d=64)),
            eps=g("rms_norm_eps", d=1e-6),
            eos_token_id=g("eos_token_id", d=200006),
        )

    @classmethod
    def from_file(cls, path: str) -> "InklingConfig":
        """Load our own JSON (field names of this class) or a HF config.json."""
        with open(path) as f:
            d = json.load(f)
        names = {f.name for f in fields(cls)}
        if set(d) <= names:
            return cls(**d)
        return cls.from_hf(d)
