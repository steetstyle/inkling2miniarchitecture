"""Load the official Thinking Machines checkpoint (original tensor names, NVFP4/MXFP8 experts) into our model."""

import json
import os
import re

import torch
from safetensors import safe_open

from .config import InklingConfig
from .vision import InklingVL, VisionConfig

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def dequant_nvfp4(codes, scale, amax, denom, dtype=torch.bfloat16, chunk=8):
    """codes: uint8 [E, R, C/2], two E2M1 values per byte (even element in the low nibble).
    scale: e4m3 [E, R, C/16], one per 16 values. Per-expert factor amax / denom. -> [E, R, C]."""
    E, R = codes.shape[:2]
    out = torch.empty(E, R, codes.shape[2] * 2, dtype=dtype)
    lut = torch.stack([E2M1[torch.arange(256) & 0xF], E2M1[torch.arange(256) >> 4]], -1)  # [256, 2]
    factor = amax.float() / denom.float()
    for s in range(0, E, chunk):
        sl = slice(s, s + chunk)
        v = lut[codes[sl].long()].view(*scale[sl].shape, 16) * scale[sl].float()[..., None]
        out[sl] = (v * factor[sl, None, None, None]).reshape(-1, R, out.shape[2]).to(dtype)
    return out


def dequant_mxfp8(values, scale, dtype=torch.bfloat16, chunk=8):
    """values: e4m3 [E, R, C]; scale: uint8 exponent (bias 127) [E, R, C/32]."""
    out = torch.empty(values.shape, dtype=dtype)
    for s in range(0, values.shape[0], chunk):
        sl = slice(s, s + chunk)
        v = values[sl].float().view(*scale[sl].shape, 32) * torch.exp2(scale[sl].float() - 127)[..., None]
        out[sl] = v.reshape(values[sl].shape).to(dtype)
    return out


def deinterleave_rows(w):
    """[E, 2F, C] with rows g0,u0,g1,u1,... -> [E, 2F, C] with all gate rows then all up rows."""
    E, R, C = w.shape
    return w.view(E, R // 2, 2, C).transpose(1, 2).reshape(E, R, C)


_TEXT = [  # (pattern after "model.llm.", our name)
    (r"embed\.weight", "embed.weight"),
    (r"embed_norm\.weight", "embed_norm.weight"),
    (r"norm\.weight", "norm.weight"),
    (r"attn_res\.output_query", "final_in.query"),
    (r"attn_res\.mlp_queries\.(\d+)", r"layers.\1.mlp_in.query"),
    (r"layers\.(\d+)\.attn\.attn_sink_proj\.weight", r"layers.\1.attn.w_sink.weight"),
    (r"layers\.(\d+)\.attn\.gate_attn\.weight", r"layers.\1.attn.w_gate.weight"),
    (r"layers\.(\d+)\.attn\.wq_du\.weight", r"layers.\1.attn.wq.weight"),
    (r"layers\.(\d+)\.attn\.wk_dv\.weight", r"layers.\1.attn.wk.weight"),
    (r"layers\.(\d+)\.attn\.wv_dv\.weight", r"layers.\1.attn.wv.weight"),
    (r"layers\.(\d+)\.attn\.wo_ud\.weight", r"layers.\1.attn.wo.weight"),
    (r"layers\.(\d+)\.attn\.wr_du\.weight", r"layers.\1.attn.rel.w.weight"),
    (r"layers\.(\d+)\.attn\.q_l2_clip\.scale", r"layers.\1.attn.q_scale"),
    (r"layers\.(\d+)\.attn\.rel_l2_clip\.scale", r"layers.\1.attn.rel.scale"),
    (r"layers\.(\d+)\.attn\.rel_logits_proj\.proj", r"layers.\1.attn.rel.bank"),
    (r"layers\.(\d+)\.attn\.([kv])_sconv\.weight", r"layers.\1.attn.\2_conv.weight"),
    (r"layers\.(\d+)\.attn\.([kv])_sconv\.static_w", r"layers.\1.attn.\2_conv.static"),
    (r"layers\.(\d+)\.attn\.([kv])_sconv\.weight_proj", r"layers.\1.attn.\2_conv.proj.weight"),
    (r"layers\.(\d+)\.attn_norm\.weight", r"layers.\1.norm_in.weight"),
    (r"layers\.(\d+)\.([qkv])_input_norm\.weight", r"layers.\1.norm_\2.weight"),
    (r"layers\.(\d+)\.mlp_norm\.weight", r"layers.\1.norm_mlp.weight"),
    (r"layers\.(\d+)\.attn_sconv\.weight", r"layers.\1.conv_attn.weight"),
    (r"layers\.(\d+)\.mlp_sconv\.weight", r"layers.\1.conv_mlp.weight"),
    (r"layers\.(\d+)\.mlp\.gate\.weight", r"layers.\1.moe.router"),
    (r"layers\.(\d+)\.mlp\.gate\.bias", r"layers.\1.moe.bias"),
    (r"layers\.(\d+)\.controllers\.attn\.(down|forget)_weight", r"layers.\1.gate_q.\2.weight"),
    (r"layers\.(\d+)\.controllers\.attn\.gain_weight", r"layers.\1.gate_q.message.weight"),
    (r"layers\.(\d+)\.controllers\.(k|v|mlp)\.(down|forget)_weight", r"layers.\1.gate_\2.\3.weight"),
    (r"layers\.(\d+)\.controllers\.(k|v|mlp)\.gain_weight", r"layers.\1.gate_\2.message.weight"),
]
_VISION = [  # (pattern after "model.visual.", our name under "vision.")
    (r"backbone\.embeddings\.class_embedding", "cls"),
    (r"backbone\.embeddings\.cls_position_embedding", "cls_pos"),
    (r"backbone\.embeddings\.patch_embedding\.weight", "patch_embed.weight"),
    (r"backbone\.embeddings\.position_embedding", "pos_grid"),
    (r"backbone\.ln_pre\.(weight|bias)", r"pre_norm.\1"),
    (r"backbone\.layers\.(\d+)\.ln_1\.(weight|bias)", r"blocks.\1.norm1.\2"),
    (r"backbone\.layers\.(\d+)\.ln_2\.(weight|bias)", r"blocks.\1.norm2.\2"),
    (r"backbone\.layers\.(\d+)\.ls_1\.gamma", r"blocks.\1.scale1"),
    (r"backbone\.layers\.(\d+)\.ls_2\.gamma", r"blocks.\1.scale2"),
    (r"backbone\.layers\.(\d+)\.mlp\.c_fc\.(weight|bias)", r"blocks.\1.fc1.\2"),
    (r"backbone\.layers\.(\d+)\.mlp\.c_proj\.(weight|bias)", r"blocks.\1.fc2.\2"),
    (r"backbone\.layers\.(\d+)\.self_attn\.([qkv])_proj\.(weight|bias)", r"blocks.\1.\2.\3"),
    (r"backbone\.layers\.(\d+)\.self_attn\.out_proj\.(weight|bias)", r"blocks.\1.o.\2"),
    (r"proj_in\.weight", "proj1.weight"),
    (r"proj_out\.weight", "proj2.weight"),
]
_TEXT = [(re.compile(p + "$"), r) for p, r in _TEXT]
_VISION = [(re.compile(p + "$"), r) for p, r in _VISION]


def _rename(key: str) -> str | None:
    for prefix, rules, out in (("model.llm.", _TEXT, ""), ("model.visual.", _VISION, "vision.")):
        if key.startswith(prefix):
            k = key[len(prefix):]
            for pat, rep in rules:
                if pat.match(k):
                    return out + pat.sub(rep, k)
    return None


def build_model(path: str, dtype=torch.bfloat16, vision: bool = True):
    """Create an empty model from `config.json` (bf16, with the fp32 islands kept fp32)."""
    with open(os.path.join(path, "config.json")) as f:
        hf = json.load(f)
    cfg, vcfg = InklingConfig.from_hf(hf), VisionConfig.from_hf(hf.get("vision_config", {}))
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("meta"):
            model = InklingVL(cfg, vcfg, hf.get("image_token_id", 200054))
    finally:
        torch.set_default_dtype(old)
    model = model.to_empty(device="cpu")
    for m in model.modules():  # buffers not in the checkpoint
        if hasattr(m, "inv_freq"):
            hd = vcfg.hidden_size // vcfg.n_heads // 2
            m.inv_freq = 1.0 / vcfg.rope_theta ** (torch.arange(0, hd, 2).float() / hd)
    if not vision:
        model.vision = None
    return model


@torch.no_grad()
def load_original(path: str, dtype=torch.bfloat16, vision: bool = True, verbose: bool = True) -> InklingVL:
    model = build_model(path, dtype, vision)
    params = dict(model.named_parameters()) | dict(model.named_buffers())
    cfg = model.lm.cfg
    files = sorted(f for f in os.listdir(path) if f.startswith("model") and f.endswith(".safetensors"))
    loaded = set()

    def put(name, t):
        name = "lm." + name if not name.startswith("vision.") else name
        p = params[name]
        p.copy_(t.reshape(p.shape).to(p.dtype))
        loaded.add(name)

    for fn in files:
        with safe_open(os.path.join(path, fn), "pt") as f:
            keys = set(f.keys())
            for key in sorted(keys):
                if not vision and key.startswith("model.visual."):
                    continue
                m = re.fullmatch(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight", key)
                if m:  # quantized experts: gather companions, dequantize
                    L, which = m.groups()
                    g = lambda s: f.get_tensor(key + s) if key + s in keys else None  # noqa: E731
                    w, scale, amax = f.get_tensor(key), g("_scale"), g("_amax")
                    if amax is not None:
                        w = dequant_nvfp4(w, scale, amax, g("_outer_scale_denominator"), dtype)
                    else:
                        w = dequant_mxfp8(w, scale, dtype)
                    if which == "w13":
                        put(f"layers.{L}.moe.w_gate_up", deinterleave_rows(w))
                    else:
                        put(f"layers.{L}.moe.w_down", w)
                    continue
                if re.search(r"_weight_(scale|amax|outer_scale_denominator)$", key):
                    continue
                if key == "model.llm.unembed.weight":
                    put("lm_head.weight", f.get_tensor(key)[: cfg.unpadded_vocab_size])
                    continue
                m = re.fullmatch(r"model\.llm\.attn_res\.attn_queries\.(\d+)", key)
                if m:  # stored without layer 0 (which has no attention input)
                    put(f"layers.{int(m.group(1)) + 1}.attn_in.query", f.get_tensor(key))
                    continue
                if key == "model.llm.middle_cycle_cross_pass_queries":
                    q = f.get_tensor(key).unflatten(0, (-1, 2))  # [query, mlp] per loop layer
                    kv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries").unflatten(0, (-1, 2))
                    put("msg_query", torch.cat([q[:, :1], kv, q[:, 1:]], dim=1))  # -> [q, k, v, mlp]
                    continue
                if key == "model.llm.middle_cycle_cross_pass_kv_queries":
                    continue
                name = _rename(key)
                if name is None:
                    raise KeyError(f"unmapped checkpoint tensor {key}")
                put(name, f.get_tensor(key))
    missing = [n for n in params if n not in loaded and not n.endswith("inv_freq") and not n.endswith((".load", ".load_acc"))]
    if missing:
        raise KeyError(f"{len(missing)} weights missing from checkpoint, e.g. {missing[:5]}")
    if verbose:
        print(f"loaded {len(loaded)} tensors from {path}")
    return model
