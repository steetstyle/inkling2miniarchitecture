"""Map Hugging Face `inkling2_loop` parameter names onto this implementation."""

import re

import torch

# (HF suffix pattern, our name). Applied to names with the "model." / "model.language_model." prefix removed.
_RULES = [
    (r"embed_tokens\.weight", "embed.weight"),
    (r"embed_tokens\.embed_norm\.weight", "embed_norm.weight"),
    (r"norm\.weight", "norm.weight"),
    (r"final_input\.query", "final_in.query"),
    (r"message_input\.query", "msg_query"),
    (r"lm_head\.weight", "lm_head.weight"),
    (r"layers\.(\d+)\.attention_input\.query", r"layers.\1.attn_in.query"),
    (r"layers\.(\d+)\.mlp_input\.query", r"layers.\1.mlp_in.query"),
    (r"layers\.(\d+)\.input_layernorm\.weight", r"layers.\1.norm_in.weight"),
    (r"layers\.(\d+)\.([qkv])_input_layernorm\.weight", r"layers.\1.norm_\2.weight"),
    (r"layers\.(\d+)\.post_attention_layernorm\.weight", r"layers.\1.norm_mlp.weight"),
    (r"layers\.(\d+)\.post_attention_convolution\.conv1d\.weight", r"layers.\1.conv_attn.weight"),
    (r"layers\.(\d+)\.post_mlp_convolution\.conv1d\.weight", r"layers.\1.conv_mlp.weight"),
    (r"layers\.(\d+)\.self_attn\.q_proj\.linear\.weight", r"layers.\1.attn.wq.weight"),
    (r"layers\.(\d+)\.self_attn\.q_proj\.norm\.scale", r"layers.\1.attn.q_scale"),
    (r"layers\.(\d+)\.self_attn\.([kv])_proj\.linear\.weight", r"layers.\1.attn.w\2.weight"),
    (r"layers\.(\d+)\.self_attn\.([kv])_proj\.sconv\.conv1d\.weight", r"layers.\1.attn.\2_conv.weight"),
    (r"layers\.(\d+)\.self_attn\.([kv])_proj\.sconv\.static_weight", r"layers.\1.attn.\2_conv.static"),
    (r"layers\.(\d+)\.self_attn\.([kv])_proj\.sconv\.weight_proj\.weight", r"layers.\1.attn.\2_conv.proj.weight"),
    (r"layers\.(\d+)\.self_attn\.o_proj\.gate_proj\.weight", r"layers.\1.attn.w_gate.weight"),
    (r"layers\.(\d+)\.self_attn\.o_proj\.linear\.weight", r"layers.\1.attn.wo.weight"),
    (r"layers\.(\d+)\.self_attn\.sink_proj\.weight", r"layers.\1.attn.w_sink.weight"),
    (r"layers\.(\d+)\.self_attn\.relative_position_bias\.linear\.weight", r"layers.\1.attn.rel.w.weight"),
    (r"layers\.(\d+)\.self_attn\.relative_position_bias\.norm\.scale", r"layers.\1.attn.rel.scale"),
    (r"layers\.(\d+)\.self_attn\.relative_position_bias\.proj", r"layers.\1.attn.rel.bank"),
    (r"layers\.(\d+)\.mlp\.gate\.weight", r"layers.\1.moe.router"),
    (r"layers\.(\d+)\.mlp\.gate\.e_score_correction_bias", r"layers.\1.moe.bias"),
    (r"layers\.(\d+)\.mlp\.experts\.gate_up_proj", r"layers.\1.moe.w_gate_up"),
    (r"layers\.(\d+)\.mlp\.experts\.down_proj", r"layers.\1.moe.w_down"),
    (r"layers\.(\d+)\.(q|k|v|mlp)_message_gate\.down_proj\.weight", r"layers.\1.gate_\2.down.weight"),
    (r"layers\.(\d+)\.(q|k|v|mlp)_message_gate\.forget_gate_proj\.weight", r"layers.\1.gate_\2.forget.weight"),
    (r"layers\.(\d+)\.(q|k|v|mlp)_message_gate\.message_gate_proj\.weight", r"layers.\1.gate_\2.message.weight"),
]
_RULES = [(re.compile(p + r"$"), r) for p, r in _RULES]

# vision tower, names after "model.vision_tower."
_VISION_RULES = [
    (r"embeddings\.patch_embedding\.weight", "patch_embed.weight"),
    (r"embeddings\.position_embedding\.weight", "pos_grid"),
    (r"embeddings\.class_embedding", "cls"),
    (r"embeddings\.cls_position_embedding", "cls_pos"),
    (r"pre_layernorm\.(weight|bias)", r"pre_norm.\1"),
    (r"layers\.(\d+)\.self_attn\.([qkv])_proj\.(weight|bias)", r"blocks.\1.\2.\3"),
    (r"layers\.(\d+)\.self_attn\.out_proj\.(weight|bias)", r"blocks.\1.o.\2"),
    (r"layers\.(\d+)\.mlp\.(fc1|fc2)\.(weight|bias)", r"blocks.\1.\2.\3"),
    (r"layers\.(\d+)\.layernorm_before\.(weight|bias)", r"blocks.\1.norm1.\2"),
    (r"layers\.(\d+)\.layernorm_after\.(weight|bias)", r"blocks.\1.norm2.\2"),
    (r"layers\.(\d+)\.lambda_1", r"blocks.\1.scale1"),
    (r"layers\.(\d+)\.lambda_2", r"blocks.\1.scale2"),
    (r"merger\.linear_1\.weight", "proj1.weight"),
    (r"merger\.linear_2\.weight", "proj2.weight"),
]
_VISION_RULES = [(re.compile(p + r"$"), r) for p, r in _VISION_RULES]


def map_vl_name(hf_name: str) -> str:
    """HF Inkling2LoopForConditionalGeneration name -> InklingVL name."""
    if hf_name.startswith("model.vision_tower."):
        name = hf_name[len("model.vision_tower."):]
        for pat, rep in _VISION_RULES:
            if pat.match(name):
                return "vision." + pat.sub(rep, name)
        raise KeyError(f"no mapping for {hf_name}")
    return "lm." + map_name(hf_name)


def map_name(hf_name: str) -> str | None:
    """HF text-model parameter name -> our name, or None for non-text weights (vision tower)."""
    name = hf_name
    for prefix in ("model.language_model.", "model."):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if name.startswith("vision_tower."):
        return None
    for pat, rep in _RULES:
        if pat.match(name):
            return pat.sub(rep, name)
    raise KeyError(f"no mapping for {hf_name}")


@torch.no_grad()
def load_hf_state_dict(model, hf_state: dict, strict: bool = True):
    """Copy a HF `inkling2_loop` state dict into `model` (Inkling or InklingVL), reshaping where layouts differ."""
    ours = model.state_dict()
    namer = map_vl_name if any(k.startswith("lm.") for k in ours) else map_name
    seen = set()
    for k, v in hf_state.items():
        name = namer(k)
        if name is None:
            continue
        if name not in ours:
            raise KeyError(f"{k} -> {name} not in model")
        ours[name].copy_(v.reshape(ours[name].shape).to(ours[name].dtype))
        seen.add(name)
    missing = set(ours) - seen
    if strict and missing:
        raise KeyError(f"missing weights: {sorted(missing)[:10]}")
    return missing
