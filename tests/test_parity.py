"""Our from-scratch model must match the Hugging Face reference (used only as an oracle) to fp32 precision."""

import pytest
import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

from inkling.config import InklingConfig
from inkling.load_hf import load_hf_state_dict
from inkling.model import Cache, Inkling

torch.manual_seed(0)


def tiny_hf_config(passes=3):
    # 8 layers, blocks of 2, layers 2..5 looped; mixed global/sliding incl. a global loop layer;
    # different head shapes for sliding layers; small window and extents so masks/bias matter.
    return Inkling2LoopTextConfig(
        vocab_size=300, unpadded_vocab_size=280, hidden_size=64, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=32,
        sliding_window_size=6, rel_extent=10, d_rel=8, log_scaling_n_floor=4, log_scaling_alpha=0.3,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid_sliding",
                     "hybrid_sliding", "hybrid"],
        moe_intermediate_size=24, n_routed_experts=8, num_experts_per_tok=3,
        qk_l2_clip_threshold=1.5, rel_l2_clip_threshold=0.7,
        n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=6,
        loop_num_passes=passes, loop_gate_rank=8,
    )


def randomize(model):
    """Overwrite every parameter (incl. zero-init queries, gates, router bias) so every path is exercised."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        router_bias = [(n, b) for n, b in model.named_buffers() if n.endswith("e_score_correction_bias")]
        for name, p in list(model.named_parameters()) + router_bias:
            if p.dtype.is_floating_point:
                base = 1.0 if p.ndim == 1 and "norm" in name else 0.0
                p.copy_(base + torch.randn(p.shape, generator=g) * 0.15)


def pair(passes=3):
    hf_cfg = tiny_hf_config(passes)
    hf = Inkling2LoopForCausalLM(hf_cfg).float().eval()
    randomize(hf)
    ours = Inkling(InklingConfig.from_hf(hf_cfg.to_dict())).float().eval()
    load_hf_state_dict(ours, hf.state_dict())
    return hf, ours


@pytest.mark.parametrize("passes", [1, 3, 5])
def test_full_forward_matches_reference(passes):
    hf, ours = pair(passes)
    ids = torch.randint(0, 280, (2, 23))
    with torch.no_grad():
        ref = hf(input_ids=ids, use_cache=False).logits
        out = ours(ids)
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)


def test_cached_decoding_matches_full_forward():
    _, ours = pair(3)
    ids = torch.randint(0, 280, (2, 21))
    with torch.no_grad():
        full = ours(ids)
        cache = Cache()
        steps = [ours(ids[:, :9], cache=cache)]  # prefill longer than the sliding window
        for t in range(9, 21):
            steps.append(ours(ids[:, t:t + 1], cache=cache))
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=2e-4, rtol=2e-4)
    # each loop pass keeps its own cache slots
    assert {(i, p) for i in range(2, 6) for p in range(3)} <= set(cache.slots)


def test_cached_decoding_matches_reference_cache():
    hf, ours = pair(3)
    ids = torch.randint(0, 280, (1, 14))
    with torch.no_grad():
        out = hf(input_ids=ids[:, :8], use_cache=True)
        ref = [out.logits]
        past = out.cache if hasattr(out, "cache") else out.past_key_values
        for t in range(8, 14):
            out = hf(input_ids=ids[:, t:t + 1], cache=past, use_cache=True)
            past = out.cache if hasattr(out, "cache") else out.past_key_values
            ref.append(out.logits)
        cache = Cache()
        mine = [ours(ids[:, :8], cache=cache)] + [ours(ids[:, t:t + 1], cache=cache) for t in range(8, 14)]
    torch.testing.assert_close(torch.cat(mine, 1), torch.cat(ref, 1), atol=2e-4, rtol=2e-4)


def test_image_text_forward_matches_reference():
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    from inkling.vision import InklingVL, VisionConfig

    text = tiny_hf_config(3).to_dict()
    vision = dict(model_type="inkling2_vision", hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                  patch_size=4, spatial_merge_size=2, posemb_grid_size=5, projection_hidden_dim=48,
                  text_hidden_size=64)
    hf_cfg = Inkling2LoopConfig(text_config=text, vision_config=vision, image_token_id=250)
    hf = Inkling2LoopForConditionalGeneration(hf_cfg).float().eval()
    randomize(hf)
    ours = InklingVL(InklingConfig.from_hf(text), VisionConfig.from_hf(hf_cfg.vision_config.to_dict()), 250).eval()
    load_hf_state_dict(ours, hf.state_dict())

    grid = torch.tensor([[1, 2, 3], [1, 1, 2]])  # two images: 6 and 2 language-model tokens
    n_img = int(grid.prod(-1).sum())
    pixels = torch.rand(n_img, 8, 8, 3) * 2 - 1
    ids = torch.randint(0, 240, (1, 20))
    ids[0, 2:8] = 250
    ids[0, 12:14] = 250
    with torch.no_grad():
        ref = hf(input_ids=ids, pixel_values=pixels, image_grid_thw=grid, use_cache=False).logits
        out = ours(ids, pixels, grid)
    torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
