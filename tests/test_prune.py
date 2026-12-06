"""Expert pruning must be exact: a pruned MoE equals the full MoE with the dropped experts made unselectable."""

import torch

from inkling.config import InklingConfig
from inkling.moe import MoE


def test_prune_matches_masked_routing():
    torch.manual_seed(0)
    cfg = InklingConfig(hidden_size=32, num_layers=4, n_heads=2, n_kv_heads=1, head_dim=16, swa_n_heads=2,
                        swa_n_kv_heads=1, swa_head_dim=16, global_layers=[1, 3], layers_per_block=2, loop_start=2,
                        loop_end=4, loop_passes=1, n_experts=12, top_k=3, moe_ffn=24, route_scale=2.0)
    moe = MoE(cfg)
    for p in (moe.router, moe.w_gate_up, moe.w_down):
        torch.nn.init.normal_(p, std=0.3)
    moe.bias.normal_(std=0.1)
    x = torch.randn(2, 50, 32)

    keep = torch.tensor([0, 2, 3, 5, 8, 9, 11])
    masked = MoE(cfg)
    masked.load_state_dict(moe.state_dict())
    drop = torch.ones(12, dtype=torch.bool)
    drop[keep] = False
    masked.bias[drop] = -1e9
    expected = masked(x)

    moe.prune(keep)
    assert moe.cfg.n_experts == 7 and moe.router.shape[0] == 7
    torch.testing.assert_close(moe(x), expected, rtol=1e-5, atol=1e-6)
