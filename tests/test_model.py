"""Structural guarantees of the fusion network, on a tiny randomly initialised one."""

import pytest
import torch

from glaucfusion.inference.explain import relevance
from glaucfusion.models.fusion import FusionConfig, GlaucFusionNet, fusion_loss

SMALL = dict(backbone="vit_tiny_patch16_224", global_size=64, local_size=64, drop_path=0.0)


def inputs(n=4):
    torch.manual_seed(0)
    return dict(
        image=torch.randn(n, 3, 64, 64),
        roi=torch.randn(n, 3, 64, 64),
        masks=torch.rand(n, 2, 64, 64),
        feats=torch.cat([torch.rand(n, 7), torch.ones(n, 1)], 1),
        roi_valid=torch.ones(n, dtype=torch.bool),
    )


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return GlaucFusionNet(FusionConfig(**SMALL), pretrained=False)


def test_gate_weights_sum_to_one(net):
    w = net.eval()(**inputs())["weights"]
    assert w.shape == (4, 3) and torch.allclose(w.sum(1), torch.ones(4))


def test_failed_segmentation_leaves_only_the_global_branch(net):
    x = inputs()
    x["roi_valid"][0] = False
    a = net.eval()(**x)
    assert a["weights"][0].tolist() == pytest.approx([1, 0, 0], abs=1e-6)
    x["roi"][0], x["masks"][0], x["feats"][0] = 9.0, 1.0, 3.0  # must not matter now
    assert net(**x)["logit"][0].item() == pytest.approx(a["logit"][0].item(), abs=1e-4)


def test_masks_reach_the_network_and_can_be_learned():
    torch.manual_seed(1)
    m = GlaucFusionNet(FusionConfig(**SMALL, branch_dropout=0.0), pretrained=False).train()
    fusion_loss(m(**inputs()), torch.tensor([0, 1, 0, 1])).backward()
    assert m.enc["local"].mask_embed.weight.grad.abs().sum() > 0


def test_frozen_layers_get_no_gradient_and_no_optimiser():
    m = GlaucFusionNet(FusionConfig(**SMALL), pretrained=False).train()
    fusion_loss(m(**inputs()), torch.tensor([0, 1, 0, 1])).backward()
    assert m.enc["global"].vit.blocks[0].attn.qkv.weight.grad is None
    assert m.enc["global"].vit.blocks[-1].attn.qkv.weight.grad is not None
    listed = sum(p.numel() for g in m.param_groups(1e-4, 1e-3, 0.05) for p in g["params"])
    assert listed == sum(p.numel() for p in m.parameters() if p.requires_grad)


@pytest.mark.parametrize("off", ["use_global", "use_local", "use_masks", "use_features"])
def test_ablations_run(off):
    m = GlaucFusionNet(FusionConfig(**SMALL, **{off: False}), pretrained=False).eval()
    out = m(**inputs())
    assert torch.isfinite(out["logit"]).all() and out["branch_logits"].shape[1] == len(m.names)


def test_relevance_maps_cover_both_views(net):
    maps = relevance(net.eval(), {k: v[:1] for k, v in inputs().items()})
    assert set(maps) == {"global", "local"}
    assert all(c.shape == (1, 4, 4) and 0 <= c.min() and c.max() <= 1 for c in maps.values())


def test_fused_score_is_the_weighted_mean_of_the_branches(net):
    out = net.eval()(**inputs())
    assert torch.allclose(out["logit"], (out["weights"] * out["branch_logits"]).sum(1), atol=1e-5)


def test_no_branch_can_be_silenced_or_take_over():
    m = GlaucFusionNet(FusionConfig(**SMALL), pretrained=False).eval()
    torch.nn.init.constant_(m.gate[-1].bias, 0)
    m.gate[-1].bias.data[2] = 1e4  # the gate shouts for one branch
    w = m(**inputs())["weights"]
    assert w.max() < 0.8 and w.min() > 0.05


def test_closed_gate_gives_equal_weights_and_survives_saving():
    m = GlaucFusionNet(FusionConfig(**SMALL), pretrained=False).eval()
    m.gate[-1].bias.data[2] = 5.0
    m.gate_open.fill_(False)
    n = GlaucFusionNet(FusionConfig(**SMALL), pretrained=False).eval()
    n.load_state_dict(m.state_dict())
    assert torch.allclose(n(**inputs())["weights"], torch.full((4, 3), 1 / 3), atol=1e-6)
