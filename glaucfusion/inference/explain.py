"""Relevance maps for the two ViT branches.

Grad-CAM on the patch tokens of a late block: the activation of each patch is
weighted by how much it moves the final fused glaucoma score. It explains the
model, not the disease, and scripts/test_explanations.py checks that it does even that.
"""

from __future__ import annotations

import numpy as np
import torch

from ..models.fusion import GlaucFusionNet

BLOCK = -3


def relevance(model: GlaucFusionNet, x: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """One map per image branch, on the patch grid, scaled to [0, 1]."""
    acts: dict[str, torch.Tensor] = {}
    hooks = []
    for name, branch in model.enc.items():

        def keep(_m, _i, out, name=name):
            out.retain_grad()
            acts[name] = out

        hooks.append(branch.vit.blocks[BLOCK].register_forward_hook(keep))
    try:
        with torch.enable_grad():
            inp = {k: v.clone().requires_grad_(True) if v.is_floating_point() else v for k, v in x.items()}
            model.zero_grad(set_to_none=True)
            model(**inp)["logit"].sum().backward()
    finally:
        for h in hooks:
            h.remove()
    maps = {}
    for name, a in acts.items():
        vit = model.enc[name].vit
        t, g = a[:, vit.num_prefix_tokens :].float(), a.grad[:, vit.num_prefix_tokens :].float()
        cam = (t * g).sum(-1).clamp_min(0)
        side = int(round(cam.shape[1] ** 0.5))
        cam = cam.reshape(-1, side, side)
        # High-norm outlier tokens are clipped so one patch cannot hide the rest.
        top = torch.quantile(cam.flatten(1), 0.99, dim=1).clamp_min(1e-9)[:, None, None]
        maps[name] = (cam / top).clamp(0, 1).detach().cpu().numpy()
    model.zero_grad(set_to_none=True)
    return maps
