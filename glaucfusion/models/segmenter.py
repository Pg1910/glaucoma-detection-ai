"""Two-stage optic disc and cup segmentation.

A single pass over a 512-pixel fundus leaves the cup only about 30 pixels tall,
so one pixel of error moves the vertical cup-to-disc ratio by several percent.
Stage 1 therefore only locates the disc; stage 2 segments disc and cup in a
magnified crop around it.
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn


def build_unet(encoder: str, classes: int, pretrained: bool = True) -> nn.Module:
    return smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=classes,
    )


class SegLoss(nn.Module):
    """Dice plus cross-entropy on nested disc and cup channels."""

    def __init__(self, bce_weight: float = 0.5):
        super().__init__()
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
        p = torch.sigmoid(logits)
        inter = (p * target).sum((2, 3))
        dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + target.sum((2, 3)) + 1)
        return self.bce_weight * bce + (1 - self.bce_weight) * dice.mean()
