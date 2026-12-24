"""Segmentation-aware dual-branch classifier.

* Global branch: a DINOv2 ViT over the whole fundus.
* Optic-nerve branch: a second DINOv2 ViT over a magnified crop of the disc whose
  patch embedding also receives the disc and cup probability maps, so the masks
  really do enter the network.
* Biomarkers: cup-to-disc ratios and rim widths measured on those masks.

Every branch gives its own opinion in log-odds, and the fused score is exactly their
weighted mean. A gate conditioned on all three sets the weights for each image. Two
rules keep it honest, because a free gate gave 92% of the weight to the measurements,
which learn fastest, and the image branches stopped mattering: its range is bounded, and
it stays closed (equal weights) until the image branches have caught up. During training
branches are dropped at random so that the model stays usable when segmentation fails.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import timm
import torch
from torch import nn

from ..inference.morphology import FEATURES


@dataclass
class FusionConfig:
    backbone: str = "vit_small_patch14_reg4_dinov2.lvd142m"
    global_size: int = 336
    local_size: int = 224
    hidden: int = 256
    dropout: float = 0.3
    drop_path: float = 0.1
    branch_dropout: float = 0.15
    gate_range: float = 1.0  # one branch can outweigh another by at most exp(2 * range), about 7
    freeze_global: int = 4  # lowest blocks of the whole-retina ViT kept as pretrained
    n_features: int = len(FEATURES)
    use_global: bool = True
    use_local: bool = True
    use_masks: bool = True
    use_features: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _backbone(cfg: FusionConfig, size: int, pretrained: bool) -> nn.Module:
    return timm.create_model(cfg.backbone, pretrained=pretrained, num_classes=0, img_size=size, drop_path_rate=cfg.drop_path)


class ViTBranch(nn.Module):
    """ViT encoder returning the class token joined with the mean patch token."""

    def __init__(self, cfg: FusionConfig, size: int, extra_channels: int, pretrained: bool):
        super().__init__()
        self.vit = _backbone(cfg, size, pretrained)
        self.dim = self.vit.num_features
        self.mask_embed = None
        if extra_channels:
            proj = self.vit.patch_embed.proj
            self.mask_embed = nn.Conv2d(extra_channels, proj.out_channels, proj.kernel_size, proj.stride)
            # Zero start: training begins from the plain pretrained ViT.
            nn.init.zeros_(self.mask_embed.weight)
            nn.init.zeros_(self.mask_embed.bias)

    def freeze(self, blocks: int) -> None:
        """Keep the embeddings and the lowest blocks fixed. Saves memory and time."""
        if blocks:
            vit = self.vit
            frozen = [vit.patch_embed, *vit.blocks[:blocks]]
            for p in [
                *(q for m in frozen for q in m.parameters()),
                *(q for n, q in vit.named_parameters() if n in ("pos_embed", "cls_token", "reg_token")),
            ]:
                p.requires_grad_(False)

    def tokens(self, x: torch.Tensor, masks: torch.Tensor | None = None) -> torch.Tensor:
        vit = self.vit
        t = vit.patch_embed(x)
        if self.mask_embed is not None and masks is not None:
            m = self.mask_embed(masks)
            t = t + (m.permute(0, 2, 3, 1) if t.ndim == 4 else m.flatten(2).transpose(1, 2))
        t = vit._pos_embed(t)
        t = vit.norm_pre(vit.patch_drop(t))
        for blk in vit.blocks:
            t = blk(t)
        return vit.norm(t)

    def forward(self, x: torch.Tensor, masks: torch.Tensor | None = None) -> torch.Tensor:
        t = self.tokens(x, masks)
        return torch.cat([t[:, 0], t[:, self.vit.num_prefix_tokens :].mean(1)], 1)


class GlaucFusionNet(nn.Module):
    NAMES = ("global", "local", "biomarker")

    def __init__(self, cfg: FusionConfig, pretrained: bool = True):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden

        def project(d: int) -> nn.Module:
            return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Dropout(cfg.dropout))

        self.enc, self.proj, self.heads = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        if cfg.use_global:
            self.enc["global"] = ViTBranch(cfg, cfg.global_size, 0, pretrained)
            self.enc["global"].freeze(cfg.freeze_global)
            self.proj["global"] = project(self.enc["global"].dim * 2)
        if cfg.use_local:
            self.enc["local"] = ViTBranch(cfg, cfg.local_size, 2 if cfg.use_masks else 0, pretrained)
            self.proj["local"] = project(self.enc["local"].dim * 2)
        if cfg.use_features:
            self.proj["biomarker"] = nn.Sequential(
                nn.Linear(cfg.n_features, 64), nn.GELU(), nn.Linear(64, h), nn.GELU(), nn.Dropout(cfg.dropout)
            )
        self.names = [n for n in self.NAMES if n in self.proj]
        for n in self.names:
            self.heads[n] = nn.Linear(h, 1)
        self.gate = nn.Sequential(nn.Linear(h * len(self.names), 64), nn.GELU(), nn.Linear(64, len(self.names)))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.register_buffer("gate_open", torch.tensor(True))
        self.register_buffer("feat_mean", torch.zeros(cfg.n_features))
        self.register_buffer("feat_std", torch.ones(cfg.n_features))

    def set_feature_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp_min(1e-3))

    def forward(self, image=None, roi=None, masks=None, feats=None, roi_valid=None) -> dict[str, torch.Tensor]:
        embed: dict[str, torch.Tensor] = {}
        if "global" in self.names:
            embed["global"] = self.proj["global"](self.enc["global"](image))
        if "local" in self.names:
            embed["local"] = self.proj["local"](self.enc["local"](roi, masks if self.cfg.use_masks else None))
        if "biomarker" in self.names:
            valid = feats[:, -1:]
            z = (feats - self.feat_mean) / self.feat_std
            embed["biomarker"] = self.proj["biomarker"](torch.cat([z[:, :-1] * valid, valid], 1))
        z = torch.stack([embed[n] for n in self.names], 1)  # B, branches, hidden
        b, k, _ = z.shape
        keep = torch.ones(b, k, dtype=torch.bool, device=z.device)
        if roi_valid is not None:
            for i, n in enumerate(self.names):
                if n != "global":
                    keep[:, i] = roi_valid.bool()
        if self.training and k > 1 and self.cfg.branch_dropout > 0:
            keep = keep & (torch.rand(b, k, device=z.device) > self.cfg.branch_dropout)
        # An image must keep at least one branch.
        none = ~keep.any(1)
        if none.any():
            keep = keep.clone()
            keep[none, 0] = True
        zk = z * keep.unsqueeze(-1)
        g = self.cfg.gate_range * self.gate_open * torch.tanh(self.gate(zk.flatten(1)).float())
        weights = torch.softmax(g.masked_fill(~keep, -1e4), 1)
        opinions = torch.stack([self.heads[n](embed[n]).squeeze(1) for n in self.names], 1).float()
        return {"logit": (weights * opinions).sum(1), "weights": weights, "keep": keep, "branch_logits": opinions}

    def param_groups(self, lr_backbone: float, lr_head: float, wd: float, layer_decay: float = 0.8) -> list[dict]:
        """Layer-wise learning-rate decay for the pretrained encoders."""
        groups: dict[tuple, dict] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            lr = lr_head
            if name.startswith("enc.") and ".vit." in name:
                depth = len(self.enc[name.split(".")[1]].vit.blocks)
                key = name.split(".vit.")[1]
                layer = int(key.split(".")[1]) + 1 if key.startswith("blocks.") else (depth + 1 if key.startswith("norm") else 0)
                lr = lr_backbone * layer_decay ** (depth + 1 - layer)
            decay = 0.0 if p.ndim <= 1 or "pos_embed" in name or "token" in name else wd
            groups.setdefault((lr, decay), {"params": [], "lr": lr, "weight_decay": decay})["params"].append(p)
        return list(groups.values())


def fusion_loss(out: dict, y: torch.Tensor, aux_weight: float = 0.3, smoothing: float = 0.05) -> torch.Tensor:
    target = y.float() * (1 - smoothing) + 0.5 * smoothing
    bce = nn.functional.binary_cross_entropy_with_logits
    loss = bce(out["logit"].float(), target)
    aux = bce(out["branch_logits"].float(), target.unsqueeze(1).expand_as(out["branch_logits"]), reduction="none")
    keep = out["keep"].float()
    return loss + aux_weight * (aux * keep).sum() / keep.sum().clamp_min(1)
