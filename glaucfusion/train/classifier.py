"""Train the fusion classifier or one of its ablations.

python -m glaucfusion.train.classifier --name fusion
python -m glaucfusion.train.classifier --name global_only --no-local --no-features
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

from .. import config as C
from ..data.datasets import FusionDataset, load_manifest
from ..evaluation.metrics import _safe_auc
from ..inference.morphology import FEATURES
from ..models.fusion import FusionConfig, GlaucFusionNet, fusion_loss
from .common import Ema, Log, ThreadLoader, cosine_warmup, seed_everything

INPUTS = ("image", "roi", "masks", "feats", "roi_valid")


def load_table() -> pd.DataFrame:
    df = load_manifest().merge(pd.read_csv(C.MANIFEST_DIR / "features.csv", dtype={"uid": str}), on="uid")
    return df[(df.label >= 0) & (df.split != "excluded")].reset_index(drop=True)


def sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Equal glaucoma rate inside every source.

    If one camera contributes mostly glaucoma, recognising the camera is enough
    to guess the label. Balancing inside each source removes that shortcut.
    Sources are weighted by the square root of their size.
    """
    cell = df.groupby(["source", "label"]).uid.transform("count").to_numpy(float)
    src = df.groupby("source").uid.transform("count").to_numpy(float)
    return np.sqrt(src) / cell


@torch.no_grad()
def predict(model, loader, device: str = "cuda", tta: bool = False) -> dict[str, np.ndarray]:
    model.eval()
    out: dict[str, list] = {"logit": [], "weights": [], "branch_logits": []}
    for b in loader:
        x = {k: b[k].to(device, non_blocking=True) for k in INPUTS}
        views = [x] + ([x | {k: x[k].flip(3) for k in ("image", "roi", "masks")}] if tta else [])
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            res = [model(**v) for v in views]
        for k in out:
            out[k].append(torch.stack([r[k].float() for r in res]).mean(0).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def macro_auc(df: pd.DataFrame, p: np.ndarray, min_pos: int = 8) -> tuple[float, dict]:
    """Mean AUC over sources, weighted by the square root of their size: a large source
    cannot hide failure on the others, and a tiny one cannot decide the result."""
    per = {
        s: _safe_auc(df.label.to_numpy()[i], p[i])
        for s, i in df.groupby("source").indices.items()
        if min(df.label.to_numpy()[i].sum(), (df.label.to_numpy()[i] == 0).sum()) >= min_pos
    }
    n = df.groupby("source").size()
    return float(np.average(list(per.values()), weights=[np.sqrt(n[s]) for s in per])), per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fusion")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--gate-warmup", type=int, default=3, help="epochs with equal branch weights")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=5, help="more threads are slower: they compete with the training loop")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--limit", type=int)
    for flag in ("global", "local", "masks", "features"):
        ap.add_argument(f"--no-{flag}", action="store_true")
    a = ap.parse_args()
    seed_everything(a.seed)
    sys.setswitchinterval(2e-4)  # hand the interpreter back to the training loop quickly
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = FusionConfig(use_global=not a.no_global, use_local=not a.no_local, use_masks=not a.no_masks, use_features=not a.no_features)
    df = load_table()
    df = df[~df.source.isin(C.UNRELIABLE_LABELS)]
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    if a.limit:
        tr, va = tr.sample(a.limit, random_state=0).reset_index(drop=True), va.sample(a.limit, random_state=0).reset_index(drop=True)
    sampler = WeightedRandomSampler(torch.from_numpy(sample_weights(tr)), len(tr))
    train = ThreadLoader(FusionDataset(tr, True, cfg.global_size, cfg.local_size), a.batch, sampler, drop_last=True, workers=a.workers)
    val = ThreadLoader(FusionDataset(va, False, cfg.global_size, cfg.local_size), a.batch * 3, workers=a.workers)
    model = GlaucFusionNet(cfg)
    f = torch.tensor(tr.loc[tr.roi_valid, [f"f_{n}" for n in FEATURES]].to_numpy(np.float32))
    model.set_feature_stats(f.mean(0), f.std(0))
    model.cuda()
    opt = torch.optim.AdamW(model.param_groups(a.lr, a.lr_head, 0.05), fused=True)
    steps = a.epochs * len(train) // a.accum
    sched = cosine_warmup(opt, steps, steps // 12 + 1)
    scaler, ema = torch.amp.GradScaler("cuda"), Ema(model)
    shadow = GlaucFusionNet(cfg, pretrained=False).cuda()
    log = Log(C.METRIC_DIR / f"train_{a.name}.jsonl")
    log(name=a.name, n_train=len(tr), n_val=len(va), params_m=sum(p.numel() for p in model.parameters()) / 1e6, config=cfg.to_dict())
    best = 0.0
    for ep in range(1, a.epochs + 1):
        model.train()
        model.gate_open.fill_(ep > a.gate_warmup)
        total = 0.0
        for k, b in enumerate(train, 1):
            x = {n: b[n].cuda(non_blocking=True) for n in INPUTS}
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(**x)
            loss = fusion_loss(out, b["label"].cuda(non_blocking=True))
            scaler.scale(loss / a.accum).backward()
            total += loss.item()
            if k % a.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                ema.update(model)
            if k % 200 == 0:
                log(epoch=ep, step=k, of=len(train), loss=total / k, vram_gb=torch.cuda.max_memory_allocated() / 1e9)
        shadow.load_state_dict(ema.shadow)
        p = predict(shadow, val)
        score, per = macro_auc(va, p["logit"])
        log(
            epoch=ep,
            train_loss=total / len(train),
            val_macro_auc=score,
            val_auc=_safe_auc(va.label.to_numpy(), p["logit"]),
            per_source={s: round(v, 3) for s, v in per.items()},
            branches={n: round(macro_auc(va, p["branch_logits"][:, i])[0], 4) for i, n in enumerate(shadow.names)},
            gate=dict(zip(shadow.names, p["weights"].mean(0).round(3).tolist())),
            best=score > best,
        )
        if score > best:
            best = score
            torch.save(
                {
                    "state_dict": {k: v.half() if v.dtype == torch.float32 else v for k, v in ema.shadow.items()},
                    "config": cfg.to_dict(),
                    "epoch": ep,
                    "val_macro_auc": score,
                    "seed": a.seed,
                },
                C.MODEL_DIR / f"{a.name}.pt",
            )
    log(done=True, best=best)


if __name__ == "__main__":
    main()
