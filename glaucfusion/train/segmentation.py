"""Train the disc locator (stage 1) or the disc/cup segmenter (stage 2).

python -m glaucfusion.train.segmentation --stage locate
python -m glaucfusion.train.segmentation --stage roi
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from .. import config as C
from ..data.datasets import LocateDataset, RoiSegDataset, load_manifest
from ..models.segmenter import SegLoss, build_unet
from .common import Ema, Log, ThreadLoader, cosine_warmup, seed_everything

SETTINGS = {
    "locate": dict(encoder="efficientnet-b0", classes=1, size=C.LOCATE_SIZE, batch=16, epochs=12, lr=6e-4),
    "roi": dict(encoder="efficientnet-b2", classes=2, size=C.ROI_SIZE, batch=16, epochs=25, lr=6e-4),
}


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    """Mean Dice per structure and, for stage 2, the vertical CDR error."""
    model.eval()
    dice, err = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(x.to(device, non_blocking=True)))
        p, y = (p > 0.5).cpu(), y > 0.5
        inter = (p & y).sum((2, 3)).float()
        dice.append((2 * inter + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1))
        if p.shape[1] == 2:
            height = lambda m: m.any(3).sum(2).float()  # noqa: E731
            hp, hy = height(p), height(y)
            err.append((hp[:, 1] / hp[:, 0].clamp_min(1) - hy[:, 1] / hy[:, 0].clamp_min(1)).abs())
    d = torch.cat(dice).mean(0).tolist()
    out = {"dice_disc": d[0]}
    if len(d) == 2:
        out |= {"dice_cup": d[1], "vcdr_mae": torch.cat(err).mean().item()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=SETTINGS, required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="use only this many images (smoke test)")
    ap.add_argument("--out", help="checkpoint name, without extension")
    a = ap.parse_args()
    s = SETTINGS[a.stage]
    epochs, batch = a.epochs or s["epochs"], a.batch or s["batch"]
    seed_everything(C.SEED)
    device = "cuda"
    df = load_manifest()
    df = df[df.has_disc & (df.has_cup if a.stage == "roi" else True)]
    tr, va = df[df.seg_split == "train"], df[df.seg_split == "val"]
    if a.limit:
        tr, va = tr.sample(min(a.limit, len(tr)), random_state=0), va.head(a.limit)
    cls = LocateDataset if a.stage == "locate" else RoiSegDataset
    # Balance the sources, so the largest dataset does not set the drawing style.
    w = 1 / np.sqrt(tr.groupby("source").uid.transform("count").to_numpy(float))
    sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), len(tr))
    train = ThreadLoader(cls(tr, True), batch, sampler, drop_last=True, workers=a.workers)
    val = ThreadLoader(cls(va, False), batch * 2, workers=a.workers)
    model = build_unet(s["encoder"], s["classes"]).to(device)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder")]
    dec = [p for n, p in model.named_parameters() if not n.startswith("encoder")]
    opt = torch.optim.AdamW([{"params": enc, "lr": s["lr"] / 3}, {"params": dec, "lr": s["lr"]}], weight_decay=1e-4)
    sched = cosine_warmup(opt, epochs * len(train), max(1, len(train) // 2))
    scaler, loss_fn, ema = torch.amp.GradScaler("cuda"), SegLoss(), Ema(model)
    name = a.out or f"seg_{a.stage}"
    log = Log(C.METRIC_DIR / f"train_{name}.jsonl")
    log(stage=a.stage, n_train=len(tr), n_val=len(va), sources=tr.source.value_counts().to_dict())
    shadow = build_unet(s["encoder"], s["classes"], pretrained=False).to(device)
    best = -1.0
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in train:
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
            loss = loss_fn(out, y.to(device, non_blocking=True))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            total += loss.item()
        shadow.load_state_dict(ema.shadow)
        m = evaluate(shadow, val, device)
        score = m["dice_disc"] + m.get("dice_cup", 0)
        log(epoch=ep, loss=total / len(train), **m, best=score > best, vram_gb=torch.cuda.max_memory_allocated() / 1e9)
        if score > best:
            best = score
            torch.save(
                {
                    "state_dict": ema.shadow,
                    "encoder": s["encoder"],
                    "classes": s["classes"],
                    "size": s["size"],
                    "stage": a.stage,
                    "epoch": ep,
                    "val": m,
                },
                C.MODEL_DIR / f"{name}.pt",
            )


if __name__ == "__main__":
    main()
