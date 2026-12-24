"""Score the checkpoints of the original repository on the held-out sources.

Two settings are measured for every classifier:

* ``as_written``: the preprocessing in the original inference notebook (images
  left in BGR order; ImageNet statistics for a network trained with 0.5/0.5; the
  DINOv2 heads placed on the stock backbone at 518 pixels).
* ``repaired``: the preprocessing the network was actually trained with, and its
  own fine-tuned backbone. This is the best the old weights can do.

    python scripts/evaluate_original.py --part dino
    python scripts/evaluate_original.py --part eomt
    python scripts/evaluate_original.py --part unet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glaucfusion import config as C  # noqa: E402
from glaucfusion.data.datasets import image_path, load_manifest, read_masks  # noqa: E402
from glaucfusion.data.preprocess import read_rgb  # noqa: E402
from glaucfusion.evaluation import metrics as M  # noqa: E402
from glaucfusion.train.common import ThreadLoader  # noqa: E402

OLD = C.ROOT / "_original" / "glaucoma-detection-ai" / "models"
if not OLD.exists():  # in a fresh clone the first version sits beside the new code
    OLD = C.ROOT / "first_version" / "models"
HEADS = {
    "airogs": "best_dinov2_classifier_airogs.pth",
    "drishti": "best_dinov2_classifier_drishti_augmented.pth",
    "hygd": "best_dinov2_classifier_hygd.pth",
    "refuge": "best_dinov2_classifier_refuge_only.pth",
}
IMAGENET, HALF = (C.MEAN, C.STD), ((0.5,) * 3, (0.5,) * 3)


class Images(Dataset):
    def __init__(self, uids, size, stats, bgr):
        self.uids, self.size, self.bgr = uids, size, bgr
        self.mean, self.std = (np.asarray(s, np.float32) for s in stats)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, i):
        img = read_rgb(image_path(self.uids[i]))
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        img = img[..., ::-1] if self.bgr else img
        return torch.from_numpy(((img / 255.0 - self.mean) / self.std).astype(np.float32).transpose(2, 0, 1))


def run(model, uids, size, stats, bgr, batch):
    dl = ThreadLoader(Images(uids, size, stats, bgr), batch)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x in dl:
            out.append(model(x.cuda()).float().cpu())
    return torch.cat(out).numpy()


def score(df, p) -> dict:
    res = {}
    for src, idx in df.groupby("source").indices.items():
        y, q, g = df.label.to_numpy()[idx], p[idx], df.group.to_numpy()[idx]
        op = M.at_threshold(y, q, 0.5)
        res[src] = {
            "auc": M._safe_auc(y, q),
            "auc_ci": M.bootstrap(M._safe_auc, y, q, groups=g, n=500),
            "sensitivity": op["sensitivity"],
            "specificity": op["specificity"],
            "n": len(y),
        }
    return res


def dino(df) -> dict:
    hub = lambda: torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False, trust_repo=True)  # noqa: E731
    uids, res, probs = df.uid.tolist(), {}, {"as_written": [], "repaired": []}
    base = hub().cuda().eval()
    # The committed inference code cannot load these heads at all: it expects "fc.1.weight".
    stock = run(base, uids, 518, IMAGENET, True, 24)
    for name, f in HEADS.items():
        ck = torch.load(OLD / f, map_location="cpu", weights_only=True)
        head = nn.Sequential(nn.Dropout(0.3), nn.Linear(384, 2)).cuda().eval()
        head.load_state_dict(ck["classifier_state_dict"])
        net = hub()
        net.load_state_dict(ck["dinov2_state_dict"])
        net.cuda().eval()
        feat = run(net, uids, 224, IMAGENET, False, 96)
        if name != "refuge":  # the other three were trained on normalised features
            feat = feat / np.linalg.norm(feat, axis=1, keepdims=True)
        for mode, x in (("as_written", stock), ("repaired", feat)):
            with torch.no_grad():
                p = torch.softmax(head(torch.from_numpy(x).cuda().float()), 1)[:, 1].cpu().numpy()
            probs[mode].append(p)
            res[f"dino_{name}_{mode}"] = score(df, p)
    for mode, p in probs.items():
        mean = np.mean(p, 0)
        res[f"dino_ensemble_{mode}"] = score(df, mean)
        np.save(C.METRIC_DIR / f"original_dino_{mode}.npy", mean)
    return res


def eomt(df) -> dict:
    from transformers import EomtConfig, EomtForUniversalSegmentation

    ck = torch.load(OLD / "best_eomt.pth", map_location="cpu", weights_only=True, mmap=True)
    cfg = EomtConfig.from_pretrained("tue-mps/ade20k_semantic_eomt_large_512")
    net = EomtForUniversalSegmentation(cfg)
    print(net.load_state_dict(ck["model_state_dict"], strict=False))
    head = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 2))
    head.load_state_dict({k.removeprefix("fc."): v for k, v in ck["classifier_state_dict"].items()})

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.head = net, head

        def forward(self, x):
            h = self.net(pixel_values=x, output_hidden_states=True).hidden_states[-1].mean(1)
            return torch.softmax(self.head(h.float()), 1)[:, 1]

    m, uids, res = Net().cuda().eval(), df.uid.tolist(), {}
    for mode, stats, bgr in (("as_written", IMAGENET, True), ("repaired", HALF, False)):
        p = run(m, uids, 512, stats, bgr, 4)
        np.save(C.METRIC_DIR / f"original_eomt_{mode}.npy", p)
        res[f"eomt_{mode}"] = score(df, p)
    return res


def unet(df) -> dict:
    import segmentation_models_pytorch as smp

    df, res = df[df.has_disc & df.has_cup], {}
    for name, enc in (("unet_efficientnetb4", "efficientnet-b4"), ("unet_resnet34", "resnet34")):
        m = smp.Unet(enc, encoder_weights=None, in_channels=3, classes=2)
        m.load_state_dict(torch.load(OLD / f"{name}_drishti.pth", map_location="cpu", weights_only=True))
        p = run(m.cuda().eval(), df.uid.tolist(), 512, IMAGENET, False, 8) > 0
        height = lambda a: np.ptp(np.where(a.any(1))[0]) + 1 if a.any() else 0  # noqa: E731
        rows = []
        for uid, src, q in zip(df.uid, df.source, p):
            d, c = read_masks(uid)
            pv, tv = height(q[1]) / max(height(q[0]), 1), height(c) / max(height(d), 1)
            rows.append((src, M.dice(q[0], d > 0), M.dice(q[1], c > 0), abs(pv - tv)))
        for src in sorted({r[0] for r in rows}):
            v = np.array([r[1:] for r in rows if r[0] == src])
            res.setdefault(name, {})[src] = {
                "dice_disc": v[:, 0].mean(),
                "dice_cup": v[:, 1].mean(),
                "vcdr_mae": v[:, 2].mean(),
                "n": len(v),
            }
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["dino", "eomt", "unet"], required=True)
    a = ap.parse_args()
    d = load_manifest()
    d = d[(d.split == "external") & (d.label >= 0)].reset_index(drop=True)
    out = {"dino": dino, "eomt": eomt, "unet": unet}[a.part](d)
    if a.part != "unet":
        (C.METRIC_DIR / f"original_{a.part}_uids.json").write_text(json.dumps(d.uid.tolist()))
    (C.METRIC_DIR / f"original_{a.part}.json").write_text(json.dumps(out, indent=2, default=float))
    for k, v in out.items():
        print(k, {s: {m: round(x, 3) for m, x in r.items() if isinstance(x, float)} for s, r in v.items()})
