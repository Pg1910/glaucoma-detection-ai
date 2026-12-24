"""Torch datasets. All of them read the 512-pixel images written by build_dataset."""

from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .. import config as C
from ..inference.morphology import FEATURES
from .preprocess import Box, crop, normalise, read_rgb, roi_box

cv2.setNumThreads(0)


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(C.MANIFEST_DIR / "manifest.csv", dtype={"patient": str, "uid": str}, low_memory=False)


def read_masks(uid: str) -> tuple[np.ndarray, np.ndarray]:
    """Ground truth stored as one PNG: 0 background, 1 disc, 2 cup."""
    m = cv2.imread(str(C.PROCESSED_DIR / "masks" / f"{uid}.png"), cv2.IMREAD_GRAYSCALE)
    return (m >= 1).astype(np.uint8), (m >= 2).astype(np.uint8)


def image_path(uid: str):
    return C.PROCESSED_DIR / "fundus" / f"{uid}.jpg"


def photometric(strength: float = 1.0) -> list:
    """Camera and compression variation, the main difference between hospitals."""
    s = strength
    return [
        A.ColorJitter(brightness=0.25 * s, contrast=0.25 * s, saturation=0.25 * s, hue=0.03 * s, p=0.8),
        A.RandomGamma(gamma_limit=(75, 130), p=0.3),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7)),
            A.Downscale(scale_range=(0.4, 0.8)),
            A.ImageCompression(quality_range=(35, 85)),
            A.GaussNoise(std_range=(0.01, 0.05)),
        ], p=0.45),
        A.CLAHE(clip_limit=2.0, p=0.1),
        A.RandomToneCurve(scale=0.15, p=0.2),
    ]


class LocateDataset(Dataset):
    """Whole fundus to disc mask."""

    def __init__(self, df: pd.DataFrame, train: bool):
        self.uids, self.train, size = df.uid.tolist(), train, C.LOCATE_SIZE
        aug = [
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.7, 1.35), translate_percent=(-0.12, 0.12), rotate=(-25, 25), p=0.9),
            *photometric(),
        ] if train else []
        self.tf = A.Compose([A.Resize(size, size, interpolation=cv2.INTER_AREA), *aug])

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, i: int):
        img = read_rgb(image_path(self.uids[i]))
        disc, _ = read_masks(self.uids[i])
        o = self.tf(image=img, mask=disc)
        return torch.from_numpy(normalise(o["image"])), torch.from_numpy(o["mask"][None].astype(np.float32))


class RoiSegDataset(Dataset):
    """Optic-nerve crop to disc and cup masks, with a jittered crop in training."""

    def __init__(self, df: pd.DataFrame, train: bool):
        self.uids, self.train = df.uid.tolist(), train
        self.tf = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.Affine(rotate=(-20, 20), shear=(-4, 4), p=0.7),
            A.ElasticTransform(alpha=25, sigma=6, p=0.15),
            *photometric(),
        ]) if train else None

    def __len__(self) -> int:
        return len(self.uids)

    def __getitem__(self, i: int):
        img = read_rgb(image_path(self.uids[i]))
        disc, cup = read_masks(self.uids[i])
        box = roi_box(disc)
        if self.train:
            s = int(box.size * np.random.uniform(0.75, 1.35))
            dx, dy = (np.random.uniform(-0.14, 0.14, 2) * box.size).astype(int)
            box = Box(box.x + (box.size - s) // 2 + dx, box.y + (box.size - s) // 2 + dy, s)
        img = crop(img, box, C.ROI_SIZE)
        lab = crop(disc + cup, box, C.ROI_SIZE, cv2.INTER_NEAREST)
        if self.tf is not None:
            o = self.tf(image=img, mask=lab)
            img, lab = o["image"], o["mask"]
        target = np.stack([lab >= 1, lab >= 2]).astype(np.float32)
        return torch.from_numpy(normalise(img)), torch.from_numpy(target)


class FusionDataset(Dataset):
    """Inputs of the fusion classifier.

    The optic-nerve crop and mask probabilities come from the trained segmenter
    (never from ground truth), so training sees the same errors as deployment.
    """

    def __init__(self, df: pd.DataFrame, train: bool, global_size: int = C.GLOBAL_SIZE, local_size: int = C.LOCAL_SIZE):
        self.df, self.train = df.reset_index(drop=True), train
        self.g, self.l = global_size, local_size
        self.photo = A.Compose(photometric()) if train else None
        self.geo_g = A.Compose([
            A.Affine(scale=(0.9, 1.15), translate_percent=(-0.05, 0.05), rotate=(-20, 20), p=0.8),
            A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(0.05, 0.15), hole_width_range=(0.05, 0.15), p=0.2),
        ]) if train else None
        self.geo_l = A.Compose([
            A.Affine(scale=(0.85, 1.15), translate_percent=(-0.06, 0.06), rotate=(-15, 15), p=0.8),
        ]) if train else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        img = read_rgb(image_path(r.uid))
        valid = bool(r.roi_valid)
        if valid:
            roi = read_rgb(C.PROCESSED_DIR / "roi" / f"{r.uid}.jpg")
            pm = cv2.imread(str(C.PROCESSED_DIR / "roi_prob" / f"{r.uid}.png"), cv2.IMREAD_COLOR)[..., :2]
        else:
            roi = np.zeros((C.ROI_SIZE, C.ROI_SIZE, 3), np.uint8)
            pm = np.zeros((C.ROI_SIZE, C.ROI_SIZE, 2), np.uint8)
        if self.train:
            # The same colour change is applied to both views of an eye. Shrinking first
            # keeps the processor ahead of the graphics card.
            g = self.g
            img = cv2.resize(img, (g, g), interpolation=cv2.INTER_AREA)
            joined = self.photo(image=np.concatenate([img, cv2.resize(roi, (g, g))], 0))["image"]
            img, roi = joined[:g], cv2.resize(joined[g:], (C.ROI_SIZE, C.ROI_SIZE), interpolation=cv2.INTER_AREA)
            img = self.geo_g(image=img)["image"]
            o = self.geo_l(image=roi, mask=pm)
            roi, pm = o["image"], o["mask"]
            if np.random.rand() < 0.5:
                img, roi, pm = img[:, ::-1], roi[:, ::-1], pm[:, ::-1]
        img = cv2.resize(np.ascontiguousarray(img), (self.g, self.g), interpolation=cv2.INTER_AREA)
        roi = cv2.resize(np.ascontiguousarray(roi), (self.l, self.l), interpolation=cv2.INTER_AREA)
        pm = cv2.resize(np.ascontiguousarray(pm), (self.l, self.l), interpolation=cv2.INTER_AREA)
        return {
            "image": torch.from_numpy(normalise(img)),
            "roi": torch.from_numpy(normalise(roi)),
            "masks": torch.from_numpy(pm.astype(np.float32).transpose(2, 0, 1) / 255.0),
            "feats": torch.tensor([float(r[f"f_{k}"]) for k in FEATURES], dtype=torch.float32),
            "roi_valid": torch.tensor(valid),
            "label": torch.tensor(int(r.label)),
            "index": torch.tensor(i),
        }
