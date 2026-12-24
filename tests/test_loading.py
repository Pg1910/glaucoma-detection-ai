"""Threaded augmentation must keep an image and its masks aligned."""

from concurrent.futures import ThreadPoolExecutor

import albumentations as A
import numpy as np
import torch

from glaucfusion.train.common import ThreadLoader


def test_threads_never_mix_up_geometry():
    yy, xx = np.mgrid[:128, :128]
    tf = A.Compose([A.HorizontalFlip(p=0.5), A.Affine(rotate=(-25, 25), scale=(0.8, 1.2), translate_percent=(-0.1, 0.1), p=0.9)])

    def one(i):
        blob = (((xx - 40 - i % 40) ** 2 + (yy - 50) ** 2) < 400).astype(np.uint8)
        o = tf(image=np.repeat(blob[..., None] * 255, 3, 2), mask=blob)
        a, b = o["image"][..., 0] > 127, o["mask"] > 0
        return (a & b).sum() / max((a | b).sum(), 1)

    with ThreadPoolExecutor(9) as pool:
        assert min(pool.map(one, range(600))) > 0.9


def test_loader_returns_whole_batches_for_single_tensors():
    data = [torch.full((3, 2), float(i)) for i in range(5)]
    assert [tuple(b.shape) for b in ThreadLoader(data, 2)] == [(2, 3, 2), (2, 3, 2), (1, 3, 2)]


def test_loader_keeps_order_and_covers_everything():
    class Numbers:
        def __len__(self):
            return 23

        def __getitem__(self, i):
            return {"i": np.int64(i)}

    seen = [int(v) for b in ThreadLoader(Numbers(), 5, workers=4) for v in b["i"]]
    assert seen == list(range(23))
    assert len(list(ThreadLoader(Numbers(), 5, drop_last=True))) == 4
