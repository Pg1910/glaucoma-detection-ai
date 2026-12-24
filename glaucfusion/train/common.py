"""Helpers shared by the training scripts."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Ema:
    """Exponential moving average of the weights, which is what gets evaluated."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.decay, self.step = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].lerp_(v.detach(), 1 - d)
            else:
                self.shadow[k].copy_(v)


def cosine_warmup(optimizer, total: int, warmup: int, floor: float = 0.02):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total - warmup)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class Log:
    """Appends JSON lines to a file and prints them."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.t0 = path, time.time()
        path.write_text("")

    def __call__(self, **kw) -> None:
        kw["elapsed"] = round(time.time() - self.t0, 1)
        kw = {k: round(v, 5) if isinstance(v, float) else v for k, v in kw.items()}
        with self.path.open("a") as f:
            f.write(json.dumps(kw) + "\n")
        print(json.dumps(kw), flush=True)


class ThreadLoader:
    """Batches a dataset with threads instead of worker processes.

    On Windows every worker process imports PyTorch again, about 1 GB each, which
    exhausts a 16 GB laptop. Decoding and augmentation run in OpenCV, which
    releases the interpreter lock, so threads are just as fast in one process.
    """

    def __init__(self, dataset, batch: int, sampler=None, drop_last: bool = False, workers: int = 8, prefetch: int = 4):
        self.dataset, self.batch, self.sampler = dataset, batch, sampler
        self.drop_last, self.workers, self.prefetch = drop_last, workers, prefetch

    def __len__(self) -> int:
        n = len(self.sampler) if self.sampler is not None else len(self.dataset)
        return n // self.batch if self.drop_last else -(-n // self.batch)

    def __iter__(self):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        from torch.utils.data import default_collate

        order = list(self.sampler) if self.sampler is not None else list(range(len(self.dataset)))
        batches = [order[i * self.batch : (i + 1) * self.batch] for i in range(len(self))]
        pin = torch.cuda.is_available()

        def finish(futures):
            b = default_collate([f.result() for f in futures])
            if not pin:
                return b
            if isinstance(b, dict):
                return {k: v.pin_memory() for k, v in b.items()}
            return b.pin_memory() if torch.is_tensor(b) else [v.pin_memory() for v in b]

        with ThreadPoolExecutor(self.workers) as pool:
            queue: deque = deque()
            todo = iter(batches)
            try:
                for idx in todo:
                    queue.append([pool.submit(self.dataset.__getitem__, i) for i in idx])
                    if len(queue) > self.prefetch:
                        yield finish(queue.popleft())
                while queue:
                    yield finish(queue.popleft())
            finally:
                for futures in queue:
                    for f in futures:
                        f.cancel()
