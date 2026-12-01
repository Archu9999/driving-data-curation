"""GTSRB traffic-sign data, cached as 32x32 uint8 tensors.

GTSRB (German Traffic Sign Recognition Benchmark) has 43 sign classes,
26,640 training crops and 12,630 test crops, all cut from real driving video.
It is small enough to run full active learning loops on a laptop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path("data")
NUM_CLASSES = 43


def _to_tensor(ds) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for img, y in ds:
        xs.append(np.asarray(img.convert("RGB").resize((32, 32))))
        ys.append(y)
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()  # N,3,32,32 uint8
    return x, torch.tensor(ys)


def load_gtsrb(root: Path = ROOT) -> dict[str, torch.Tensor]:
    """Return {'x_train','y_train','x_test','y_test'}; downloads and caches on first call."""
    cache = root / "gtsrb32.pt"
    if cache.exists():
        return torch.load(cache)
    from torchvision.datasets import GTSRB

    root.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr = _to_tensor(GTSRB(root, split="train", download=True))
    x_te, y_te = _to_tensor(GTSRB(root, split="test", download=True))
    out = {"x_train": x_tr, "y_train": y_tr, "x_test": x_te, "y_test": y_te}
    torch.save(out, cache)
    return out


MEAN = torch.tensor([0.34, 0.31, 0.32]).view(1, 3, 1, 1)
STD = torch.tensor([0.27, 0.26, 0.27]).view(1, 3, 1, 1)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """uint8 N,3,H,W -> float, per-channel standardized."""
    return (x.float() / 255.0 - MEAN.to(x.device)) / STD.to(x.device)
