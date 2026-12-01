"""Continual learning helpers: a reservoir replay buffer and an EWC penalty."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from curate.data import normalize


class ReplayBuffer:
    """Fixed-size reservoir sample of everything seen so far (Vitter's algorithm R)."""

    def __init__(self, capacity: int, seed: int = 0) -> None:
        self.capacity, self.seen = capacity, 0
        self.idx: list[int] = []
        self.g = torch.Generator().manual_seed(seed)

    def add(self, indices: torch.Tensor) -> None:
        for i in indices.tolist():
            self.seen += 1
            if len(self.idx) < self.capacity:
                self.idx.append(i)
            else:
                j = int(torch.randint(0, self.seen, (1,), generator=self.g))
                if j < self.capacity:
                    self.idx[j] = i

    def indices(self) -> torch.Tensor:
        return torch.tensor(self.idx, dtype=torch.long)


class EWC:
    """Elastic Weight Consolidation (Kirkpatrick et al., 2017) with a diagonal empirical Fisher."""

    def __init__(self, lam: float) -> None:
        self.lam = lam
        self.anchors: list[tuple[dict, dict]] = []  # (params, fisher) per finished task

    def consolidate(self, model, x: torch.Tensor, y: torch.Tensor, n: int = 1000, batch_size: int = 100) -> None:
        dev = next(model.parameters()).device
        model.eval()
        params = {k: p.detach().clone() for k, p in model.named_parameters()}
        fisher = {k: torch.zeros_like(p) for k, p in params.items()}
        sel = torch.randperm(len(x))[:n]
        for b in range(0, len(sel), batch_size):
            bi = sel[b : b + batch_size]
            model.zero_grad()
            F.cross_entropy(model(normalize(x[bi].to(dev))), y[bi].to(dev)).backward()
            for k, p in model.named_parameters():
                if p.grad is not None:
                    fisher[k] += p.grad.detach() ** 2 * len(bi) / len(sel)
        model.zero_grad()
        self.anchors.append((params, fisher))

    def penalty(self, model) -> torch.Tensor:
        loss = 0.0
        for params, fisher in self.anchors:
            for k, p in model.named_parameters():
                loss = loss + (fisher[k] * (p - params[k]) ** 2).sum()
        return self.lam / 2 * loss
