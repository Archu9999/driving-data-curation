"""Out-of-distribution scores. Higher score = more likely OOD."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def msp_score(logits: torch.Tensor) -> torch.Tensor:
    """Negative max softmax probability (Hendrycks & Gimpel, 2017)."""
    return -F.softmax(logits, dim=1).max(1).values


def energy_score(logits: torch.Tensor, t: float = 1.0) -> torch.Tensor:
    """Energy = -T * logsumexp(logits / T) (Liu et al., 2020). In-distribution inputs get lower energy."""
    return -t * torch.logsumexp(logits / t, dim=1)


class Mahalanobis:
    """Class-conditional Gaussians with a shared covariance on embeddings (Lee et al., 2018)."""

    def __init__(self, emb: torch.Tensor, y: torch.Tensor, num_classes: int, eps: float = 1e-4) -> None:
        emb = emb.double()
        self.classes = [c for c in range(num_classes) if (y == c).any()]
        self.means = torch.stack([emb[y == c].mean(0) for c in self.classes])
        centered = emb - self.means[torch.searchsorted(torch.tensor(self.classes), y)]
        cov = centered.T @ centered / len(emb)
        self.prec = torch.linalg.inv(cov + eps * torch.eye(cov.shape[0], dtype=cov.dtype))

    def score(self, emb: torch.Tensor) -> torch.Tensor:
        """Minimum Mahalanobis distance to any class mean."""
        out = []
        for chunk in emb.double().split(512):  # N,C,D in chunks to bound memory
            d = chunk.unsqueeze(1) - self.means.unsqueeze(0)
            out.append(torch.einsum("ncd,de,nce->nc", d, self.prec, d).min(1).values)
        return torch.cat(out).float()


def auroc(scores_in: torch.Tensor, scores_out: torch.Tensor) -> float:
    """AUROC for separating OOD (positive) from in-distribution inputs (ties count half)."""
    from sklearn.metrics import roc_auc_score

    labels = [0] * len(scores_in) + [1] * len(scores_out)
    return float(roc_auc_score(labels, torch.cat([scores_in, scores_out]).double().numpy()))


def fpr_at_tpr(scores_in: torch.Tensor, scores_out: torch.Tensor, tpr: float = 0.95) -> float:
    """Share of in-distribution inputs wrongly flagged when the threshold catches `tpr` of the OOD inputs."""
    thr = torch.quantile(scores_out.double(), 1 - tpr)
    return float((scores_in.double() >= thr).float().mean())
