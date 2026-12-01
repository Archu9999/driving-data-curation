"""Active learning acquisition functions.

Each function takes model outputs on the unlabeled pool and returns the
indices (into the pool) of the k examples to label next.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def random_select(n_pool: int, k: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randperm(n_pool, generator=g)[:k]


def entropy_select(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Highest predictive entropy first."""
    p = F.softmax(logits, dim=1)
    ent = -(p * p.clamp_min(1e-12).log()).sum(1)
    return ent.topk(k).indices


def margin_select(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Smallest gap between the top-2 class probabilities first."""
    top2 = F.softmax(logits, dim=1).topk(2, dim=1).values
    return (top2[:, 0] - top2[:, 1]).topk(k, largest=False).indices


def coreset_select(pool_emb: torch.Tensor, labeled_emb: torch.Tensor, k: int) -> torch.Tensor:
    """Greedy k-center (Sener & Savarese, 2018): repeatedly pick the pool point farthest from all chosen centers."""
    dist = torch.cdist(pool_emb, labeled_emb).min(1).values if len(labeled_emb) else torch.full((len(pool_emb),), float("inf"))
    chosen = []
    for _ in range(k):
        i = int(dist.argmax())
        chosen.append(i)
        dist = torch.minimum(dist, torch.cdist(pool_emb[i : i + 1], pool_emb).squeeze(0))
        dist[i] = -1.0
    return torch.tensor(chosen)


def badge_embeddings(logits: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    """Gradient of the cross-entropy loss w.r.t. the last layer, using the predicted label (Ash et al., 2020).

    For a linear head, that gradient is (p - onehot(yhat)) outer emb, so its norm grows with uncertainty
    and its direction carries the example's features.
    """
    p = F.softmax(logits, dim=1)
    g = p.clone()
    g[torch.arange(len(p)), p.argmax(1)] -= 1.0
    return (g.unsqueeze(2) * emb.unsqueeze(1)).flatten(1)


def kmeanspp_select(x: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    """k-means++ seeding: pick points with probability proportional to squared distance from those already picked."""
    g = torch.Generator().manual_seed(seed)
    first = int(x.norm(dim=1).argmax())
    chosen = [first]
    d2 = ((x - x[first]) ** 2).sum(1)
    for _ in range(k - 1):
        probs = d2 / d2.sum() if d2.sum() > 0 else torch.full_like(d2, 1 / len(d2))
        i = int(torch.multinomial(probs, 1, generator=g))
        chosen.append(i)
        d2 = torch.minimum(d2, ((x - x[i]) ** 2).sum(1))
    return torch.tensor(chosen)


def badge_select(logits: torch.Tensor, emb: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    """BADGE: k-means++ over last-layer gradient embeddings, which balances uncertainty and diversity."""
    return kmeanspp_select(badge_embeddings(logits, emb), k, seed)
