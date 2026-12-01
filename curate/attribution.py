"""TracIn data attribution, restricted to the final linear layer (Pruthi et al., 2020).

TracIn scores how much training example z changed the loss on a test example z'
by summing, over saved checkpoints, lr * grad L(z) . grad L(z'). Using only the
last layer keeps it cheap: for a linear head the per-example gradient is
(softmax - onehot(y)) outer [embedding, 1].

Self-influence (z' = z) is large for examples the model found hard to fit,
which makes it a good detector of mislabeled training data.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from curate.model import SignNet, predict


def last_layer_grads(model: SignNet, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-example gradient of cross-entropy w.r.t. head weight and bias, flattened: N x (C*(D+1))."""
    logits, emb = predict(model, x)
    g = F.softmax(logits, dim=1)
    g[torch.arange(len(y)), y] -= 1.0
    emb1 = torch.cat([emb, torch.ones(len(emb), 1)], dim=1)
    return (g.unsqueeze(2) * emb1.unsqueeze(1)).flatten(1)


def _with_state(model: SignNet, state: dict) -> SignNet:
    model.load_state_dict(state)
    return model.eval()


def self_influence(model: SignNet, checkpoints: list[dict], x: torch.Tensor, y: torch.Tensor, lrs: list[float]) -> torch.Tensor:
    """TracIn self-influence for every training example."""
    total = torch.zeros(len(x))
    for state, lr in zip(checkpoints, lrs):
        g = last_layer_grads(_with_state(model, state), x, y)
        total += lr * (g * g).sum(1)
    return total


def influence(
    model: SignNet, checkpoints: list[dict], x_tr, y_tr, x_te, y_te, lrs: list[float]
) -> torch.Tensor:
    """TracIn influence matrix (n_test x n_train). Positive = training example reduced the test loss."""
    total = torch.zeros(len(x_te), len(x_tr))
    for state, lr in zip(checkpoints, lrs):
        m = _with_state(model, state)
        total += lr * last_layer_grads(m, x_te, y_te) @ last_layer_grads(m, x_tr, y_tr).T
    return total
