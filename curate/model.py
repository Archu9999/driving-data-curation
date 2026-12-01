"""Small CNN and a plain training loop shared by every experiment."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from curate.data import normalize


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SignNet(nn.Module):
    """Three conv blocks -> 128-d embedding -> linear head."""

    def __init__(self, num_classes: int, emb_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Sequential(nn.Linear(128, emb_dim), nn.ReLU())
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(emb_dim, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.features(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.embed(x)))


def _augment(x: torch.Tensor) -> torch.Tensor:
    """Cheap augmentation: random shift by up to 2 px and brightness jitter (no flips: signs are not symmetric)."""
    pad = F.pad(x, (2, 2, 2, 2), mode="replicate")
    i, j = torch.randint(0, 5, (2,)).tolist()
    x = pad[:, :, i : i + 32, j : j + 32]
    return x * (1 + 0.2 * (torch.rand(x.shape[0], 1, 1, 1, device=x.device) - 0.5))


def train(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 2e-3,
    seed: int = 0,
    model: SignNet | None = None,
    order=None,
    extra_loss=None,
    checkpoints: list | None = None,
) -> SignNet:
    """Train (or continue training) a SignNet.

    order: optional callable(epoch) -> index tensor giving the samples and their order for that epoch
           (used for curriculum pacing); default is a fresh shuffle of all samples each epoch.
    extra_loss: optional callable(model) -> scalar added to the loss (e.g. EWC penalty).
    checkpoints: if a list is given, a copy of the head weights is appended after each epoch (for TracIn).
    """
    torch.manual_seed(seed)
    dev = device()
    model = (model or SignNet(num_classes)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    orders = [order(ep) if order is not None else torch.randperm(len(x)) for ep in range(epochs)]
    steps = sum((len(o) + batch_size - 1) // batch_size for o in orders)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    x, y = x.to(dev), y.to(dev)
    for ep in range(epochs):
        model.train()
        idx = orders[ep].to(dev)
        for b in range(0, len(idx), batch_size):
            bi = idx[b : b + batch_size]
            loss = F.cross_entropy(model(_augment(normalize(x[bi]))), y[bi])
            if extra_loss is not None:
                loss = loss + extra_loss(model)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if checkpoints is not None:
            checkpoints.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    return model.eval()


@torch.no_grad()
def predict(model: SignNet, x: torch.Tensor, batch_size: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (logits, embeddings) on CPU."""
    model.eval()
    dev = next(model.parameters()).device
    logits, embs = [], []
    for b in range(0, len(x), batch_size):
        xb = normalize(x[b : b + batch_size].to(dev))
        e = model.embed(xb)
        embs.append(e.cpu())
        logits.append(model.head(e).cpu())
    return torch.cat(logits), torch.cat(embs)


def accuracy(model: SignNet, x: torch.Tensor, y: torch.Tensor) -> float:
    logits, _ = predict(model, x)
    return (logits.argmax(1) == y).float().mean().item()
