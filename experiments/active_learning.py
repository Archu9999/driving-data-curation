"""Pool-based active learning on GTSRB: which frames should we pay to label?

Start with 500 random labels, then add 500 per round up to 4,000. After each
round a fresh model is trained on the labeled set and scored on the full test set.

    python -m experiments.active_learning --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from curate import active
from curate.data import NUM_CLASSES, load_gtsrb
from curate.model import accuracy, predict, train

STRATEGIES = ["random", "entropy", "margin", "coreset", "badge"]


def acquire(name: str, model, x_pool, labeled: torch.Tensor, unlabeled: torch.Tensor, k: int, seed: int) -> torch.Tensor:
    """Return pool indices (absolute) of the next k examples to label."""
    if name == "random":
        return unlabeled[active.random_select(len(unlabeled), k, seed)]
    if name == "badge":  # gradient embeddings are C*D wide, so score a random candidate subset
        g = torch.Generator().manual_seed(seed)
        unlabeled = unlabeled[torch.randperm(len(unlabeled), generator=g)[:5000]]
    logits, emb = predict(model, x_pool[unlabeled])
    if name == "entropy":
        pick = active.entropy_select(logits, k)
    elif name == "margin":
        pick = active.margin_select(logits, k)
    elif name == "coreset":
        _, lab_emb = predict(model, x_pool[labeled])
        pick = active.coreset_select(emb, lab_emb, k)
    elif name == "badge":
        pick = active.badge_select(logits, emb, k, seed)
    else:
        raise ValueError(name)
    return unlabeled[pick]


def run(name: str, seed: int, d: dict, init: int, step: int, budget: int, epochs: int) -> list[dict]:
    x, y = d["x_train"], d["y_train"]
    labeled = active.random_select(len(x), init, seed)  # same seed set for every strategy
    curve = []
    while True:
        model = train(x[labeled], y[labeled], NUM_CLASSES, epochs=epochs, seed=seed)
        acc = accuracy(model, d["x_test"], d["y_test"])
        curve.append({"labels": len(labeled), "acc": acc})
        print(f"{name:8s} seed={seed} labels={len(labeled):5d} acc={acc:.4f}", flush=True)
        if len(labeled) >= budget:
            return curve
        mask = torch.ones(len(x), dtype=torch.bool)
        mask[labeled] = False
        new = acquire(name, model, x, labeled, mask.nonzero().squeeze(1), step, seed + len(labeled))
        labeled = torch.cat([labeled, new])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategies", nargs="+", default=STRATEGIES)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--init", type=int, default=500)
    p.add_argument("--step", type=int, default=500)
    p.add_argument("--budget", type=int, default=4000)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", type=Path, default=Path("results/active_learning.json"))
    args = p.parse_args()

    d = load_gtsrb()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # resume: keep finished (strategy, seed) runs and save after each new one
    done = json.loads(args.out.read_text())["results"] if args.out.exists() else {}
    t0 = time.time()
    for name in args.strategies:
        runs = done.setdefault(name, {})
        for s in args.seeds:
            if str(s) not in runs:
                runs[str(s)] = run(name, s, d, args.init, args.step, args.budget, args.epochs)
                cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
                args.out.write_text(json.dumps({"config": cfg, "results": done}, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
