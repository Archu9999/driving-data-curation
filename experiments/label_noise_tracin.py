"""Find mislabeled training frames with TracIn self-influence, then retrain without them.

A random 8,000-example training set gets 10% of its labels flipped to a wrong
class. We rank every example by (a) TracIn self-influence, (b) final-epoch loss
and (c) random order, and check how many flipped labels each catches in its top 10%.
Then we drop the flagged examples and retrain.

    python -m experiments.label_noise_tracin --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from curate.attribution import self_influence
from curate.data import NUM_CLASSES, load_gtsrb
from curate.model import accuracy, predict, train


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n", type=int, default=8000)
    p.add_argument("--noise", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--out", type=Path, default=Path("results/label_noise_tracin.json"))
    args = p.parse_args()

    d = load_gtsrb()
    runs = []
    for seed in args.seeds:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(d["x_train"]), generator=g)[: args.n]
        x, y_clean = d["x_train"][idx], d["y_train"][idx]
        n_flip = int(args.noise * args.n)
        flip = torch.randperm(args.n, generator=g)[:n_flip]
        y = y_clean.clone()
        y[flip] = (y[flip] + torch.randint(1, NUM_CLASSES, (n_flip,), generator=g)) % NUM_CLASSES
        is_noisy = torch.zeros(args.n, dtype=torch.bool)
        is_noisy[flip] = True

        ckpts: list[dict] = []
        model = train(x, y, NUM_CLASSES, epochs=args.epochs, seed=seed, checkpoints=ckpts)
        acc_noisy = accuracy(model, d["x_test"], d["y_test"])

        # TracIn-CP with equal checkpoint weights (the one-cycle LR is folded into a constant).
        si = self_influence(model, ckpts, x, y, lrs=[1.0] * len(ckpts))
        logits, _ = predict(model, x)
        loss = F.cross_entropy(logits, y, reduction="none")
        k = n_flip
        rankings = {
            "tracin_self_influence": si.topk(k).indices,
            "final_loss": loss.topk(k).indices,
            "random": torch.randperm(args.n, generator=g)[:k],
        }
        row = {"seed": seed, "acc_trained_on_noisy": acc_noisy}
        for name, top in rankings.items():
            row[f"precision_{name}"] = is_noisy[top].float().mean().item()

        def retrain(keep: torch.Tensor) -> float:
            return accuracy(train(x[keep], y[keep], NUM_CLASSES, epochs=args.epochs, seed=seed), d["x_test"], d["y_test"])

        keep_tracin = torch.ones(args.n, dtype=torch.bool)
        keep_tracin[rankings["tracin_self_influence"]] = False
        keep_random = torch.ones(args.n, dtype=torch.bool)
        keep_random[rankings["random"]] = False
        row["acc_after_removing_tracin_top"] = retrain(keep_tracin)
        row["acc_after_removing_random"] = retrain(keep_random)
        row["acc_oracle_clean_labels"] = accuracy(
            train(x, y_clean, NUM_CLASSES, epochs=args.epochs, seed=seed), d["x_test"], d["y_test"]
        )
        print(json.dumps(row), flush=True)
        runs.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": {"n": args.n, "noise": args.noise}, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
