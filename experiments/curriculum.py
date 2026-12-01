"""Curriculum learning with a small label budget: does easy-to-hard ordering help?

A teacher model trained on a disjoint 2,000-example split scores difficulty
(its loss) for a 2,000-example student set. The student then trains with:
  - random:      a fresh shuffle of all examples every epoch
  - curriculum:  starts on the easiest 30%, grows linearly to 100% by half-way
  - anti:        same pacing, hardest examples first

    python -m experiments.curriculum --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from curate.data import NUM_CLASSES, load_gtsrb
from curate.model import accuracy, predict, train


def paced_order(by_difficulty: torch.Tensor, epochs: int, start: float = 0.3):
    """Return order(epoch): the easiest fraction f(epoch) of examples, shuffled."""
    n = len(by_difficulty)

    def order(ep: int) -> torch.Tensor:
        frac = min(1.0, start + (1 - start) * ep / max(1, epochs // 2))
        sub = by_difficulty[: max(1, int(frac * n))]
        return sub[torch.randperm(len(sub))]

    return order


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path("results/curriculum.json"))
    args = p.parse_args()

    d = load_gtsrb()
    runs = []
    for seed in args.seeds:
        g = torch.Generator().manual_seed(100 + seed)
        perm = torch.randperm(len(d["x_train"]), generator=g)
        t_idx, s_idx = perm[: args.n], perm[args.n : 2 * args.n]
        teacher = train(d["x_train"][t_idx], d["y_train"][t_idx], NUM_CLASSES, epochs=20, seed=seed)
        x, y = d["x_train"][s_idx], d["y_train"][s_idx]
        logits, _ = predict(teacher, x)
        easy_first = F.cross_entropy(logits, y, reduction="none").argsort()
        row = {"seed": seed}
        for name, order in [
            ("random", None),
            ("curriculum", paced_order(easy_first, args.epochs)),
            ("anti_curriculum", paced_order(easy_first.flip(0), args.epochs)),
        ]:
            torch.manual_seed(seed)
            m = train(x, y, NUM_CLASSES, epochs=args.epochs, seed=seed, order=order)
            row[name] = accuracy(m, d["x_test"], d["y_test"])
        print(json.dumps(row), flush=True)
        runs.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"config": {"n": args.n, "epochs": args.epochs}, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
