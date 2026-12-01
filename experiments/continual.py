"""Class-incremental continual learning: new sign types arrive in 4 batches.

The 43 classes are split into 4 tasks (11/11/11/10 classes). The model trains on
each task in turn with one shared 43-way head, and is tested on every class seen so far.
Compared: plain fine-tuning, EWC, a 1,000-example replay buffer, and joint training (upper bound).

    python -m experiments.continual --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from curate.continual import EWC, ReplayBuffer
from curate.data import NUM_CLASSES, load_gtsrb
from curate.model import SignNet, accuracy, train

TASKS = [list(range(0, 11)), list(range(11, 22)), list(range(22, 33)), list(range(33, 43))]


def task_mask(y: torch.Tensor, classes: list[int]) -> torch.Tensor:
    return torch.isin(y, torch.tensor(classes))


def run(method: str, d: dict, seed: int, epochs: int, ewc_lambda: float, buffer: int) -> dict:
    x, y, xt, yt = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    torch.manual_seed(seed)
    model = SignNet(NUM_CLASSES)
    ewc = EWC(ewc_lambda) if method == "ewc" else None
    replay = ReplayBuffer(buffer, seed) if method == "replay" else None
    acc = torch.zeros(len(TASKS), len(TASKS))  # acc[i, j] = accuracy on task j after training task i
    for i, classes in enumerate(TASKS):
        cur = task_mask(y, classes).nonzero().squeeze(1)
        if method == "joint":
            cur = task_mask(y, sum(TASKS[: i + 1], [])).nonzero().squeeze(1)
        idx = torch.cat([cur, replay.indices()]) if replay is not None and i > 0 else cur
        model = train(
            x[idx], y[idx], NUM_CLASSES, epochs=epochs, seed=seed + i, model=model,
            extra_loss=ewc.penalty if ewc is not None and i > 0 else None,
        )
        if ewc is not None:
            ewc.consolidate(model, x[cur], y[cur])
        if replay is not None:
            replay.add(cur[torch.randperm(len(cur))])
        for j in range(i + 1):
            m = task_mask(yt, TASKS[j])
            acc[i, j] = accuracy(model, xt[m], yt[m])
    final = acc[-1].mean().item()
    forgetting = (acc[:-1, :-1].max(0).values - acc[-1, :-1]).mean().item()
    return {"final_avg_acc": final, "avg_forgetting": forgetting, "acc_matrix": acc.tolist()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=["finetune", "ewc", "replay", "joint"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--ewc-lambda", type=float, default=5000.0)
    p.add_argument("--buffer", type=int, default=1000)
    p.add_argument("--out", type=Path, default=Path("results/continual.json"))
    args = p.parse_args()

    d = load_gtsrb()
    results = {}
    for m in args.methods:
        results[m] = []
        for s in args.seeds:
            r = run(m, d, s, args.epochs, args.ewc_lambda, args.buffer)
            print(f"{m:8s} seed={s} final={r['final_avg_acc']:.4f} forgetting={r['avg_forgetting']:.4f}", flush=True)
            results[m].append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"tasks": TASKS, "results": results}, indent=1))


if __name__ == "__main__":
    main()
