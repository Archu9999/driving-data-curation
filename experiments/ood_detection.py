"""Out-of-distribution detection: can the model tell it is looking at a sign type it never trained on?

Every 5th GTSRB class (9 of 43) is held out entirely. The model trains on the
other 34 classes; test images of the held-out classes are the OOD set.

    python -m experiments.ood_detection --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from curate.data import load_gtsrb
from curate.model import accuracy, predict, train
from curate.ood import Mahalanobis, auroc, energy_score, fpr_at_tpr, msp_score

OOD_CLASSES = list(range(0, 43, 5))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--out", type=Path, default=Path("results/ood_detection.json"))
    args = p.parse_args()

    d = load_gtsrb()
    in_classes = [c for c in range(43) if c not in OOD_CLASSES]
    remap = torch.full((43,), -1, dtype=torch.long)
    remap[in_classes] = torch.arange(len(in_classes))
    tr = remap[d["y_train"]] >= 0
    te_in = remap[d["y_test"]] >= 0
    x_tr, y_tr = d["x_train"][tr], remap[d["y_train"][tr]]
    x_in, y_in = d["x_test"][te_in], remap[d["y_test"][te_in]]
    x_out = d["x_test"][~te_in]
    print(f"train {len(x_tr)}  test in-dist {len(x_in)}  test OOD {len(x_out)}")

    runs = []
    for seed in args.seeds:
        model = train(x_tr, y_tr, len(in_classes), epochs=args.epochs, seed=seed)
        acc = accuracy(model, x_in, y_in)
        lg_tr, emb_tr = predict(model, x_tr)
        lg_in, emb_in = predict(model, x_in)
        lg_out, emb_out = predict(model, x_out)
        maha = Mahalanobis(emb_tr, y_tr, len(in_classes))
        scores = {
            "msp": (msp_score(lg_in), msp_score(lg_out)),
            "energy": (energy_score(lg_in), energy_score(lg_out)),
            "mahalanobis": (maha.score(emb_in), maha.score(emb_out)),
        }
        row = {"seed": seed, "in_dist_acc": acc}
        for k, (s_in, s_out) in scores.items():
            row[k] = {"auroc": auroc(s_in, s_out), "fpr95": fpr_at_tpr(s_in, s_out)}
        print(json.dumps(row), flush=True)
        runs.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"ood_classes": OOD_CLASSES, "runs": runs}, indent=1))


if __name__ == "__main__":
    main()
