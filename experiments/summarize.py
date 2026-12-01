"""Turn results/*.json into the Markdown tables used in the README (mean ± std over seeds).

    python -m experiments.summarize
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

R = Path("results")


def ms(xs: list[float], pct: bool = True) -> str:
    k = 100 if pct else 1
    m = st.mean(xs) * k
    s = st.stdev(xs) * k if len(xs) > 1 else 0.0
    return f"{m:.1f} ± {s:.1f}" if pct else f"{m:.3f} ± {s:.3f}"


def active_learning() -> str:
    res = {k: list(v.values()) for k, v in json.loads((R / "active_learning.json").read_text())["results"].items()}
    budgets = [p["labels"] for p in next(iter(res.values()))[0]]
    lines = ["| Strategy | " + " | ".join(f"{b:,}" for b in budgets) + " |", "|---" * (len(budgets) + 1) + "|"]
    for name, runs in res.items():
        cells = [ms([r[i]["acc"] for r in runs]) for i in range(len(budgets))]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    # labels each strategy needs to match random sampling at the full budget
    target = st.mean(r[-1]["acc"] for r in res["random"])
    lines.append("")
    lines.append(f"Labels needed to reach random sampling's accuracy at {budgets[-1]:,} labels ({target * 100:.1f}%):")
    lines.append("")
    for name, runs in res.items():
        curve = [st.mean(r[i]["acc"] for r in runs) for i in range(len(budgets))]
        hit = next((b for b, a in zip(budgets, curve) if a >= target), None)
        lines.append(f"- {name}: {f'{hit:,}' if hit else 'not reached'}")
    return "\n".join(lines)


def ood() -> str:
    runs = json.loads((R / "ood_detection.json").read_text())["runs"]
    lines = [
        f"In-distribution accuracy: {ms([r['in_dist_acc'] for r in runs])}%",
        "",
        "| Score | AUROC (%) ↑ | FPR at 95% TPR (%) ↓ |",
        "|---|---|---|",
    ]
    for k in ["msp", "energy", "mahalanobis"]:
        lines.append(f"| {k} | {ms([r[k]['auroc'] for r in runs])} | {ms([r[k]['fpr95'] for r in runs])} |")
    return "\n".join(lines)


def tracin() -> str:
    runs = json.loads((R / "label_noise_tracin.json").read_text())["runs"]
    lines = ["| Ranking | Share of flagged examples that were truly mislabeled (%) |", "|---|---|"]
    for k in ["tracin_self_influence", "final_loss", "random"]:
        lines.append(f"| {k} | {ms([r['precision_' + k] for r in runs])} |")
    lines += ["", "| Training set | Test accuracy (%) |", "|---|---|"]
    for k, label in [
        ("acc_trained_on_noisy", "10% noisy labels, as is"),
        ("acc_after_removing_random", "drop a random 10%"),
        ("acc_after_removing_tracin_top", "drop the top 10% by TracIn self-influence"),
        ("acc_oracle_clean_labels", "clean labels (oracle)"),
    ]:
        lines.append(f"| {label} | {ms([r[k] for r in runs])} |")
    return "\n".join(lines)


def continual() -> str:
    res = json.loads((R / "continual.json").read_text())["results"]
    lines = ["| Method | Final accuracy, all 43 classes (%) ↑ | Average forgetting (pts) ↓ |", "|---|---|---|"]
    for name, runs in res.items():
        lines.append(f"| {name} | {ms([r['final_avg_acc'] for r in runs])} | {ms([r['avg_forgetting'] for r in runs])} |")
    return "\n".join(lines)


def curriculum() -> str:
    runs = json.loads((R / "curriculum.json").read_text())["runs"]
    lines = ["| Ordering | Test accuracy (%) |", "|---|---|"]
    for k in ["random", "curriculum", "anti_curriculum"]:
        lines.append(f"| {k} | {ms([r[k] for r in runs])} |")
    return "\n".join(lines)


if __name__ == "__main__":
    for title, fn in [
        ("Active learning", active_learning),
        ("OOD detection", ood),
        ("Label noise + TracIn", tracin),
        ("Continual learning", continual),
        ("Curriculum", curriculum),
    ]:
        try:
            print(f"### {title}\n\n{fn()}\n")
        except FileNotFoundError as e:
            print(f"### {title}\n\n(missing {e.filename})\n")
