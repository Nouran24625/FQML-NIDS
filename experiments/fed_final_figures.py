"""The two figures of the federated finals, from the committed summary_runs.csv. Owner: Kareem.

    python -m experiments.fed_final_figures [--csv results/fed_final/summary/summary_runs.csv] [--out <folder>]

- `never_held.png`: attack types a site never held, protocol A: a site alone, FedAvg, pooled training.
- `detected_attacks.png`: share of all attacks detected at 1% false alarms under FedAvg, one dot per run.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results/fed_final/summary/summary_runs.csv"
MODELS = (("mlp_p64", "MLP"), ("vqc", "VQC"))
SPLITS = (("iid", "IID"), ("sites", "8 types\neach"), ("sitesfam", "whole\nfamilies"))
ARMS = (("local", "Site alone", "#257de0"), ("fedavg", "FedAvg", "#f47230"), ("central", "Pooled training", "#00b894"))
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(path=CSV) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def values(rows, column, **want) -> np.ndarray:
    """The column of the runs that match, ordered by fold and seed."""
    got = [r for r in rows if all(r[k] == v for k, v in want.items())]
    return np.array([float(r[column]) for r in sorted(got, key=lambda r: (int(r["fold"]), int(r["seed"])))])


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SOFT, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def never_held(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    groups = [(m, name, s, label) for s, label in SPLITS[1:] for m, name in MODELS]
    for ax, column, title in ((axes[0], "never_family", "Named: put in the right attack family"),
                              (axes[1], "never_detect_1pct", "Noticed: detected at 1% false alarms")):
        for i, (m, _, s, _) in enumerate(groups):
            for j, (arm, arm_label, colour) in enumerate(ARMS):
                v = values(rows, column, model=m, protocol="A", split=s, arm=arm)
                x = i + (j - 1) * 0.27
                ax.bar(x, v.mean(), 0.24, color=colour, label=arm_label if i == 0 else None)
                ax.errorbar(x, v.mean(), v.std(ddof=1), color=INK, linewidth=1, capsize=2)
                ax.text(x, v.mean() + v.std(ddof=1) + 0.02, f"{v.mean():.2f}", ha="center", fontsize=8, color=INK)
        style(ax, title)
        ax.set_xticks(range(len(groups)), [f"{name}\n{label.replace(chr(10), ' ')}" for _, name, _, label in groups],
                      fontsize=8)
    axes[0].set_ylabel("share, mean over sites", fontsize=9, color=SOFT)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def detected_attacks(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, protocol, title in ((axes[0], "A", "Protocol A"), (axes[1], "B", "Protocol B: some types new to every site")):
        for j, ((m, name), colour) in enumerate(zip(MODELS, ("#6a4ce2", "#f2a600"))):
            for i, (s, _) in enumerate(SPLITS):
                v = values(rows, "recall_1pct", model=m, protocol=protocol, split=s, arm="fedavg")
                x = i + (j - 0.5) * 0.4
                ax.scatter(x + np.linspace(-0.12, 0.12, len(v)), v, s=30, color=colour, edgecolor="white",
                           linewidth=0.8, label=name if i == 0 else None, zorder=3)
                ax.hlines(v.mean(), x - 0.17, x + 0.17, color=INK, linewidth=1.6, zorder=4,
                          label="mean of 15 runs" if i == 0 and j == 1 else None)
        style(ax, title)
        ax.set_xticks(range(len(SPLITS)), [label for _, label in SPLITS])
    axes[0].set_ylabel("share of attacks detected\nat 1% false alarms", fontsize=9, color=SOFT)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", type=Path, default=CSV)
    ap.add_argument("--out", type=Path, default=None, help="default: the folder of the CSV")
    a = ap.parse_args(argv)
    out = a.out or a.csv.parent
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.csv)
    never_held(rows, out / "never_held.png")
    detected_attacks(rows, out / "detected_attacks.png")
    print(f"-> {out / 'never_held.png'}\n-> {out / 'detected_attacks.png'}")


if __name__ == "__main__":
    main()
