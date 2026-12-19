"""PRIV-4 summary (docs/notes/PRIV4_plan.md section 5). Owner: Nouran.

    python -m experiments.priv4_summary            # reads results/priv4_preliminary/runs/, writes summary.{json,md,png}

Lost for model m, epsilon e, seed s = metric(m, inf, s) - metric(m, e, s), for the two primary measures (test
8-class macro-F1; mean detection at 1% FPR over the attack types) and the secondary ones. Per model and epsilon:
mean over the seeds that have both runs, 95% t-interval, range. Smoke runs are ignored. Missing or failed runs are
listed, never silently dropped.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.priv4_pilot import DEFAULT_OUT, EPSILONS, MODELS, eps_tag

MEASURES = ("c8_macro_f1", "mean_detection_fpr_1pct", "c8_macro_f1_no_twin", "mean_detection_fpr_0.1pct",
            "c7m_macro_f1")
PRIMARY = MEASURES[:2]


def t_interval(x) -> tuple[float, float, float]:
    from scipy import stats
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2:
        return m, math.nan, math.nan
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return m, m - h, m + h


def load_runs(runs_dir: Path) -> dict:
    out = {}
    for f in sorted(Path(runs_dir).glob("PRIV4-*.json")):
        if f.stem.endswith(".smoke"):
            continue
        r = json.loads(f.read_text())
        s = r["setting"]
        out[(s["model"], s["epsilon"], int(s["seed"]))] = r
    return out


def summarise(runs: dict, seeds=range(5)) -> dict:
    rows, missing = [], []
    for m in MODELS:
        for e in map(eps_tag, EPSILONS):
            for s in seeds:
                if (m, e, s) not in runs:
                    missing.append(f"{m} eps {e} seed {s}")
        n_params = next((r["model"].get("n_params") for (mm, _, _), r in runs.items() if mm == m), None)
        for e in map(eps_tag, EPSILONS):
            have = [s for s in seeds if (m, e, s) in runs]
            if not have:
                continue
            row = {"model": m, "n_params": n_params, "epsilon": e, "seeds": have}
            for k in MEASURES:
                vals = [runs[(m, e, s)]["primary"][k] for s in have]
                row[k] = dict(zip(("mean", "lo", "hi"), t_interval(vals))) | {"min": min(vals), "max": max(vals)}
                paired = [s for s in have if (m, "inf", s) in runs]
                if e != "inf" and paired:
                    lost = [runs[(m, "inf", s)]["primary"][k] - runs[(m, e, s)]["primary"][k] for s in paired]
                    row[f"lost_{k}"] = dict(zip(("mean", "lo", "hi"), t_interval(lost))) | {
                        "min": min(lost), "max": max(lost), "seeds": paired}
            tr = [runs[(m, e, s)]["training"] for s in have]
            row["epsilon_spent"] = [t["epsilon"] for t in tr]
            row["epochs_run"] = [t["epochs_run"] for t in tr]
            row["clipped_share"] = [t["clipped_share"] for t in tr]
            rows.append(row)
    return {"rows": rows, "missing": missing, "n_runs": len(runs)}


def _fmt(d, key="mean"):
    return "—" if d is None or d.get(key) is None or (isinstance(d[key], float) and math.isnan(d[key])) else f"{d[key]:.3f}"


def markdown(summary: dict) -> str:
    lines = ["# PRIV-4 summary (preliminary until the PRIV-4 PR is merged)", "",
             f"{summary['n_runs']} runs read; missing: {len(summary['missing'])}.", ""]
    for k, title in (("c8_macro_f1", "Test 8-class macro-F1"), ("mean_detection_fpr_1pct", "Mean detection at 1% FPR")):
        lines += [f"## {title}: score at ε = ∞ and loss at each ε (mean over seeds [95% CI])", "",
                  "| Model | Params | ε = ∞ | lost ε = 8 | lost ε = 4 | lost ε = 1 |", "|---|---|---|---|---|---|"]
        by = {(r["model"], r["epsilon"]): r for r in summary["rows"]}
        for m in MODELS:
            if (m, "inf") not in by and not any((m, e) in by for e in ("8", "4", "1")):
                continue
            base = by.get((m, "inf"), {}).get(k)
            cells = []
            for e in ("8", "4", "1"):
                d = by.get((m, e), {}).get(f"lost_{k}")
                cells.append("—" if d is None else f"{_fmt(d)} [{_fmt(d, 'lo')}, {_fmt(d, 'hi')}] (n={len(d['seeds'])})")
            n = next((by[(m, e)]["n_params"] for e in ("inf", "8", "4", "1") if (m, e) in by), None)
            lines.append(f"| `{m}` | {n} | {_fmt(base)} | " + " | ".join(cells) + " |")
        lines.append("")
    if summary["missing"]:
        lines += ["## Missing runs", "", *[f"- {x}" for x in summary["missing"]], ""]
    return "\n".join(lines)


def figures(summary: dict, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = {(r["model"], r["epsilon"]): r for r in summary["rows"]}
    paths = []
    for k, title in (("c8_macro_f1", "8-class macro-F1 lost"), ("mean_detection_fpr_1pct", "mean detection lost (1% FPR)")):
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for e, c in (("8", "#4C78A8"), ("4", "#F58518"), ("1", "#E45756")):
            ladder = [(by[(m, e)]["n_params"], by[(m, e)][f"lost_{k}"]) for m in MODELS
                      if m.startswith("mlp_p") and f"lost_{k}" in by.get((m, e), {})]
            if ladder:
                ladder.sort(key=lambda t: t[0])
                ax.errorbar([p for p, _ in ladder], [d["mean"] for _, d in ladder],
                            yerr=[[d["mean"] - d["lo"] if not math.isnan(d["lo"]) else 0 for _, d in ladder],
                                  [d["hi"] - d["mean"] if not math.isnan(d["hi"]) else 0 for _, d in ladder]],
                            color=c, marker="o", capsize=3, label=f"MLP ladder, ε = {e}")
            for m, mk in (("vqc", "*"), ("vqc_noent", "P"), ("rff", "s"), ("logreg", "D")):
                d = by.get((m, e), {}).get(f"lost_{k}")
                if d:
                    ax.plot(by[(m, e)]["n_params"], d["mean"], mk, color=c, markersize=10 if mk == "*" else 7,
                            markeredgecolor="black", label=f"{m}" if e == "8" else None)
        ax.set_xscale("log")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel("trainable parameters")
        ax.set_ylabel(title)
        ax.set_title(f"PRIV-4 (preliminary): {title}, protocol A fold 0, mean over seeds, 95% CI")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        path = out_dir / f"summary_{k}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    d = Path(a.dir)
    s = summarise(load_runs(d / "runs"))
    (d / "summary.json").write_text(json.dumps(s, indent=1, default=float))
    (d / "summary.md").write_text(markdown(s))
    if s["rows"]:
        figures(s, d)
    print(markdown(s))


if __name__ == "__main__":
    main()
