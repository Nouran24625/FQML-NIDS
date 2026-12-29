"""PRIV-4 summary (docs/notes/PRIV4_plan.md section 5 and Amendment 1). Owner: Nouran.

    python -m experiments.priv4_summary            # reads results/priv4_preliminary/runs/, writes summary.{json,md,png}

Lost for model m, epsilon e, fold f, seed s = metric(m, inf, f, s) - metric(m, e, f, s), for the two primary
measures (test 8-class macro-F1; mean detection at 1% FPR over the attack types) and the secondary ones.

Per fold, model and epsilon: mean over the seeds that have both runs, 95% t-interval, range (plan section 5; fold 0
is the 220-run pilot). Five folds (Amendment 1, the models run on every fold): the seeds are averaged within each
fold first, then mean and sample sd over the 5 folds, with the corrected interval of the E0 report
(fqml.eval.stats.paired_test: Nadeau and Bengio, folds share training rows); also the difference of the losses
vqc - mlp_p64, paired by fold. A fold counts only when every planned seed has both runs; otherwise it is named
as missing and no five-fold number is given.

Runs are keyed by model, epsilon, FOLD and seed: two files with the same key stop the summary. Smoke runs are
ignored. Missing runs and runs outside the plan are listed, never silently dropped.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.priv4_pilot import DEFAULT_OUT, EPSILONS, MODELS, eps_tag

# Runs planned per fold: fold 0 is the pilot (plan section 2), folds 1-4 the two models of Amendment 1.
FOLD_PLAN = {0: MODELS, **{f: ("vqc", "mlp_p64") for f in (1, 2, 3, 4)}}
PAIR = ("vqc", "mlp_p64")                      # difference of losses reported over the five folds (Amendment 1)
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
    """{(model, epsilon tag, fold, seed): result}. A second file with the same key stops the summary."""
    out, where = {}, {}
    for f in sorted(Path(runs_dir).glob("PRIV4-*.json")):
        if f.stem.endswith(".smoke"):
            continue
        r = json.loads(f.read_text())
        s = r["setting"]
        if s.get("fold") is None:
            raise ValueError(f"{f} has no setting.fold")
        key = (s["model"], s["epsilon"], int(s["fold"]), int(s["seed"]))
        if key in out:
            raise ValueError(f"two result files for {key}: {where[key]} and {f}")
        out[key], where[key] = r, f
    return out


def _fold_counts(runs: dict, fold: int) -> tuple[int, int] | None:
    """(training-block rows, test rows) of a fold, the same in every run of it (checked)."""
    seen = {(int(r["rows"]["train_pool"]), int(r["rows"]["test"]))
            for (_, _, f, _), r in runs.items() if f == fold and r.get("rows")}
    if len(seen) > 1:
        raise ValueError(f"fold {fold}: runs disagree on (training-block rows, test rows): {sorted(seen)}")
    return seen.pop() if seen else None


def _fold_rows(runs: dict, fold: int, models, seeds) -> tuple[list, list]:
    rows, missing = [], []
    for m in models:
        for e in map(eps_tag, EPSILONS):
            for s in seeds:
                if (m, e, fold, s) not in runs:
                    missing.append(f"{m} eps {e} fold {fold} seed {s}")
        n_params = next((r["model"].get("n_params") for (mm, _, _, _), r in runs.items() if mm == m), None)
        for e in map(eps_tag, EPSILONS):
            have = [s for s in seeds if (m, e, fold, s) in runs]
            if not have:
                continue
            row = {"model": m, "n_params": n_params, "epsilon": e, "seeds": have}
            for k in MEASURES:
                vals = [runs[(m, e, fold, s)]["primary"][k] for s in have]
                row[k] = dict(zip(("mean", "lo", "hi"), t_interval(vals))) | {"min": min(vals), "max": max(vals)}
                paired = [s for s in have if (m, "inf", fold, s) in runs]
                if e != "inf" and paired:
                    lost = [runs[(m, "inf", fold, s)]["primary"][k] - runs[(m, e, fold, s)]["primary"][k]
                            for s in paired]
                    row[f"lost_{k}"] = dict(zip(("mean", "lo", "hi"), t_interval(lost))) | {
                        "min": min(lost), "max": max(lost), "seeds": paired}
            tr = [runs[(m, e, fold, s)]["training"] for s in have]
            row["epsilon_spent"] = [t["epsilon"] for t in tr]
            row["epochs_run"] = [t["epochs_run"] for t in tr]
            row["clipped_share"] = [t["clipped_share"] for t in tr]
            row["fold"] = fold
            rows.append(row)
    return rows, missing


def _corrected(per_fold: dict, counts: dict) -> dict:
    """Mean, sd and corrected 95% interval over the folds of a per-fold value (E0's paired_test against 0)."""
    import pandas as pd

    from fqml.eval.stats import paired_test
    folds = sorted(per_fold)
    a = pd.Series([per_fold[f] for f in folds], index=folds, dtype=float)
    t = paired_test(a, a * 0.0, pd.Series([counts[f][0] for f in folds], index=folds, dtype=float),
                    pd.Series([counts[f][1] for f in folds], index=folds, dtype=float), n_folds=len(folds))
    return {"mean": t["mean"], "sd": t["sd"], "se": t["se"], "lo": t["ci95"][0], "hi": t["ci95"][1], "r": t["r"],
            "K": t["K"], "per_fold": {f: per_fold[f] for f in folds}}


def _five_fold(rows: list, runs: dict, plan: dict, seeds) -> dict:
    folds = sorted(plan)
    models = [m for m in MODELS if all(m in plan[f] for f in folds)]
    by = {(r["fold"], r["model"], r["epsilon"]): r for r in rows}
    seeds = list(seeds)
    counts = {f: _fold_counts(runs, f) for f in folds}

    def per_fold(m, e, key):
        """{fold: seed mean} for the folds where every planned seed has its value; and the folds without."""
        got, miss = {}, []
        for f in folds:
            d = by.get((f, m, e), {}).get(key)
            if d is not None and (d.get("seeds") or by[(f, m, e)]["seeds"]) == seeds:
                got[f] = d["mean"]
            else:
                miss.append(f)
        return got, miss

    out = {"folds": folds, "models": models, "seeds": seeds, "rows": [], "difference": []}
    for m in models:
        for e in map(eps_tag, EPSILONS):
            for k in MEASURES:
                key = k if e == "inf" else f"lost_{k}"
                got, miss = per_fold(m, e, key)
                entry = {"model": m, "epsilon": e, "measure": key, "missing_folds": miss, "per_fold": got}
                if not miss:
                    entry |= _corrected(got, counts)
                out["rows"].append(entry)
    if all(m in models for m in PAIR):
        for e in map(eps_tag, EPSILONS[1:]):
            for k in MEASURES:
                a, ma = per_fold(PAIR[0], e, f"lost_{k}")
                b, mb = per_fold(PAIR[1], e, f"lost_{k}")
                miss = sorted(set(ma) | set(mb))
                entry = {"models": list(PAIR), "epsilon": e, "measure": f"lost_{k}", "missing_folds": miss}
                if not miss:
                    entry |= _corrected({f: a[f] - b[f] for f in folds}, counts)
                out["difference"].append(entry)
    return out


def summarise(runs: dict, seeds=range(5), plan: dict | None = None) -> dict:
    plan = FOLD_PLAN if plan is None else plan
    seeds = list(seeds)
    rows, missing = [], []
    for fold in sorted(plan):
        r, m = _fold_rows(runs, fold, [x for x in MODELS if x in plan[fold]], seeds)
        rows += r
        missing += m
    outside = sorted(f"{m} eps {e} fold {f} seed {s}" for (m, e, f, s) in runs
                     if f not in plan or m not in plan[f] or s not in seeds or e not in map(eps_tag, EPSILONS))
    return {"rows": rows, "missing": missing, "outside_plan": outside, "n_runs": len(runs),
            "five_fold": _five_fold(rows, runs, plan, seeds) if len(plan) > 1 else None}


def _fmt(d, key="mean"):
    return "—" if d is None or d.get(key) is None or (isinstance(d[key], float) and math.isnan(d[key])) else f"{d[key]:.3f}"


def _table(summary: dict, fold: int, k: str) -> list:
    lines = ["| Model | Params | ε = ∞ | lost ε = 8 | lost ε = 4 | lost ε = 1 |", "|---|---|---|---|---|---|"]
    by = {(r["model"], r["epsilon"]): r for r in summary["rows"] if r["fold"] == fold}
    for m in MODELS:
        if not any((m, e) in by for e in ("inf", "8", "4", "1")):
            continue
        base = by.get((m, "inf"), {}).get(k)
        cells = []
        for e in ("8", "4", "1"):
            d = by.get((m, e), {}).get(f"lost_{k}")
            cells.append("—" if d is None else f"{_fmt(d)} [{_fmt(d, 'lo')}, {_fmt(d, 'hi')}] (n={len(d['seeds'])})")
        n = next((by[(m, e)]["n_params"] for e in ("inf", "8", "4", "1") if (m, e) in by), None)
        lines.append(f"| `{m}` | {n} | {_fmt(base)} | " + " | ".join(cells) + " |")
    return lines


def _five_cell(d: dict) -> str:
    if d.get("missing_folds"):
        return "folds missing: " + ", ".join(map(str, d["missing_folds"]))
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}] (sd {d['sd']:.3f})"


TITLES = (("c8_macro_f1", "Test 8-class macro-F1"), ("mean_detection_fpr_1pct", "Mean detection at 1% FPR"))


def markdown(summary: dict) -> str:
    lines = ["# PRIV-4 summary (preliminary until the PRIV-4 PR is merged)", "",
             (f"{summary['n_runs']} runs read; missing: {len(summary['missing'])}; outside the plan: "
              f"{len(summary.get('outside_plan', []))}."), ""]
    for fold in sorted({r["fold"] for r in summary["rows"]}):
        for k, title in TITLES:
            lines += [f"## Fold {fold}. {title}: score at ε = ∞ and loss at each ε (mean over seeds [95% CI])", "",
                      *_table(summary, fold, k), ""]
    ff = summary.get("five_fold")
    if ff and any(r["fold"] != 0 for r in summary["rows"]):        # shown once a run beyond fold 0 exists
        by = {(r["model"], r["epsilon"], r["measure"]): r for r in ff["rows"]}
        diff = {(r["epsilon"], r["measure"]): r for r in ff["difference"]}
        for k, title in TITLES:
            lines += [(f"## Folds {ff['folds'][0]}–{ff['folds'][-1]}. {title}: seeds averaged within each fold, "
                       "then mean over the folds [95% corrected interval] (sd over folds)"), "",
                      "| Model | ε = ∞ | lost ε = 8 | lost ε = 4 | lost ε = 1 |", "|---|---|---|---|---|"]
            for m in ff["models"]:
                cells = [_five_cell(by[(m, "inf", k)])] + [_five_cell(by[(m, e, f"lost_{k}")]) for e in ("8", "4", "1")]
                lines.append(f"| `{m}` | " + " | ".join(cells) + " |")
            if ff["difference"]:
                cells = [_five_cell(diff[(e, f"lost_{k}")]) for e in ("8", "4", "1")]
                lines.append(f"| lost `{PAIR[0]}` − lost `{PAIR[1]}` | — | " + " | ".join(cells) + " |")
            lines.append("")
    if summary["missing"]:
        lines += ["## Missing runs", "", *[f"- {x}" for x in summary["missing"]], ""]
    if summary.get("outside_plan"):
        lines += ["## Runs outside the plan (read, not summarised)", "", *[f"- {x}" for x in summary["outside_plan"]],
                  ""]
    return "\n".join(lines)


def figures(summary: dict, out_dir: Path, fold: int = 0):
    """Loss against parameter count on one fold (the size ladder exists on fold 0 only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = {(r["model"], r["epsilon"]): r for r in summary["rows"] if r["fold"] == fold}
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
        ax.set_title(f"PRIV-4 (preliminary): {title}, protocol A fold {fold}, mean over seeds, 95% CI")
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
    if any(r["fold"] == 0 for r in s["rows"]):
        figures(s, d)
    print(markdown(s))


if __name__ == "__main__":
    main()
