"""Statistics for E0 (task EVAL-2). Builds it: Sheghaf. Spec and review: Nouran (docs/specs/EVAL-2_stats.md).

Implements docs/PREREG_E0.md section 3 (the decision rule for the six comparisons) and section 4 (the VQC's
classical-equivalent size), exactly as written there. Input: the run log `results/results_log.csv` (EVAL-3,
`python -m fqml.exp.results`), one row per run.

Why these methods (spec section 1):
    - The unit is the FOLD: rows of one test block are consecutive windows of one recording, not independent
      samples. Each model gets one score per fold (the mean over seeds 0, 1, 2) and two models are compared on the
      same folds.
    - Folds share training data, so the paired t-test uses the Nadeau and Bengio (2003) correction: the variance
      of the mean difference is (1/K + n_test/n_train) * sd^2 instead of sd^2 / K, with n_test and n_train the
      fold's test-block and training-block row counts (r = n_test / n_train is about 1/3; PREREG section 3 rule 2
      and section 7, 1 Dec).
    - Five folds are too few for a bootstrap or a Wilcoxon test; six comparisons are corrected with Holm's method.

    log = pd.read_csv("results/results_log.csv")
    e0_primary(log)                      # the six comparisons under protocol A, with Holm
    e0_primary(log, protocol="B")        # same table, "reported, does not decide"
    e0_primary(log, protocol="C")        # the same; needs the scored protocol A runs in the log too (n_train)
    e0_sizes(log)                        # classical-equivalent size of vqc, vqc_lin, vqc_noent

    python -m fqml.eval.stats            # prints both tables from results/results_log.csv
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from fqml.utils.run_id import make_run_id

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "results/results_log.csv"
FOLDS = tuple(range(5))
SEEDS = (0, 1, 2)
MAIN_VARIANT = "c8.top8"                 # N = 5,000 per type, top-8 inputs, 3-layer VQC, exact training
METRICS = {"c8": "all_c8_macro_f1", "c7m": "all_c7m_macro_f1"}     # deciding metrics (PREREG section 2)
PAIRS = (("vqc", "mlp_p64"), ("vqc", "rff"), ("vqc_lin", "vqc_noent"))   # PREREG section 3
LADDER = ("mlp_p64", "mlp_p120", "mlp_p128", "mlp_p256", "mlp_p512", "mlp_p1000", "mlp_p3000")   # D11 part 2
VQCS = ("vqc", "vqc_lin", "vqc_noent")
DECIDES = "decides"
N_TRAIN = {"block": "train_pool_rows", "sample": "train_rows"}   # what n_train counts (spec, 1 Dec: the block)
REPORTED = "reported, does not decide"


# ---- one model's score per fold ---------------------------------------------------------------------------
def _runs(log: pd.DataFrame, model: str, protocol: str, filters: dict) -> pd.DataFrame:
    m = (log["model"] == model) & (log["protocol"] == protocol)
    for k, v in filters.items():
        if k not in log.columns:
            raise KeyError(f"the run log has no column {k!r}")
        m &= log[k] == v
    sub = log[m]
    for col in ("variant", "dataset"):
        if col in sub and sub[col].nunique() > 1:
            raise ValueError(f"{model} / {protocol}: runs of several settings match ({col}: "
                             f"{sorted(sub[col].unique())}); pass {col}=... to choose one")
    dup = sub[sub.duplicated(["fold", "seed"], keep=False)]
    if len(dup):
        raise ValueError(f"{model} / {protocol}: the same fold and seed appear twice: "
                         f"{sorted(dup.get('run_id', dup.index).astype(str))}")
    return sub


def _check_complete(sub: pd.DataFrame, model: str, protocol: str, filters: dict, folds, seeds) -> pd.DataFrame:
    have = set(zip(sub["fold"].astype(int), sub["seed"].astype(int)))
    missing = [(f, s) for f in folds for s in seeds if (f, s) not in have]
    if missing:
        variant = filters.get("variant", sub["variant"].iloc[0] if len(sub) and "variant" in sub else None)
        dataset = filters.get("dataset", sub["dataset"].iloc[0] if len(sub) and "dataset" in sub else "ciciot2023")
        exp = filters.get("experiment", 0)
        try:
            names = [make_run_id(int(exp), dataset, model, variant, protocol, f, s) for f, s in missing]
        except (ValueError, TypeError):
            names = [f"{model} {protocol} fold {f} seed {s}" for f, s in missing]
        raise ValueError(f"{len(missing)} run(s) missing: {', '.join(names)}")
    return sub[sub["fold"].isin(folds) & sub["seed"].isin(seeds)]


def fold_scores(log: pd.DataFrame, model: str, metric: str, protocol: str, *, folds=FOLDS, seeds=SEEDS,
                **filters) -> pd.Series:
    """Index = fold, value = mean over seeds of `metric`. Raises with the run IDs if a fold or a seed is missing,
    and if a run's metric is undefined (NaN)."""
    if metric not in log.columns:
        raise KeyError(f"the run log has no column {metric!r}")
    sub = _check_complete(_runs(log, model, protocol, filters), model, protocol, filters, folds, seeds)
    bad = sub[sub[metric].isna()]
    if len(bad):
        raise ValueError(f"{metric} is undefined (NaN) in {sorted(bad.get('run_id', bad.index).astype(str))}")
    return sub.groupby("fold")[metric].mean().reindex(list(folds)).rename(f"{model}:{metric}")


def fold_counts(log: pd.DataFrame, model: str, protocol: str, *, folds=FOLDS, seeds=SEEDS, n_train="block",
                **filters) -> tuple[pd.Series, pd.Series]:
    """(n_train, n_test) per fold from the model's runs: n_test = test-block rows; n_train = the fold's
    training-block rows (n_train="block", the spec) or the training sample (n_train="sample", for comparison
    only: it gives r of about 62, and then no comparison can ever be decided).

    Protocol C trains nothing: run C f<k> s<j> scores the model of protocol A run f<k> s<j> on CICIoMT2024 (DATA-8b
    section 7.1), so its n_train is read from those protocol A runs, which must be in the same log, and n_test is the
    rows its class scores count (`all_rows`: the five shared families, not the MQTT rows)."""
    if n_train not in N_TRAIN:
        raise ValueError(f"n_train must be one of {sorted(N_TRAIN)}")
    if protocol == "C":
        trained = {k: v for k, v in filters.items() if k != "dataset"}
        return (fold_scores(log, model, N_TRAIN[n_train], "A", folds=folds, seeds=seeds, **trained),
                fold_scores(log, model, "all_rows", protocol, folds=folds, seeds=seeds, **filters))
    return (fold_scores(log, model, N_TRAIN[n_train], protocol, folds=folds, seeds=seeds, **filters),
            fold_scores(log, model, "test_rows", protocol, folds=folds, seeds=seeds, **filters))


# ---- the corrected paired t-test ---------------------------------------------------------------------------
def paired_test(a: pd.Series, b: pd.Series, n_train: pd.Series, n_test: pd.Series, alpha: float = 0.05,
                n_comparisons: int = 6, n_folds: int = 5) -> dict:
    """Corrected resampled t-test (Nadeau and Bengio 2003) of mean(a - b) = 0 over the folds present in both.

    d_k = a_k - b_k; r = mean_k(n_test_k / n_train_k); se = sqrt((1/K + r) * sd^2) with sd of ddof 1;
    t = mean / se; df = K - 1; p two-sided. ci95 and ci_bonf (level 1 - alpha / n_comparisons) are
    mean +- t_quantile * se. When every d_k is equal (sd = 0), p is 0 for a non-zero mean and 1 for a zero mean."""
    folds = sorted(set(a.dropna().index) & set(b.dropna().index))
    if len(folds) != n_folds:
        raise ValueError(f"{len(folds)} folds in common, {n_folds} needed (a: {sorted(a.dropna().index)}, "
                         f"b: {sorted(b.dropna().index)})")
    d = (a.loc[folds] - b.loc[folds]).to_numpy(np.float64)
    ratio = (n_test.loc[folds].to_numpy(np.float64) / n_train.loc[folds].to_numpy(np.float64))
    if not np.isfinite(ratio).all() or (ratio < 0).any():
        raise ValueError("n_train and n_test must be positive counts for every fold")
    k = len(d)
    mean, sd, r = float(d.mean()), float(d.std(ddof=1)), float(ratio.mean())
    se = math.sqrt((1.0 / k + r) * sd ** 2)
    df = k - 1
    if se > 0:
        t = mean / se
        p = float(2 * sps.t.sf(abs(t), df))
    else:
        t = math.copysign(math.inf, mean) if mean else 0.0
        p = 0.0 if mean else 1.0

    def ci(level):
        q = float(sps.t.ppf(1 - (1 - level) / 2, df))
        return (mean - q * se, mean + q * se)

    return {"mean": mean, "sd": sd, "se": se, "t": t, "df": df, "p": p, "r": r, "K": k,
            "ci95": ci(0.95), "ci_bonf": ci(1 - alpha / n_comparisons), "d": d.tolist(), "folds": folds}


def holm(pvalues: dict, alpha: float = 0.05) -> dict:
    """Holm step-down adjustment. Returns per comparison {p, p_adjusted, reject}; p_adjusted is monotone in the
    order of the raw p-values and at most 1; reject = p_adjusted < alpha (PREREG section 3: "adjusted p < 0.05")."""
    items = list(pvalues.items())
    for name, p in items:
        if p is None or not 0 <= float(p) <= 1 or math.isnan(float(p)):
            raise ValueError(f"p-value of {name!r} must be in [0, 1], got {p}")
    m = len(items)
    order = sorted(range(m), key=lambda i: (float(items[i][1]), i))
    out, running = {}, 0.0
    for rank, i in enumerate(order):
        name, p = items[i]
        running = max(running, min(1.0, (m - rank) * float(p)))
        out[name] = {"p": float(p), "p_adjusted": running, "reject": running < alpha}
    return {name: out[name] for name, _ in items}


def outcome(test: dict, adjusted: dict, margin: float = 0.01) -> str:
    """'wins' | 'wins (negligible)' | 'loses' | 'no detectable difference' (PREREG section 3, rule 4)."""
    if not adjusted["reject"] or test["mean"] == 0:
        return "no detectable difference"
    if test["mean"] < 0:
        return "loses"
    return "wins" if test["mean"] >= margin else "wins (negligible)"


# ---- the six comparisons -------------------------------------------------------------------------------------
def e0_primary(log: pd.DataFrame, protocol: str = "A", *, alpha: float = 0.05, margin: float = 0.01,
               variant: str = MAIN_VARIANT, folds=FOLDS, seeds=SEEDS, dataset: str | None = None,
               n_train: str = "block") -> pd.DataFrame:
    """The six comparisons of PREREG section 3, one row each, Holm applied across the six. Under protocol A the
    table decides; under B and C it is the same calculation, labelled 'reported, does not decide'.

    n_train="block" (the spec since 1 Dec) puts the fold's training-block size in the correction term
    r = n_test / n_train (about 1/3: one test block against three training blocks). n_train="sample" uses the
    training sample instead (~150,000 rows at N = 5,000 per type, r about 62); it is kept for comparison only.
    The column `r` shows the value used."""
    filters = {"variant": variant, **({"dataset": dataset} if dataset else {})}
    tests, rows = {}, []
    for model, rival in PAIRS:
        n_tr, n_test = fold_counts(log, model, protocol, folds=folds, seeds=seeds, n_train=n_train, **filters)
        for task, metric in METRICS.items():
            name = f"{model} vs {rival} ({task})"
            a = fold_scores(log, model, metric, protocol, folds=folds, seeds=seeds, **filters)
            b = fold_scores(log, rival, metric, protocol, folds=folds, seeds=seeds, **filters)
            tests[name] = (model, rival, task, metric,
                           paired_test(a, b, n_tr, n_test, alpha, len(PAIRS) * len(METRICS), len(folds)))
    adjusted = holm({name: t[-1]["p"] for name, t in tests.items()}, alpha)
    for name, (model, rival, task, metric, t) in tests.items():
        adj = adjusted[name]
        rows.append({"comparison": name, "model": model, "rival": rival, "task": task, "metric": metric,
                     "protocol": protocol, "role": DECIDES if protocol == "A" else REPORTED, "K": t["K"],
                     "mean": t["mean"], "sd": t["sd"], "se": t["se"], "t": t["t"], "df": t["df"], "p": t["p"],
                     "p_adjusted": adj["p_adjusted"], "reject": adj["reject"],
                     "ci95_lo": t["ci95"][0], "ci95_hi": t["ci95"][1],
                     "ci_bonf_lo": t["ci_bonf"][0], "ci_bonf_hi": t["ci_bonf"][1],
                     "outcome": outcome(t, adj, margin), "r": t["r"], "n_train": n_train, "d": t["d"]})
    return pd.DataFrame(rows)


# ---- classical-equivalent size ---------------------------------------------------------------------------------
def _below_label(params: np.ndarray, names: dict | None) -> str:
    """A score below the smallest rung: 'below mlp_p64 (59 parameters)' when the rung's name is known (PREREG_E0
    section 7, wording row of 3 Dec), else '< 59'."""
    name = (names or {}).get(params[0])
    return f"below {name} ({params[0]:g} parameters)" if name else f"< {params[0]:g}"


def _locate(params: np.ndarray, curve: np.ndarray, v: float, names: dict | None = None) -> tuple[float | None, str]:
    """Parameter count at which the non-decreasing `curve` (over sorted `params`) first reaches `v`."""
    if v < curve[0]:
        return None, _below_label(params, names)
    if v > curve[-1]:
        return None, f"> {params[-1]:g}"
    i = int(np.argmax(curve >= v))                       # first rung whose score reaches v
    if i == 0 or curve[i] == v:
        value = float(params[i])
    else:
        frac = (v - curve[i - 1]) / (curve[i] - curve[i - 1])
        value = float(math.exp(math.log(params[i - 1]) + frac * (math.log(params[i]) - math.log(params[i - 1]))))
    return value, f"{value:.0f}"


def _rank(entry: dict) -> float:
    if entry["value"] is not None:
        return entry["value"]
    return math.inf if entry["label"].startswith(">") else -math.inf


def classical_equivalent_size(ladder: dict, vqc: pd.Series, names: dict | None = None) -> dict:
    """PREREG section 4. `ladder`: {parameter count: Series of fold scores}; `vqc`: Series of fold scores;
    `names` (optional): {parameter count: rung name}, for the wording below the first rung.

    Per fold, the ladder scores are made non-decreasing with isotonic regression on log(parameters); the VQC's
    score is located on that curve, interpolating linearly in log(parameters) between neighbouring rungs.
    Below the first rung: 'below mlp_p64 (59 parameters)' with `names` (PREREG_E0 section 7, 3 Dec), '< 59'
    without; above the last: '> {max}'. Returns {per_fold, median, min, max}; median, min and max are
    {value, label} (value None for an answer below or above the ladder)."""
    from sklearn.isotonic import IsotonicRegression

    params = np.array(sorted(ladder), dtype=np.float64)
    if len(params) < 2 or (params <= 0).any():
        raise ValueError("the ladder needs at least two rungs with positive parameter counts")
    per_fold = []
    for fold in vqc.dropna().index:
        y = np.array([ladder[p].get(fold, np.nan) for p in sorted(ladder)], dtype=np.float64)
        if np.isnan(y).any():
            raise ValueError(f"fold {fold}: a ladder rung has no score")
        curve = IsotonicRegression(increasing=True).fit(np.log(params), y).predict(np.log(params))
        value, label = _locate(params, curve, float(vqc[fold]), names)
        per_fold.append({"fold": int(fold), "vqc_score": float(vqc[fold]), "value": value, "label": label,
                         "curve": curve.tolist()})
    if not per_fold:
        raise ValueError("no VQC fold scores")
    ordered = sorted(per_fold, key=_rank)
    n = len(ordered)
    if n % 2:
        mid = ordered[n // 2]
        median = {"value": mid["value"], "label": mid["label"]}
    else:
        lo, hi = ordered[n // 2 - 1], ordered[n // 2]
        if lo["value"] is not None and hi["value"] is not None:
            v = (lo["value"] + hi["value"]) / 2
            median = {"value": v, "label": f"{v:.0f}"}
        else:
            pick = lo if lo["value"] is None else hi
            median = {"value": None, "label": pick["label"]}
    pick = (lambda e: {"value": e["value"], "label": e["label"]})
    return {"per_fold": per_fold, "median": median, "min": pick(ordered[0]), "max": pick(ordered[-1]),
            "params": params.tolist()}


def e0_sizes(log: pd.DataFrame, protocol: str = "A", *, variant: str = MAIN_VARIANT, folds=FOLDS,
             seeds=SEEDS) -> pd.DataFrame:
    """Classical-equivalent size of vqc, vqc_lin and vqc_noent on 8-class and 7-class macro-F1 (PREREG section 4).

    The ladder's x-axis is each rung's ACTUAL parameter count from the log (fqml.models.sizes: targets are met only
    approximately), e.g. 59 for mlp_p64 with 8 inputs and 8 classes. Rungs that come out as the same network (with
    8 inputs and 8 classes, mlp_p120 and mlp_p128 both have 7 hidden units, 127 parameters) are one point of the
    curve: their fold scores are averaged, and the `note` column says so."""
    rows = []
    rung_params = {}
    for rung in LADDER:
        sub = _runs(log, rung, protocol, {"variant": variant})
        counts = sub["n_params"].dropna().unique() if "n_params" in sub else []
        if len(counts) != 1:
            raise ValueError(f"{rung}: expected one parameter count in the log, found {list(counts)}")
        rung_params[rung] = int(counts[0])
    by_params = {}
    for rung, n in rung_params.items():
        by_params.setdefault(n, []).append(rung)
    shared = [f"{' and '.join(r)} are the same network ({n} parameters): scores averaged"
              for n, r in by_params.items() if len(r) > 1]
    for task, metric in METRICS.items():
        ladder = {n: pd.concat([fold_scores(log, r, metric, protocol, folds=folds, seeds=seeds, variant=variant)
                                for r in rungs], axis=1).mean(axis=1)
                  for n, rungs in by_params.items()}
        names = {float(n): " / ".join(rungs) for n, rungs in by_params.items()}
        for model in VQCS:
            res = classical_equivalent_size(ladder, fold_scores(log, model, metric, protocol, folds=folds,
                                                                seeds=seeds, variant=variant), names)
            rows.append({"model": model, "task": task, "protocol": protocol, "median": res["median"]["label"],
                         "min": res["min"]["label"], "max": res["max"]["label"],
                         "per_fold": [e["label"] for e in res["per_fold"]], "ladder_params": res["params"],
                         "note": "; ".join(shared)})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="E0 statistics (PREREG_E0 sections 3 and 4) from the run log.")
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--protocol", default="A", choices=("A", "B", "C"))
    ap.add_argument("--n-train", default="block", choices=sorted(N_TRAIN),
                    help="what n_train counts in the correction: the training block (spec) or the sample "
                         "(comparison only)")
    a = ap.parse_args(argv)
    log = pd.read_csv(a.log)
    pd.set_option("display.width", 200)
    primary = e0_primary(log, a.protocol, n_train=a.n_train)
    print(primary[["comparison", "mean", "ci95_lo", "ci95_hi", "p", "p_adjusted", "outcome", "r", "role"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if a.protocol == "A":
        print()
        print(e0_sizes(log)[["model", "task", "median", "min", "max", "per_fold"]].to_string(index=False))
    return primary


if __name__ == "__main__":
    main()
