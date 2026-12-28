"""Every E0 table and chart, made from the run log by script (task EVAL-4). Owner: Sheghaf. Reviewer: Ganna.

    python scripts/make_e0_tables.py                                   # results/results_log.csv -> results/e0_tables/
    python scripts/make_e0_tables.py --log results/results_log_standin.csv --out results/e0_tables_standin

Nothing in the output is edited by hand: to change a number, change the runs and run this again. The script works on
a partial log (the first pass, or a grid still running): a table whose runs are not all there says what is missing
instead of stopping the rest.

Output (`--out`):
    E0_tables.md                  every table below, with the log it was made from (SHA-256, rows, date, commit)
    t1_primary_A.csv              the six comparisons under protocol A (PREREG_E0 section 3), Holm across the six
    t2_primary_B.csv              the same calculation under protocol B (reported, does not decide)
    t3_models_A.csv, t3_models_B.csv   every model: mean and sd over folds of the seed means, all reported metrics
    t4_sizes.csv                  classical-equivalent size of vqc, vqc_lin, vqc_noent (section 4)
    t5_gap.csv                    gap from each VQC to the best classical model, per metric (description, no test)
    t6_side_checks.csv            depth 2 / 4, N = 20,000 and shot training against the main setting (seed 0)
    t7_shots.csv                  every VQC exact against 1,024 shots (E5)
    t8_sensitivity_B.csv          protocol B sensitivity check: main against top 8 without Tot sum/Rate (PREREG_E0
                                  section 7), with each fold's re-chosen top 8 printed in E0_tables.md; only when
                                  the log holds runs of that variant
    t9_per_type.csv               detection per attack type (protocol A): every model and setting, every type, mean
                                  and sd over folds of the seed means (needs the log's type:<type>:<field> columns)
    t9_per_family.csv             report table 4: per family, F1 of vqc, mlp_p64 and the best XGBoost setting (chosen on
                                  the validation blocks), and
                                  each family's lowest-detected type at 1% FPR (vqc and XGBoost)
    t10_twins.csv                 report table 5: macro-F1 on all test rows, rows with no twin, rows with
                                  conflict = 0 (8-class; 7-class in E0_tables.md too), core models + best XGBoost
    t10b_comparisons_twins.csv    the six comparisons' mean differences on those three row sets (description, no
                                  test): does any change sign on no-twin rows?
    t11_twin_share.csv            share of test rows with a twin in training, per protocol and fold, and its spread
                                  over runs (it depends only on the fold, so the spread should be 0)
    t12_primary_C.csv, t12_models_C.csv   protocol C (trained on CICIoT2023, tested on CICIoMT2024): the same
                                  calculation as t1, reported beside A, never deciding; and every model's scores.
                                  Only when the log holds protocol C runs; it needs their protocol A runs too
    t12_report_table1.csv         report table 1: the six comparisons (and the extra one) under A, B and C side by
                                  side
    t12_mqtt_C.csv                protocol C's extra: detection per MQTT type at the 1% and 0.1% thresholds (binary
                                  only; needs the log's outside:<type>:<field> columns)
    c1_score_vs_size.png          8-class and 7-class macro-F1 against parameter count (ladder, VQCs, RFF, trees)
    c2_comparisons.png            the six comparisons: mean difference with 95% and Bonferroni intervals
"""
from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fqml.eval import stats

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "results/results_log.csv"
PREPROCESS = ROOT / "results/preprocess"
OUT = ROOT / "results/e0_tables"
MAIN = stats.MAIN_VARIANT
CEILING_A = {"all_c8_macro_f1": 0.955, "all_c7m_macro_f1": 0.997}     # DATA-4, protocol A test folds
METRICS = {                                                            # column -> label (PREREG_E0 section 2)
    "all_c8_macro_f1": "8-class macro-F1",
    "all_c7m_macro_f1": "7-class macro-F1",
    "all_recall_fpr_1pct": "attack recall at 1% FPR",
    "all_recall_fpr_0.1pct": "attack recall at 0.1% FPR",
    "all_roc_auc": "ROC-AUC",
    "mean_detection_fpr_1pct": "mean detection over attack types (1% FPR)",
    "no_twin_c8_macro_f1": "8-class macro-F1, no twin",
    "no_twin_c7m_macro_f1": "7-class macro-F1, no twin",
    "no_conflict_c8_macro_f1": "8-class macro-F1, conflict = 0",
    "no_conflict_c7m_macro_f1": "7-class macro-F1, conflict = 0",
    "all_default_f1": "binary F1 at the default threshold (published-work comparison only)",
}
METRICS_B = {"unseen_detected_fpr_1pct": "unseen types detected at 1% FPR",
             "unseen_family_correct": "unseen types: right family (8-class)",
             "unseen_family_correct_c7m": "unseen types: right family (7-class)"}
METRICS_C = {                          # protocol C: the 1% / 0.1% FPR thresholds come from CICIoT2023 validation rows
    "all_c8_macro_f1": "8-class macro-F1 (5 shared families)",
    "all_c7m_macro_f1": "7-class macro-F1 (shared families)",
    "all_roc_auc": "ROC-AUC",
    "all_recall_fpr_1pct": "attack recall at the CICIoT2023 1% FPR threshold",
    "all_fpr_reached_fpr_1pct": "false-alarm rate the 1% threshold reaches on CICIoMT2024",
    "all_recall_fpr_0.1pct": "attack recall at the CICIoT2023 0.1% FPR threshold",
    "all_fpr_reached_fpr_0.1pct": "false-alarm rate the 0.1% threshold reaches on CICIoMT2024",
    "mean_detection_fpr_1pct": "mean detection over the 13 shared attack types (1% threshold)",
    "no_conflict_c8_macro_f1": "8-class macro-F1, conflict = 0",
    "outside_detected_fpr_1pct": "MQTT rows detected (extra, binary only, 1% threshold)",
    "outside_detected_fpr_0.1pct": "MQTT rows detected (extra, binary only, 0.1% threshold)"}
SHOT_METRICS = {"all_c8_macro_f1": "shots_c8_macro_f1", "all_c7m_macro_f1": "shots_c7m_macro_f1",
                "all_recall_fpr_1pct": "shots_recall_fpr_1pct"}
TREES = ("xgb", "rf")
CORE = ("vqc", "vqc_lin", "vqc_noent", "mlp_p64", "mlp_p120", "rff")    # fqml.exp.e0.CORE_MODELS
SENS = "noTotRate"                                                     # fqml.exp.e0.EXCLUDE_SETS
SENS_VARIANT = f"{MAIN}.{SENS}"
SENS_LABEL = "B, top 8 without Tot sum/Rate (sensitivity check; does not create or remove a win, §1)"
SENS_METRICS = {"unseen_detected_fpr_1pct": "unseen types detected at 1% FPR",
                "unseen_detected_fpr_0.1pct": "unseen types detected at 0.1% FPR",
                "all_c8_macro_f1": "8-class macro-F1"}
EXTRA = ("vqc_lin", "mlp_p120")         # reported extra comparison (PREREG section 3), not one of the six
TYPE_PREFIX = "type:"                   # fqml.exp.results.TYPE_PREFIX: type:<native label>:<field>
OUTSIDE_PREFIX = "outside:"             # fqml.exp.results.OUTSIDE_PREFIX: protocol C's MQTT types
TYPE_NUMERIC = ("rows", "family_recall", "share_to_it", "detection_fpr_1pct", "detection_fpr_0.1pct")
TYPE_TEXT = ("family", "is_attack", "most_confused_with")
REPORT_MODELS = ("vqc", "mlp_p64")      # report table 4, beside the best XGBoost setting
LOWEST_FOR = ("vqc", "xgb")             # report table 4: lowest-detected type per family for these two
TWIN_SUBSETS = {"all": "all test rows", "no_twin": "no twin", "no_conflict": "conflict = 0"}
TASKS = {"c8": "8-class", "c7m": "7-class"}
CHOOSE_BY = "val_c8_macro_f1"           # picks "XGBoost (best setting)": validation blocks, never the test block


# ---- summaries that work on partial logs ----------------------------------------------------------------
def summarise(log: pd.DataFrame, metrics, protocol: str) -> pd.DataFrame:
    """One row per (model, variant): mean and sd over folds of the per-fold seed means, with fold and run counts."""
    sub = log[log["protocol"] == protocol]
    rows = []
    for (model, variant), g in sub.groupby(["model", "variant"], sort=True):
        row = {"model": model, "variant": variant, "folds": g["fold"].nunique(), "runs": len(g),
               "n_params": _one(g.get("n_params"))}
        for col in metrics:
            if col not in g:
                continue
            per_fold = g.groupby("fold")[col].mean().dropna()
            row[f"{col}_mean"] = float(per_fold.mean()) if len(per_fold) else math.nan
            row[f"{col}_sd"] = float(per_fold.std(ddof=1)) if len(per_fold) > 1 else math.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _one(series):
    if series is None:
        return None
    vals = series.dropna().unique()
    return int(vals[0]) if len(vals) == 1 else None


def _fmt(mean, sd=None, digits=3):
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "–"
    s = f"{mean:.{digits}f}"
    if sd is not None and not (isinstance(sd, float) and math.isnan(sd)):
        s += f" ± {sd:.{digits}f}"
    return s


def md_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "_no rows_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.tolist()) + " |")
    return "\n".join(lines) + "\n"


# ---- the tables --------------------------------------------------------------------------------------------
def t_primary(log, protocol):
    table = stats.e0_primary(log, protocol)
    extra = _extra_comparison(log, protocol)
    show = table[["comparison", "mean", "ci95_lo", "ci95_hi", "ci_bonf_lo", "ci_bonf_hi", "p", "p_adjusted",
                  "outcome", "role", "r"]].copy()
    if extra is not None:
        show = pd.concat([show, extra], ignore_index=True)
    return table, show


def _extra_comparison(log, protocol):
    """vqc_lin against its same-size twin mlp_p120: reported, unadjusted, not one of the six (PREREG section 3)."""
    rows = []
    for task, metric in stats.METRICS.items():
        try:
            n_tr, n_te = stats.fold_counts(log, EXTRA[0], protocol, variant=MAIN)
            a = stats.fold_scores(log, EXTRA[0], metric, protocol, variant=MAIN)
            b = stats.fold_scores(log, EXTRA[1], metric, protocol, variant=MAIN)
        except (ValueError, KeyError):
            return None
        t = stats.paired_test(a, b, n_tr, n_te)
        rows.append({"comparison": f"{EXTRA[0]} vs {EXTRA[1]} ({task})", "mean": t["mean"], "ci95_lo": t["ci95"][0],
                     "ci95_hi": t["ci95"][1], "ci_bonf_lo": t["ci_bonf"][0], "ci_bonf_hi": t["ci_bonf"][1],
                     "p": t["p"], "p_adjusted": math.nan, "outcome": "extra comparison (unadjusted p)",
                     "role": "reported, not one of the six", "r": t["r"]})
    return pd.DataFrame(rows)


def t_models(log, protocol):
    """Every model and variant, except the sensitivity-check variant (table 8 only)."""
    metrics = dict(METRICS, **(METRICS_B if protocol == "B" else {}))
    log = log[~log["variant"].astype(str).str.contains(f".{SENS}", regex=False)]
    s = summarise(log, metrics, protocol)
    if s.empty:
        return s, s
    show = s[["model", "variant", "n_params", "folds", "runs"]].copy()
    show["n_params"] = show["n_params"].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    for col, label in metrics.items():
        if f"{col}_mean" in s:
            show[label] = [_fmt(m, sd) for m, sd in zip(s[f"{col}_mean"], s.get(f"{col}_sd", np.nan))]
    if protocol == "A":
        show.insert(5, "ceiling 8-class / 7-class", f"{CEILING_A['all_c8_macro_f1']} / "
                                                     f"{CEILING_A['all_c7m_macro_f1']}")
    return s, show


def t_models_C(log):
    """Protocol C: every model's scores on CICIoMT2024. The alarm thresholds are the CICIoT2023 ones, unchanged, so
    the false-alarm rate they reach is shown beside the recall: the recall is NOT recall at 1% FPR here."""
    s = summarise(_not_sens(log), METRICS_C, "C")
    if s.empty:
        return s, s
    show = s[["model", "variant", "folds", "runs"]].copy()
    for col, label in METRICS_C.items():
        if f"{col}_mean" in s and s[f"{col}_mean"].notna().any():
            show[label] = [_fmt(m, sd) for m, sd in zip(s[f"{col}_mean"], s[f"{col}_sd"])]
    return s, show


def t_mqtt_C(log):
    """Protocol C's extra (DATA-8b section 7.1): the share of each MQTT type's rows flagged as attacks at the CICIoT2023
    1% and 0.1% thresholds, mean and sd over folds of the seed means. Binary only; in no comparison and not averaged
    into the 13 shared attack types."""
    cols = [c for c in log.columns if str(c).startswith(OUTSIDE_PREFIX)]
    if not cols:
        raise ValueError("the log has no outside:<type>:<field> columns: rebuild it from the result files "
                         "(python -m fqml.exp.results)")
    s = summarise(_not_sens(log), cols, "C")
    rows = []
    for _, r in s.iterrows():
        for label in sorted({c[len(OUTSIDE_PREFIX):].rsplit(":", 1)[0] for c in cols}):
            c = f"{OUTSIDE_PREFIX}{label}"
            if pd.isna(r.get(f"{c}:rows_mean", np.nan)):
                continue
            rows.append({"model": r["model"], "variant": r["variant"], "MQTT type": label,
                         "rows": int(round(r[f"{c}:rows_mean"])),
                         "detected, 1% threshold": _fmt(r[f"{c}:detection_fpr_1pct_mean"],
                                                        r[f"{c}:detection_fpr_1pct_sd"]),
                         "detected, 0.1% threshold": _fmt(r[f"{c}:detection_fpr_0.1pct_mean"],
                                                          r[f"{c}:detection_fpr_0.1pct_sd"])})
    if not rows:
        raise ValueError("no protocol C run in the log has per-type MQTT detection")
    return pd.DataFrame(rows)


def t_report_table1(log):
    """Report table 1: mean difference and 95% interval of each comparison under A (with its Holm-adjusted p and
    outcome, which decide), B and C (reported beside it). Returns (table, {protocol: why}): a protocol whose runs are
    not complete is left out of the table and named with the reason."""
    out, left_out = None, {}
    for protocol in ("A", "B", "C"):
        try:
            _, show = t_primary(log, protocol)
        except (ValueError, KeyError) as e:
            if protocol == "A":
                raise
            left_out[protocol] = str(e)
            continue
        cell = [f"{m:.4f} [{lo:.4f}, {hi:.4f}]" for m, lo, hi in zip(show["mean"], show["ci95_lo"], show["ci95_hi"])]
        part = pd.DataFrame({"comparison": show["comparison"], f"{protocol}: difference [95% CI]": cell})
        if protocol == "A":
            part["A: adjusted p"] = [f"{q:.4f}" if pd.notna(q) else f"{p:.4f} (unadjusted)"
                                     for p, q in zip(show["p"], show["p_adjusted"])]
            part["A: outcome"] = show["outcome"]
        out = part if out is None else out.merge(part, on="comparison", how="left")
    return out, left_out


def t_sizes(log):
    sizes = stats.e0_sizes(log)
    show = sizes[["model", "task", "median", "min", "max", "per_fold", "note"]].copy()
    show["per_fold"] = show["per_fold"].map(lambda v: ", ".join(v))
    return sizes, show


def t_gap(log):
    """Gap from each VQC to the best classical model (trees at either N and feature set), per metric: a
    description, not a test (PREREG section 4, last paragraph)."""
    s = summarise(log, METRICS, "A")
    if s.empty:
        return s
    trees = s[s["model"].isin(TREES)]
    rows = []
    for vqc in stats.VQCS:
        v = s[(s["model"] == vqc) & (s["variant"] == MAIN)]
        if v.empty or trees.empty:
            continue
        for col, label in METRICS.items():
            if f"{col}_mean" not in s or trees[f"{col}_mean"].isna().all():
                continue
            best = trees.loc[trees[f"{col}_mean"].idxmax()]
            vm = float(v[f"{col}_mean"].iloc[0])
            rows.append({"vqc": vqc, "metric": label, "vqc_mean": round(vm, 4),
                         "best_classical": f"{best['model']} {best['variant']}",
                         "best_mean": round(float(best[f"{col}_mean"]), 4),
                         "gap": round(float(best[f"{col}_mean"]) - vm, 4)})
    return pd.DataFrame(rows)


def t_side_checks(log):
    """Side checks (D11 part 2, E5) against the main setting on the same folds, seed 0, protocol A."""
    a = log[(log["protocol"] == "A") & (log["seed"] == 0)]
    rows = []
    for (model, variant), g in a.groupby(["model", "variant"]):
        if variant == MAIN or not variant.startswith(MAIN):
            continue
        main = a[(a["model"] == model) & (a["variant"] == MAIN)].set_index("fold")
        side = g.set_index("fold")
        folds = sorted(set(main.index) & set(side.index))
        if not folds:
            continue
        row = {"model": model, "side check": variant[len(MAIN) + 1:], "folds": len(folds)}
        for col in ("all_c8_macro_f1", "all_c7m_macro_f1", "all_recall_fpr_1pct"):
            if col in side:
                d = side.loc[folds, col] - main.loc[folds, col]
                row[f"{METRICS[col]}: side"] = round(float(side.loc[folds, col].mean()), 4)
                row[f"{METRICS[col]}: main"] = round(float(main.loc[folds, col].mean()), 4)
                row[f"{METRICS[col]}: diff"] = round(float(d.mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def t_shots(log):
    rows = []
    for protocol in ("A", "B"):
        sub = log[(log["protocol"] == protocol) & log["model"].isin(stats.VQCS) & (log["variant"] == MAIN)]
        for model, g in sub.groupby("model"):
            row = {"protocol": protocol, "model": model, "folds": g["fold"].nunique()}
            for exact, shot in SHOT_METRICS.items():
                if shot in g and exact in g:
                    e = g.groupby("fold")[exact].mean()
                    s = g.groupby("fold")[shot].mean()
                    row[f"{METRICS[exact]}: exact"] = round(float(e.mean()), 4)
                    row[f"{METRICS[exact]}: 1,024 shots"] = round(float(s.mean()), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def t_sensitivity_B(log):
    """Protocol B sensitivity check (PREREG_E0 section 7): per core model, main against the top 8 re-chosen
    without Tot sum and Rate, on the folds where both exist; mean over folds of the per-fold seed means and the
    difference (noTotRate - main). A report beside the results, not a comparison: no test."""
    b = log[log["protocol"] == "B"]
    rows = []
    for model in CORE:
        main = b[(b["model"] == model) & (b["variant"] == MAIN)]
        sens = b[(b["model"] == model) & (b["variant"] == SENS_VARIANT)]
        if main.empty or sens.empty:
            continue
        folds = sorted(set(main["fold"]) & set(sens["fold"]))
        if not folds:
            continue
        row = {"model": model, "folds": len(folds)}
        for col, label in SENS_METRICS.items():
            if col not in b:
                continue
            m = main[main["fold"].isin(folds)].groupby("fold")[col].mean()
            x = sens[sens["fold"].isin(folds)].groupby("fold")[col].mean()
            row[f"{label}: main"] = round(float(m.mean()), 4)
            row[f"{label}: {SENS}"] = round(float(x.mean()), 4)
            row[f"{label}: diff"] = round(float((x - m).mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_top8(preprocess_dir=PREPROCESS, dataset="ciciot2023", folds=range(5)) -> pd.DataFrame:
    """Each protocol B fold's top 8, main against re-chosen without Tot sum/Rate, from the settings files, so a
    near-copy taking their place (e.g. Tot size or AVG for Tot sum) is visible."""
    import json
    rows = []
    for k in folds:
        files = {"main": Path(preprocess_dir) / f"{dataset}_B_f{k}.json",
                 SENS: Path(preprocess_dir) / f"{dataset}_B_f{k}.{SENS}.json"}
        if not files[SENS].is_file():
            continue
        top = {name: json.loads(f.read_text())["top8"] if f.is_file() else None for name, f in files.items()}
        new = [f for f in top[SENS] if top["main"] is None or f not in top["main"]]
        rows.append({"fold": k, "top 8, main": ", ".join(top["main"]) if top["main"] else "–",
                     f"top 8, {SENS}": ", ".join(top[SENS]), "new in the top 8": ", ".join(new) or "–"})
    return pd.DataFrame(rows)


def _fold_stats(g: pd.DataFrame, col: str) -> tuple[float, float, int]:
    """Mean and sd over folds of the per-fold seed means of `col`, and the number of folds with a value."""
    if col not in g:
        return math.nan, math.nan, 0
    per_fold = pd.to_numeric(g[col], errors="coerce").groupby(g["fold"]).mean().dropna()
    mean = float(per_fold.mean()) if len(per_fold) else math.nan
    sd = float(per_fold.std(ddof=1)) if len(per_fold) > 1 else math.nan
    return mean, sd, len(per_fold)


def _not_sens(log):
    return log[~log["variant"].astype(str).str.contains(f".{SENS}", regex=False)]


def best_variant(log, model, protocol="A"):
    """The setting of `model` with the highest mean VALIDATION 8-class macro-F1 (`CHOOSE_BY`, over folds of the
    seed means); None if the model has no runs. Used to pick 'XGBoost (best setting)' for the report. Never picked
    by a test score: every choice is made on validation blocks (PREREG_E0 section 1), and the best of several
    settings on the test block would look higher than it is."""
    runs = _not_sens(log[(log["model"] == model) & (log["protocol"] == protocol)])
    if runs.empty:
        return None
    s = summarise(runs, [CHOOSE_BY], protocol)
    if f"{CHOOSE_BY}_mean" not in s or s[f"{CHOOSE_BY}_mean"].isna().any():
        raise ValueError(f"cannot choose a setting of {model}: {CHOOSE_BY} is missing for some of its protocol "
                         f"{protocol} runs (the test score is never used instead)")
    return str(s.loc[s[f"{CHOOSE_BY}_mean"].idxmax(), "variant"])


def _report_models(log, protocol="A"):
    """[(label, model, variant)]: vqc and mlp_p64 in the main setting, then the best XGBoost setting, if present."""
    out = [(m, m, MAIN) for m in REPORT_MODELS
           if ((log["protocol"] == protocol) & (log["model"] == m) & (log["variant"] == MAIN)).any()]
    xgb = best_variant(log, "xgb", protocol)
    if xgb is not None:
        out.append((f"xgb ({xgb})", "xgb", xgb))
    return out


def per_type_long(log, protocol="A") -> pd.DataFrame:
    """One row per run and attack type, from the log's per-type columns (type:<label>:<field>)."""
    cols = [c for c in log.columns if str(c).startswith(TYPE_PREFIX)]
    if not cols:
        raise ValueError("the log has no per-type columns: rebuild it with `python -m fqml.exp.results` "
                         "(per-type columns are in the log since 10 Dec)")
    sub = log[log["protocol"] == protocol]
    if sub.empty:
        raise ValueError(f"no protocol {protocol} runs in the log")
    keys = ["model", "variant", "fold", "seed"]
    parts = []
    for label in sorted({c[len(TYPE_PREFIX):].rsplit(":", 1)[0] for c in cols}):
        d = sub[keys].copy()
        d["type"] = label
        for f in (*TYPE_NUMERIC, *TYPE_TEXT):
            c = f"{TYPE_PREFIX}{label}:{f}"
            d[f] = sub[c].to_numpy() if c in sub else np.nan
        parts.append(d)
    long = pd.concat(parts, ignore_index=True)
    for f in TYPE_NUMERIC:
        long[f] = pd.to_numeric(long[f], errors="coerce")
    long["is_attack"] = long["is_attack"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0"))
    return long.dropna(subset=["rows"])


def t_per_type(log, protocol="A"):
    """Every model and setting (not the sensitivity variant), every attack type: test rows, family recall and
    detection at 1% / 0.1% FPR, mean and sd over folds of the seed means; the family it is most often mistaken for
    (most common over runs) and the mean share of its rows that go there."""
    long = _not_sens(per_type_long(log, protocol))
    rows = []
    for (model, variant, typ), g in long.groupby(["model", "variant", "type"], sort=True):
        fam = g["family"].dropna()
        conf = g["most_confused_with"].dropna()
        row = {"model": model, "variant": variant, "type": typ, "family": fam.mode().iloc[0] if len(fam) else None,
               "is_attack": bool(g["is_attack"].any()), "folds": g["fold"].nunique(), "runs": len(g)}
        rows_mean, _, _ = _fold_stats(g, "rows")
        row["test_rows"] = int(round(rows_mean)) if not math.isnan(rows_mean) else None
        for f in ("family_recall", "detection_fpr_1pct", "detection_fpr_0.1pct", "share_to_it"):
            m, sd, _ = _fold_stats(g, f)
            row[f"{f}_mean"], row[f"{f}_sd"] = m, sd
        row["most_confused_with"] = conf.mode().iloc[0] if len(conf) else None
        rows.append(row)
    return pd.DataFrame(rows)


def _families(log):
    return [c[len("all_f1_"):] for c in log.columns if str(c).startswith("all_f1_")]


def t_per_family(log, protocol="A", per_type=None):
    """Report table 4: per family, test F1 of vqc, mlp_p64 and the best XGBoost setting (mean and sd over folds),
    and the family's attack type with the lowest detection at 1% FPR, for vqc and XGBoost."""
    pt = t_per_type(log, protocol) if per_type is None else per_type
    models = _report_models(log, protocol)
    if not models:
        raise ValueError(f"no protocol {protocol} runs of {', '.join(REPORT_MODELS)} or xgb")
    fams = _families(log) or sorted(pt["family"].dropna().unique())
    sub = log[log["protocol"] == protocol]
    rows = []
    for fam in fams:
        row = {"family": fam}
        for label, model, variant in models:
            g = sub[(sub["model"] == model) & (sub["variant"] == variant)]
            m, sd, _ = _fold_stats(g, f"all_f1_{fam}")
            row[f"{label} F1_mean"], row[f"{label} F1_sd"] = m, sd
        for label, model, variant in models:
            if model not in LOWEST_FOR:
                continue
            t = pt[(pt["model"] == model) & (pt["variant"] == variant) & (pt["family"] == fam) & pt["is_attack"]]
            t = t.dropna(subset=["detection_fpr_1pct_mean"])
            if t.empty:
                row[f"{label} lowest type"], row[f"{label} lowest detection_fpr_1pct"] = None, math.nan
                continue
            low = t.loc[t["detection_fpr_1pct_mean"].idxmin()]
            row[f"{label} lowest type"] = low["type"]
            row[f"{label} lowest detection_fpr_1pct"] = float(low["detection_fpr_1pct_mean"])
            row[f"{label} lowest test_rows"] = low["test_rows"]
        rows.append(row)
    return pd.DataFrame(rows), models


def _per_family_md(table, models):
    show = pd.DataFrame({"Family": table["family"]})
    for label, _, _ in models:
        show[f"{label} F1"] = [_fmt(m, sd) for m, sd in zip(table[f"{label} F1_mean"], table[f"{label} F1_sd"])]
    lows = [label for label, model, _ in models if model in LOWEST_FOR]
    if lows:
        cells = []
        for _, r in table.iterrows():
            parts = []
            for label in lows:
                typ = r.get(f"{label} lowest type")
                parts.append("–" if typ is None or (isinstance(typ, float) and math.isnan(typ))
                             else f"{typ} {r[f'{label} lowest detection_fpr_1pct']:.3f}")
            cells.append(" / ".join(parts))
        show[f"lowest-detected type at 1% FPR ({' / '.join(lows)})"] = cells
    return md_table(show)


def _per_type_md(pt, models, families):
    """The report models side by side, one row per ATTACK type in family order. Benign types are left out here:
    their "detection" is the false-alarm rate (in t9_per_type.csv and, as the FPR reached, in the log)."""
    order = {f: i for i, f in enumerate(families)}
    base = pt[pt["is_attack"]][["type", "family"]].drop_duplicates("type")
    base = base.assign(_o=base["family"].map(lambda f: order.get(f, len(order)))).sort_values(["_o", "type"])
    show = pd.DataFrame({"type": base["type"].to_numpy(), "family": base["family"].to_numpy()})
    first = pt[(pt["model"] == models[0][1]) & (pt["variant"] == models[0][2])].set_index("type")
    show["test rows"] = [f"{int(n):,}" if pd.notna(n := first["test_rows"].get(t)) else "–" for t in show["type"]]
    for col, name in (("detection_fpr_1pct", "detected at 1% FPR"), ("family_recall", "right family")):
        for label, model, variant in models:
            t = pt[(pt["model"] == model) & (pt["variant"] == variant)].set_index("type")
            show[f"{name}: {label}"] = [_fmt(t[f"{col}_mean"].get(x, math.nan)) for x in show["type"]]
    return md_table(show)


def t_twins(log, protocol="A"):
    """Report table 5: macro-F1 on all test rows, on rows with no twin in the training block and on rows with
    conflict = 0, 8-class and 7-class, mean and sd over folds of the seed means; core models and the best XGBoost
    setting."""
    sub = log[log["protocol"] == protocol]
    models = [(m, m, MAIN) for m in CORE]
    xgb = best_variant(log, "xgb", protocol)
    if xgb is not None:
        models.append((f"xgb ({xgb}, best on validation)", "xgb", xgb))
    rows = []
    for label, model, variant in models:
        g = sub[(sub["model"] == model) & (sub["variant"] == variant)]
        if g.empty:
            continue
        row = {"model": label, "variant": variant, "folds": g["fold"].nunique(), "runs": len(g)}
        for task in TASKS:
            for name in TWIN_SUBSETS:
                m, sd, _ = _fold_stats(g, f"{name}_{task}_macro_f1")
                row[f"{task}_{name}_mean"], row[f"{task}_{name}_sd"] = m, sd
        rows.append(row)
    return pd.DataFrame(rows)


def _twins_md(table, task):
    show = pd.DataFrame({"model": table["model"], "folds": table["folds"]})
    for name, label in TWIN_SUBSETS.items():
        show[label] = [_fmt(m, sd) for m, sd in zip(table[f"{task}_{name}_mean"], table[f"{task}_{name}_sd"])]
    return md_table(show)


def t_comparisons_by_subset(log, protocol="A"):
    """The six comparisons (PREREG_E0 section 3): mean over folds of the difference model - rival, on all test rows,
    on no-twin rows and on conflict = 0 rows. A description beside table 1, no test: it shows whether a difference
    changes sign or size once rows that repeat the training data are left out."""
    rows = []
    for model, rival in stats.PAIRS:
        for task in stats.METRICS:
            row = {"comparison": f"{model} vs {rival} ({task})"}
            for name, label in TWIN_SUBSETS.items():
                col = f"{name}_{task}_macro_f1"
                a = stats.fold_scores(log, model, col, protocol, variant=MAIN)
                b = stats.fold_scores(log, rival, col, protocol, variant=MAIN)
                row[label] = round(float((a - b).mean()), 4)
            ref = np.sign(row[TWIN_SUBSETS["all"]])
            row["same sign as all rows"] = "yes" if all(np.sign(row[TWIN_SUBSETS[k]]) == ref
                                                        for k in ("no_twin", "no_conflict")) else "NO"
            rows.append(row)
    return pd.DataFrame(rows)


def t_twin_share(log):
    """Share of test rows with a twin (35 input features equal to a row of the fold's training block), per
    protocol and fold, from every run's `test_twin_share`. It depends on the fold only, so all runs of a fold
    should agree: the spread (max - min over runs) shows whether they do."""
    if "test_twin_share" not in log:
        raise KeyError("test_twin_share")
    sub = log.assign(test_twin_share=pd.to_numeric(log["test_twin_share"], errors="coerce"))
    sub = sub.dropna(subset=["test_twin_share"])
    if sub.empty:
        raise ValueError("no run in the log has test_twin_share")
    rows = []
    for (protocol, fold), g in sub.groupby(["protocol", "fold"], sort=True):
        s = g["test_twin_share"]
        rows.append({"protocol": protocol, "fold": int(fold), "twin share": round(float(s.mean()), 4),
                     "runs": len(g), "spread over runs": round(float(s.max() - s.min()), 6),
                     "test rows": _one(g.get("test_rows"))})
    return pd.DataFrame(rows)


def _twin_share_md(table):
    lines = []
    for protocol, g in table.groupby("protocol", sort=True):
        lo, hi = g["twin share"].min(), g["twin share"].max()
        lines.append(f"- Protocol {protocol}: {lo:.1%}–{hi:.1%} of test rows have a twin in the training block "
                     f"(folds {', '.join(str(f) for f in g['fold'])}).")
    bad = table[table["spread over runs"] > 1e-6]
    if len(bad):
        lines.append("- **Check:** the runs of " + ", ".join(f"{p} fold {f}" for p, f in zip(bad["protocol"],
                     bad["fold"])) + " disagree on the twin share; it should depend on the fold only.")
    return "\n".join(lines) + "\n\n" + md_table(table)


# ---- the charts --------------------------------------------------------------------------------------------
def c_score_vs_size(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summarise(log, METRICS, "A")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), sharey=False)
    for ax, col in zip(axes, ("all_c8_macro_f1", "all_c7m_macro_f1")):
        lad = s[s["model"].isin(stats.LADDER) & (s["variant"] == MAIN)].dropna(subset=["n_params"])
        lad = lad.groupby("n_params", as_index=False)[[f"{col}_mean", f"{col}_sd"]].mean().sort_values("n_params")
        if len(lad):
            ax.errorbar(lad["n_params"], lad[f"{col}_mean"], yerr=lad[f"{col}_sd"].fillna(0), marker="o",
                        color="#4a6fa5", capsize=3, label="MLP size ladder")
        for model, marker, color in (("vqc", "*", "#c0392b"), ("vqc_lin", "D", "#e67e22"),
                                     ("vqc_noent", "s", "#8e44ad"), ("rff", "^", "#27ae60")):
            m = s[(s["model"] == model) & (s["variant"] == MAIN)].dropna(subset=["n_params"])
            if len(m):
                ax.errorbar(m["n_params"], m[f"{col}_mean"], yerr=m[f"{col}_sd"].fillna(0), marker=marker,
                            ms=10 if marker == "*" else 7, ls="none", color=color, capsize=3, label=model)
        trees = s[s["model"].isin(TREES)]
        if len(trees) and trees[f"{col}_mean"].notna().any():
            best = trees.loc[trees[f"{col}_mean"].idxmax()]
            ax.axhline(best[f"{col}_mean"], ls="--", color="#555555",
                       label=f"best tree ({best['model']} {best['variant']})")
        ax.axhline(CEILING_A[col], ls=":", color="#999999", label="ceiling (identical rows, DATA-4)")
        ax.set_xscale("log")
        ax.set_xlabel("trainable parameters (log scale)")
        ax.set_ylabel(METRICS[col] + " (test, protocol A)")
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("E0: score against model size (mean ± sd over folds of the seed means)", fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def c_comparisons(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 0.55 * len(table) + 1.2))
    y = np.arange(len(table))[::-1]
    ax.hlines(y, table["ci_bonf_lo"], table["ci_bonf_hi"], color="#bbbbbb", lw=6, label="Bonferroni (99.17%)")
    ax.hlines(y, table["ci95_lo"], table["ci95_hi"], color="#4a6fa5", lw=2.5, label="95%")
    ax.plot(table["mean"], y, "o", color="#222222", label="mean difference")
    ax.axvline(0, color="#c0392b", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c} — {o}" for c, o in zip(table["comparison"], table["outcome"])], fontsize=8)
    ax.set_xlabel("model − rival, macro-F1 (protocol A, test)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---- the report --------------------------------------------------------------------------------------------
def _git_commit():
    try:
        out = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def build(log_path=LOG, out=OUT, preprocess_dir=PREPROCESS) -> dict:
    """Write every table and chart that the log allows; return {name: "ok" | reason}."""
    log_path, out = Path(log_path), Path(out)
    log = pd.read_csv(log_path)
    out.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(log_path.read_bytes()).hexdigest()
    status, parts = {}, []
    parts.append("# E0 tables\n\n"
                 f"Generated by `scripts/make_e0_tables.py` from `{log_path.name}` (SHA-256 `{sha[:16]}…`, "
                 f"{len(log)} runs) on {time.strftime('%Y-%m-%d %H:%M')} at commit {_git_commit()}. "
                 "Do not edit: re-run the script.\n\n"
                 "Scores are test-block scores: per fold, the mean over seeds; then mean ± sd over folds. "
                 "Protocol A decides the six comparisons; B and C are reported (PREREG_E0 section 1).\n")

    def section(name, title, fn):
        try:
            text = fn()
            status[name] = "ok"
        except (ValueError, KeyError) as e:
            text = f"_Not available yet: {e}_\n"
            status[name] = str(e)
        parts.append(f"\n## {title}\n\n{text}")

    def primary(protocol):
        table, show = t_primary(log, protocol)
        show.round(4).to_csv(out / f"t{1 if protocol == 'A' else 2}_primary_{protocol}.csv", index=False)
        if protocol == "A":
            c_comparisons(table, out / "c2_comparisons.png")
        return md_table(show.round(4)) + ("\n![six comparisons](c2_comparisons.png)\n" if protocol == "A" else "")

    def models(protocol):
        s, show = t_models(log, protocol)
        if s.empty:
            raise ValueError(f"no protocol {protocol} runs in the log")
        s.round(5).to_csv(out / f"t3_models_{protocol}.csv", index=False)
        return md_table(show)

    def sizes():
        s, show = t_sizes(log)
        show.to_csv(out / "t4_sizes.csv", index=False)
        return md_table(show)

    def gap():
        g = t_gap(log)
        if g.empty:
            raise ValueError("needs protocol A runs of the VQCs and of xgb or rf")
        g.to_csv(out / "t5_gap.csv", index=False)
        return md_table(g)

    def side():
        g = t_side_checks(log)
        if g.empty:
            raise ValueError("no side-check runs (depth, N = 20,000, shot training) in the log")
        g.to_csv(out / "t6_side_checks.csv", index=False)
        return md_table(g)

    def shots():
        g = t_shots(log)
        if g.empty:
            raise ValueError("no VQC runs in the log")
        g.to_csv(out / "t7_shots.csv", index=False)
        return md_table(g)

    def size_chart():
        if not (log["protocol"] == "A").any():
            raise ValueError("no protocol A runs in the log")
        c_score_vs_size(log, out / "c1_score_vs_size.png")
        return "![score against size](c1_score_vs_size.png)\n"

    def sensitivity():
        g = t_sensitivity_B(log)
        if g.empty:
            raise ValueError(f"no protocol B runs of a core model in both {MAIN} and {SENS_VARIANT}")
        g.to_csv(out / "t8_sensitivity_B.csv", index=False)
        top = sensitivity_top8(preprocess_dir)
        missing = [f"ciciot2023_B_f{k}.{SENS}.json" for k in range(5) if k not in set(top.get("fold", []))]
        note = (f"\n**Settings files missing:** {', '.join(missing)}. The scores above do not depend on them, but "
                "the top 8 of these folds cannot be shown (`--preprocess-dir`).\n" if missing else "")
        return (f"{SENS_LABEL}. Mean over the folds where both exist of the per-fold seed means; diff = "
                f"{SENS} − main. No test: a report beside the results (PREREG_E0 section 7).\n\n" + md_table(g)
                + "\nEach fold's top 8 (DATA-6 settings files):\n\n" + (md_table(top) if len(top) else "") + note)

    section("t1", "1. The six comparisons, protocol A (decides)", lambda: primary("A"))
    section("t2", "2. The same comparisons, protocol B (reported, does not decide)", lambda: primary("B"))
    section("t3A", "3a. Every model, protocol A", lambda: models("A"))
    section("t3B", "3b. Every model, protocol B", lambda: models("B"))
    section("t4", "4. Classical-equivalent size (protocol A)", sizes)
    section("c1", "Chart: score against model size (protocol A)", size_chart)
    section("t5", "5. Gap from each VQC to the best classical model (description, no test)", gap)
    section("t6", "6. Side checks against the main setting (protocol A, seed 0)", side)
    section("t7", "7. Every VQC exact against 1,024 shots (E5)", shots)
    if (log["variant"] == SENS_VARIANT).any():               # optional check: only when its runs are in the log
        section("t8", "8. " + SENS_LABEL, sensitivity)

    def per_type():
        pt = t_per_type(log, "A")
        if pt.empty:
            raise ValueError("no per-type values in the protocol A runs")
        pt.round(5).to_csv(out / "t9_per_type.csv", index=False)
        fam, models = t_per_family(log, "A", per_type=pt)
        fam.round(5).to_csv(out / "t9_per_family.csv", index=False)
        return ("Report table 4. Per family: test F1 (mean ± sd over folds of the seed means), and the family's "
                "attack type with the lowest detection at 1% FPR (mean over folds). XGBoost is its setting with "
                "the highest 8-class macro-F1 on the validation blocks.\n\n" + _per_family_md(fam, models)
                + "\nEvery attack type, the same models (mean over folds; benign and every other model and "
                "setting in `t9_per_type.csv`):\n\n" + _per_type_md(pt, models, _families(log)))

    def twins():
        g = t_twins(log, "A")
        if g.empty:
            raise ValueError("no protocol A runs of the core models")
        g.round(5).to_csv(out / "t10_twins.csv", index=False)
        return ("Report table 5. Macro-F1 on all test rows, on rows with no twin in the training block and on "
                "rows with conflict = 0; mean ± sd over folds of the seed means.\n\n**8-class**\n\n"
                + _twins_md(g, "c8") + "\n**7-class** (appendix)\n\n" + _twins_md(g, "c7m"))

    def comparisons_by_subset():
        g = t_comparisons_by_subset(log, "A")
        g.to_csv(out / "t10b_comparisons_twins.csv", index=False)
        return ("Mean difference (model − rival) over folds on each set of rows. A description beside table 1, "
                "no test.\n\n" + md_table(g))

    def twin_share():
        g = t_twin_share(log)
        g.to_csv(out / "t11_twin_share.csv", index=False)
        return _twin_share_md(g)

    section("t9", "9. Detection per attack type (protocol A)", per_type)
    section("t10", "10. Scores with and without twins (protocol A)", twins)
    section("t10b", "10b. The six comparisons on all, no-twin and conflict = 0 rows (description, no test)",
            comparisons_by_subset)
    section("t11", "11. Share of test rows with a twin in training, per fold", twin_share)

    def protocol_c():
        _, show = t_primary(log, "C")
        show.round(4).to_csv(out / "t12_primary_C.csv", index=False)
        s, models_show = t_models_C(log)
        s.round(5).to_csv(out / "t12_models_C.csv", index=False)
        table1, left_out = t_report_table1(log)
        table1.to_csv(out / "t12_report_table1.csv", index=False)
        try:
            mqtt = t_mqtt_C(log)
            mqtt.to_csv(out / "t12_mqtt_C.csv", index=False)
            mqtt = md_table(mqtt)
        except ValueError as e:
            mqtt = f"Not available: {e}\n"
        return ("Models trained on CICIoT2023 (the protocol A runs), scored once on CICIoMT2024. In the correction "
                "term r = n_test / n_train, n_train is the scored protocol A run's training block and n_test the "
                "CICIoMT2024 rows of the five shared families. The alarm thresholds are the CICIoT2023 ones: read "
                "the recall together with the false-alarm rate reached, never as recall at 1% or 0.1% FPR. Every fold "
                "scores the same CICIoMT2024 rows, so the correction, which assumes a fresh test block per fold, is an "
                "approximation here: the intervals show how much the five protocol A models of each kind vary on this "
                "one dataset, not the uncertainty from sampling its rows.\n\n"
                + md_table(show.round(4)) + "\nEvery model:\n\n" + md_table(models_show)
                + "\nReport table 1 (A decides; B and C beside it):\n\n" + md_table(table1)
                + "".join(f"\n**Protocol {p} is left out of this table:** {why}\n" for p, why in left_out.items())
                + "\nMQTT, per attack type (extra, binary only: in no comparison and not in the mean over the 13 "
                  "shared types):\n\n" + mqtt)

    if (log["protocol"] == "C").any():                       # only when the log holds protocol C runs
        section("t12", "12. Protocol C (reported, does not decide)", protocol_c)
    (out / "E0_tables.md").write_text("".join(parts))
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description="Every E0 table and chart from the run log (EVAL-4).")
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--preprocess-dir", default=str(PREPROCESS), help="DATA-6 settings files (for the top 8 "
                                                                      "of table 8)")
    a = ap.parse_args(argv)
    status = build(a.log, a.out, a.preprocess_dir)
    for name, s in status.items():
        print(f"{name:4s} {'ok' if s == 'ok' else 'not available: ' + s[:110]}")
    print(f"-> {Path(a.out) / 'E0_tables.md'}")
    return status


if __name__ == "__main__":
    main()
