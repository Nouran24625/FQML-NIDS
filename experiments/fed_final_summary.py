"""Summary of the FED-1 / FED-4 final runs (experiments/fed_final.py). Owner: Kareem.

    python -m experiments.fed_final_summary [results/fed_final_standin] [--out <folder>]
    python -m experiments.fed_final_summary results/fed_final --from-csv results/fed_final/summary/summary_runs.csv --out <folder>

Reads `<dir>/runs/*.json` (FedAvg and the two centralised arms) and `<dir>/runs_local/*.json` (local-only, one score
block per client) and writes, next to them:
- `summary_runs.csv`: one row per run and arm, every number below (local-only: the mean over its clients);
- `summary.md`: the tables, mean ± sd over folds and seeds, with n.
With `--from-csv` the tables are made again from a `summary_runs.csv`, without the result files (they are not in git).

Tables:
1. Whole test block per model, protocol, split and arm: 8-class macro-F1, macro-F1 on test rows with no exact twin
   in training, attack recall at 1% and 0.1% benign FPR, mean family recall per type; VQCs also with 1,024 shots.
   Local-only clients are scored on at most 20,000 rows per type (fed_final.LOCAL_EVAL_PER_TYPE), a different mix
   of traffic, so only their per-type means are shown (the others are in the CSV as sample_<name>).
2. **Attack types a site never held** (the federation question, as in results/FED_FIRST_PASS.md §0): per site, the
   test-block attack types not in that site's training rows; each type counts once, then the mean over sites.
   Family recall (the right family) and detection at 1% benign FPR. FedAvg and the centralised models are one model
   scored for every site; local-only scores each site's own model (on its per-type sample). "FedAvg > local" counts
   runs where FedAvg is higher by more than 0.02.
3. Protocol B: the attack types **no** site trained on (EVAL-1 "unseen"), mean per type.
4. The VQC against `mlp_p64` (59 parameters), paired on the same protocol, split, arm, fold and seed.
5. The optimizer check on IID sites: centralised (one Adam), centralised with FedAvg's fresh Adam every round, FedAvg.

Pooled arms are stored once per fold and seed (under "iid"); for tables 1 and 2 they are scored against each split's
sites. Files from before that change stored the same centralised model once per split: they are counted as
duplicates, checked to agree, and used once.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

POOLED = ("central", "central_reset")
ARM_ORDER = ("central", "central_reset", "fedavg", "local")
SPLIT_ORDER = ("iid", "dir0.5", "sites", "sitesfam")
MODEL_ORDER = ("mlp_p64", "vqc")
BENIGN = "BenignTraffic"
WHOLE = ("c8_f1", "no_twin_c8_f1", "recall_1pct", "recall_01pct", "family_recall_types")
SHOTS = ("shots_c8_f1", "shots_recall_1pct")
NEVER = ("never_family", "never_detect_1pct")
NOWHERE = ("nowhere_family", "nowhere_detect_1pct")
# Numbers that depend on the mix of attack types in the scored rows. Local-only clients are scored on a per-type
# sample, so for them these are kept as sample_<name> and left out of the tables; per-type means are comparable.
MIX_DEPENDENT = ("c8_f1", "no_twin_c8_f1", "recall_1pct", "recall_01pct")
MARGIN = 0.02


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return math.nan
        d = d[k]
    return d if d is not None else math.nan


def whole_scores(test: dict) -> dict:
    """Headline numbers from one EVAL-1 test block."""
    return {"c8_f1": _get(test, "all", "c8", "macro_f1"), "no_twin_c8_f1": _get(test, "no_twin", "c8", "macro_f1"),
            "recall_1pct": _get(test, "all", "binary", "fpr_1pct", "attack_recall"),
            "recall_01pct": _get(test, "all", "binary", "fpr_0.1pct", "attack_recall"),
            "family_recall_types": _get(test, "per_type", "mean_family_recall"),
            "nowhere_family": _get(test, "unseen", "mean_family_correct"),
            "nowhere_detect_1pct": _get(test, "unseen", "mean_detected_fpr_1pct")}


def never_held(per_type: dict, held: list[str]) -> tuple[float, float]:
    """Mean family recall and detection at 1% FPR over the attack types in `per_type` that are not in `held`
    (each type counts once). NaN when the site held every type."""
    rows = [v for t, v in per_type.items() if v.get("is_attack", t != BENIGN) and t not in set(held)]
    if not rows:
        return math.nan, math.nan
    return (float(np.mean([v["family_recall"] for v in rows])),
            float(np.mean([v["detection_fpr_1pct"] for v in rows])))


def sites_mean(pairs: list[tuple[float, float]]) -> dict:
    a = np.array(pairs, float).reshape(-1, 2)
    ok = ~np.isnan(a[:, 0])
    if not ok.any():
        return {"never_family": math.nan, "never_detect_1pct": math.nan, "sites_scored": 0}
    return {"never_family": float(a[ok, 0].mean()), "never_detect_1pct": float(a[ok, 1].mean()),
            "sites_scored": int(ok.sum())}


def _key(d: dict) -> tuple:
    p = d["params"]
    return d["setting"]["model"], p["protocol"], int(p["fold"]), int(p["seed"])


def load(result_dir) -> tuple[list[dict], dict]:
    """One record per (model, protocol, split, arm, fold, seed). Pooled arms appear once per split that has a FedAvg
    or local-only run of the same model, protocol, fold and seed (scored against that split's sites)."""
    result_dir = Path(result_dir)
    info = {"files": 0, "duplicate_pooled": 0, "skipped_unfinished": 0}
    pooled, split_runs = {}, defaultdict(dict)       # split_runs[(key, split)][arm] = file
    for f in sorted(glob.glob(str(result_dir / "runs" / "*.json")) + glob.glob(str(result_dir / "runs_local" / "*.json"))):
        d = json.load(open(f))
        info["files"] += 1
        if d.get("status") != "done":
            info["skipped_unfinished"] += 1
            continue
        arm = d["setting"]["arm"]
        if arm in POOLED:
            # A centralised arm trains on every row whatever the split. Files from before pooling stored the same
            # model once per split; they are duplicates and must agree.
            k = (_key(d), arm)
            if k in pooled:
                info["duplicate_pooled"] += 1
                a, b = _get(pooled[k], "test", "all", "c8", "macro_f1"), _get(d, "test", "all", "c8", "macro_f1")
                if not (a == b or (math.isnan(a) and math.isnan(b))):
                    raise SystemExit(f"two {arm} results for {k[0]} disagree ({a} vs {b}): {d['run_id']}")
                if str(d["setting"]["split"]).startswith("pooled"):
                    pooled[k] = d
                continue
            pooled[k] = d
        else:
            split_runs[(_key(d), d["setting"]["split"])][arm] = d
    records = []
    for (key, split), arms in sorted(split_runs.items()):
        site_types = next((a["site_types"] for a in arms.values() if a.get("site_types")), None)
        todo = dict(arms)
        todo.update({arm: pooled[(key, arm)] for arm in POOLED if (key, arm) in pooled})
        for arm, d in todo.items():
            records.append(record(d, key, split, arm, site_types))
    return records, info


def record(d: dict, key: tuple, split: str, arm: str, site_types) -> dict:
    model, protocol, fold, seed = key
    r = {"model": model, "protocol": protocol, "split": split, "arm": arm, "fold": fold, "seed": seed,
         "run_id": d["run_id"], "lr": _get(d, "params", "lr"), "lr_from": _get(d, "params", "lr_from")}
    if arm == "local":
        clients = d["clients"]
        per = [whole_scores(c["test"]) for c in clients]
        for k in (per[0] if per else {}):
            v = np.array([p[k] for p in per], float)
            r[k] = float(v[~np.isnan(v)].mean()) if (~np.isnan(v)).any() else math.nan   # protocol A: no "nowhere"
        for k in MIX_DEPENDENT:          # scored on a per-type sample: a different traffic mix from the full block
            r["sample_" + k] = r.pop(k)
        held = d.get("site_types") or [[] for _ in clients]
        r.update(sites_mean([never_held(_get(c, "test", "per_type", "types") or {}, h) for c, h in zip(clients, held)]))
        r["n_sites"] = len(clients)
    else:
        r.update(whole_scores(d["test"]))
        shots = _get(d, "test_shots", "metrics")
        if isinstance(shots, dict):
            r["shots_c8_f1"] = _get(shots, "all", "c8", "macro_f1")
            r["shots_recall_1pct"] = _get(shots, "all", "binary", "fpr_1pct", "attack_recall")
        types = _get(d, "test", "per_type", "types")
        if site_types and isinstance(types, dict):
            r.update(sites_mean([never_held(types, h) for h in site_types]))
            r["n_sites"] = len(site_types)
    return r


def ms(v) -> str:
    v = np.array([x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))], float)
    if not len(v):
        return "–"
    return f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.3f}"


def _order(values, order):
    return sorted(set(values), key=lambda x: (order.index(x) if x in order else len(order), x))


def group(records, *fields):
    g = defaultdict(list)
    for r in records:
        g[tuple(r[f] for f in fields)].append(r)
    return g


def paired(a: list[dict], b: list[dict], metric: str) -> tuple[list[float], int]:
    """Differences a - b on the same fold and seed; also how many pairs there are."""
    ib = {(r["fold"], r["seed"]): r.get(metric, math.nan) for r in b}
    d = [r.get(metric, math.nan) - ib[(r["fold"], r["seed"])] for r in a if (r["fold"], r["seed"]) in ib]
    d = [x for x in d if not math.isnan(x)]
    return d, len(d)


def wins(d: list[float]) -> str:
    return f"{sum(x > MARGIN for x in d)}/{len(d)} higher, {sum(x < -MARGIN for x in d)}/{len(d)} lower"


def tables(records: list[dict], info: dict, source: str) -> str:
    out = [f"# Federated final runs: summary of `{source}`", "",
           f"{info['files']} result files; {len(records)} runs (pooled arms counted once per split); "
           f"{info['duplicate_pooled']} duplicate centralised files from before pooling (identical, used once), "
           f"{info['skipped_unfinished']} unfinished skipped. Mean ± sd over folds and seeds; n = runs.", ""]
    by = group(records, "model", "protocol", "split", "arm")
    models = _order([r["model"] for r in records], MODEL_ORDER)
    protocols = _order([r["protocol"] for r in records], ("A", "B"))
    splits = _order([r["split"] for r in records], SPLIT_ORDER)

    out += ["## 1. Whole test block", "",
            "Local-only: per-type mean only; its other columns were scored on a per-type sample (a different mix of "
            "traffic) and are not comparable.", "",
            "| model | P | split | arm | n | macro-F1 (8) | no-twin macro-F1 | recall @1% FPR | recall @0.1% FPR "
            "| family recall per type | 1,024 shots: macro-F1 | 1,024 shots: recall @1% |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for p in protocols:
            for s in splits:
                for a in ARM_ORDER:
                    rs = by.get((m, p, s, a))
                    if rs:
                        out.append(f"| {m} | {p} | {s} | {a} | {len(rs)} | "
                                   + " | ".join(ms([r.get(k, math.nan) for r in rs]) for k in WHOLE + SHOTS) + " |")
    out += ["", "## 2. Attack types a site never held", "",
            "Per site: mean over the attack types of the test block that the site had no training rows of; then the "
            f"mean over sites. FedAvg vs local-only: paired on fold and seed, margin {MARGIN}.", "",
            "| model | P | split | arm | n | right family | detected @1% FPR | FedAvg − local: family | FedAvg − local: detected |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for p in protocols:
            for s in splits:
                if s == "iid":
                    continue
                for a in ARM_ORDER:
                    rs = by.get((m, p, s, a))
                    if not rs:
                        continue
                    extra = ["", ""]
                    if a == "fedavg" and by.get((m, p, s, "local")):
                        extra = []
                        for k in NEVER:
                            d, _ = paired(rs, by[(m, p, s, "local")], k)
                            extra.append(f"{np.mean(d):+.3f} ({wins(d)})" if d else "–")
                    out.append(f"| {m} | {p} | {s} | {a} | {len(rs)} | {ms([r.get(NEVER[0], math.nan) for r in rs])} | "
                               f"{ms([r.get(NEVER[1], math.nan) for r in rs])} | {extra[0]} | {extra[1]} |")
    if "B" in protocols:
        out += ["", "## 3. Protocol B: attack types no site trained on", "",
                "| model | split | arm | n | right family | detected @1% FPR |", "|---|---|---|---|---|---|"]
        for m in models:
            for s in splits:
                for a in ARM_ORDER:
                    rs = by.get((m, "B", s, a))
                    if rs:
                        out.append(f"| {m} | {s} | {a} | {len(rs)} | {ms([r.get(NOWHERE[0], math.nan) for r in rs])} "
                                   f"| {ms([r.get(NOWHERE[1], math.nan) for r in rs])} |")
    if "vqc" in models and "mlp_p64" in models:
        out += ["", "## 4. VQC − mlp_p64 (paired on fold and seed)", "",
                "| P | split | arm | n | macro-F1 | recall @1% FPR | never held: right family |",
                "|---|---|---|---|---|---|---|"]
        for p in protocols:
            for s in splits:
                for a in ARM_ORDER:
                    v, c = by.get(("vqc", p, s, a)), by.get(("mlp_p64", p, s, a))
                    if not (v and c):
                        continue
                    cells = []
                    for k in ("c8_f1", "recall_1pct", "never_family"):
                        d, _ = paired(v, c, k)
                        cells.append(f"{np.mean(d):+.3f} ({wins(d)})" if d else "–")
                    out.append(f"| {p} | {s} | {a} | {paired(v, c, 'c8_f1')[1]} | " + " | ".join(cells) + " |")
    out += ["", "## 5. Optimizer check on IID sites", "",
            "FedAvg starts a fresh Adam every round; `central_reset` trains the pooled rows on the same schedule. "
            "If FedAvg is close to `central_reset` and both are below `central`, the IID gap is the optimizer, "
            "not federation.", "",
            "| model | P | n | central | central_reset | fedavg | fedavg − central_reset | central − central_reset |",
            "|---|---|---|---|---|---|---|---|"]
    for m in models:
        for p in protocols:
            c, cr, f = by.get((m, p, "iid", "central")), by.get((m, p, "iid", "central_reset")), by.get((m, p, "iid", "fedavg"))
            if not (c and cr and f):
                continue
            d1, _ = paired(f, cr, "c8_f1")
            d2, _ = paired(c, cr, "c8_f1")
            out.append(f"| {m} | {p} | {len(cr)} | {ms([r['c8_f1'] for r in c])} | {ms([r['c8_f1'] for r in cr])} | "
                       f"{ms([r['c8_f1'] for r in f])} | {np.mean(d1):+.3f} ({wins(d1)}) | {np.mean(d2):+.3f} ({wins(d2)}) |")
    learning = sorted({(r["model"], r["lr"], r["lr_from"]) for r in records}, key=str)
    out += ["", "Learning rates: " + "; ".join(f"{m} {lr:g} ({src})" for m, lr, src in learning), ""]
    return "\n".join(out)


def write(records: list[dict], info: dict, out_dir, source: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in records for k in r))
    runs = out_dir / "summary_runs.csv"
    with open(runs, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
    md = out_dir / "summary.md"
    md.write_text(tables(records, info, source) + "\n")
    return runs, md


def read_csv(path) -> tuple[list[dict], dict]:
    """The records of a summary_runs.csv, as `load` gives them. A duplicate or unfinished file leaves no row there."""
    text, whole = ("model", "protocol", "split", "arm", "run_id", "lr_from"), ("fold", "seed", "sites_scored", "n_sites")
    records = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            r = {k: v if k in text else int(v) if k in whole else float(v) for k, v in row.items() if v != ""}
            records.append({**r, "lr": r.get("lr"), "lr_from": r.get("lr_from")})
    return records, {"files": len({r["run_id"] for r in records}), "duplicate_pooled": 0, "skipped_unfinished": 0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", nargs="?", default="results/fed_final_standin")
    ap.add_argument("--out", default=None, help="folder for summary.md and summary_runs.csv (default: the results folder)")
    ap.add_argument("--from-csv", default=None, help="make the tables from this summary_runs.csv, not from the result files")
    a = ap.parse_args(argv)
    records, info = read_csv(a.from_csv) if a.from_csv else load(a.dir)
    if not records:
        raise SystemExit(f"no finished runs in {a.dir}/runs or {a.dir}/runs_local")
    runs, md = write(records, info, a.out or a.dir, a.dir)
    print(md.read_text())
    print(f"wrote {md} and {runs}")


if __name__ == "__main__":
    main()
