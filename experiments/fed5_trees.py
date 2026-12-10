"""FED-5 evidence for decision D12: can the tree models (XGBoost, Random Forest) be trained federated? Owner: Kareem.

Same training sample, inputs and splits as the FED-6 control: D11 sample, the fold's DATA-6 top 8 (IAT and Number
excluded) when fqml.data.preprocess is in the checkout, else the stand-in. Scored on the validation block (macro-F1
over the 8 families and recall per family):

  central_xgb, central_rf   pooled data: the ceiling. Histogram-based federated XGBoost (XGBoost's own federated
                            mode, NVFlare's histogram recipe) sends gradient histograms instead of rows and grows the
                            same trees as pooled training apart from the feature-quantile sketch, so central_xgb is
                            also the expected result of that option.
  local_rf                  every client trains a forest alone; mean and worst client (the local-only baseline)
  fed_rf                    one round: every client trains a forest on its own rows, the server averages the
                            clients' class probabilities, weighted by row count (no data leaves a client)
  fed_xgb_ens               the same with one XGBoost model per client (close to Flower's bagging strategy run
                            for one round)

Writes results/fed5/trees_<protocol>_f<fold>[_s<seed>]<tags>.json; tags '_xNumber' (Number excluded) and '_d6'
(DATA-6 inputs). The first run (24 Nov, D12's table) is trees_A_f0.json: stand-in inputs with Number.

    python -m experiments.fed5_trees --protocol A --fold 0 --seed 0 --threads 2
    python -m experiments.fed5_trees --summary        # D12's table over all folds and seeds -> results/fed5/summary_xNumber_d6.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score

from experiments.fed3_partitions import GAP, REPORT, label_ranges_from_report
from experiments.fed6_zero_attacker import (EXCLUDE, exclude_tag, input_features, load_block, parse_exclude,
                                            prepare_inputs, splits)
from fqml.data.folds import build_time_blocked, load_manifest, manifest_path

ROOT = Path(__file__).resolve().parents[1]


def full_proba(model, X, n_classes):
    """predict_proba over all classes, also when a client's model saw only some of them."""
    p = np.zeros((len(X), n_classes))
    p[:, model.classes_ if hasattr(model, "classes_") else np.arange(n_classes)] = model.predict_proba(X)
    return p


THREADS = -1                               # n_jobs of every forest and booster; --threads sets it (Slurm: its CPUs)


def rf(seed):
    return RandomForestClassifier(n_estimators=100, n_jobs=THREADS, random_state=seed,
                                  class_weight="balanced_subsample")


class Xgb:
    """XGBoost on a client that may hold only some classes: labels re-indexed to 0..k-1, mapped back."""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        from xgboost import XGBClassifier
        self.classes_ = np.unique(y)
        if len(self.classes_) == 1:
            return self
        idx = np.searchsorted(self.classes_, y)
        self.m = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist",
                               n_jobs=THREADS, random_state=self.seed)
        self.m.fit(X, idx)
        return self

    def predict_proba(self, X):
        if len(self.classes_) == 1:
            return np.ones((len(X), 1))
        return self.m.predict_proba(X)


def score(y, proba, families):
    pred = proba.argmax(axis=1)
    rec = recall_score(y, pred, labels=range(len(families)), average=None, zero_division=0)
    return {"macro_f1": float(f1_score(y, pred, average="macro")), "recall": dict(zip(families, map(float, rec)))}


def summarize(tag="_xNumber_d6", folder=None):
    """D12's table over folds and seeds: mean ± sd of 8-class macro-F1 per protocol and split, from the files
    trees_<P>_f<k>[_s<seed>]<tag>.json; plus, per family, the runs in which the ensembles' recall is 0."""
    import re
    folder = Path(folder or ROOT / "results/fed5")
    pat = re.compile(rf"trees_([AB])_f(\d)(?:_s(\d+))?{re.escape(tag)}\.json$")
    runs = {}
    for f in sorted(folder.glob(f"trees_*{tag}.json")):
        m = pat.search(f.name)
        if m:
            runs.setdefault(m.group(1), []).append(json.loads(f.read_text()))
    if not runs:
        raise SystemExit(f"no trees_*{tag}.json in {folder}")

    def ms(v):
        return f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0.0:.3f}"

    lines = [f"# FED-5 / D12: federated tree models over folds and seeds (`results/fed5/trees_*{tag}.json`)", "",
             "8-class macro-F1 on the validation block, mean ± sd over runs (folds × seeds); inputs: "
             + ", ".join(sorted({r.get("inputs", "?").split(" (")[0] for rs in runs.values() for r in rs})) + ".", ""]
    for p, rs in sorted(runs.items()):
        lines += [f"## Protocol {p} ({len(rs)} runs)", "",
                  "| Split | Central XGBoost | Central RF | Fed XGBoost ensemble | Fed RF ensemble | Local-only RF, mean "
                  "client | Local-only RF, worst client | Fed RF − local mean: runs higher |", "|---|---|---|---|---|---|---|---|"]
        cx = [r["central"]["central_xgb"]["macro_f1"] for r in rs]
        cr = [r["central"]["central_rf"]["macro_f1"] for r in rs]
        zero = {}
        for split in ("iid", "sites", "sitesfam"):
            ss = [r["splits"][split] for r in rs if split in r["splits"]]
            if not ss:
                continue
            fx = [s["fed_xgb_ens"]["macro_f1"] for s in ss]
            fr = [s["fed_rf"]["macro_f1"] for s in ss]
            lm = [s["local_rf"]["macro_f1_mean"] for s in ss]
            lw = [s["local_rf"]["macro_f1_min"] for s in ss]
            up = sum(a - b > 0.01 for a, b in zip(fr, lm))
            lines.append(f"| {split} | {ms(cx)} | {ms(cr)} | {ms(fx)} | {ms(fr)} | {ms(lm)} | {ms(lw)} | {up}/{len(ss)} |")
            for kind in ("fed_xgb_ens", "fed_rf"):
                for fam in rs[0]["families"]:
                    n0 = sum(s[kind]["recall"][fam] == 0.0 for s in ss)
                    if n0:
                        zero.setdefault((split, fam), {})[kind] = n0
        lines.append("")
        if zero:
            lines += [f"Families with recall exactly 0 under an ensemble (not one row caught), runs out of {len(rs)}:", ""]
            lines += [f"- {split}, {fam}: XGBoost ensemble {d.get('fed_xgb_ens', 0)}, RF ensemble {d.get('fed_rf', 0)}"
                      for (split, fam), d in sorted(zero.items())]
            lines.append("")
    return "\n".join(lines)


def main():
    import sys
    if "--summary" in sys.argv:                   # python -m experiments.fed5_trees --summary [--tag _xNumber_d6]
        tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "_xNumber_d6"
        text = summarize(tag)
        dest = ROOT / f"results/fed5/summary{tag}.md"
        dest.write_text(text + "\n")
        print(text + f"\nwrote {dest.relative_to(ROOT)}")
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--protocol", default="A")
    ap.add_argument("--cap", type=int, default=5000)
    ap.add_argument("--val-cap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", default="iid,sites,sitesfam")
    ap.add_argument("--exclude", default=",".join(EXCLUDE), help="features never used as inputs (IAT always)")
    ap.add_argument("--features", default="auto", help="auto (DATA-6 when present, else stand-in), stand-in, data6")
    ap.add_argument("--threads", type=int, default=-1, help="threads per forest / booster (-1: all cores)")
    a = ap.parse_args()
    global THREADS
    THREADS = a.threads
    exclude = parse_exclude(a.exclude)
    t0 = time.perf_counter()
    report = json.loads(REPORT.read_text())
    families = report["families"]
    C = len(families)
    feats = input_features(report, exclude)                          # D9 and its Number addition
    ranges = label_ranges_from_report(report)
    path = manifest_path("ciciot2023", a.protocol)
    m = load_manifest(path) if path.exists() else build_time_blocked(ranges, dataset="ciciot2023", n_folds=5, gap=GAP)
    print(f"[data] reading protocol {a.protocol} fold {a.fold} ...", flush=True)
    Ftr, native, ytr = load_block(m, a.fold, "train", ranges, a.cap, feats)
    Fva, _, yva = load_block(m, a.fold, "val", ranges, a.val_cap, feats)
    names, transform, source = prepare_inputs(m, a.fold, ranges, report, feats, exclude, Ftr, ytr,
                                              protocol=a.protocol, source=a.features)
    Xtr, Xva = transform(Ftr), transform(Fva)
    print(f"[data] train {len(ytr):,}, validation {len(yva):,}; features {names} [{source}] "
          f"({time.perf_counter() - t0:.0f}s)", flush=True)

    out = {"task": "FED-5 / D12 evidence", "protocol": a.protocol, "fold": a.fold, "cap": a.cap, "seed": a.seed,
           "families": families, "features": list(names), "inputs": source, "exclude": list(exclude),
           "central": {}, "splits": {}}

    def show(name, s):
        print(f"  {name:22s} macro-F1 {s['macro_f1']:.3f} | " +
              " ".join(f"{f[:5]} {r:.2f}" for f, r in s["recall"].items()), flush=True)

    print("\n[central] pooled training (ceiling)", flush=True)
    for name, model in (("central_xgb", Xgb(a.seed)), ("central_rf", rf(a.seed))):
        t1 = time.perf_counter()
        model.fit(Xtr, ytr)
        s = score(yva, full_proba(model, Xva, C), families)
        s["seconds"] = time.perf_counter() - t1
        out["central"][name] = s
        show(name, s)

    parts_by = splits(native, ytr, a.seed)
    for split in a.splits.split(","):
        parts = parts_by[split]
        sizes = np.array([len(p) for p in parts], dtype=float)
        print(f"\n[{split}] {len(parts)} clients", flush=True)
        res = {}
        for kind, make in (("rf", rf), ("xgb", Xgb)):
            t1 = time.perf_counter()
            probas = []
            for k, p in enumerate(parts):
                probas.append(full_proba(make(a.seed + k).fit(Xtr[p], ytr[p]), Xva, C))
                print(f"    {kind} client {k + 1}/{len(parts)}", end="\r", flush=True)
            fed = np.tensordot(sizes / sizes.sum(), np.stack(probas), axes=1)
            res[f"fed_{kind}" if kind == "rf" else "fed_xgb_ens"] = s = score(yva, fed, families)
            s["seconds"] = time.perf_counter() - t1
            show(f"fed_{kind}" if kind == "rf" else "fed_xgb_ens", s)
            if kind == "rf":
                loc = [score(yva, pr, families)["macro_f1"] for pr in probas]
                res["local_rf"] = {"macro_f1_mean": float(np.mean(loc)), "macro_f1_min": float(np.min(loc)),
                                   "macro_f1_max": float(np.max(loc))}
                print(f"  {'local_rf':22s} macro-F1 mean {np.mean(loc):.3f}  worst {np.min(loc):.3f}  "
                      f"best {np.max(loc):.3f}", flush=True)
        out["splits"][split] = res

    tag = (f"_s{a.seed}" if a.seed else "") + exclude_tag(exclude) + ("_d6" if source.startswith("DATA-6") else "")
    dest = ROOT / f"results/fed5/trees_{a.protocol}_f{a.fold}{tag}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest.relative_to(ROOT)}  (total {time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
