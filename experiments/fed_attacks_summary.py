"""Tables of the FED-2 / FED-6 finals (experiments/fed_attacks_final.py). Owner: Kareem.

    python -m experiments.fed_attacks_summary results/fed_attacks --out results/fed_attacks/summary

Reads <dir>/runs/*.json and writes summary_runs.csv (one line per run, test block only) and summary.md:
  1. every setting: macro-F1, attack recall at 1% FPR, recall of Web and Mirai, share of their rows called Benign;
  2. what each aggregator costs with no attacker, against FedAvg;
  3. what each attack does, against no attacker with the same aggregator;
  4. under attack, each robust aggregator against FedAvg.
Differences are paired on fold and seed, with counts of runs higher / lower by more than the margin.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from experiments.fed_attacks_final import PRELIMINARY
from experiments.fed_final_summary import MARGIN, _get, _order, group, ms, paired, wins

AGGS = ("fedavg", "median", "trimmed_mean")
ATTACK_ORDER = ("none", "lf20", "cs20web", "cs20mirai")
SPLITS = ("iid", "dir0.5", "sites", "sitesfam")
MODELS = ("mlp_p3000", "mlp_p64", "vqc")
TARGETS = ("Web", "Mirai")


def record(d: dict) -> dict:
    s, p, t = d["setting"], d["params"], d["test"]
    r = {"model": s["model"], "protocol": s["protocol"], "split": s["split"], "attack": s["attack"],
         "aggregator": s["aggregator"], "fold": int(p["fold"]), "seed": int(p["seed"]), "run_id": d["run_id"],
         "lr": p["lr"], "n_malicious": len(d["attack"]["malicious"]), "labels_changed": d["attack"]["labels_changed"],
         "c8_f1": _get(t, "all", "c8", "macro_f1"), "no_twin_c8_f1": _get(t, "no_twin", "c8", "macro_f1"),
         "recall_1pct": _get(t, "all", "binary", "fpr_1pct", "attack_recall")}
    fams = t["families"]
    cm = np.asarray(_get(t, "all", "c8", "confusion"), float)
    for fam in fams:
        r[f"recall_{fam}"] = _get(t, "all", "c8", "per_class", fam, "recall")
    for fam in TARGETS:
        row = cm[fams.index(fam)]
        r[f"benign_{fam}"] = float(row[0] / row.sum()) if row.sum() > 0 else math.nan
    return r


def marks(records: list[dict]) -> list[str]:
    """What the result files say under "preliminary". A file without the field is from before it existed (24 Dec 2026)
    and is as internal as the others."""
    return sorted({m for m in (r.get("preliminary", PRELIMINARY) for r in records) if m})


def load(result_dir) -> list[dict]:
    out = []
    for f in sorted((Path(result_dir) / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        if d.get("status") == "done" and "attack" in d and not d.get("limits"):
            out.append({**record(d), "preliminary": d.get("preliminary", PRELIMINARY)})
    return out


def _cell(a, b, metric):
    d, n = paired(a, b, metric)
    return f"{np.mean(d):+.3f} ({wins(d)})" if n else "–"


def tables(records: list[dict], source: str) -> str:
    by = group(records, "model", "protocol", "split", "attack", "aggregator")
    out = [f"# Attacks and robust aggregators: summary of `{source}`", "",
           *[line for m in marks(records) for line in (f"**Preliminary: {m}.**", "")],
           f"{len(records)} runs, DATA-6 inputs, test block, thresholds from the validation block. Mean ± sd over folds "
           f"and seeds; n = runs. Differences are paired on fold and seed; higher / lower = by more than {MARGIN}. "
           "Under protocol B the test block's Web and Mirai rows are attack types no site trained on.", "",
           "## 1. Every setting", "",
           "| model | P | split | attack | aggregator | n | macro-F1 (8) | recall @1% FPR | Web recall | Web called Benign "
           "| Mirai recall | Mirai called Benign |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    settings = [(m, p, s) for m in _order([r["model"] for r in records], MODELS)
                for p in _order([r["protocol"] for r in records], ("A", "B"))
                for s in _order([r["split"] for r in records], SPLITS)]
    cols = ("c8_f1", "recall_1pct", "recall_Web", "benign_Web", "recall_Mirai", "benign_Mirai")
    for m, p, s in settings:
        for a in ATTACK_ORDER:
            for g in AGGS:
                rs = by.get((m, p, s, a, g))
                if rs:
                    out.append(f"| {m} | {p} | {s} | {a} | {g} | {len(rs)} | "
                               + " | ".join(ms([r[c] for r in rs]) for c in cols) + " |")
    out += ["", "## 2. Cost with no attacker (robust − FedAvg)", "",
            "| model | P | split | aggregator | n | macro-F1 | recall @1% FPR | Web recall | Mirai recall |",
            "|---|---|---|---|---|---|---|---|---|"]
    c2 = ("c8_f1", "recall_1pct", "recall_Web", "recall_Mirai")
    for m, p, s in settings:
        for g in AGGS[1:]:
            x, y = by.get((m, p, s, "none", g)), by.get((m, p, s, "none", "fedavg"))
            if x and y:
                out.append(f"| {m} | {p} | {s} | {g} | {paired(x, y, 'c8_f1')[1]} | "
                           + " | ".join(_cell(x, y, c) for c in c2) + " |")
    out += ["", "## 3. Effect of each attack (attacked − no attacker, same aggregator)", "",
            "| model | P | split | attack | aggregator | n | macro-F1 | recall @1% FPR | target recall |",
            "|---|---|---|---|---|---|---|---|---|"]
    target = {"cs20web": "recall_Web", "cs20mirai": "recall_Mirai"}
    for m, p, s in settings:
        for a in ATTACK_ORDER[1:]:
            for g in AGGS:
                x, y = by.get((m, p, s, a, g)), by.get((m, p, s, "none", g))
                if x and y:
                    out.append(f"| {m} | {p} | {s} | {a} | {g} | {paired(x, y, 'c8_f1')[1]} | {_cell(x, y, 'c8_f1')} | "
                               f"{_cell(x, y, 'recall_1pct')} | {_cell(x, y, target[a]) if a in target else ''} |")
    out += ["", "## 4. Defence under attack (robust − FedAvg, same attack)", "",
            "| model | P | split | attack | aggregator | n | macro-F1 | target recall |", "|---|---|---|---|---|---|---|---|"]
    for m, p, s in settings:
        for a in ATTACK_ORDER[1:]:
            for g in AGGS[1:]:
                x, y = by.get((m, p, s, a, g)), by.get((m, p, s, a, "fedavg"))
                if x and y:
                    out.append(f"| {m} | {p} | {s} | {a} | {g} | {paired(x, y, 'c8_f1')[1]} | {_cell(x, y, 'c8_f1')} | "
                               f"{_cell(x, y, target[a]) if a in target else ''} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir", nargs="?", default="results/fed_attacks")
    ap.add_argument("--out", default=None, help="default: <dir>/summary")
    a = ap.parse_args(argv)
    records = load(a.dir)
    if not records:
        raise SystemExit(f"no finished runs in {a.dir}/runs")
    out = Path(a.out or Path(a.dir) / "summary")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary_runs.csv", "w", newline="") as fh:
        columns = [c for c in records[0] if c != "preliminary"]                    # said once, at the top of summary.md
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    (out / "summary.md").write_text(tables(records, Path(a.dir).as_posix()), encoding="utf-8")
    print(f"{len(records)} runs -> {out / 'summary.md'}, {out / 'summary_runs.csv'}")


if __name__ == "__main__":
    main()
