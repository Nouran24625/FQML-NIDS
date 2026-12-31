"""DATA-9: do the 35 input features mean the same thing in CICIoT2023 and CICIoMT2024? Read-only on the data.

Same names do not prove the same computation (D16). The check uses the 13 types that match by name (D16: benign and 12
attack types). A feature PASSES if it meets all four limits in LIMITS:

  type_ks     KS distance between the two datasets' values of the same type, median over the 13 types
  benign_ks   the same distance on benign rows alone (the false alarms come from benign rows)
  benign_out  share of CICIoMT2024 benign rows outside the 1st-99th percentile of CICIoT2023 benign rows
  drop        a tree with at most 8 leaves on this feature alone, trained on CICIoT2023: mean recall over the five shared families on
              held-out CICIoT2023 rows minus the same on CICIoMT2024 rows, averaged over the folds of protocol A

Otherwise it FAILS; it is NOT INFORMATIVE if the tree is close to guessing inside CICIoT2023 and nothing else fails, and
UNDECIDED if a matched type has no rows on one side. Every measure uses the same number of rows of a type from both
datasets, so a different mix of attacks cannot look like a feature that changed.

NORMAL DIFFERENCE. The same four measures are taken between two parts of CICIoT2023: the first against the last time block
for the first three, and the test against the validation block of every fold for the tree. They show how much difference
is normal without changing the dataset. They are reported and decide nothing.

TWO-LAB RUN (FED-8). Its inputs are the eight of protocol A fold 0. It is comparable only if all eight count as passed:
PASS, or NOT INFORMATIVE (which means that the first three limits are met). FAIL and UNDECIDED do not count. A feature that
does not count is not swapped for another one; the run is then reported as "not comparable".

The limits and their reasons are in docs/specs/DATA-9.md and PREREG_E0 section 7 (31 Dec 2026). They count only once all
four members have approved them, before a result is read: main() refuses to run without --limits-approved.

    python scripts/data/feature_stability.py --limits-approved "PR number"     # from the repository root, project image

Needs both cleaned parquet files, both cleaning reports, data/folds/ciciot2023_A.json and results/preprocess/.
Writes results/data/feature_stability.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXCLUDE = ("IAT", "Number")
LIMITS = {"type_ks": 0.30, "benign_ks": 0.30, "benign_out": 0.05, "drop": 0.10}
MIN_WITHIN = 0.25                       # mean recall inside CICIoT2023; guessing among five families gives 0.20
KS_SENSITIVITY = (0.20, 0.40)           # reported beside the 0.30 limit; they decide nothing
EPS = 1e-9                              # a value equal to the limit meets it, whatever the float rounding
# D16: CICIoMT2024 type -> CICIoT2023 type, the 13 name matches
PAIRS = {
    "Benign": "BenignTraffic",
    "ARP_Spoofing": "MITM-ArpSpoofing",
    "Recon-OS_Scan": "Recon-OSScan", "Recon-Ping_Sweep": "Recon-PingSweep",
    "Recon-Port_Scan": "Recon-PortScan", "Recon-VulScan": "VulnerabilityScan",
    "TCP_IP-DDoS-ICMP": "DDoS-ICMP_Flood", "TCP_IP-DDoS-SYN": "DDoS-SYN_Flood",
    "TCP_IP-DDoS-TCP": "DDoS-TCP_Flood", "TCP_IP-DDoS-UDP": "DDoS-UDP_Flood",
    "TCP_IP-DoS-SYN": "DoS-SYN_Flood", "TCP_IP-DoS-TCP": "DoS-TCP_Flood", "TCP_IP-DoS-UDP": "DoS-UDP_Flood",
}

def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max distance of the empirical CDFs)."""
    a, b = np.sort(np.asarray(a, np.float64)), np.sort(np.asarray(b, np.float64))
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                        - np.searchsorted(b, grid, side="right") / len(b)).max())


def median_shift(a: np.ndarray, b: np.ndarray) -> float | None:
    """(median b - median a) / IQR of a. If the IQR is 0: 0 when the medians agree, None (no scale) when they do not."""
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    d = float(np.median(b) - med)
    iqr = float(q3 - q1)
    return d / iqr if iqr > 0 else (0.0 if d == 0 else None)


def outside_share(ref: np.ndarray, x: np.ndarray) -> float:
    """Share of `x` strictly outside the 1st-99th percentile of `ref`."""
    lo, hi = np.percentile(np.asarray(ref, np.float64), [1, 99])
    x = np.asarray(x, np.float64)
    return float(np.mean((x < lo) | (x > hi)))


def mean_recall(y, pred) -> float:
    """Recall averaged over the families in `y`. Unlike macro-F1 it does not depend on how many rows a family has."""
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def one_feature_model(x_fit, y_fit, x_within, y_within, x_across, y_across, seed: int = 0,
                      other=None) -> dict:
    """Tree with at most 8 leaves on one feature (a depth limit of 3 can lose one of five families, because the tree may
    split off one family at a time); mean recall within CICIoT2023 and across to CICIoMT2024."""
    from sklearn.tree import DecisionTreeClassifier

    def col(x):
        return np.asarray(x, np.float32).reshape(-1, 1)
    tree = DecisionTreeClassifier(max_leaf_nodes=8, class_weight="balanced", random_state=seed)
    tree.fit(col(x_fit), y_fit)
    within = mean_recall(y_within, tree.predict(col(x_within)))
    across = mean_recall(y_across, tree.predict(col(x_across)))
    out = {"within": within, "across": across, "drop": within - across}
    if other is not None:                                         # another held-out block of CICIoT2023
        out["normal_drop"] = abs(within - mean_recall(other[1], tree.predict(col(other[0]))))
    return out


def even(n: int, k: int) -> np.ndarray:
    """k positions spread evenly over 0..n-1 (all of them if n <= k)."""
    return np.arange(n) if n <= k else np.linspace(0, n - 1, k).round().astype(np.int64)


def same_rows(*parts) -> tuple:
    """The arrays cut to the row count of the shortest one, evenly spread."""
    n = min(len(p) for p in parts)
    return tuple(p[even(len(p), n)] for p in parts)


def fold_sets(a_fit: dict, a_test: dict, a_val: dict, b: dict) -> dict:
    """One fold's rows for the one-feature models. Each argument: {CICIoMT2024 type: (rows, features) array}.
    The three scoring sets get the same number of rows of every type."""
    fam = family_of()
    types = [t for t in a_fit if len(a_fit[t]) and len(a_test[t]) and len(a_val[t]) and len(b[t])]
    n = {t: min(len(a_test[t]), len(a_val[t]), len(b[t])) for t in types}

    def stack(parts):
        return np.vstack([p for _, p in parts]), np.concatenate([np.repeat(fam[t], len(p)) for t, p in parts])
    return {"fit": stack([(t, a_fit[t]) for t in types]),
            "within": stack([(t, a_test[t][even(len(a_test[t]), n[t])]) for t in types]),
            "other": stack([(t, a_val[t][even(len(a_val[t]), n[t])]) for t in types]),
            "across": stack([(t, b[t][even(len(b[t]), n[t])]) for t in types])}


def family_of() -> dict:
    """CICIoMT2024 type -> shared family."""
    def f(t):
        return next((v for k, v in (("Benign", "Benign"), ("ARP", "Spoofing"), ("Recon", "Recon"), ("TCP_IP-DDoS", "DDoS"),
                                    ("TCP_IP-DoS", "DoS")) if t.startswith(k)))
    return {t: f(t) for t in PAIRS}


def verdict(m: dict, limits: dict = LIMITS) -> tuple[str, list]:
    """(result, limits missed) of one feature's measures."""
    if m["missing_types"]:
        return "undecided", []
    informative = m["within"] >= MIN_WITHIN
    missed = [k for k, lim in limits.items() if m[k] > lim + EPS and (k != "drop" or informative)]
    return ("fail" if missed else "pass" if informative else "not informative"), missed


def stability_table(a_all: dict, a_blocks: dict, b_all: dict, folds: list, features: list, seed: int = 0) -> dict:
    """{feature: measures and result}. `a_all` / `b_all`: {CICIoMT2024 type: (rows, features) sample} of CICIoT2023 and
    CICIoMT2024. `a_blocks`: {type: (first block, last block)} of CICIoT2023, for the normal difference. `folds`: list
    of (train, test, validation) of CICIoT2023, each {type: array}."""
    missing = [t for t in PAIRS if not len(a_all[t]) or not len(b_all[t])
               or any(not len(part[t]) for fold in folds for part in fold)]
    sets = [] if missing else [fold_sets(*fold, b_all) for fold in folds]
    pairs = {t: same_rows(a_all[t], b_all[t]) for t in PAIRS if t not in missing}
    blocks = {} if missing else {t: _block_pair(a_blocks[t], len(pairs[t][0])) for t in PAIRS}
    out = {}
    for j, f in enumerate(features):
        shift = {t: _shift(a[:, j], b[:, j]) for t, (a, b) in pairs.items()}
        m = {"missing_types": missing, "shift": shift}
        if not missing:
            runs = [one_feature_model(s["fit"][0][:, j], s["fit"][1], s["within"][0][:, j], s["within"][1],
                                      s["across"][0][:, j], s["across"][1], seed, (s["other"][0][:, j], s["other"][1]))
                    for s in sets]
            worst = worst_attack({t: v["ks"] for t, v in shift.items()})
            m.update(type_ks=float(np.median([v["ks"] for v in shift.values()])), benign_ks=shift["Benign"]["ks"],
                     benign_out=outside_share(*(x[:, j] for x in pairs["Benign"])),
                     **{k: float(np.mean([r[k] for r in runs])) for k in ("within", "across", "drop")},
                     drop_per_fold=[r["drop"] for r in runs], worst_attack=worst, worst_attack_ks=shift[worst]["ks"],
                     normal={**_normal(blocks, j), "drop": float(np.mean([r["normal_drop"] for r in runs]))})
        m["result"], m["missed"] = verdict(m)
        m["result_at_ks"] = {f"{k:.2f}": verdict(m, {**LIMITS, "type_ks": k, "benign_ks": k})[0] for k in KS_SENSITIVITY}
        out[f] = m
    return out


def worst_attack(ks: dict) -> str:
    """The attack type with the largest KS distance. Benign has its own limit, so it is left out here."""
    return max((t for t in ks if t != "Benign"), key=ks.get)


def _shift(a: np.ndarray, b: np.ndarray) -> dict:
    """One type's KS distance and median shift, from equally many rows of both datasets."""
    d = {"ks": ks_statistic(a, b), "median_shift_iqr": median_shift(a, b), "rows_each": len(a)}
    if d["median_shift_iqr"] is None:
        d["median_shift_note"] = "no scale: the medians differ and the IQR in CICIoT2023 is 0"
    return d


def _block_pair(blocks: tuple, n: int) -> tuple:
    """The first and the last block with equally many rows, at most n: the count used between the datasets."""
    n = min(n, *(len(x) for x in blocks))
    return tuple(x[even(len(x), n)] for x in blocks)


def _normal(a_blocks: dict, j: int) -> dict:
    """The first three measures between the first and the last time block of CICIoT2023, for feature j."""
    ks = {t: ks_statistic(a_blocks[t][0][:, j], a_blocks[t][1][:, j]) for t in PAIRS}
    first, last = a_blocks["Benign"]
    worst = worst_attack(ks)
    return {"type_ks": float(np.median(list(ks.values()))), "benign_ks": ks["Benign"],
            "benign_out": outside_share(first[:, j], last[:, j]), "worst_attack": worst, "worst_attack_ks": ks[worst]}


def two_lab(res: dict, inputs: list) -> tuple[str, list]:
    """FED-8: ("comparable" or "not comparable", the inputs that do not count as passed). None is swapped. "not informative" counts:
    verdict() gives it only when the first three limits are met."""
    bad = [f for f in inputs if res[f]["result"] not in ("pass", "not informative")]
    return ("not comparable" if bad else "comparable"), bad


def missing_types(res: dict) -> list:
    return sorted({t for v in res.values() for t in v["missing_types"]})


# ---- reading: chosen rows only, never the whole file -----------------------------------------------------------
def _by_type(df, rows: dict, cols: list) -> dict:
    pos = df["row_id"].to_numpy()
    x = df[cols].to_numpy(np.float32)
    return {t: x[np.searchsorted(pos, r)] for t, r in rows.items()}


def load(path_a: Path, path_b: Path, rep_a: dict, rep_b: dict, manifest: dict, cols: list, per_type: int):
    """The arrays stability_table() needs: at most `per_type` rows of a type in every sample, evenly spread in time."""
    from fqml.data.folds import fold_rows
    from fqml.data.rows import even_pick, read_rows

    def span(rep, t):
        d = rep["per_label"][t]
        return int(d["row_start"]), int(d["row_stop"])

    def inside(rows, t):
        lo, hi = span(rep_a, t)
        return even_pick(rows[np.searchsorted(rows, lo):np.searchsorted(rows, hi)], per_type)
    whole = {t: even_pick(np.arange(*span(rep_a, s)), per_type) for t, s in PAIRS.items()}
    blocks = {t: manifest["labels"][s]["blocks"] for t, s in PAIRS.items()}
    first, last = ({t: even_pick(np.arange(*blocks[t][i]), per_type) for t in PAIRS} for i in (0, -1))
    folds = []
    for k in range(manifest["n_folds"]):
        parts = []
        for role in ("train", "test", "val"):
            rows = np.sort(fold_rows(manifest, k, role))
            parts.append({t: inside(rows, s) for t, s in PAIRS.items()})
        folds.append(parts)
    want = np.unique(np.concatenate([r for d in (whole, first, last, *(p for f in folds for p in f)) for r in d.values()]))
    df = read_rows(path_a, want, cols)
    a_all, a0, a1 = (_by_type(df, d, cols) for d in (whole, first, last))
    a_folds = [tuple(_by_type(df, p, cols) for p in f) for f in folds]
    rows_b = {t: even_pick(np.arange(*span(rep_b, t)), per_type) for t in PAIRS}
    b_all = _by_type(read_rows(path_b, np.sort(np.concatenate(list(rows_b.values()))), cols), rows_b, cols)
    return a_all, {t: (a0[t], a1[t]) for t in PAIRS}, b_all, a_folds


def _md(res: dict, meta: dict) -> str:
    L = meta["limits"]
    lines = ["# DATA-9: do the input features carry over from CICIoT2023 to CICIoMT2024?", "",
             f"Limits approved in: {meta['approved']}. At most {meta['per_type']:,} rows per type and sample.", "",
             f"Limits: type KS <= {L['type_ks']:.2f}, benign KS <= {L['benign_ks']:.2f}, benign rows outside <= "
             f"{L['benign_out']:.0%}, drop <= {L['drop']:.2f}.", "",
             "| Feature | Result | Missed | Type KS (median) | Benign KS | Benign outside | Recall within | across | Drop "
             "| Worst attack type (KS) |", "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for f, m in res.items():
        if m["missing_types"]:
            lines.append(f"| {f} | undecided | | | | | | | | |")
        else:
            lines.append(f"| {f} | {m['result']} | {', '.join(m['missed'])} | {m['type_ks']:.3f} | {m['benign_ks']:.3f} | "
                         f"{m['benign_out']:.1%} | {m['within']:.3f} | {m['across']:.3f} | {m['drop']:+.3f} | "
                         f"{m['worst_attack']} ({m['worst_attack_ks']:.3f}) |")
    lines += ["", "## Normal difference: the same measures between two parts of CICIoT2023 (decides nothing)", "",
              "| Feature | Type KS (median) | Benign KS | Benign outside | Recall difference | Worst attack type (KS) |",
              "|---|---:|---:|---:|---:|---|"]
    for f, m in res.items():
        if not m["missing_types"]:
            v = m["normal"]
            lines.append(f"| {f} | {v['type_ks']:.3f} | {v['benign_ks']:.3f} | {v['benign_out']:.1%} | {v['drop']:.3f} | "
                         f"{v['worst_attack']} ({v['worst_attack_ks']:.3f}) |")
    names = ("pass", "fail", "not informative", "undecided")
    at = [("0.30 (decides)", [m["result"] for m in res.values()])]
    at += [(k, [m["result_at_ks"][k] for m in res.values()]) for k in (f"{x:.2f}" for x in KS_SENSITIVITY)]
    lines += ["", "| KS limit | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    lines += [f"| {k} | " + " | ".join(str(r.count(n)) for n in names) + " |" for k, r in at]
    if meta.get("top8"):
        lines += ["", "| Protocol A fold | Of its 8 inputs, pass | Not passing |", "|---|---:|---|"]
        for k, top in meta["top8"].items():
            bad = [f for f in top if res[f]["result"] != "pass"]
            lines.append(f"| {k} | {len(top) - len(bad)} | {', '.join(bad)} |")
        result, bad = two_lab(res, meta["top8"][0])
        lines += ["", f"**Two-lab run (FED-8), inputs of fold 0:** {result}." + (f" Not passed: {', '.join(bad)}." if bad
                                                                               else "")]
    miss = missing_types(res)
    if miss:
        lines += ["", "Types without rows on one side: " + ", ".join(miss) + "."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ciciot2023", type=Path, default=ROOT / "data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet")
    ap.add_argument("--ciciomt2024", type=Path, default=ROOT / "data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet")
    ap.add_argument("--per-type", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limits-approved", metavar="PR", help="the pull request in which all four members approved LIMITS")
    ap.add_argument("--out", type=Path, default=ROOT / "results/data/feature_stability")
    a = ap.parse_args(argv)
    if not a.limits_approved:
        raise SystemExit("LIMITS must be approved by all four members before the first run: --limits-approved <PR>")
    from fqml.data.folds import load_manifest
    r_a = json.loads((ROOT / "results/data_reports/ciciot2023_clean_v1.json").read_text())
    r_b = json.loads((ROOT / "results/data_reports/ciciomt2024_clean_v1.json").read_text())
    cols = [f for f in r_a["features"] if f not in EXCLUDE]
    if [f for f in r_b["features"] if f not in EXCLUDE] != cols:
        raise SystemExit("the two cleaning reports do not list the same input features in the same order")
    manifest = load_manifest(ROOT / "data/folds/ciciot2023_A.json")
    top8 = {k: json.loads((ROOT / f"results/preprocess/ciciot2023_A_f{k}.json").read_text())["top8"]
            for k in range(manifest["n_folds"])}
    res = stability_table(*load(a.ciciot2023, a.ciciomt2024, r_a, r_b, manifest, cols, a.per_type), cols, a.seed)
    meta = {"approved": a.limits_approved, "limits": LIMITS, "min_within": MIN_WITHIN, "per_type": a.per_type,
            "seed": a.seed, "features": cols, "pairs": PAIRS, "top8": top8, "two_lab": two_lab(res, top8[0])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "features": res}, indent=1, allow_nan=False))
    a.out.with_suffix(".md").write_text(_md(res, meta))
    print(f"wrote {a.out.with_suffix('.json')} and .md")
    if missing_types(res):
        raise SystemExit("incomplete comparison, no feature decided. No rows for: " + ", ".join(missing_types(res)))


if __name__ == "__main__":
    main()
