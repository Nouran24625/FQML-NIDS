"""DATA-9 (DRAFT): do the 35 input features carry over from CICIoT2023 to CICIoMT2024? Read-only on the data.

Same names do not prove the same computation (D16). For each of the 35 input features this script measures,
on the 13 types that match by name (D16 table: Benign and 12 attack types). A pair is measured only when both
datasets have rows of both types in the sample. A missing pair is never skipped silently: each feature carries
`pairs_measured` / `pairs_total`, a `missing_pairs` list and an `incomplete` flag (also a coverage column in the .md
table), and main() exits non-zero if any pair is missing unless `--allow-missing` is given:

  shift     per matched type pair: KS statistic between the two datasets' values (0 = same distribution, 1 = disjoint)
            and the difference of the medians in units of the CICIoT2023 inter-quartile range
  one-feature model   a depth-3 decision tree on that feature alone, trained on CICIoT2023 rows of the five shared
            families, scored (macro-F1 over those five families) on held-out CICIoT2023 rows and on CICIoMT2024 rows.
            `drop` = within - across. A feature that works inside CICIoT2023 and collapses on CICIoMT2024 does not
            carry over.

DRAFT, not the audit: the decision thresholds (what counts as "carries over") are NOT set here. They are the
team's, to be written down before the results are read (as for the D9 shortcut rule). This draft also holds out
a seeded random half of the CICIoT2023 sample; the real run uses protocol A's fold manifests.

    python scripts/data/feature_stability.py --per-type 20000        # from the repository root, in the project image

Needs both cleaned parquet files and both cleaning reports (CICIoT2023 file via the read-only link, DATA-8b spec
section 6). Writes results/data/feature_stability_draft.json and .md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXCLUDE = ("IAT", "Number")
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
SHARED_FAMILIES = ("Benign", "DDoS", "DoS", "Recon", "Spoofing")


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (max distance of the empirical CDFs)."""
    a, b = np.sort(np.asarray(a, np.float64)), np.sort(np.asarray(b, np.float64))
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                        - np.searchsorted(b, grid, side="right") / len(b)).max())


def median_shift(a: np.ndarray, b: np.ndarray) -> float:
    """(median b - median a) / IQR of a; 0 when a is constant and the medians agree, inf when they do not."""
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    d = float(np.median(b) - med)
    iqr = float(q3 - q1)
    return d / iqr if iqr > 0 else (0.0 if d == 0 else float("inf") * np.sign(d))


def one_feature_model(x_fit, y_fit, x_within, y_within, x_across, y_across, seed: int = 0) -> dict:
    """Depth-3 tree on one feature; macro-F1 over the classes with true rows, within and across datasets."""
    from sklearn.metrics import f1_score
    from sklearn.tree import DecisionTreeClassifier
    tree = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=seed)
    tree.fit(np.asarray(x_fit, np.float32).reshape(-1, 1), y_fit)

    def score(x, y):
        pred = tree.predict(np.asarray(x, np.float32).reshape(-1, 1))
        return float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))
    within, across = score(x_within, y_within), score(x_across, y_across)
    return {"within": within, "across": across, "drop": within - across}


def stability_table(xa, type_a, fam_a, xb, type_b, fam_b, features, pairs=PAIRS, seed: int = 0) -> dict:
    """xa / xb: (rows, features) arrays of CICIoT2023 and CICIoMT2024 samples; type_* / fam_*: per-row type and
    family names. Returns {feature: {"shift": {ciciomt_type: {ks, median_shift}}, "model": {...},
    "pairs_measured": n, "pairs_total": N, "missing_pairs": [...], "incomplete": bool}}."""
    rng = np.random.default_rng(seed)
    shared_a = np.isin(fam_a, SHARED_FAMILIES)
    shared_b = np.isin(fam_b, SHARED_FAMILIES)
    half = rng.random(len(xa)) < 0.5                              # DRAFT: the real run uses the fold manifests
    fit, held = shared_a & half, shared_a & ~half
    out = {}
    for j, f in enumerate(features):
        shift, missing = {}, []
        for tb, ta in pairs.items():
            a, b = xa[type_a == ta, j], xb[type_b == tb, j]
            if len(a) and len(b):
                shift[tb] = {"ks": ks_statistic(a, b), "median_shift_iqr": median_shift(a, b),
                             "rows_a": int(len(a)), "rows_b": int(len(b))}
            else:                                                 # missing pair: recorded, not dropped silently
                missing.append(tb)
        model = one_feature_model(xa[fit, j], fam_a[fit], xa[held, j], fam_a[held], xb[shared_b, j], fam_b[shared_b], seed)
        out[f] = {"shift": shift, "model": model, "pairs_measured": len(shift), "pairs_total": len(pairs),
                  "missing_pairs": missing, "incomplete": bool(missing)}
    return out


def missing_pairs(res: dict) -> list:
    """CICIoMT2024 types whose pair had no rows in one of the two samples (the same for every feature)."""
    return sorted({t for v in res.values() for t in v["missing_pairs"]})


# ---- reading: a seeded sample per attack type, never the whole file -------------------------------------------
def sample_rows(parquet: Path, report: dict, columns: list[str], per_type: int, seed: int):
    """Up to `per_type` rows of every attack type (seeded), in row_id order. Returns (X, type names, family names)."""
    from fqml.data.quality import ParquetSource
    rng = np.random.default_rng(seed)
    idx, types, fams = [], [], []
    for t, d in report["per_label"].items():
        n = int(d["row_stop"]) - int(d["row_start"])
        if n <= 0:
            continue
        pick = np.sort(rng.choice(n, size=min(per_type, n), replace=False)) + int(d["row_start"])
        idx.append(pick), types.extend([t] * len(pick)), fams.extend([d["family"]] * len(pick))
    idx = np.concatenate(idx)
    order = np.argsort(idx, kind="stable")
    idx, types, fams = idx[order], np.asarray(types)[order], np.asarray(fams)[order]
    src, off, k, parts = ParquetSource(parquet), 0, 0, []
    for b in src.batches(columns):
        m = len(b[columns[0]])
        take = idx[(idx >= off) & (idx < off + m)] - off
        if len(take):
            parts.append(np.column_stack([np.asarray(b[c], np.float32)[take] for c in columns]))
        off += m
    return np.vstack(parts), types, fams


def _md(res: dict, meta: dict) -> str:
    lines = ["# DATA-9 draft: feature stability, CICIoT2023 -> CICIoMT2024", "",
             f"Sample: up to {meta['per_type']:,} rows per attack type, seed {meta['seed']}. DRAFT: no thresholds set; "
             "the team fixes them before the results are read.", "",
             "| Feature | one-feature macro-F1 within | across | drop | max KS (matched types) | mean KS | coverage |",
             "|---|---|---|---|---|---|---|"]
    for f, v in res.items():
        ks = [s["ks"] for s in v["shift"].values()]
        m = v["model"]
        mx, mean = (f"{max(ks):.3f}", f"{np.mean(ks):.3f}") if ks else ("n/a", "n/a")   # no pair at all
        lines.append(f"| {f} | {m['within']:.3f} | {m['across']:.3f} | {m['drop']:+.3f} | {mx} | {mean} | {v['pairs_measured']}/{v['pairs_total']}{' incomplete' if v['incomplete'] else ''} |")
    miss = missing_pairs(res)
    if miss:
        lines += ["", "Pairs not measured (no rows of this type in one of the two samples): " + ", ".join(miss) + "."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ciciot2023", type=Path, default=ROOT / "data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet")
    ap.add_argument("--ciciomt2024", type=Path, default=ROOT / "data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet")
    ap.add_argument("--per-type", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true",
                    help="write the output and exit 0 even when a matched pair has no rows (flagged `incomplete`)")
    ap.add_argument("--out", type=Path, default=ROOT / "results/data/feature_stability_draft")
    a = ap.parse_args()
    r_a = json.loads((ROOT / "results/data_reports/ciciot2023_clean_v1.json").read_text())
    r_b = json.loads((ROOT / "results/data_reports/ciciomt2024_clean_v1.json").read_text())
    cols = [f for f in r_a["features"] if f not in EXCLUDE]
    if [f for f in r_b["features"] if f not in EXCLUDE] != cols:
        raise SystemExit("the two cleaning reports do not list the same input features in the same order")
    xa, ta, fa = sample_rows(a.ciciot2023, r_a, cols, a.per_type, a.seed)
    xb, tb, fb = sample_rows(a.ciciomt2024, r_b, cols, a.per_type, a.seed)
    res = stability_table(xa, ta, fa, xb, tb, fb, cols, seed=a.seed)
    miss = missing_pairs(res)
    if miss:
        print("WARNING: pairs not measured (missing rows):", ", ".join(miss))
    meta = {"per_type": a.per_type, "seed": a.seed, "features": cols, "pairs": PAIRS, "missing_pairs": miss}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "features": res}, indent=1, allow_nan=True))
    a.out.with_suffix(".md").write_text(_md(res, meta))
    print(f"wrote {a.out.with_suffix('.json')} and .md")
    if miss and not a.allow_missing:
        raise SystemExit(f"incomplete comparison: {len(miss)} matched pair(s) missing; use --allow-missing to accept")


if __name__ == "__main__":
    main()
