"""Twins inside CICIoMT2024's site split (FED-8, protocol S). Read-only on the data. Owner: Kareem.

How many test and validation rows of data/folds/ciciomt2024_S.json are identical to a training row, per attack type.
Identity is E0's twin key on the 35 input features (no IAT, no Number): fqml.exp.e0.row_keys.

    python scripts/data/site_split_twins.py --cache-dir CACHE     # from the repository root, in the project image

Writes results/data/ciciomt2024_S_twins.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def counts(keys, manifest, ranges) -> dict:
    """{type or "all": {"test_rows", "test_twins", "val_rows", "val_twins"}} against the fold's training rows."""
    from fqml.data.folds import fold_rows
    train = np.unique(np.asarray(keys[fold_rows(manifest, 0, "train")]))
    out = {lab: {} for lab in (*ranges, "all")}
    for role in ("test", "val"):
        rows = fold_rows(manifest, 0, role)
        twin = np.isin(np.asarray(keys[rows]), train)
        for lab, (a, b) in ranges.items():
            m = (rows >= a) & (rows < b)
            out[lab].update({f"{role}_rows": int(m.sum()), f"{role}_twins": int(twin[m].sum())})
        out["all"].update({f"{role}_rows": int(len(rows)), f"{role}_twins": int(twin.sum())})
    return out


def main():
    from fqml.data.folds import load_manifest
    from fqml.exp import e0
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", default=str(e0.CACHE_DIR))
    ap.add_argument("--out", type=Path, default=ROOT / "results/data/ciciomt2024_S_twins")
    a = ap.parse_args()
    data = e0.Data.load("ciciomt2024")
    res = counts(e0.row_keys(data, Path(a.cache_dir)), load_manifest(ROOT / "data/folds/ciciomt2024_S.json"),
                 data.label_ranges)
    meta = {"manifest": "data/folds/ciciomt2024_S.json", "n_features": len(data.input_features),
            "features": data.input_features, "data_sha256_recorded": data.identity()["sha256_recorded"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "types": res}, indent=1) + "\n")
    fam = {lab: data.report["per_label"][lab]["family"] for lab in data.label_ranges}
    pct = (lambda t, n: f"{t:,} ({100 * t / n:.2f}%)")
    lines = ["# CICIoMT2024 site split (protocol S): rows identical to a training row", "",
             f"Key: E0's twin key over the {len(data.input_features)} input features (no IAT, no Number).", "",
             "| Attack type | Family | Test rows | Test twins | Validation rows | Validation twins |", "|---|---|---|---|---|---|"]
    lines += [f"| {lab} | {fam.get(lab, '')} | {r['test_rows']:,} | {pct(r['test_twins'], r['test_rows'])} | "
              f"{r['val_rows']:,} | {pct(r['val_twins'], r['val_rows'])} |" for lab, r in res.items()]
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
