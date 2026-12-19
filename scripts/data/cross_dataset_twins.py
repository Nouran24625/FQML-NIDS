"""Cross-dataset twins for protocol C (DATA-8b spec section 6, "cross-dataset twins"). Read-only on the data.

For each protocol A fold k, how many CICIoMT2024 rows are identical to a CICIoT2023 training row of fold k, per
family. Identity is E0's twin key (PREREG_E0 section 2): `fqml.data.quality.feature_set_keys` (the cleaner's
`row_hash` over float32 values) on the 35 input features (no IAT, no Number), in CICIoT2023's order on both
datasets. Not `dup_group`, which covers 37 features.

    python scripts/data/cross_dataset_twins.py            # from the repository root, in the project image
    python scripts/data/cross_dataset_twins.py --ciciot2023 PATH_TO_PARQUET   # a read-only link, see spec section 6

Needs data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet (the git-ignored hard link, spec section 6) and
data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet, plus both cleaning reports and data/folds/ciciot2023_A.json.
Writes results/data/ciciomt2024_cross_dataset_twins.json and .md. Memory: one 64-bit key per row of both datasets
(about 375 MB for CICIoT2023). The CICIoT2023 file is only read; its SHA-256 is recorded before and after the run
and the script stops if they differ (spec section 6, rule 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXCLUDE = ("IAT", "Number")                      # D9 and its addition: the 35 input features remain
CIOT_PARQUET = ROOT / "data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet"
CIOMT_PARQUET = ROOT / "data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet"
CIOT_REPORT = ROOT / "results/data_reports/ciciot2023_clean_v1.json"
CIOMT_REPORT = ROOT / "results/data_reports/ciciomt2024_clean_v1.json"
MANIFEST = ROOT / "data/folds/ciciot2023_A.json"
OUT = ROOT / "results/data/ciciomt2024_cross_dataset_twins"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def family_ranges(report: dict) -> dict[str, list[tuple[int, int]]]:
    """family -> row ranges, from the cleaning report (every attack type is one contiguous row_id range)."""
    out: dict[str, list[tuple[int, int]]] = {}
    for d in report["per_label"].values():
        if d["rows_written"] > 0:
            out.setdefault(d["family"], []).append((int(d["row_start"]), int(d["row_stop"])))
    return out


def twin_counts(train_keys_by_fold: dict[int, np.ndarray], other_keys: np.ndarray,
                fam_ranges: dict[str, list[tuple[int, int]]]) -> dict:
    """Per fold and family: rows of `other_keys` whose key occurs among that fold's training keys.

    `train_keys_by_fold[k]` are the keys of the training rows of fold k; `fam_ranges` maps each family of the
    other dataset to its row ranges. Returns {fold: {family: {"rows", "twins", "share"}, "all": ...}}."""
    result = {}
    for k, tk in train_keys_by_fold.items():
        mask = np.isin(other_keys, np.unique(tk))
        per = {}
        for fam, ranges in fam_ranges.items():
            rows = sum(b - a for a, b in ranges)
            tw = int(sum(mask[a:b].sum() for a, b in ranges))
            per[fam] = {"rows": int(rows), "twins": tw, "share": (tw / rows) if rows else float("nan")}
        n, t = len(other_keys), int(mask.sum())
        per["all"] = {"rows": n, "twins": t, "share": t / n if n else float("nan")}
        result[int(k)] = per
    return result


def _md(res: dict, meta: dict) -> str:
    folds = sorted(res)
    fams = list(res[folds[0]])
    lines = ["# CICIoMT2024 rows identical to a CICIoT2023 training row (protocol A folds)", "",
             f"Key: E0's twin key over the {meta['n_features']} input features (no IAT, no Number), "
             "`fqml.data.quality.feature_set_keys`. Share = CICIoMT2024 rows with a twin / rows of the family.", "",
             "| Family | Rows | " + " | ".join(f"fold {k}" for k in folds) + " |",
             "|---|---|" + "---|" * len(folds)]
    for f in fams:
        cells = " | ".join(f"{res[k][f]['twins']:,} ({100 * res[k][f]['share']:.2f}%)" for k in folds)
        lines.append(f"| {f} | {res[folds[0]][f]['rows']:,} | {cells} |")
    lines += ["", f"CICIoT2023 file SHA-256 before and after the run: `{meta['sha256_before']}` (equal).", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ciciot2023", type=Path, default=CIOT_PARQUET)
    ap.add_argument("--ciciomt2024", type=Path, default=CIOMT_PARQUET)
    ap.add_argument("--out", type=Path, default=OUT, help="output path without extension")
    a = ap.parse_args()

    from fqml.data.folds import fold_rows, load_manifest
    from fqml.data.quality import ParquetSource, feature_set_keys

    r_t, r_m = json.loads(CIOT_REPORT.read_text()), json.loads(CIOMT_REPORT.read_text())
    cols = [f for f in r_t["features"] if f not in EXCLUDE]
    if len(cols) != 35:
        raise SystemExit(f"expected 35 input features, got {len(cols)}")
    if [f for f in r_m["features"] if f not in EXCLUDE] != cols:
        raise SystemExit("the two cleaning reports do not list the same input features in the same order")

    before = sha256(a.ciciot2023)
    manifest = load_manifest(MANIFEST)
    nfold = len(manifest["folds"]) if "folds" in manifest else 5

    def keys(path, n):
        src = ParquetSource(path)
        if src.n_rows != n:
            raise SystemExit(f"{path} has {src.n_rows:,} rows, its report says {n:,}")
        return feature_set_keys(src, SimpleNamespace(n=n), cols, print)

    print("CICIoT2023 keys")
    k_t = keys(a.ciciot2023, int(r_t["totals"]["rows_written"]))
    print("CICIoMT2024 keys")
    k_m = keys(a.ciciomt2024, int(r_m["totals"]["rows_written"]))
    res = twin_counts({k: k_t[fold_rows(manifest, k, "train")] for k in range(nfold)}, k_m, family_ranges(r_m))

    after = sha256(a.ciciot2023)
    if after != before:
        raise SystemExit(f"CICIoT2023 file changed during the run: {before} -> {after}")
    meta = {"n_features": len(cols), "features": cols, "sha256_before": before, "sha256_after": after,
            "manifest": str(MANIFEST.relative_to(ROOT)), "key": "fqml.data.quality.feature_set_keys (row_hash, float32)"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "folds": res}, indent=1, allow_nan=True))
    a.out.with_suffix(".md").write_text(_md(res, meta))
    print(f"wrote {a.out.with_suffix('.json')} and .md")


if __name__ == "__main__":
    main()
