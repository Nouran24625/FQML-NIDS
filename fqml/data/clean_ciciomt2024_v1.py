"""CICIoMT2024 cleaner v1 (task DATA-8b; spec docs/specs/DATA-8b.md). Owner: Ganna.

Same output columns as the CICIoT2023 cleaner v1 (INTERFACES 1.1), in the same order, plus two:
  is_attack   int8: 0 for Benign rows, 1 for every attack row (the 5 MQTT types included)
  cic_split   str: "train" or "test", the CIC folder the row came from

  input    data/raw/ciciomt2024/WiFI_and_MQTT/attacks/CSV/{train,test}/*.pcap.csv (DATA-8a): 72 files, no label
           column; the attack type, the part number and the CIC split come from the file name (spec section 2).
  order    attack types in label-map order (data/label_maps/ciciomt2024.yaml: `map`, then `outside`); inside a
           type the CIC test files first, then the CIC train files, each in part order (no number = 0); rows as
           they are in the file. NOTHING is shuffled. `row_id` is the position in this order (spec section 3).
  labels   the eight CICIoT2023 families with the CICIoT2023 indices (D16), so a CICIoT2023 model reads them
           directly. The 5 MQTT types are outside the eight: family "MQTT", y = -1 (spec Q1).
  features the 37 features of the CICIoT2023 v1 file, same names and order; the 8 extra CICIoMT2024 columns are
           dropped. Rows with NaN / +-inf are removed (counted per file); nothing else is removed.
  dups     marked, not deleted (D8): `dup_group` = the CICIoT2023 v1 row hash over the 37 float32 features, within
           CICIoMT2024; `conflict` 0 / 1 / 2 as in v1 (MQTT counts as its own family). `--conflicts keep`.
  sampling none: `sample_rate` = 1.0 for every row (protocol C tests on every row).

    python -m fqml.data.clean_ciciomt2024_v1 --check        # file -> type, part, split, order; no cleaning
    python -m fqml.data.clean_ciciomt2024_v1                # clean
    python -m fqml.data.checksums record interim/ciciomt2024_v1

Writes data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet (one row group per source file) and the report
results/data_reports/ciciomt2024_clean_v1.json (counts per step, per file and per attack type, row ranges).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fqml.data.clean_ciciot2023_v1 import (HASH_NAME, ParquetSink, _copies_within, _finite, _read, duplicate_stats,
                                           row_hash)

ROOT = Path(__file__).resolve().parents[2]
VERSION = "v1"
DATASET = "ciciomt2024"
RAW = ROOT / "data/raw/ciciomt2024/WiFI_and_MQTT/attacks/CSV"
OUT = ROOT / "data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet"
REPORT = ROOT / "results/data_reports/ciciomt2024_clean_v1.json"
CICIOT2023_REPORT = ROOT / "results/data_reports/ciciot2023_clean_v1.json"
LABEL_MAP = ROOT / "fqml/data/label_maps/ciciomt2024.yaml"
SPLITS = ("test", "train")                     # order inside a type: CIC test files first (spec section 3)

_NAME = re.compile(r"^(?P<label>.+?)(?P<part>\d*)_(?P<split>train|test)\.pcap\.csv$")


def parse_name(name: str) -> tuple[str, int, str]:
    """'TCP_IP-DDoS-ICMP3_train.pcap.csv' -> ('TCP_IP-DDoS-ICMP', 3, 'train'); no number -> part 0.
    Raises ValueError for a name that does not parse."""
    m = _NAME.match(name)
    if not m:
        raise ValueError(f"file name does not parse as <type><part>_<train|test>.pcap.csv: {name!r}")
    return m["label"], int(m["part"] or 0), m["split"]


def load_map(path: Path = LABEL_MAP) -> tuple[list[str], dict[str, str], dict[str, int]]:
    """(families, native type -> family, family -> y) for the eight families plus the `outside` types."""
    spec = yaml.safe_load(Path(path).read_text())
    families = list(spec["families"])
    mapping = dict(spec["map"])
    y_of = {f: i for i, f in enumerate(families)}
    out = spec.get("outside") or {}
    for native, fam in (out.get("map") or {}).items():
        if native in mapping:
            raise ValueError(f"{native} is both in `map` and in `outside`")
        mapping[native] = fam
        y_of[fam] = int(out["y"])
    unknown = sorted(set(mapping.values()) - set(y_of))
    if unknown or families[0] != "Benign":
        raise ValueError(f"bad label map: families {families}, unmapped {unknown}")
    return families, mapping, y_of


def list_files(raw: Path) -> list[Path]:
    return sorted(p for split in SPLITS for p in (Path(raw) / split).glob("*.pcap.csv")
                  if not p.name.startswith("._"))


def order_files(files: list[Path], mapping: dict[str, str]) -> list[Path]:
    """Label-map order, then CIC test before train, then part number, then name. Stops on an unknown type or a
    file whose folder disagrees with its name."""
    rank = {lab: i for i, lab in enumerate(mapping)}
    keyed = []
    for f in files:
        lab, part, split = parse_name(f.name)
        if lab not in rank:
            raise SystemExit(f"{f.name}: type {lab!r} is not in the CICIoMT2024 label map")
        if f.parent.name in SPLITS and f.parent.name != split:
            raise SystemExit(f"{f}: in the {f.parent.name} folder but named _{split}")
        keyed.append(((rank[lab], SPLITS.index(split), part, f.name), f))
    return [f for _, f in sorted(keyed)]


def clean(files: list[Path], sink, *, features: list[str], label_map: Path = LABEL_MAP, log=print) -> dict:
    """Clean `files` into `sink` (an object with write(DataFrame)); returns the report dict. `features` are the
    CICIoT2023 v1 features, in order (from its cleaning report)."""
    families, mapping, y_of = load_map(label_map)
    files = order_files(files, mapping)
    label_order = list(mapping)
    lab_idx = {lab: i for i, lab in enumerate(label_order)}
    fam_names = list(dict.fromkeys([*families, *mapping.values()]))      # the eight, then MQTT
    fam_of_label = np.array([fam_names.index(mapping[lab]) for lab in label_order], dtype=np.int16)

    header = {f: list(pd.read_csv(f, nrows=0).columns) for f in files}
    common = set.intersection(*(set(c) for c in header.values()))
    missing = [c for c in features if c not in common]
    if missing:
        raise SystemExit(f"CICIoMT2024 files lack CICIoT2023 v1 features {missing}")
    extra = sorted(set.union(*(set(c) for c in header.values())) - set(features))
    log(f"{len(features)} CICIoT2023 v1 features, all present; dropped extra columns {extra}")

    # ---- pass 1: one hash and one type code per finite row
    info, hashes, labs = [], [], []
    for i, f in enumerate(files, 1):
        log(f"  pass 1/2  [{i}/{len(files)}] {f.name}")
        lab, part, split = parse_name(f.name)
        df = _read(f, features)
        a32, ok = _finite(df, features)
        info.append({"file": f.name, "native_label": lab, "file_seq": part, "cic_split": split,
                     "rows_raw": int(len(df)), "rows_finite": int(ok.sum())})
        hashes.append(row_hash(a32[ok]))
        labs.append(np.full(int(ok.sum()), lab_idx[lab], dtype=np.int16))
    h = np.concatenate(hashes) if hashes else np.zeros(0, np.uint64)
    lab_codes = np.concatenate(labs) if labs else np.zeros(0, np.int16)
    del hashes, labs
    if not len(h):
        raise SystemExit("no finite rows found")
    conflict, in_dup, totals = duplicate_stats(h, lab_codes, fam_of_label)

    # ---- pass 2: write every finite row, in the same order
    offset = row_id = 0
    columns = None
    for i, (f, entry) in enumerate(zip(files, info), 1):
        log(f"  pass 2/2  [{i}/{len(files)}] {f.name}")
        lab = entry["native_label"]
        df = _read(f, features)
        a32, ok = _finite(df, features)
        n = int(ok.sum())
        if n != entry["rows_finite"]:
            raise SystemExit(f"{f.name} changed between the two passes")
        sl = slice(offset, offset + n)
        offset += n
        entry.update(rows_written=n, row_start=int(row_id), row_stop=int(row_id + n))
        if not n:
            continue
        fam = mapping[lab]
        out = pd.DataFrame({
            "row_id": np.arange(row_id, row_id + n, dtype=np.int64),
            "file": f.name,
            "file_seq": np.int32(entry["file_seq"]),
            "row_index": np.flatnonzero(ok).astype(np.int64),            # 0-based row of the source CSV
            "native_label": lab,
            "family": fam,
            "y": np.int64(y_of[fam]),
            "dup_group": h[sl].view(np.int64),
            "conflict": conflict[sl],
            "sample_rate": np.float32(1.0),
            "is_attack": np.int8(fam != families[0]),
            "cic_split": entry["cic_split"],
        })
        out = pd.concat([out, pd.DataFrame(a32[ok], columns=features)], axis=1)
        columns = list(out.columns)
        sink.write(out)
        row_id += n

    per_label = {}
    for lab in label_order:
        mine = [e for e in info if e["native_label"] == lab]
        if not mine:
            continue
        rows = np.flatnonzero(lab_codes == lab_idx[lab])
        start, stop = min(e["row_start"] for e in mine), max(e["row_stop"] for e in mine)
        assert stop - start == len(rows)
        per_label[lab] = {
            "family": mapping[lab], "y": y_of[mapping[lab]], "files": len(mine),
            "rows_raw": sum(e["rows_raw"] for e in mine), "rows_finite": int(len(rows)),
            "rows_written": int(len(rows)),
            "rows_per_cic_split": {s: sum(e["rows_written"] for e in mine if e["cic_split"] == s) for s in SPLITS},
            "distinct_feature_rows": int(len(np.unique(h[rows]))),
            "rows_with_an_exact_copy": int(in_dup[rows].sum()),
            "rows_conflict_same_family": int((conflict[rows] == 1).sum()),
            "rows_conflict_cross_family": int((conflict[rows] == 2).sum()),
            "sample_rate": 1.0, "row_start": int(start), "row_stop": int(stop),
        }
    rows_raw = sum(e["rows_raw"] for e in info)
    totals = {"files": len(files), "rows_raw": rows_raw, "rows_finite": int(len(h)),
              "rows_removed_nan_inf": rows_raw - int(len(h)), **totals, "rows_written": int(row_id),
              "rows_per_cic_split": {s: sum(e["rows_written"] for e in info if e["cic_split"] == s) for s in SPLITS},
              "rows_per_family": {fam: sum(d["rows_written"] for d in per_label.values() if d["family"] == fam)
                                  for fam in fam_names},
              "written_rows_with_an_exact_copy_among_written": int(_copies_within(h))}
    return {
        "cleaner": f"fqml.data.clean_{DATASET}_{VERSION}", "version": VERSION, "dataset": DATASET,
        "source": "CICIoMT2024 WiFI_and_MQTT attacks CSV/{train,test}; type, part and CIC split from the file name",
        "settings": {"per_label_cap": 0, "conflicts": "keep"},
        "hash": HASH_NAME, "families": families,
        "outside_families": {fam: y for fam, y in y_of.items() if fam not in families},
        "features": list(features), "features_missing": [], "key_columns": [], "extra_columns_ignored": extra,
        "columns": columns, "totals": totals, "per_label": per_label, "files": info,
    }


def label_ranges(report: dict) -> dict[str, tuple[int, int]]:
    """{native type: (row_start, row_stop)} from the cleaning report; input of fqml.data.folds."""
    return {lab: (d["row_start"], d["row_stop"]) for lab, d in report["per_label"].items() if d["rows_written"] > 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--ciciot2023-report", default=str(CICIOT2023_REPORT),
                    help="CICIoT2023 v1 cleaning report: its `features` (names and order) are kept")
    ap.add_argument("--check", action="store_true", help="only show file -> type, part, split and the order")
    a = ap.parse_args()
    files = list_files(Path(a.raw))
    if not files:
        raise SystemExit(f"no CSVs under {a.raw}/{{train,test}}")
    _, mapping, _ = load_map()
    if a.check:
        for f in order_files(files, mapping):
            lab, part, split = parse_name(f.name)
            print(f"  {lab:28s} {mapping[lab]:9s} {split:5s} part {part}  {f.name}")
        found = {parse_name(f.name)[0] for f in files}
        print(f"{len(files)} files, {len(found)} of {len(mapping)} types found; types with no file: "
              f"{sorted(set(mapping) - found) or 'none'}")
        return
    features = json.loads(Path(a.ciciot2023_report).read_text())["features"]
    print(f"cleaning {len(files)} CSV files (two passes)...")
    sink = ParquetSink(Path(a.out))
    report = clean(files, sink, features=features, log=lambda m: print(m, flush=True))
    sink.close()
    out = Path(a.out).resolve()
    report["output"] = str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else a.out
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=2))
    t = report["totals"]
    print(f"raw {t['rows_raw']:,} -> written {t['rows_written']:,} rows ({t['rows_removed_nan_inf']:,} NaN/inf removed)")
    print(f"per family: {t['rows_per_family']}; per CIC split: {t['rows_per_cic_split']}")
    print(f"wrote {a.out}\nwrote {a.report}\nnext: python -m fqml.data.checksums record interim/ciciomt2024_v1")


if __name__ == "__main__":
    main()
