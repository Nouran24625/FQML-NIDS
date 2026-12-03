"""D16 table: CICIoMT2024 (Wi-Fi/MQTT attack CSVs) against CICIoT2023 cleaner v1. Read-only on the data.

Run from the repository root, in the project image (standard library only; reads the whole 2.3 GB once, so on the
workstation run it through sbatch):
    python scripts/data/d16_table.py              # Docker: docker compose -f docker/compose.yml exec dev ...
    ~/bin/fqml python scripts/data/d16_table.py   # workstation (FQML_REPO = this clone)
Needs data/raw/ciciomt2024/ (scripts/data/download_ciciomt2024.sh) and results/data_reports/ciciot2023_clean_v1.json.
Writes results/data/ciciomt2024_d16.json and results/data/ciciomt2024_d16.md. An optional argument names another
repository root.

Columns: every CICIoMT2024 column against CICIoT2023's 37 cleaner-v1 features (and the columns cleaner v1 found
missing or ignored in the CICIoT2023 per-capture CSVs).
Labels: CICIoMT2024 has no label column; the attack type is the file name (minus _train/_test, the trailing part
number and .pcap.csv), as for CICIoT2023. Each type is listed with its row count per split, the CICIoT2023 type
with the matching name where one exists, and that type's family. This is a name match for D16 to decide on,
not a decision: types with no CICIoT2023 counterpart (MQTT, DoS-ICMP) are marked "no match".
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/ciciomt2024/WiFI_and_MQTT/attacks/CSV"
REPORT = ROOT / "results/data_reports/ciciot2023_clean_v1.json"
OUT = ROOT / "results/data"

# CICIoMT2024 type -> CICIoT2023 type with the same attack by name (None: no counterpart in CICIoT2023).
NAME_MATCH = {
    "Benign": "BenignTraffic",
    "ARP_Spoofing": "MITM-ArpSpoofing",
    "Recon-OS_Scan": "Recon-OSScan",
    "Recon-Ping_Sweep": "Recon-PingSweep",
    "Recon-Port_Scan": "Recon-PortScan",
    "Recon-VulScan": "VulnerabilityScan",
    "TCP_IP-DDoS-ICMP": "DDoS-ICMP_Flood",
    "TCP_IP-DDoS-SYN": "DDoS-SYN_Flood",
    "TCP_IP-DDoS-TCP": "DDoS-TCP_Flood",
    "TCP_IP-DDoS-UDP": "DDoS-UDP_Flood",
    "TCP_IP-DoS-ICMP": None,
    "TCP_IP-DoS-SYN": "DoS-SYN_Flood",
    "TCP_IP-DoS-TCP": "DoS-TCP_Flood",
    "TCP_IP-DoS-UDP": "DoS-UDP_Flood",
    "MQTT-DDoS-Connect_Flood": None,
    "MQTT-DDoS-Publish_Flood": None,
    "MQTT-DoS-Connect_Flood": None,
    "MQTT-DoS-Publish_Flood": None,
    "MQTT-Malformed_Data": None,
}
NAME_RE = re.compile(r"^(?P<type>.+?)(?P<part>\d*)_(?P<split>train|test)\.pcap\.csv$")


def count_rows(path: Path) -> int:
    """Data rows = newlines minus the header line (every file ends with a newline: truncation check)."""
    n = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            n += chunk.count(b"\n")
    return n - 1


def main():
    report = json.loads(REPORT.read_text())
    feats23 = list(report["features"])
    missing23, ignored23 = list(report["features_missing"]), list(report["extra_columns_ignored"])
    fam23 = {t: v["family"] for t, v in report["per_label"].items()}
    for t, m in NAME_MATCH.items():
        if m is not None and m not in fam23:
            sys.exit(f"name table: {m} is not a CICIoT2023 type")

    files = sorted(RAW.glob("*/*.csv"))
    if len(files) != 72:
        sys.exit(f"expected 72 CSV files under {RAW}, found {len(files)}")
    headers, per_type = {}, {}
    for i, p in enumerate(files, 1):
        m = NAME_RE.match(p.name)
        if not m or m["split"] != p.parent.name:
            sys.exit(f"unexpected file name: {p}")
        t = m["type"]
        if t not in NAME_MATCH:
            sys.exit(f"type {t!r} ({p.name}) is not in the name table")
        with open(p, "rb") as f:
            headers.setdefault(f.readline().decode().rstrip("\r\n"), []).append(p.name)
        rows = count_rows(p)
        d = per_type.setdefault(t, {"train_files": 0, "test_files": 0, "train_rows": 0, "test_rows": 0})
        d[f"{m['split']}_files"] += 1
        d[f"{m['split']}_rows"] += rows
        print(f"[{i}/{len(files)}] {p.parent.name}/{p.name}: {rows:,} rows", flush=True)
    if len(headers) != 1:
        sys.exit(f"{len(headers)} different headers: {[(h[:80], len(v)) for h, v in headers.items()]}")
    cols = next(iter(headers)).split(",")

    def status(c):
        if c in feats23:
            return "CICIoT2023 v1 feature" + (" (excluded: D9)" if c in ("IAT", "Number") else "")
        if c in missing23:
            return "not in the CICIoT2023 per-capture CSVs (cleaner v1: features_missing)"
        if c in ignored23:
            return "in CICIoT2023 but ignored by cleaner v1"
        return "not in CICIoT2023"

    columns = [{"column": c, "status": status(c)} for c in cols]
    absent = [f for f in feats23 if f not in cols]
    labels = []
    for t in NAME_MATCH:
        if t not in per_type:
            sys.exit(f"type {t} has no files")
        m = NAME_MATCH[t]
        labels.append({"ciciomt2024_type": t, **per_type[t], "ciciot2023_type": m,
                       "ciciot2023_family": fam23.get(m) if m else None})

    result = {"source": str(RAW.relative_to(ROOT)), "n_files": len(files), "n_columns": len(cols),
              "columns": columns, "ciciot2023_features_absent_here": absent, "labels": labels,
              "note": "Labels from file names. ciciot2023_type is a name match for D16 to decide on, not a decision."}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ciciomt2024_d16.json").write_text(json.dumps(result, indent=1) + "\n")

    md = ["# D16 table: CICIoMT2024 (Wi-Fi/MQTT attack CSVs) against CICIoT2023 cleaner v1", "",
          f"{len(files)} CSV files, one header for all ({len(cols)} columns); labels from file names. "
          "Generated by `d16_table.py`; a name match for D16 to decide on, not a decision.", "",
          "## Columns", "", "| # | CICIoMT2024 column | Status against CICIoT2023 |", "|---:|---|---|"]
    md += [f"| {i} | {c['column']} | {c['status']} |" for i, c in enumerate(columns, 1)]
    md += ["", f"CICIoT2023 v1 features absent from CICIoMT2024: {', '.join(absent) or 'none'}.", "",
           "## Labels", "",
           "| CICIoMT2024 type | Train files | Train rows | Test files | Test rows | CICIoT2023 type (name match) | Family |",
           "|---|---:|---:|---:|---:|---|---|"]
    for r in labels:
        md.append(f"| {r['ciciomt2024_type']} | {r['train_files']} | {r['train_rows']:,} | {r['test_files']} | "
                  f"{r['test_rows']:,} | {r['ciciot2023_type'] or 'no match'} | {r['ciciot2023_family'] or '—'} |")
    tr, te = sum(r["train_rows"] for r in labels), sum(r["test_rows"] for r in labels)
    md += ["", f"Total rows: train {tr:,}, test {te:,}."]
    (OUT / "ciciomt2024_d16.md").write_text("\n".join(md) + "\n")
    print(f"wrote {OUT / 'ciciomt2024_d16.json'} and {OUT / 'ciciomt2024_d16.md'}; rows train {tr:,}, test {te:,}")


if __name__ == "__main__":
    main()
