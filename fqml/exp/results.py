"""Result files and the results log (task EVAL-3; INTERFACES 5). Owner: Sheghaf. Reviewer: Ganna.

Every finished E0 run writes ONE result file, `results/e0/runs/<run ID>.json` (written by `fqml.exp.e0`). Nothing
else is the record of a run: tables and charts are made from these files by script, never by hand.

    python -m fqml.exp.results                          # results/e0/runs/*.json -> results/results_log.csv
    python -m fqml.exp.results --dirs results/e0_standin --out results/results_log_standin.csv

`results/results_log.csv` has one row per run, sorted by run ID: the run ID and its parts, the setting, the tuning
choice, and the headline scores of the test block (all rows, rows with no twin in training, rows with
conflict == 0, per attack type, unseen types under protocol B, and the 1,024-shot scores of every VQC). Per attack
type, every field of `test.per_type.types.<type>` is a column `type:<type>:<field>` (TYPE_FIELDS: rows, family,
family recall, the family it is most mistaken for and that share, detection at each FPR target). Protocol C's MQTT
types (y = -1, binary only) are kept apart as `outside:<type>:<field>` (rows, detection at each FPR target).
Everything else (per-class precision and recall, confusion matrices, training history, the per-type block of unseen types) stays
in the JSON files.

A result file is plain JSON with "format": "fqml-e0-result/1". Undefined scores are NaN (EVAL-1 rule 6), written
as the JSON token NaN, which Python's json module reads back.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from fqml.utils.run_id import parse_run_id

ROOT = Path(__file__).resolve().parents[2]
RESULT_FORMAT = "fqml-e0-result/1"
TUNING_FORMAT = "fqml-e0-tuning/1"
LOG = ROOT / "results/results_log.csv"
PACKAGES = ("torch", "numpy", "pandas", "scikit-learn", "xgboost-cpu", "xgboost", "pyarrow", "pennylane")
FPR_NAMES = ("fpr_1pct", "fpr_0.1pct")
OUTSIDE_PREFIX = "outside:"              # protocol C's MQTT types: outside:<native label>:<field>
TYPE_PREFIX = "type:"                    # per-type log columns: type:<native label>:<field> (test.per_type.types)
TYPE_FIELDS = ("rows", "family", "is_attack", "family_recall", "most_confused_with", "share_to_it",
               *(f"detection_{t}" for t in FPR_NAMES))


# ---- writing -----------------------------------------------------------------------------------------
def _plain(x):
    """json.dumps fallback for numpy values."""
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON serialisable: {type(x).__name__}")


def write_json(path, obj) -> Path:
    """Write `obj` as JSON through a temporary file and a rename, so a reader never sees half a file and two runs
    writing the same file cannot interleave."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_plain) + "\n")
    os.replace(tmp, path)
    return path


def read_json(path) -> dict:
    return json.loads(Path(path).read_text())


def is_done(path) -> bool:
    """True if `path` is a finished result file."""
    try:
        r = read_json(path)
    except (OSError, ValueError):
        return False
    return r.get("format") == RESULT_FORMAT and r.get("status") == "done"


def sha256_file(path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


# ---- where and on what a run happened (D14) -----------------------------------------------------------
CODE_DIRS = ("fqml", "experiments", "scripts", "spikes", "configs")   # an uncommitted file here makes a run dirty


def _git(*args, root=ROOT) -> str | None:
    try:
        out = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), *args], capture_output=True,
                             text=True, timeout=10)
        return out.stdout.rstrip() if out.returncode == 0 else None     # rstrip: porcelain lines start with a space
    except Exception:
        return None


def git_state(root=ROOT) -> dict:
    """Commit, and whether the checkout differs from it (D14): a modified tracked file anywhere, or a file not yet
    committed under the code folders (CODE_DIRS). Results, logs and caches live outside those folders, so a grid
    writing its own results stays clean. `changed` lists up to 20 of the paths that made it dirty."""
    commit = _git("rev-parse", "HEAD", root=root)
    tracked = _git("status", "--porcelain", "--untracked-files=no", root=root)
    untracked = _git("status", "--porcelain", "--untracked-files=all", "--", *CODE_DIRS, root=root)
    if tracked is None or untracked is None:
        return {"commit": commit or "unknown", "dirty": None, "changed": []}
    lines = [ln for ln in tracked.splitlines() if ln.strip()]
    lines += [ln for ln in untracked.splitlines() if ln.startswith("??")]
    changed = sorted({ln[3:].strip() for ln in lines})
    return {"commit": commit or "unknown", "dirty": bool(changed), "changed": changed[:20]}


def environment(*, device: str | None = None, threads: int | None = None) -> dict:
    """Machine, software versions, environment hash (sha256 of requirements/lock.txt) and git commit."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    env = {"machine": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
           "packages": versions, "lock_sha256": sha256_file(ROOT / "requirements/lock.txt"),
           "git": git_state(), "device": device, "threads": threads,
           "slurm": {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                                                "SLURMD_NODENAME") if k in os.environ}}
    torch = sys.modules.get("torch")
    if torch is not None and device and device.startswith("cuda") and torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(torch.device(device))
    return env


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# ---- the results log ------------------------------------------------------------------------------------
def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _subset_columns(prefix: str, s: dict | None, families) -> dict:
    row = {f"{prefix}_rows": _get(s, "rows"),
           f"{prefix}_c8_macro_f1": _get(s, "c8", "macro_f1"),
           f"{prefix}_c8_accuracy": _get(s, "c8", "accuracy"),
           f"{prefix}_c7m_macro_f1": _get(s, "c7m", "macro_f1")}
    for t in FPR_NAMES:
        row[f"{prefix}_recall_{t}"] = _get(s, "binary", t, "attack_recall")
        row[f"{prefix}_fpr_reached_{t}"] = _get(s, "binary", t, "fpr_reached")
    row[f"{prefix}_roc_auc"] = _get(s, "binary", "roc_auc")
    row[f"{prefix}_benign_pr_auc"] = _get(s, "binary", "benign_pr_auc")
    row[f"{prefix}_attack_pr_auc"] = _get(s, "binary", "attack_pr_auc")
    row[f"{prefix}_default_f1"] = _get(s, "binary", "default", "f1")
    row[f"{prefix}_default_fpr"] = _get(s, "binary", "default", "fpr")
    row[f"{prefix}_dos_predicted_ddos"] = _get(s, "dos_predicted_ddos")
    row[f"{prefix}_ddos_predicted_dos"] = _get(s, "ddos_predicted_dos")
    for fam in families:
        row[f"{prefix}_f1_{fam}"] = _get(s, "c8", "per_class", fam, "f1")
    return row


def flatten(r: dict) -> dict:
    """One results-log row from one result file."""
    rid = parse_run_id(r["run_id"])
    test = r.get("test") or {}
    families = test.get("families") or r.get("families") or []
    s = r.get("setting", {})
    tuning = r.get("tuning", {})
    row = {"run_id": r["run_id"], **rid.asdict(),
           "preliminary": r.get("preliminary"), "trained_on": "+".join(s.get("trained_on") or []) or None,
           "task": s.get("task"), "features": s.get("features"), "rows_per_type": s.get("rows_per_type"),
           "layers": s.get("layers"), "train_shots": s.get("train_shots"),
           "inputs": _get(r, "inputs", "source"), "n_params": _get(r, "params", "n_params"),
           "tuning_from": tuning.get("from"), "chosen_trial": tuning.get("chosen"),
           "lr": _get(r, "params", "lr"), "weight_decay": _get(r, "params", "weight_decay"),
           "best_epoch": _get(r, "fit", "best_epoch"), "stopped_because": _get(r, "fit", "stopped_because"),
           "train_rows": _get(r, "rows", "train"), "train_pool_rows": _get(r, "rows", "train_pool"),
           "val_rows": _get(r, "rows", "val"),
           "test_rows": _get(r, "rows", "test"), "test_twin_share": _get(r, "rows", "test_twin_share"),
           "val_c8_macro_f1": _get(r, "validation", "c8_macro_f1"),
           "threshold_fpr_1pct": _get(r, "thresholds", "fpr_1pct"),
           "threshold_fpr_0.1pct": _get(r, "thresholds", "fpr_0.1pct")}
    for name in ("all", "no_twin", "no_conflict"):
        row.update(_subset_columns(name, test.get(name), families))
    pt = test.get("per_type") or {}
    row["mean_family_recall"] = pt.get("mean_family_recall")
    for t in FPR_NAMES:
        row[f"mean_detection_{t}"] = pt.get(f"mean_detection_{t}")
    for label, entry in sorted((pt.get("types") or {}).items()):        # one column per attack type and field
        for field in TYPE_FIELDS:
            row[f"{TYPE_PREFIX}{label}:{field}"] = entry.get(field)
    u = test.get("unseen") or {}
    row["unseen_rows"] = u.get("rows")
    for t in FPR_NAMES:
        row[f"unseen_detected_{t}"] = u.get(f"detected_{t}")
        row[f"unseen_mean_detected_{t}"] = u.get(f"mean_detected_{t}")
    row["unseen_family_correct"] = u.get("family_correct")
    row["unseen_family_correct_c7m"] = u.get("family_correct_c7m")
    row["scored_run"] = _get(r, "scored_run", "run_id")              # protocol C: the protocol A run it scores
    o = r.get("outside_families") or {}                               # protocol C: MQTT, binary only
    row["outside_rows"] = o.get("rows")
    for t in FPR_NAMES:
        row[f"outside_detected_{t}"] = o.get(f"detected_{t}")
        row[f"outside_mean_detected_{t}"] = o.get(f"mean_detected_{t}")
    for label, entry in sorted((o.get("per_type") or {}).items()):   # kept apart from type:, which is scored rows
        for field in ("rows", *(f"detection_{t}" for t in FPR_NAMES)):
            row[f"{OUTSIDE_PREFIX}{label}:{field}"] = entry.get(field)
    sh = r.get("test_shots") or {}
    shot_all = _get(sh, "metrics", "all")
    row["shots"] = sh.get("shots")
    row["shots_c8_macro_f1"] = _get(shot_all, "c8", "macro_f1")
    row["shots_c7m_macro_f1"] = _get(shot_all, "c7m", "macro_f1")
    for t in FPR_NAMES:
        row[f"shots_recall_{t}"] = _get(shot_all, "binary", t, "attack_recall")
    row["shots_roc_auc"] = _get(shot_all, "binary", "roc_auc")
    row["seconds_total"] = _get(r, "seconds", "total")
    row["device"] = _get(r, "environment", "device")
    row["machine"] = _get(r, "environment", "machine")
    row["git_commit"] = _get(r, "environment", "git", "commit")
    row["git_dirty"] = _get(r, "environment", "git", "dirty")         # D14: a dirty run is re-done before a table
    row["finished"] = r.get("finished")
    return row


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    if isinstance(v, (list, dict)):
        return json.dumps(v)
    return v


def build_log(dirs, out=LOG) -> list[dict]:
    """Read every finished result file in `dirs` (each a results directory holding runs/*.json, or a runs
    directory itself), write one CSV row per run sorted by run ID, and return the rows. Unfinished files are
    skipped; two files with the same run ID are an error."""
    rows, seen = [], {}
    for d in dirs:
        d = Path(d)
        folder = d / "runs" if (d / "runs").is_dir() else d
        for path in sorted(folder.glob("*.json")):
            if not is_done(path):
                continue
            r = read_json(path)
            if r["run_id"] in seen:
                raise SystemExit(f"run {r['run_id']} appears twice: {seen[r['run_id']]} and {path}")
            seen[r["run_id"]] = path
            rows.append(flatten(r))
    rows.sort(key=lambda x: x["run_id"])
    columns = []
    for row in rows:
        columns += [c for c in row if c not in columns]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for row in rows:
            w.writerow({c: _cell(row.get(c)) for c in columns})
    os.replace(tmp, out)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Build the results log (one CSV row per finished run).")
    ap.add_argument("--dirs", nargs="+", default=[str(ROOT / "results/e0")],
                    help="results directories (each holding runs/*.json); default results/e0")
    ap.add_argument("--out", default=str(LOG))
    a = ap.parse_args()
    rows = build_log(a.dirs, a.out)
    print(f"{len(rows)} finished runs -> {a.out}")


if __name__ == "__main__":
    main()
