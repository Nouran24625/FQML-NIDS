"""Per-fold preprocessing: features, clipping, scaling to [0, pi] (task DATA-6, INTERFACES 1.3). Owner: Ganna.

Spec: docs/specs/DATA-6_preprocessing.md. Every model, quantum or classical, gets the same inputs from the same
fitted settings. Everything is fitted on one fold's TRAINING rows only (a fixed sample of them: at most 20,000 rows
per native attack type, spread evenly over time); validation and test rows are only transformed.

Steps, in order, all fitted on the fitting sample:
  1. log1p on a heavy-tailed feature: training minimum >= 0 and p99 > log_ratio x median (median 0: heavy if
     p99 > 0 and the feature is not a 0/1 flag).
  2. Clip to the 1st and 99th training percentiles [lo, hi] (after step 1).
  3. hi == lo: the feature is constant on this fold; it maps to 0 and is never chosen.
  4. Mutual information (nats) with the 8-class family y from n_bins equal-count bins of the clipped feature.
  5. Top k in decreasing MI, skipping a feature whose |Spearman rho| with an already chosen one is >= max_abs_rho
     (rho on the clipped values of the fitting sample; the record names the chosen feature with the highest |rho|).
  6. Scale: x' = pi * (clip(x) - lo) / (hi - lo), float32.

    from fqml.data.preprocess import fit, Preprocessor
    pre = fit(train_df, y_train, features=report_features, exclude=("IAT", "Number"))
    X = pre.transform(df, feature_set="top8")        # float32 [n, 8] in [0, pi]
    pre.to_json(path); pre = Preprocessor.from_json(path)

    python -m fqml.data.preprocess --dataset ciciot2023 --protocol A            # all folds
    python -m fqml.data.preprocess --dataset ciciot2023 --protocol B --fold 0
    python -m fqml.data.preprocess --protocol B --exclude "IAT,Number,Tot sum,Rate" --suffix .noTotRate
"""
from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FORMAT = "fqml-preprocess/1"
FEATURE_SETS = ("top8", "all")
DEFAULT_EXCLUDE = ("IAT", "Number")          # D9 and its addition (DATA-4)
FIT_PER_TYPE = 20_000                        # fitting sample: rows per native attack type (spec section 2)
NEVER_INPUTS = ("row_id", "file", "file_seq", "row_index", "dup_group", "conflict", "sample_rate", "ts", "y",
                "native_label", "family")
OUT_DIR = ROOT / "results/preprocess"
FOLDS_DIR = ROOT / "data/folds"
DATASETS = {"ciciot2023": {"data": ROOT / "data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet",
                           "report": ROOT / "results/data_reports/ciciot2023_clean_v1.json"},
            "ciciomt2024": {"data": ROOT / "data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet",
                            "report": ROOT / "results/data_reports/ciciomt2024_clean_v1.json"}}   # FED-8, protocol S
PI32 = np.float32(np.pi)


# ---- the fitted settings ------------------------------------------------------------------------------------
@dataclass
class Preprocessor:
    """Fitted settings of one fold. `features` is the `all` set (report order, exclusions removed); `settings` holds,
    per feature, log, lo, hi, constant and mi; `top8` the chosen features in rank order (top_k of them)."""
    features: list
    settings: dict
    top8: list
    skipped: list = field(default_factory=list)       # [{"feature", "duplicates", "rho"}]
    exclude: tuple = DEFAULT_EXCLUDE
    params: dict = field(default_factory=dict)        # top_k, log_ratio, n_bins, max_abs_rho
    fit_rows: dict = field(default_factory=dict)      # fitting-sample size per family
    dataset: str | None = None
    protocol: str | None = None
    fold: int | None = None
    commit: str | None = None

    def names(self, feature_set: str) -> list:
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")
        return list(self.top8) if feature_set == "top8" else list(self.features)

    def transform(self, df, feature_set: str = "top8") -> np.ndarray:
        """float32 [n, len(feature set)], every value in [0, pi]. Reads only the set's columns of `df` (by name)."""
        names = self.names(feature_set)
        missing = [f for f in names if f not in df.columns]
        if missing:
            raise KeyError(f"columns missing for feature set {feature_set!r}: {missing}")
        out = np.zeros((len(df), len(names)), np.float32)
        for j, f in enumerate(names):
            s = self.settings[f]
            if s["constant"]:
                continue                                   # constant on this fold: maps to 0
            x = df[f].to_numpy(np.float64)
            if np.isnan(x).any():
                raise ValueError(f"{f}: NaN in the rows to transform (the cleaned files have none)")
            if s["log"]:
                x = np.log1p(np.maximum(x, 0.0))           # training min >= 0, so lo >= 0: same as clipping first
            out[:, j] = np.pi * (np.clip(x, s["lo"], s["hi"]) - s["lo"]) / (s["hi"] - s["lo"])
        return np.clip(out, np.float32(0.0), PI32)

    # -- files --
    def to_dict(self) -> dict:
        return {"format": FORMAT, "dataset": self.dataset, "protocol": self.protocol, "fold": self.fold,
                "commit": self.commit, "exclude": list(self.exclude), "params": dict(self.params),
                "fit_rows": dict(self.fit_rows), "features": list(self.features), "top8": list(self.top8),
                "skipped": [dict(s) for s in self.skipped],
                "settings": {f: dict(self.settings[f]) for f in self.features}}

    def to_json(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return path

    @classmethod
    def from_dict(cls, d: dict) -> "Preprocessor":
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format {d.get('format')!r})")
        return cls(features=list(d["features"]), settings={f: dict(v) for f, v in d["settings"].items()},
                   top8=list(d["top8"]), skipped=list(d.get("skipped", [])), exclude=tuple(d["exclude"]),
                   params=dict(d.get("params", {})), fit_rows=dict(d.get("fit_rows", {})), dataset=d.get("dataset"),
                   protocol=d.get("protocol"), fold=d.get("fold"), commit=d.get("commit"))

    @classmethod
    def from_json(cls, path) -> "Preprocessor":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ---- fitting --------------------------------------------------------------------------------------------------
def is_heavy(x: np.ndarray, log_ratio: float) -> bool:
    """Step 1: min >= 0 and p99 > log_ratio x median; median 0 is heavy if p99 > 0 and x is not a 0/1 flag."""
    if x.min() < 0:
        return False
    med, p99 = float(np.median(x)), float(np.percentile(x, 99))
    if med > 0:
        return p99 > log_ratio * med
    binary = bool(np.all((x == 0) | (x == 1)))
    return p99 > 0 and not binary


def binned_mi(x: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    """Step 4: mutual information (nats) between y and x cut into n_bins equal-count bins (ties stay in one bin)."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1))[1:-1])
    b = np.searchsorted(edges, x, side="right")
    k = int(y.max()) + 1
    joint = np.bincount(b * k + y, minlength=(len(edges) + 1) * k).reshape(-1, k).astype(np.float64)
    joint /= joint.sum()
    pb, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pb @ py)[nz])).sum())


def _ranks(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    r = rankdata(x)                                          # average ranks for ties, as Spearman's rho uses
    return (r - r.mean()) / np.sqrt(((r - r.mean()) ** 2).sum())


def fit(train_df, y_train, *, features, exclude=DEFAULT_EXCLUDE, top_k: int = 8, log_ratio: float = 100.0,
        n_bins: int = 32, max_abs_rho: float = 0.95, families=None, dataset=None, protocol=None,
        fold=None) -> Preprocessor:
    """Fit on the fold's fitting sample (training rows only). `features`: the cleaner's feature list in report order;
    `exclude` is removed from it. `families` (optional) names the family indices for the fitting-sample counts."""
    exclude = tuple(exclude or ())
    feats = [f for f in features if f not in exclude]
    bad = sorted(set(feats) & set(NEVER_INPUTS))
    if bad:
        raise ValueError(f"never model inputs: {bad}")
    if len(set(feats)) != len(feats):
        raise ValueError("duplicate feature names")
    y = np.asarray(y_train, dtype=np.int64)
    if len(y) != len(train_df) or len(y) == 0:
        raise ValueError("y_train must have one label per row of train_df (and at least one row)")
    if y.min() < 0:
        raise ValueError("labels must be family indices >= 0")

    settings, clipped = {}, {}
    for f in feats:
        x = train_df[f].to_numpy(np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"{f}: NaN or inf in the fitting sample")
        log = is_heavy(x, log_ratio)
        if log:
            x = np.log1p(x)
        lo, hi = (float(v) for v in np.percentile(x, [1, 99]))
        constant = not hi > lo
        clipped[f] = np.clip(x, lo, hi)
        settings[f] = {"log": bool(log), "lo": lo, "hi": hi, "constant": bool(constant),
                       "mi": 0.0 if constant else binned_mi(clipped[f], y, n_bins)}

    ranked = sorted((f for f in feats if not settings[f]["constant"]), key=lambda f: (-settings[f]["mi"], feats.index(f)))
    chosen, skipped, ranks = [], [], {}
    for f in ranked:
        if len(chosen) == top_k:
            break
        ranks[f] = _ranks(clipped[f])
        rhos = [(float(ranks[f] @ ranks[c]), c) for c in chosen]
        if rhos:
            rho, dup = max(rhos, key=lambda t: (abs(t[0]), -chosen.index(t[1])))
            if abs(rho) >= max_abs_rho:
                skipped.append({"feature": f, "duplicates": dup, "rho": rho})
                continue
        chosen.append(f)
    if len(chosen) < top_k:
        raise ValueError(f"only {len(chosen)} features can be chosen (need {top_k}): constant or redundant features")

    counts = np.bincount(y)
    names = list(families) if families is not None else [str(i) for i in range(len(counts))]
    fit_rows = {names[i]: int(n) for i, n in enumerate(counts) if n > 0}
    return Preprocessor(features=feats, settings=settings, top8=chosen, skipped=skipped, exclude=exclude,
                        params={"top_k": top_k, "log_ratio": log_ratio, "n_bins": n_bins, "max_abs_rho": max_abs_rho,
                                "fit_per_type": FIT_PER_TYPE, "n_fit": int(len(y))},
                        fit_rows=fit_rows, dataset=dataset, protocol=protocol, fold=fold, commit=git_commit())


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(ROOT), "status", "--porcelain",
                                "--untracked-files=no"], capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip() + ("-dirty" if dirty.returncode == 0 and dirty.stdout.strip() else "")
    except Exception:
        pass
    return "unknown"


# ---- one fold from the cleaned file and its manifest ---------------------------------------------------------
def fitting_rows(manifest: dict, fold: int, report: dict, per_type: int = FIT_PER_TYPE) -> np.ndarray:
    """The fold's fitting sample: at most `per_type` TRAINING rows per native attack type, spread over time. Types
    outside the eight families (y < 0: CICIoMT2024's MQTT) are left out: they have no class to fit on."""
    from fqml.data.clean_ciciot2023_v1 import label_ranges
    from fqml.data.folds import fold_rows
    from fqml.data.rows import cap_per_label
    rows, ranges = fold_rows(manifest, fold, "train"), label_ranges(report)
    outside = [lab for lab in ranges if report["per_label"][lab].get("y", 0) < 0]
    for lab in outside:
        a, b = ranges.pop(lab)
        rows = rows[(rows < a) | (rows >= b)]
    return cap_per_label(rows, ranges, per_type)


def fit_fold(data_path, report: dict, manifest: dict, fold: int, *, exclude=DEFAULT_EXCLUDE,
             per_type: int = FIT_PER_TYPE, **kw) -> Preprocessor:
    """Read the fold's fitting sample (training rows only) from the cleaned file and fit."""
    from fqml.data.rows import read_rows
    rows = fitting_rows(manifest, fold, report, per_type)
    df = read_rows(data_path, rows, ["y", *report["features"]])
    return fit(df, df["y"].to_numpy(np.int64), features=report["features"], exclude=exclude,
               families=report.get("families"), dataset=manifest.get("dataset"), protocol=manifest.get("protocol"),
               fold=int(fold), **kw)


def settings_path(dataset: str, protocol: str, fold: int, out_dir=OUT_DIR, suffix: str = "") -> Path:
    return Path(out_dir) / f"{dataset}_{protocol}_f{fold}{suffix}.json"


def main(argv=None):
    from fqml.data.folds import load_manifest
    ap = argparse.ArgumentParser(description="DATA-6: fit and save the per-fold preprocessing settings.")
    ap.add_argument("--dataset", default="ciciot2023", choices=sorted(DATASETS))
    ap.add_argument("--protocol", required=True, choices=["A", "B", "S"])
    ap.add_argument("--fold", type=int, default=None, help="one fold (default: every fold of the manifest)")
    ap.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE), help="comma-separated features to leave out")
    ap.add_argument("--data", default=None, help="cleaned parquet (default: the dataset's v1 file)")
    ap.add_argument("--report", default=None, help="cleaning report (default: the dataset's v1 report)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--suffix", default="", help="added to the file name before .json, e.g. .noTotRate "
                                                 "(E0 protocol B sensitivity check, PREREG_E0 section 7)")
    a = ap.parse_args(argv)
    paths = DATASETS[a.dataset]
    data, report_path = Path(a.data or paths["data"]), Path(a.report or paths["report"])
    if not data.is_file():
        raise SystemExit(f"cleaned data not found: {data}")
    report = json.loads(report_path.read_text())
    manifest = load_manifest(FOLDS_DIR / f"{a.dataset}_{a.protocol}.json")
    folds = [a.fold] if a.fold is not None else list(range(int(manifest["n_folds"])))
    exclude = tuple(c.strip() for c in a.exclude.split(",") if c.strip())
    fitted = {}
    for k in folds:
        pre = fit_fold(data, report, manifest, k, exclude=exclude)
        out = pre.to_json(settings_path(a.dataset, a.protocol, k, a.out_dir, a.suffix))
        fitted[k] = pre
        print(f"fold {k}: {pre.params['n_fit']:,} fitting rows -> {out}", flush=True)
    print(f"\nTop {len(next(iter(fitted.values())).top8)} by mutual information (nats), {a.dataset} protocol {a.protocol}")
    for k, pre in fitted.items():
        print(f"  f{k}: " + ", ".join(f"{f} ({pre.settings[f]['mi']:.3f})" for f in pre.top8))
        for s in pre.skipped:
            print(f"       skipped {s['feature']} (rho {s['rho']:+.3f} with {s['duplicates']})")
        logs = [f for f in pre.features if pre.settings[f]["log"]]
        consts = [f for f in pre.features if pre.settings[f]["constant"]]
        print(f"       log1p: {', '.join(logs) or '-'}; constant: {', '.join(consts) or '-'}")


if __name__ == "__main__":
    main()
