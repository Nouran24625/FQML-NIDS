"""E0 runner: one command trains, tunes and tests ONE run (task EXP-0). Owner: Sheghaf. Reviewers: Nouran, Kareem.

    python -m fqml.exp.e0 --model vqc --features top8 --protocol A --fold 0 --seed 0
    python -m fqml.exp.e0 --model xgb --features all --rows-per-type 50000 --protocol A --fold 3 --seed 1
    python -m fqml.exp.e0 --model mlp_p64 --protocol A --fold 0 --seed 0 --smoke      # 2-minute pipeline check
    python -m fqml.exp.e0 --model vqc --protocol B --fold 0 --seed 0 --exclude noTotRate   # PREREG_E0 section 7

What one run does, in order (PREREG_E0, D11 parts 1 and 2, EVAL-1):
  1. Rows of the fold from the committed manifest (data/folds/<dataset>_<protocol>.json): training pool,
     validation block, test block.
  2. Inputs: the fold's DATA-6 preprocessing (results/preprocess/<dataset>_<protocol>_f<fold>.json), the same for
     every model. With `--exclude <set>` (protocol B sensitivity check, PREREG_E0 section 7, 3 Dec 2026) the
     fold's settings file fitted without that set as well: <dataset>_<protocol>_f<fold>.<set>.json.
     Until DATA-6 is on main, `--inputs stand-in` (the default when fqml.data.preprocess is missing)
     fits a labelled stand-in and the run is written to results/e0_standin/, never to results/e0/.
  3. Training sample: at most N rows per attack type, spread evenly over time (cap_per_label, D11 part 1);
     N = --rows-per-type (5,000 by default, 50,000 for the reference models).
  4. Settings (D11 part 2):
       seed 0, protocol A   the 12 committed trials of configs/tuning/<model>.yaml, each trained with seed 0 and
                            scored on the FULL validation block (8-class macro-F1); the best one is kept and
                            written to <out>/tuning/<setting>-f<fold>.json. Its trained model IS the seed-0 model.
       seeds 1, 2           the setting chosen in that fold's tuning file (run seed 0 first).
       protocol B and S     no tuning: the setting chosen most often over the five protocol A folds (ties: best
                            mean validation score, then the lower trial id).
       side checks          VQC depth (--layers 2 or 4), the N = 20,000 check and the shot-trained subset
                            (--train-shots 1024) use the tuned setting of the main variant (protocol A only).
  5. Early stopping (PyTorch models, H-10) and XGBoost's early stopping score a fixed validation sample: at most
     2,000 rows per attack type, spread evenly over time, the same rows for every model.
  6. Alarm thresholds at 1% and 0.1% false-positive rate from the full validation block (benign rows).
  7. The test block is scored ONCE, with fqml.eval.metrics.evaluate: all rows, rows with no twin in the fold's
     training block (identical on the 35 input features, PREREG_E0 section 2), rows with conflict == 0, per attack
     type, and the unseen types under protocol B. Rows weigh 1 / sample_rate.
  8. Every VQC is also scored with 1,024 shots (E5; --test-shots, thresholds from 1,024-shot validation scores).
  9. One result file, <out>/runs/<run ID>.json (fqml.exp.results). A run whose result file is finished is skipped;
     --force runs it again. Weights go to runs/<out name>/models/ (not committed).

Only 8-class models are trained (D11 part 2): the 7-class (c7m) and binary scores come from their predictions.
Threads (D2): --threads (default 1) sets torch.set_num_threads and the tree models' n_jobs.

Caches (data/interim/e0_cache/, or --cache-dir / FQML_CACHE_DIR; never committed): the 64-bit key of every row
over the 35 input features (fqml.data.quality.feature_set_keys, built once per dataset, ~375 MB for CICIoT2023),
the twin mask of each fold's test block, and the stand-in preprocessing of each fold.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from fqml.data.folds import fold_rows, load_manifest
from fqml.data.rows import cap_per_label, read_rows
from fqml.eval.metrics import evaluate, fit_thresholds, multiclass
from fqml.exp.results import (TUNING_FORMAT, RESULT_FORMAT, environment, is_done, now, read_json, sha256_file,
                              write_json)
from fqml.models.classical import TUNING_DIR, VQC_LAYOUT, build, fit_sklearn, is_torch, load_tuning
from fqml.utils.run_id import make_run_id

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = 0
DATASETS = {"ciciot2023": {"data": ROOT / "data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet",
                           "report": ROOT / "results/data_reports/ciciot2023_clean_v1.json"},
            "ciciomt2024": {"data": ROOT / "data/interim/ciciomt2024_v1/ciciomt2024_clean_v1.parquet",
                            "report": ROOT / "results/data_reports/ciciomt2024_clean_v1.json"}}
TRAIN_DATASET = "ciciot2023"           # protocols A and B train here; protocol C scores these models elsewhere
FOLDS_DIR = ROOT / "data/folds"
PREPROCESS_DIR = ROOT / "results/preprocess"
CACHE_DIR = Path(os.environ.get("FQML_CACHE_DIR", ROOT / "data/interim/e0_cache"))
EXCLUDE = ("IAT", "Number")            # D9 and its addition: never model inputs (35 features remain)
EXCLUDE_SETS = {"noTotRate": ("Tot sum", "Rate")}   # PREREG_E0 section 7, 3 Dec 2026
CORE_MODELS = ("vqc", "vqc_lin", "vqc_noent", "mlp_p64", "mlp_p120", "rff")   # the six core models (PREREG_E0)
DEFAULT_ROWS_PER_TYPE = 5_000          # N for the six comparisons and the ladder (D11 part 2)
SIDE_CHECK_ROWS = 20_000               # N of the side check that reuses the N = 5,000 tuning
ES_PER_TYPE = 2_000                    # fixed early-stopping validation sample (D11 part 2)
FIT_PER_TYPE = 20_000                  # DATA-6 fitting sample (spec section 2), used by the stand-in too
TEST_SHOTS = 1_024                     # E5: every VQC also scored with 1,024 shots
SHOT_SEED = 10_000                     # shot generator seed = SHOT_SEED + run seed
CHUNK_ROWS = 1_000_000                 # rows read and scored at a time (memory stays under ~1 GB)
TREE_MODELS = ("lr", "rf", "xgb")
INPUT_MODES = ("auto", "data6", "stand-in")
PI = np.float32(np.pi)


def log_to_stdout(msg: str) -> None:
    print(msg, flush=True)


# ---- the setting of a run ---------------------------------------------------------------------------------
@dataclass(frozen=True)
class Setting:
    """Everything that names a run except fold and seed. `variant` is the run-ID part (INTERFACES 5)."""
    model: str
    features: str = "top8"
    protocol: str = "A"
    task: str = "c8"
    rows_per_type: int = DEFAULT_ROWS_PER_TYPE
    layers: int = 3
    train_shots: int = 0
    dataset: str = "ciciot2023"
    extra_exclude: str = ""            # a name in EXCLUDE_SETS, or "" (main runs); always the last field

    def __post_init__(self):
        if self.task != "c8":
            raise ValueError("only 8-class models are trained (D11 part 2); c7m and binary scores come from the "
                             "8-class predictions")
        if self.features not in ("top8", "all"):
            raise ValueError(f"features must be top8 or all, got {self.features!r}")
        if self.protocol not in ("A", "B", "C", "S"):
            raise ValueError(f"protocol {self.protocol!r}: the runner does A, B, C and S (the random-split reference "
                             "R is not built yet)")
        if (self.protocol in ("C", "S")) != (self.dataset != TRAIN_DATASET):
            raise ValueError(f"protocol C scores {TRAIN_DATASET} models on another dataset (DATA-8b), protocol S trains "
                             f"and tests on that dataset (FED-8); A and B run on {TRAIN_DATASET}")
        if self.protocol == "S" and self.extra_exclude:
            raise ValueError("protocol S runs the main settings only (no exclude set)")
        if self.protocol == "C" and (self.extra_exclude or self.is_side_check):
            raise ValueError("protocol C scores the main protocol A settings only (no side check, no exclude set)")
        if not (is_torch(self.model) or self.model in TREE_MODELS) or self.model == "logreg":
            raise ValueError(f"unknown E0 model {self.model!r}")
        if self.rows_per_type < 1:
            raise ValueError("rows_per_type must be >= 1")
        if self.is_vqc:
            if self.features != "top8":
                raise ValueError("the VQC takes the top-8 features (one per qubit)")
            if self.layers < 1 or self.train_shots < 0:
                raise ValueError("layers must be >= 1 and train_shots >= 0")
        elif self.layers != 3 or self.train_shots:
            raise ValueError("--layers and --train-shots apply to the VQCs only")
        if self.is_side_check and self.protocol != "A":
            raise ValueError("side checks (depth, N = 20,000, shot training) run under protocol A only (D11 part 2)")
        if self.extra_exclude:
            if self.extra_exclude not in EXCLUDE_SETS:
                raise ValueError(f"unknown exclude set; allowed: {', '.join(EXCLUDE_SETS)}")
            # the limits PREREG_E0 section 7 registers for the protocol B sensitivity check
            if self.protocol != "B":
                raise ValueError(f"--exclude {self.extra_exclude} runs under protocol B only (PREREG_E0 section 7)")
            if self.features != "top8":
                raise ValueError(f"--exclude {self.extra_exclude} uses the top-8 features only (PREREG_E0 section 7)")
            if self.model not in CORE_MODELS:
                raise ValueError(f"--exclude {self.extra_exclude} runs the six core models only "
                                 f"({', '.join(CORE_MODELS)}), not {self.model!r} (PREREG_E0 section 7)")
            if self.rows_per_type != DEFAULT_ROWS_PER_TYPE:
                raise ValueError(f"--exclude {self.extra_exclude} uses N = {DEFAULT_ROWS_PER_TYPE:,} rows per type "
                                 "only (PREREG_E0 section 7)")
            if self.layers != 3 or self.train_shots:
                raise ValueError(f"--exclude {self.extra_exclude} is not combined with a side check "
                                 "(PREREG_E0 section 7)")

    @property
    def is_vqc(self) -> bool:
        return self.model in VQC_LAYOUT

    @property
    def variant(self) -> str:
        v = f"{self.task}.{self.features}"
        if self.rows_per_type != DEFAULT_ROWS_PER_TYPE:
            n = self.rows_per_type
            v += f".n{n // 1000}k" if n % 1000 == 0 else f".n{n}"
        if self.layers != 3:
            v += f".L{self.layers}"
        if self.train_shots:
            v += f".shots{self.train_shots}"
        if self.extra_exclude:
            v += f".{self.extra_exclude}"
        return v

    @property
    def exclude(self) -> tuple:
        """Features that are never inputs of this run: EXCLUDE, plus the extra set if one is named."""
        return EXCLUDE + EXCLUDE_SETS[self.extra_exclude] if self.extra_exclude else EXCLUDE

    @property
    def without_exclude(self) -> "Setting":
        """The same setting with no extra exclude set (whose protocol A tuning a sensitivity run reuses)."""
        return replace(self, extra_exclude="")

    @property
    def scored(self) -> "Setting":
        """The protocol A setting on CICIoT2023: protocol C scores its saved models (DATA-8b, spec section 7.1),
        protocol S reuses its tuning (FED-8)."""
        return replace(self, protocol="A", dataset=TRAIN_DATASET)

    @property
    def base(self) -> "Setting":
        """The setting whose tuning a side check reuses (itself when it is not a side check)."""
        rows = DEFAULT_ROWS_PER_TYPE if self.rows_per_type == SIDE_CHECK_ROWS else self.rows_per_type
        return Setting(self.model, self.features, "A", self.task, rows, 3, 0, self.dataset)

    @property
    def is_side_check(self) -> bool:
        return self.rows_per_type == SIDE_CHECK_ROWS or self.layers != 3 or self.train_shots > 0

    def key(self, protocol: str | None = None) -> str:
        return f"E{EXPERIMENT}-{self.dataset}-{self.model}-{self.variant}-{protocol or self.protocol}"

    def run_id(self, fold: int, seed: int) -> str:
        return make_run_id(EXPERIMENT, self.dataset, self.model, self.variant, self.protocol, fold, seed)


@dataclass
class Limits:
    """Smaller runs for pipeline checks (--smoke) and tests; never used for reported results."""
    rows_per_type: int | None = None     # cap on the training sample per attack type
    eval_per_type: int | None = None     # cap on validation and test rows per attack type
    trials: int | None = None            # first k tuning trials only
    max_epochs: int | None = None
    patience: int | None = None


SMOKE = Limits(rows_per_type=200, eval_per_type=500, trials=2, max_epochs=3, patience=2)


# ---- the data ---------------------------------------------------------------------------------------------
def label_ranges(report: dict) -> dict[str, tuple[int, int]]:
    return {lab: (int(d["row_start"]), int(d["row_stop"])) for lab, d in report["per_label"].items()
            if d["rows_written"] > 0}


class Data:
    """A cleaned dataset (cleaner v1 file + its report). `frame` replaces the parquet file in tests."""

    def __init__(self, dataset: str, report: dict, path=None, frame=None):
        if (path is None) == (frame is None):
            raise ValueError("give exactly one of path and frame")
        self.dataset, self.report, self.frame = dataset, report, frame
        self.path = Path(path) if path is not None else None
        self.families = list(report["families"])
        self.label_ranges = label_ranges(report)
        self.input_features = [f for f in report["features"] if f not in EXCLUDE]
        self.benign_types = [lab for lab in self.label_ranges
                             if report["per_label"][lab]["family"] == self.families[0]]
        self.n_rows = int(report["totals"]["rows_written"])
        self._columns = None

    @classmethod
    def load(cls, dataset: str, path=None, report=None) -> "Data":
        paths = DATASETS.get(dataset, {})
        path = Path(path or paths.get("data", ""))
        report_path = Path(report or paths.get("report", ""))
        if not path.is_file():
            raise SystemExit(f"cleaned data not found: {path}")
        if not report_path.is_file():
            raise SystemExit(f"cleaning report not found: {report_path}")
        return cls(dataset, json.loads(report_path.read_text()), path=path)

    @property
    def columns(self) -> list[str]:
        if self._columns is None:
            if self.frame is not None:
                self._columns = list(self.frame.columns)
            else:
                import pyarrow.parquet as pq
                self._columns = list(pq.ParquetFile(self.path).schema_arrow.names)
        return self._columns

    def read(self, rows, columns):
        """Rows at positions `rows` (sorted, unique) with `columns` and a `row_id` column."""
        rows = np.asarray(rows, dtype=np.int64)
        if self.frame is None:
            return read_rows(self.path, rows, columns)
        part = self.frame.iloc[rows][list(columns)].reset_index(drop=True)
        part.insert(0, "row_id", rows)
        return part

    @property
    def family_ranges(self) -> dict[str, tuple[int, int]]:
        """label_ranges of the attack types inside the eight families (without CICIoMT2024's MQTT, y = -1)."""
        return {lab: r for lab, r in self.label_ranges.items()
                if self.report["per_label"][lab].get("y", 0) >= 0}

    def family_rows(self, rows) -> np.ndarray:
        """`rows` without the attack types outside the eight families: no 8-class model can train on them."""
        if len(self.family_ranges) == len(self.label_ranges):
            return rows
        return rows_in_types(rows, self.label_ranges, self.family_ranges)

    def source(self):
        """Column batches over the whole file, in row order (fqml.data.quality sources)."""
        from fqml.data.quality import FrameSource, ParquetSource
        return FrameSource(self.frame) if self.frame is not None else ParquetSource(self.path)

    def identity(self) -> dict:
        """Which file this is: path, size and the sha256 recorded in data/checksums.json (not recomputed)."""
        if self.frame is not None:
            return {"path": None, "rows": self.n_rows, "sha256_recorded": None}
        out = {"path": str(self.path), "rows": self.n_rows, "bytes": self.path.stat().st_size,
               "sha256_recorded": None}
        rels = set()
        for here, data_dir in ((self.path.absolute(), (ROOT / "data").absolute()),
                               (self.path.resolve(), (ROOT / "data").resolve())):   # the data may be a link
            try:
                rels.add(str(here.relative_to(data_dir)))
            except ValueError:
                pass
        try:
            for group in json.loads((ROOT / "data/checksums.json").read_text()).values():
                for rel in rels & set((group.get("files") or {}) if isinstance(group, dict) else ()):
                    out["sha256_recorded"] = group["files"][rel]
        except (OSError, ValueError):
            pass
        return out

    def tag(self) -> str:
        """Short id of this file for cache names (changes when the file does)."""
        ident = self.identity()
        text = json.dumps([self.dataset, ident.get("rows"), ident.get("bytes"), ident.get("sha256_recorded"),
                           self.input_features])
        return hashlib.sha1(text.encode()).hexdigest()[:10]


def chunks(rows: np.ndarray, size: int = CHUNK_ROWS):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def fold_tag(manifest: dict, fold: int) -> str:
    """Short id of one fold's row ranges, so a cache made for an older manifest is never reused."""
    f = manifest["folds"][fold]
    return hashlib.sha1(json.dumps([f["train"], f["val"], f["test"]]).encode()).hexdigest()[:8]


def rows_in_types(rows: np.ndarray, ranges: dict, types) -> np.ndarray:
    keep = np.zeros(len(rows), bool)
    for lab in types:
        a, b = ranges[lab]
        keep |= (rows >= a) & (rows < b)
    return rows[keep]


# ---- inputs: DATA-6 preprocessing, or a labelled stand-in until it exists ---------------------------------------
class StandIn:
    """Stand-in for DATA-6 (docs/specs/DATA-6_preprocessing.md), used only until fqml.data.preprocess is on main.

    Follows the spec's steps 1-4 and 6 on the spec's fitting sample (at most 20,000 training rows per attack type,
    spread over time): log1p on heavy-tailed features, clip to the 1st-99th training percentiles, constant features
    map to 0 and are never chosen, top 8 by mutual information from 32 equal-count bins, scale to [0, pi].
    Step 5 (the redundancy rule) is NOT done. Results made with it go to results/e0_standin/."""

    FORMAT = "fqml-standin/1"

    def __init__(self, features, settings, top8, info=None):
        self.features, self.settings, self.top8, self.info = list(features), settings, list(top8), info or {}

    @classmethod
    def fit(cls, df, y, features, top_k=8, log_ratio=100.0, n_bins=32, info=None):
        settings = {}
        cols = {}
        y = np.asarray(y, dtype=np.int64)
        for f in features:
            x = df[f].to_numpy(np.float64)
            lo0, med, p99 = float(np.min(x)), float(np.median(x)), float(np.percentile(x, 99))
            binary = np.isin(np.unique(x), (0.0, 1.0)).all()
            heavy = lo0 >= 0 and not binary and (p99 > log_ratio * med if med > 0 else p99 > 0)
            if heavy:
                x = np.log1p(x)
            lo, hi = (float(v) for v in np.percentile(x, [1, 99]))
            const = not hi > lo
            settings[f] = {"log": bool(heavy), "lo": lo, "hi": hi, "constant": bool(const)}
            cols[f] = np.clip(x, lo, hi)
        for f in features:
            settings[f]["mi"] = 0.0 if settings[f]["constant"] else _binned_mi(cols[f], y, n_bins)
        ranked = sorted((f for f in features if not settings[f]["constant"]),
                        key=lambda f: (-settings[f]["mi"], features.index(f)))
        return cls(features, settings, ranked[:top_k], info)

    def names(self, feature_set: str) -> list[str]:
        return list(self.top8) if feature_set == "top8" else list(self.features)

    def transform(self, df, feature_set: str) -> np.ndarray:
        names = self.names(feature_set)
        out = np.zeros((len(df), len(names)), np.float32)
        for j, f in enumerate(names):
            s = self.settings[f]
            if s["constant"]:
                continue
            x = df[f].to_numpy(np.float64)
            if s["log"]:
                x = np.log1p(np.maximum(x, 0.0))
            out[:, j] = np.pi * (np.clip(x, s["lo"], s["hi"]) - s["lo"]) / (s["hi"] - s["lo"])
        return np.clip(out, 0.0, PI)

    def to_json(self) -> dict:
        return {"format": self.FORMAT, "features": self.features, "settings": self.settings, "top8": self.top8,
                "info": self.info, "not_done": "DATA-6 step 5 (redundancy rule)"}

    @classmethod
    def from_json(cls, d: dict) -> "StandIn":
        if d.get("format") != cls.FORMAT:
            raise ValueError("not a stand-in preprocessing file")
        return cls(d["features"], d["settings"], d["top8"], d.get("info"))


def _binned_mi(x: np.ndarray, y: np.ndarray, n_bins: int) -> float:
    """Mutual information (nats) between y and x cut into equal-count bins (ties kept in one bin)."""
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1))[1:-1])
    b = np.searchsorted(edges, x, side="right")
    k = int(y.max()) + 1
    joint = np.bincount(b * k + y, minlength=(len(edges) + 1) * k).reshape(-1, k).astype(np.float64)
    joint /= joint.sum()
    pb, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pb @ py)[nz])).sum())


class Data6:
    """The fold's DATA-6 Preprocessor (fqml.data.preprocess, Ganna), read from its committed settings file."""

    def __init__(self, pre, all_features, origin, exclude=EXCLUDE):
        self.pre, self.all_features, self.origin = pre, list(all_features), origin
        self.top8 = list(pre.top8)
        self.features = [f for f in self.all_features if f not in exclude]

    def names(self, feature_set: str) -> list[str]:
        return list(self.top8) if feature_set == "top8" else list(self.features)

    def transform(self, df, feature_set: str) -> np.ndarray:
        frame = df.reindex(columns=self.all_features, fill_value=0.0)    # excluded columns are never used
        return np.asarray(self.pre.transform(frame, feature_set=feature_set), dtype=np.float32)


def load_inputs(data: Data, manifest: dict, fold: int, protocol: str, mode: str, *, cache_dir: Path,
                preprocess_dir: Path = PREPROCESS_DIR, exclude: tuple = EXCLUDE, suffix: str = "",
                log=log_to_stdout):
    """(inputs, source label). mode: auto (DATA-6 when fqml.data.preprocess exists, else the stand-in), data6,
    stand-in. `exclude` is the setting's exclude list and `suffix` names its settings file
    (<dataset>_<protocol>_f<fold><suffix>.json); a file fitted with another exclude list stops the run."""
    if mode not in INPUT_MODES:
        raise ValueError(f"inputs must be one of {INPUT_MODES}")
    exclude = tuple(exclude)
    have6 = importlib.util.find_spec("fqml.data.preprocess") is not None
    if mode == "auto":
        mode = "data6" if have6 else "stand-in"
    if mode == "data6":
        if not have6:
            raise SystemExit("--inputs data6: fqml.data.preprocess (DATA-6) is not in this checkout yet")
        path = Path(preprocess_dir) / f"{data.dataset}_{protocol}_f{fold}{suffix}.json"
        if not path.is_file():
            extra = f' --exclude "{",".join(exclude)}" --suffix {suffix}' if suffix else ""
            raise SystemExit(f"{path} is missing. Fit it first, so every model of this fold gets the same inputs:\n"
                             f"  python -m fqml.data.preprocess --dataset {data.dataset} --protocol {protocol} "
                             f"--fold {fold}{extra}")
        from fqml.data.preprocess import Preprocessor
        pre = Preprocessor.from_json(path)
        fitted = tuple(getattr(pre, "exclude", EXCLUDE) or ())
        if set(fitted) != set(exclude):
            raise SystemExit(f"{path} excludes {sorted(fitted)}, the run expects {sorted(exclude)}")
        try:
            origin = str(path.relative_to(ROOT))
        except ValueError:
            origin = str(path)
        return Data6(pre, data.report["features"], origin, exclude), f"DATA-6 ({origin})"

    if suffix or set(exclude) != set(EXCLUDE):
        raise SystemExit("the stand-in inputs take no extra exclude set (stand-in results are never reported); "
                         "use --inputs data6")

    path = Path(cache_dir) / f"standin_{data.dataset}_{protocol}_f{fold}_{data.tag()}_{fold_tag(manifest, fold)}.json"
    if path.is_file():
        return StandIn.from_json(read_json(path)), "stand-in (DATA-6 pending)"
    rows = cap_per_label(data.family_rows(fold_rows(manifest, fold, "train")), data.family_ranges, FIT_PER_TYPE)
    log(f"  stand-in inputs: fitting on {len(rows):,} training rows")
    df = data.read(rows, ["y", *data.input_features])
    pre = StandIn.fit(df, df["y"].to_numpy(np.int64), data.input_features,
                      info={"dataset": data.dataset, "protocol": protocol, "fold": fold, "fit_rows": int(len(rows))})
    write_json(path, pre.to_json())
    return pre, "stand-in (DATA-6 pending)"


# ---- twins: test rows identical (35 input features) to a row of the fold's training block --------------------
def row_keys(data: Data, cache_dir: Path, log=log_to_stdout) -> np.ndarray:
    """64-bit key of every row over the 35 input features (DATA-4's feature_set_keys), cached as .npy."""
    path = Path(cache_dir) / f"keys_{data.dataset}_{data.tag()}.npy"
    if path.is_file():
        return np.load(path, mmap_mode="r")
    from types import SimpleNamespace

    from fqml.data.quality import feature_set_keys
    log(f"  twin keys: hashing {data.n_rows:,} rows over {len(data.input_features)} features (once per dataset)")
    # only the row count is needed; quality.Layout knows the eight families only, not CICIoMT2024's MQTT
    keys = feature_set_keys(data.source(), SimpleNamespace(n=data.n_rows), data.input_features,
                            lambda *a, **k: None)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, keys)
    os.replace(tmp, path)
    return keys


def twin_mask_of_fold(data: Data, manifest: dict, fold: int, protocol: str, cache_dir: Path, log=log_to_stdout):
    """Bool per row of the fold's (full) test block: True if an identical row is in the fold's training block."""
    path = Path(cache_dir) / f"twins_{data.dataset}_{protocol}_f{fold}_{data.tag()}_{fold_tag(manifest, fold)}.npy"
    test = fold_rows(manifest, fold, "test")
    if path.is_file():
        mask = np.load(path)
        if len(mask) == len(test):
            return mask
    keys = row_keys(data, cache_dir, log)
    train_keys = np.unique(np.asarray(keys[fold_rows(manifest, fold, "train")]))
    mask = np.isin(np.asarray(keys[test]), train_keys)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, mask)
    os.replace(tmp, path)
    return mask


# ---- models: the same interface for PyTorch and tree / scikit-learn models ----------------------------------
class TorchModel:
    """A PyTorch model from the E0 factory, trained by the shared loop (fqml.train.loop.fit, H-10)."""

    def __init__(self, name, n_in, n_classes, seed, settings, device="cpu"):
        import torch
        self.name, self.n_classes, self.device, self.settings = name, n_classes, torch.device(device), settings
        self.net = build(name, n_in=n_in, n_classes=n_classes, seed=seed, **settings).to(self.device)
        self.fit_result = None

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def train(self, X, y, X_es, y_es, *, seed, families, allow_absent, limits: Limits, max_seconds=None):
        from fqml.train.loop import fit
        s = self.settings
        loop = {"lr": float(s["lr"]), "weight_decay": float(s.get("weight_decay", 0.0)),
                "batch_size": int(s.get("batch_size", 256)), "max_epochs": int(s.get("max_epochs", 100)),
                "patience": int(s.get("patience", 10))}
        if limits.max_epochs:
            loop["max_epochs"] = min(loop["max_epochs"], limits.max_epochs)
        if limits.patience:
            loop["patience"] = min(loop["patience"], limits.patience)
        self.fit_result = fit(self.net, X, y, self.n_classes, X_val=X_es, y_val=y_es, seed=seed, families=families,
                              allow_absent=allow_absent, max_seconds=max_seconds, **loop)
        return {**self.fit_result.to_dict(), "loop": loop}

    def proba(self, X) -> np.ndarray:
        from fqml.train.loop import predict_proba
        return predict_proba(self.net, X)

    def set_shots(self, shots, seed):
        """Score with `shots` measurements from now on (E5); a seeded generator makes the shots reproducible."""
        import torch
        self.net.shots = int(shots) if shots else None
        self.net.shot_generator = torch.Generator(device=self.device).manual_seed(int(seed)) if shots else None

    def describe(self) -> dict:
        out = {"n_params": self.n_params}
        if self.name in VQC_LAYOUT:
            out.update({"entangler": self.net.entangler, "circuit_version": self.net.version,
                        "readout": self.net.readout, "n_layers": self.net.n_layers, "n_qubits": self.net.n_qubits})
        if hasattr(self.net, "target_params"):
            out["target_params"] = self.net.target_params
        if isinstance(getattr(self.net, "hidden", None), int):
            out["hidden"] = self.net.hidden
        return out

    def save(self, path: Path):
        import torch
        path = path.parent / f"{path.name}.pt"           # not with_suffix: run IDs contain dots
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), path)
        return path


class TreeModel:
    """lr, rf and xgb, trained by their own fit with the D11 class weights (fqml.models.classical.fit_sklearn).
    A family with no training rows (protocol B) is left out of the model and gets probability 0."""

    def __init__(self, name, n_in, n_classes, seed, settings, threads=1):
        self.name, self.n_in, self.n_classes, self.seed = name, n_in, n_classes, seed
        self.settings, self.threads = settings, threads
        self.net, self.present = None, None

    n_params = None

    def train(self, X, y, X_es, y_es, *, seed, families, allow_absent, limits: Limits, max_seconds=None):
        y = np.asarray(y, dtype=np.int64)
        self.present = np.unique(y)
        if len(self.present) < 2:
            raise RuntimeError("the training sample holds fewer than 2 families")
        yc = np.searchsorted(self.present, y)
        es = np.isin(y_es, self.present)
        self.net = build(self.name, n_in=self.n_in, n_classes=len(self.present), seed=seed, n_jobs=self.threads,
                         **self.settings)
        t0 = time.perf_counter()
        fit_sklearn(self.net, self.name, X, yc, len(self.present), X_val=X_es[es],
                    y_val=np.searchsorted(self.present, y_es[es]))
        out = {"seconds": round(time.perf_counter() - t0, 3), "families_in_model": int(len(self.present))}
        best = getattr(self.net, "best_iteration", None) if self.name == "xgb" else None
        if best is not None:
            out["trees"] = int(best) + 1
        return out

    def proba(self, X) -> np.ndarray:
        out = np.zeros((len(X), self.n_classes), np.float32)
        out[:, self.present] = self.net.predict_proba(X)
        return out

    def describe(self) -> dict:
        return {"n_params": None}

    def save(self, path: Path):
        if self.name != "xgb":
            return None                       # Random Forest files are too large to keep for every run
        path = path.parent / f"{path.name}.xgb.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.net.save_model(str(path))
        return path


def make_model(setting: Setting, n_in, n_classes, seed, settings, *, device="cpu", threads=1):
    if is_torch(setting.model):
        return TorchModel(setting.model, n_in, n_classes, seed, settings, device)
    return TreeModel(setting.model, n_in, n_classes, seed, settings, threads)


def model_settings(setting: Setting, fixed: dict, trial: dict) -> dict:
    s = {**fixed, **trial}
    if setting.is_vqc:
        s["n_layers"] = setting.layers
        if setting.train_shots:
            s.update({"shots": setting.train_shots, "shot_grad": "shift"})
    return s


# ---- scoring a block ----------------------------------------------------------------------------------------
@dataclass
class Scored:
    y: np.ndarray
    w: np.ndarray
    p: list = field(default_factory=list)          # per model: predicted family (int8)
    score: list = field(default_factory=list)      # per model: attack score 1 - P(benign), all rows or benign only
    row_ids: np.ndarray | None = None
    conflict: np.ndarray | None = None


def score_rows(models, data: Data, rows, inputs, feature_set, *, benign_scores_only=False, keep_rows=False,
               chunk_rows=CHUNK_ROWS, log=log_to_stdout, label="") -> Scored:
    """Read `rows` chunk by chunk, transform them, and score every model on them in the same pass."""
    names = inputs.names(feature_set)
    extra = [c for c in ("conflict", "sample_rate") if c in data.columns]
    cols = ["y", *extra, *data.input_features]
    ys, ws, ids, conf = [], [], [], []
    ps, ss = [[] for _ in models], [[] for _ in models]
    t0, done = time.perf_counter(), 0
    for chunk in chunks(np.asarray(rows, dtype=np.int64), chunk_rows):
        df = data.read(chunk, cols)
        X = inputs.transform(df, feature_set)
        if X.shape[1] != len(names):
            raise RuntimeError(f"inputs gave {X.shape[1]} columns, expected {len(names)}")
        y = df["y"].to_numpy(np.int64)
        ys.append(y.astype(np.int8))
        rate = df["sample_rate"].to_numpy(np.float64) if "sample_rate" in df else np.ones(len(df))
        ws.append((1.0 / rate).astype(np.float32))
        if keep_rows:
            ids.append(df["row_id"].to_numpy(np.int64))
            if "conflict" in df:
                conf.append(df["conflict"].to_numpy())
        for i, m in enumerate(models):
            proba = m.proba(X)
            ps[i].append(proba.argmax(axis=1).astype(np.int8))
            s = (1.0 - proba[:, 0]).astype(np.float32)
            ss[i].append(s[y == 0] if benign_scores_only else s)
        done += len(chunk)
        if len(rows) > chunk_rows:
            log(f"    {label} {done:,} / {len(rows):,} rows ({time.perf_counter() - t0:.0f} s)")
    cat = (lambda parts, dt: np.concatenate(parts) if parts else np.zeros(0, dt))
    return Scored(y=cat(ys, np.int8).astype(np.int64), w=cat(ws, np.float32),
                  p=[cat(p, np.int8) for p in ps], score=[cat(s, np.float32) for s in ss],
                  row_ids=cat(ids, np.int64) if keep_rows else None,
                  conflict=cat(conf, np.int8) if keep_rows and conf else None)


def thresholds_from(benign_scores: np.ndarray) -> dict:
    """Alarm thresholds (1% and 0.1% FPR) from the attack scores of the validation block's benign rows."""
    return fit_thresholds(benign_scores, np.zeros(len(benign_scores), np.int64))


# ---- which setting a run trains -------------------------------------------------------------------------
def tuning_path(out_dir: Path, setting: Setting, fold: int, protocol: str = "A") -> Path:
    return Path(out_dir) / "tuning" / f"{setting.key(protocol)}-f{fold}.json"


def majority_choice(out_dir: Path, setting: Setting, n_folds: int = 5) -> dict:
    """Protocol B (D11 part 2): the trial chosen most often over the protocol A folds; ties go to the best mean
    validation score, then the lower trial id."""
    files = [tuning_path(out_dir, setting, k, "A") for k in range(n_folds)]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise SystemExit("protocol B reuses the protocol A tuning of all five folds; missing:\n  "
                         + "\n  ".join(missing) + "\nRun seed 0 of protocol A on every fold first.")
    tunings = [read_json(f) for f in files]
    count, scores, settings = {}, {}, {}
    for t in tunings:
        count[t["chosen"]] = count.get(t["chosen"], 0) + 1
        for tr in t["trials"]:
            scores.setdefault(tr["id"], []).append(tr["val_c8_macro_f1"])
            settings[tr["id"]] = tr["settings"]
    mean = {i: float(np.nanmean(v)) if not all(math.isnan(x) for x in v) else -math.inf for i, v in scores.items()}
    chosen = min(count, key=lambda i: (-count[i], -mean[i], i))
    return {"from": "protocol A majority", "chosen": chosen, "settings": settings[chosen],
            "chosen_in_folds": count, "mean_val_c8_macro_f1": mean[chosen],
            "files": [str(f) for f in files]}


def plan_settings(setting: Setting, fold: int, seed: int, out_dir: Path, *, force=False) -> dict:
    """{"tune": True} when this run tunes; otherwise the fixed setting and where it came from."""
    if setting.protocol == "B":
        # a sensitivity run (--exclude) reuses the main protocol A tuning: no new tuning (PREREG_E0 section 7)
        return majority_choice(out_dir, setting.without_exclude)
    if setting.protocol == "S":                 # FED-8: both labs use the settings tuned on CICIoT2023, no new tuning
        return majority_choice(out_dir, setting.scored)
    if setting.is_side_check:
        path = tuning_path(out_dir, setting.base, fold)
        if not path.is_file():
            raise SystemExit(f"side check {setting.variant} reuses the tuning of {setting.base.variant}: "
                             f"{path} is missing (run seed 0 of {setting.base.variant} on fold {fold} first)")
        t = read_json(path)
        return {"from": f"side check: tuning of {setting.base.variant}", "chosen": t["chosen"],
                "settings": t["chosen_settings"], "file": str(path)}
    path = tuning_path(out_dir, setting, fold)
    if path.is_file() and not (force and seed == 0):
        t = read_json(path)
        return {"from": "this fold's tuning", "chosen": t["chosen"], "settings": t["chosen_settings"],
                "file": str(path)}
    if seed != 0:
        raise SystemExit(f"{path} is missing: seed {seed} trains the setting tuned by seed 0 of fold {fold}; "
                         "run seed 0 first (D11 part 2)")
    return {"tune": True}


# ---- one run ------------------------------------------------------------------------------------------------
def run(setting: Setting, fold: int, seed: int, *, data: Data, out_dir: Path, folds_dir: Path = FOLDS_DIR,
        models_dir: Path | None = None, cache_dir: Path = CACHE_DIR, preprocess_dir: Path = PREPROCESS_DIR,
        inputs_mode: str = "auto", device: str = "cpu", threads: int = 1, max_seconds: float | None = None,
        test_shots: int | None = None, force: bool = False, limits: Limits | None = None,
        tuning_dir: Path = TUNING_DIR, chunk_rows: int = CHUNK_ROWS, log=log_to_stdout) -> dict:
    """Run one E0 run and write its result file; returns the result. See the module docstring."""
    limits = limits or Limits()
    out_dir = Path(out_dir)
    run_id = setting.run_id(fold, seed)
    path = out_dir / "runs" / f"{run_id}.json"
    if is_done(path) and not force:
        log(f"{run_id}: already finished ({path}), skipped")
        return read_json(path)
    if setting.dataset != data.dataset:
        raise ValueError(f"setting is for {setting.dataset}, data is {data.dataset}")
    t_start = time.perf_counter()
    secs = {}

    def stamp(msg):
        log(f"[{time.perf_counter() - t_start:7.1f} s] {msg}")

    if is_torch(setting.model):
        import torch
        torch.set_num_threads(int(threads))
    stamp(f"{run_id}: start")
    manifest = load_manifest(Path(folds_dir) / f"{setting.dataset}_{setting.protocol}.json")
    if not 0 <= fold < manifest["n_folds"]:
        raise SystemExit(f"fold {fold}: the protocol {setting.protocol} manifest has {manifest['n_folds']} folds")
    # rows of attack types outside the eight families (protocol S: CICIoMT2024's MQTT) are neither trained nor scored
    families, ranges, k = data.families, data.family_ranges, len(data.families)
    pool = data.family_rows(fold_rows(manifest, fold, "train"))
    val_rows = data.family_rows(fold_rows(manifest, fold, "val"))
    test_rows_full = fold_rows(manifest, fold, "test")
    test_rows = data.family_rows(test_rows_full)
    if limits.eval_per_type:
        val_rows = cap_per_label(val_rows, ranges, limits.eval_per_type)
        test_rows = cap_per_label(test_rows, ranges, limits.eval_per_type)
    unseen_types = list(manifest["folds"][fold].get("test_types") or []) if setting.protocol == "B" else []
    plan = plan_settings(setting, fold, seed, out_dir, force=force)      # fails fast if a tuning file is missing

    # inputs and the training sample
    t = time.perf_counter()
    inputs, inputs_source = load_inputs(data, manifest, fold, setting.protocol, inputs_mode, cache_dir=cache_dir,
                                        preprocess_dir=preprocess_dir, exclude=setting.exclude,
                                        suffix=f".{setting.extra_exclude}" if setting.extra_exclude else "",
                                        log=stamp)
    names = inputs.names(setting.features)
    n_cap = min(setting.rows_per_type, limits.rows_per_type or setting.rows_per_type)
    train_ids = cap_per_label(pool, ranges, n_cap)
    df = data.read(train_ids, ["y", *data.input_features])
    X, y = inputs.transform(df, setting.features), df["y"].to_numpy(np.int64)
    es_ids = cap_per_label(val_rows, ranges, ES_PER_TYPE)
    df = data.read(es_ids, ["y", *data.input_features])
    X_es, y_es = inputs.transform(df, setting.features), df["y"].to_numpy(np.int64)
    del df
    counts = np.bincount(y, minlength=k)
    absent = [families[i] for i in range(k) if counts[i] == 0]
    if absent and setting.protocol == "A":
        raise RuntimeError(f"protocol A training sample has no rows of {absent}")
    secs["inputs_and_sample"] = round(time.perf_counter() - t, 1)
    stamp(f"inputs: {inputs_source}; {len(names)} features; training sample {len(y):,} rows "
          f"({n_cap:,} per type at most), early-stopping sample {len(y_es):,}, validation {len(val_rows):,}, "
          f"test {len(test_rows):,}" + (f"; families absent from training: {absent}" if absent else ""))

    common = dict(seed=seed, families=families, allow_absent=setting.protocol in ("B", "S"), limits=limits,
                  max_seconds=max_seconds)

    # settings: tune (seed 0, protocol A) or take them from a tuning file
    t = time.perf_counter()
    if plan.get("tune"):
        trials, fixed = load_tuning(setting.model, tuning_dir)
        ids = list(range(len(trials)))[: limits.trials or None]
        stamp(f"tuning: {len(ids)} trials of {Path(tuning_dir) / (setting.model + '.yaml')}")
        records, best, best_val = [], None, None
        torch_model = is_torch(setting.model)
        pending = []
        for i in ids:
            settings = model_settings(setting, fixed, trials[i])
            m = make_model(setting, len(names), k, 0, settings, device=device, threads=threads)
            t_fit = time.perf_counter()
            fit_info = m.train(X, y, X_es, y_es, **{**common, "seed": 0})
            rec = {"id": i, "settings": trials[i], "fit": fit_info,
                   "seconds_train": round(time.perf_counter() - t_fit, 1)}
            stamp(f"  trial {i}: trained ({rec['seconds_train']} s)")
            pending.append((rec, m))
            if not torch_model:                            # trees: score now, keep only the best model
                best, best_val = _score_pending(pending, records, best, best_val, data, val_rows, inputs, setting,
                                                families, chunk_rows, stamp)
                pending = []
        if pending:                                        # PyTorch: every trial scored in one validation pass
            best, best_val = _score_pending(pending, records, best, best_val, data, val_rows, inputs, setting,
                                            families, chunk_rows, stamp)
        chosen_rec, model = best
        val = best_val
        tuning = {"from": "this run (seed 0 tunes the fold)", "chosen": chosen_rec["id"],
                  "settings": chosen_rec["settings"], "trials": records}
        write_json(tuning_path(out_dir, setting, fold), {
            "format": TUNING_FORMAT, "setting": setting.key(), "model": setting.model, "variant": setting.variant,
            "protocol": "A", "fold": fold, "seed": 0, "run_id": run_id,
            "config": str(Path(tuning_dir) / f"{setting.model}.yaml"),
            "config_sha256": sha256_file(Path(tuning_dir) / f"{setting.model}.yaml"),
            "rule": "best 8-class macro-F1 on the full validation block; ties: lower trial id (D11 part 2)",
            "n_trials": len(ids), "limits": asdict(limits), "trials": records,
            "chosen": chosen_rec["id"], "chosen_settings": chosen_rec["settings"], "finished": now()})
        fit_info = chosen_rec["fit"]
        stamp(f"tuning: trial {chosen_rec['id']} chosen (validation 8-class macro-F1 "
              f"{chosen_rec['val_c8_macro_f1']:.4f})")
    else:
        trials, fixed = load_tuning(setting.model, tuning_dir)
        settings = model_settings(setting, fixed, plan["settings"])
        model = make_model(setting, len(names), k, seed, settings, device=device, threads=threads)
        stamp(f"setting: trial {plan['chosen']} ({plan['from']}); training with seed {seed}")
        fit_info = model.train(X, y, X_es, y_es, **common)
        if setting.train_shots:                            # shot-trained subset (E5): scored exactly, like every VQC
            model.set_shots(None, 0)
        val = score_rows([model], data, val_rows, inputs, setting.features, benign_scores_only=True,
                         chunk_rows=chunk_rows, log=stamp, label="validation")
        tuning = plan
    secs["settings_and_training"] = round(time.perf_counter() - t, 1)
    p_val, s_val_benign = val.p[0], val.score[0]
    val_mc = multiclass(val.y, p_val, families, val.w)
    thresholds = thresholds_from(s_val_benign)
    del X, y

    # the test block, once
    t = time.perf_counter()
    twins_full = twin_mask_of_fold(data, manifest, fold, setting.protocol, cache_dir, log=stamp)
    twins = twins_full[np.searchsorted(test_rows_full, test_rows)]
    test = score_rows([model], data, test_rows, inputs, setting.features, keep_rows=True, chunk_rows=chunk_rows,
                      log=stamp, label="test")
    metrics = evaluate(test.y, test.p[0], test.score[0], families=families, row_ids=test.row_ids,
                       label_ranges=ranges, thresholds=thresholds,
                       # the twin mask is precomputed over the 35 input features (PREREG_E0 section 2):
                       # group 1 = "has a twin in training", so evaluate's no_twin subset is exactly ~twins
                       train_dup_groups=np.ones(1, np.int8), dup_group=twins.astype(np.int8),
                       conflict=test.conflict, unseen_types=unseen_types, w=test.w, dataset=TRAIN_DATASET)
    secs["test"] = round(time.perf_counter() - t, 1)
    stamp(f"test: 8-class macro-F1 {metrics['all']['c8']['macro_f1']:.4f}, c7m "
          f"{metrics['all']['c7m']['macro_f1']:.4f}, attack recall at 1% FPR "
          f"{metrics['all']['binary']['fpr_1pct']['attack_recall']:.4f}; twins {twins.mean():.1%} of test rows")

    # E5: every VQC also scored with 1,024 shots
    shots = TEST_SHOTS if test_shots is None else int(test_shots)
    shot_block = None
    if setting.is_vqc and shots > 0:
        t = time.perf_counter()
        model.set_shots(shots, SHOT_SEED + seed)
        benign_val = rows_in_types(val_rows, ranges, data.benign_types)
        sv = score_rows([model], data, benign_val, inputs, setting.features, benign_scores_only=True,
                        chunk_rows=chunk_rows, log=stamp, label=f"validation benign, {shots} shots")
        st = thresholds_from(sv.score[0])
        ts = score_rows([model], data, test_rows, inputs, setting.features, chunk_rows=chunk_rows, log=stamp,
                        label=f"test, {shots} shots")
        shot_metrics = evaluate(ts.y, ts.p[0], ts.score[0], families=families, row_ids=test.row_ids,
                                label_ranges=ranges, thresholds=st, train_dup_groups=np.ones(1, np.int8),
                                dup_group=twins.astype(np.int8), conflict=test.conflict, unseen_types=unseen_types,
                                w=ts.w, dataset=TRAIN_DATASET)
        model.set_shots(None, 0)
        shot_block = {"shots": shots, "shot_seed": SHOT_SEED + seed,
                      "thresholds_from": "validation benign rows scored with the same shots",
                      "metrics": shot_metrics}
        secs["test_shots"] = round(time.perf_counter() - t, 1)
        stamp(f"test with {shots} shots: 8-class macro-F1 {shot_metrics['all']['c8']['macro_f1']:.4f}")

    models_dir = Path(models_dir) if models_dir is not None else ROOT / "runs" / out_dir.name / "models"
    weights = model.save(models_dir / run_id)
    secs["total"] = round(time.perf_counter() - t_start, 1)
    used = dict(model.settings)
    loop = fit_info.get("loop", {}) if isinstance(fit_info, dict) else {}
    s = {"lr": loop.get("lr"), "weight_decay": loop.get("weight_decay"), "batch_size": loop.get("batch_size"),
         "max_epochs": loop.get("max_epochs"), "patience": loop.get("patience"), "settings": used}
    result = {
        "format": RESULT_FORMAT, "status": "done", "run_id": run_id, "experiment": EXPERIMENT,
        "setting": {"model": setting.model, "task": setting.task, "features": setting.features,
                    "protocol": setting.protocol, "rows_per_type": setting.rows_per_type, "layers": setting.layers,
                    "train_shots": setting.train_shots, "variant": setting.variant,
                    "extra_exclude": setting.extra_exclude, "side_check": setting.is_side_check,
                    "label_map": f"{data.dataset} (8 families); c7m and binary from the 8-class predictions"},
        "params": {"dataset": data.dataset, "data": data.identity(), "protocol": setting.protocol, "fold": fold,
                   "seed": seed, "features": names, "task": setting.task, "model": setting.model,
                   **model.describe(), **s, "n_clients": None, "clients_per_round": None, "partition": None,
                   "rounds": None, "local_steps": None},
        "inputs": {"source": inputs_source, "feature_set": setting.features, "names": names,
                   "exclude": list(setting.exclude)},
        "rows": {"train_pool": int(len(pool)), "train": int(len(train_ids)), "train_per_family":
                 {families[i]: int(counts[i]) for i in range(k)}, "families_absent_from_training": absent,
                 "early_stopping_val": int(len(es_ids)), "val": int(len(val_rows)), "test": int(len(test_rows)),
                 "types_outside_families": sorted(set(data.label_ranges) - set(ranges)),
                 "test_twin_share": float(twins.mean()) if len(twins) else math.nan},
        "limits": asdict(limits) if limits != Limits() else None,
        "tuning": tuning,
        "fit": fit_info,
        "validation": {"rows": int(len(val.y)), "c8_macro_f1": val_mc["macro_f1"], "c8_accuracy": val_mc["accuracy"],
                       "benign_rows": int(len(s_val_benign))},
        "thresholds": thresholds,
        "test": metrics,
        "test_shots": shot_block,
        "unseen_types": unseen_types,
        "weights": str(weights) if weights else None,
        "seconds": secs,
        "environment": environment(device=str(device), threads=int(threads)),
        "finished": now(),
    }
    write_json(path, result)
    stamp(f"{run_id}: done -> {path}")
    return result


def _score_pending(pending, records, best, best_val, data, val_rows, inputs, setting, families, chunk_rows, stamp):
    """Score trained trials on the full validation block in one pass; keep the best (ties: lower trial id)."""
    val = score_rows([m for _, m in pending], data, val_rows, inputs, setting.features, benign_scores_only=True,
                     chunk_rows=chunk_rows, log=stamp, label=f"validation, {len(pending)} trial(s)")
    for j, (rec, m) in enumerate(pending):
        mc = multiclass(val.y, val.p[j], families, val.w)
        rec["val_c8_macro_f1"], rec["val_c8_accuracy"] = mc["macro_f1"], mc["accuracy"]
        records.append(rec)
        score = mc["macro_f1"] if not math.isnan(mc["macro_f1"]) else -math.inf
        best_score = -math.inf if best is None else (best[0]["val_c8_macro_f1"]
                                                     if not math.isnan(best[0]["val_c8_macro_f1"]) else -math.inf)
        if best is None or score > best_score:
            best = (rec, m)
            best_val = Scored(y=val.y, w=val.w, p=[val.p[j]], score=[val.score[j]])
        stamp(f"  trial {rec['id']}: validation 8-class macro-F1 {mc['macro_f1']:.4f}")
    return best, best_val


# ---- protocol C: score each protocol A fold's saved model on an independent dataset ------------------------------
def load_saved_model(setting: Setting, result: dict, n_in: int, n_classes: int, *, weights_root: Path = ROOT,
                     device: str = "cpu", threads: int = 1):
    """The model a finished protocol A run saved (its `weights` file), rebuilt with the run's settings."""
    if not result.get("weights"):
        raise SystemExit(f"{result['run_id']}: no saved weights (Random Forest and logistic regression keep none), "
                         "so protocol C cannot score it without re-training")
    path = Path(result["weights"])
    if not path.is_absolute() or str(path).startswith("/workspace/"):
        path = Path(weights_root) / str(path).replace("/workspace/", "", 1)
    if not path.is_file():
        raise SystemExit(f"{result['run_id']}: weights file not found: {path}")
    trials, fixed = load_tuning(setting.model, TUNING_DIR)
    settings = model_settings(setting, fixed, result["tuning"]["settings"])
    model = make_model(setting, n_in, n_classes, int(result["params"]["seed"]), settings, device=device,
                       threads=threads)
    if is_torch(setting.model):
        import torch
        model.net.load_state_dict(torch.load(path, map_location=device))
    elif setting.model == "xgb":
        import xgboost
        model.net = xgboost.XGBClassifier()
        model.net.load_model(str(path))
        model.present = np.arange(n_classes)   # protocol A trains on every family
    else:
        raise SystemExit(f"{setting.model}: no way to load saved weights")
    return model, path


def run_c(setting: Setting, fold: int, seed: int, *, data: Data, out_dir: Path, a_dir: Path | None = None,
          folds_dir: Path = FOLDS_DIR, preprocess_dir: Path = PREPROCESS_DIR, weights_root: Path = ROOT,
          device: str = "cpu", threads: int = 1, test_shots: int | None = None, force: bool = False,
          limits: Limits | None = None, chunk_rows: int = CHUNK_ROWS, log=log_to_stdout) -> dict:
    """Protocol C (PREREG_E0 section 1; DATA-8b spec section 7.1): score the model of protocol A run
    (`setting.scored`, `fold`, `seed`) on every row of the independent dataset `data`. Nothing is trained or fitted:
      - inputs: fold `fold`'s stored CICIoT2023 DATA-6 settings (results/preprocess/ciciot2023_A_f<fold>.json),
        no refit;
      - thresholds: the protocol A run's own, fitted on fold `fold`'s CICIoT2023 validation block;
      - the PREREG_E0 scores (`test`) count the five shared families only (rows with y >= 0); the types outside
        them (CICIoMT2024 MQTT, y = -1) are scored as an extra, binary only (`outside_families`).
    The run ID's fold is the protocol A fold of the scored model (DATA-8b Q3)."""
    limits = limits or Limits()
    if setting.protocol != "C":
        raise ValueError("run_c scores protocol C runs only")
    out_dir = Path(out_dir)
    a_dir = Path(a_dir) if a_dir is not None else ROOT / "results/e0"     # where the protocol A runs are
    run_id = setting.run_id(fold, seed)
    path = out_dir / "runs" / f"{run_id}.json"
    if is_done(path) and not force:
        log(f"{run_id}: already finished ({path}), skipped")
        return read_json(path)
    t_start = time.perf_counter()
    secs = {}

    def stamp(msg):
        log(f"[{time.perf_counter() - t_start:7.1f} s] {msg}")

    if is_torch(setting.model):
        import torch
        torch.set_num_threads(int(threads))
    stamp(f"{run_id}: start")
    a_setting = setting.scored
    a_id = a_setting.run_id(fold, seed)
    a_path = a_dir / "runs" / f"{a_id}.json"
    if not is_done(a_path):
        raise SystemExit(f"{a_id}: the protocol A run is not finished ({a_path}); protocol C scores its model")
    a_res = read_json(a_path)

    manifest = load_manifest(Path(folds_dir) / f"{data.dataset}_C.json")
    if manifest.get("protocol") != "C" or manifest.get("dataset") != data.dataset:
        raise SystemExit(f"{data.dataset}_C.json is not a protocol C manifest of {data.dataset}")
    # a stale manifest must not silently change the evaluation population: same row count and the same attack-type
    # boundaries as the cleaning report of the data being scored
    m_ranges = {lab: tuple(int(x) for x in v["range"]) for lab, v in manifest["labels"].items()}
    if int(manifest["n_rows"]) != data.n_rows or m_ranges != dict(data.label_ranges):
        raise SystemExit(f"{data.dataset}_C.json does not match the cleaning report: n_rows {manifest['n_rows']:,} vs "
                         f"{data.n_rows:,}; attack-type ranges {'equal' if m_ranges == dict(data.label_ranges) else 'differ'}")
    test_rows = fold_rows(manifest, 0, "test")
    if limits.eval_per_type:
        test_rows = cap_per_label(test_rows, data.label_ranges, limits.eval_per_type)
    families, ranges, k = data.families, data.label_ranges, len(data.families)

    # inputs: the scored fold's CICIoT2023 DATA-6 settings, exactly as stored (no refit on this dataset)
    from fqml.data.preprocess import Preprocessor
    pre_path = Path(preprocess_dir) / f"{TRAIN_DATASET}_A_f{fold}.json"
    if not pre_path.is_file():
        raise SystemExit(f"{pre_path} is missing: protocol C uses fold {fold}'s protocol A settings")
    pre = Preprocessor.from_json(pre_path)
    if set(getattr(pre, "exclude", EXCLUDE) or ()) != set(EXCLUDE):
        raise SystemExit(f"{pre_path} excludes {sorted(pre.exclude)}, the runner expects {sorted(EXCLUDE)}")
    inputs = Data6(pre, data.report["features"], str(pre_path.relative_to(ROOT)) if pre_path.is_relative_to(ROOT)
                   else str(pre_path))
    names = inputs.names(setting.features)
    if names != list(a_res["params"]["features"]):
        raise SystemExit(f"{pre_path}: features {names} differ from the scored run's {a_res['params']['features']}")
    missing = sorted(set(pre.features) - set(data.columns))
    if missing:
        raise SystemExit(f"{data.dataset} lacks input features {missing}")

    model, weights = load_saved_model(a_setting, a_res, len(names), k, weights_root=weights_root, device=device,
                                      threads=threads)
    thresholds = {kk: float(v) for kk, v in a_res["thresholds"].items()}
    stamp(f"scoring {a_id} ({weights}) on {len(test_rows):,} {data.dataset} rows; inputs {inputs.origin}; "
          f"thresholds from {a_id} (fold {fold} {TRAIN_DATASET} validation)")

    def score_all(label):
        t = time.perf_counter()
        sc = score_rows([model], data, test_rows, inputs, setting.features, keep_rows=True, chunk_rows=chunk_rows,
                        log=stamp, label=label)
        return sc, round(time.perf_counter() - t, 1)

    def blocks(sc, thr):
        y, p, s_, w = sc.y, sc.p[0], sc.score[0], sc.w
        shared = y >= 0
        shared_ranges = {lab: r for lab, r in ranges.items() if data.report["per_label"][lab]["y"] >= 0}
        outside_ranges = {lab: r for lab, r in ranges.items() if data.report["per_label"][lab]["y"] < 0}
        main_block = evaluate(y[shared], p[shared], s_[shared], families=families, row_ids=sc.row_ids[shared],
                              label_ranges=shared_ranges, thresholds=thr, train_dup_groups=None, dup_group=None,
                              conflict=sc.conflict[shared] if sc.conflict is not None else None, w=w[shared],
                              dataset=TRAIN_DATASET)
        outside = None
        if outside_ranges:
            from fqml.eval.metrics import per_type
            o = ~shared
            pt = per_type(sc.row_ids[o], y[o], p[o], s_[o], outside_ranges, thr, families=families, w=w[o])
            total = w[o].sum()
            outside = {"families": sorted({data.report["per_label"][lab]["family"] for lab in outside_ranges}),
                       "rows": int(o.sum()), "scores": "binary only (DATA-8b section 7.1), not in the PREREG_E0 "
                                                       "comparisons",
                       **{f"detected_{tn}": (float(w[o][s_[o] > float(t)].sum() / total) if total else math.nan)
                          for tn, t in thr.items()},
                       "detected_at_default": float(w[o][p[o] != 0].sum() / total) if total else math.nan,
                       **{f"mean_detected_{tn}": pt[f"mean_detection_{tn}"] for tn in thr},
                       "per_type": {lab: {kk: e[kk] for kk in e if kk.startswith("detection_") or kk == "rows"}
                                    for lab, e in pt["types"].items()}}
        return main_block, outside

    test, secs["test"] = score_all("test")
    metrics, outside = blocks(test, thresholds)
    stamp(f"test (shared families): 8-class macro-F1 {metrics['all']['c8']['macro_f1']:.4f}, attack recall at 1% "
          f"FPR {metrics['all']['binary']['fpr_1pct']['attack_recall']:.4f}"
          + (f"; outside families detected at 1% FPR {outside['detected_fpr_1pct']:.4f}" if outside else ""))

    # E5: a VQC is also scored with 1,024 shots, with the shot thresholds of its protocol A run
    shots = TEST_SHOTS if test_shots is None else int(test_shots)
    shot_block = None
    if setting.is_vqc and shots > 0 and a_res.get("test_shots"):
        if int(a_res["test_shots"]["shots"]) != shots:
            raise SystemExit(f"{a_id} was scored with {a_res['test_shots']['shots']} shots, not {shots}")
        st = {kk: float(v) for kk, v in a_res["test_shots"]["metrics"]["thresholds"].items()}
        model.set_shots(shots, SHOT_SEED + seed)
        ts, secs["test_shots"] = score_all(f"test, {shots} shots")
        model.set_shots(None, 0)
        sm, so = blocks(ts, st)
        shot_block = {"shots": shots, "shot_seed": SHOT_SEED + seed,
                      "thresholds_from": f"{a_id}: fold {fold} {TRAIN_DATASET} validation benign rows, same shots",
                      "metrics": sm, "outside_families": so}

    secs["total"] = round(time.perf_counter() - t_start, 1)
    result = {
        "format": RESULT_FORMAT, "status": "done", "run_id": run_id, "experiment": EXPERIMENT,
        "setting": {"model": setting.model, "task": setting.task, "features": setting.features, "protocol": "C",
                    "rows_per_type": setting.rows_per_type, "layers": setting.layers,
                    "train_shots": setting.train_shots, "variant": setting.variant, "extra_exclude": "",
                    "side_check": False,
                    "label_map": f"{data.dataset} (the 8 {TRAIN_DATASET} families; types outside them: y < 0)"},
        "params": {**a_res["params"], "dataset": data.dataset, "data": data.identity(), "protocol": "C",
                   "fold": fold, "seed": seed},
        "scored_run": {"run_id": a_id, "result": str(a_path), "weights": str(weights),
                       "weights_sha256": sha256_file(weights), "trained_on": TRAIN_DATASET,
                       "fold_meaning": "the protocol A fold of the scored model (DATA-8b Q3)"},
        "inputs": {"source": f"DATA-6 ({inputs.origin}), fold {fold} of {TRAIN_DATASET} protocol A, not refitted",
                   "feature_set": setting.features, "names": names, "exclude": list(EXCLUDE),
                   "settings_sha256": sha256_file(pre_path)},
        "rows": {"test": int(len(test_rows)), "test_shared_families": int((test.y >= 0).sum()),
                 "test_outside_families": int((test.y < 0).sum()), "manifest": f"{data.dataset}_C.json",
                 "train_from": manifest.get("train_from")},
        "limits": asdict(limits) if limits != Limits() else None,
        "tuning": a_res.get("tuning"),
        "fit": None,
        "thresholds": thresholds,
        "thresholds_from": f"{a_id}: fold {fold} {TRAIN_DATASET} validation benign rows (never {data.dataset})",
        "test": metrics,
        "outside_families": outside,
        "test_shots": shot_block,
        "unseen_types": [],
        "weights": None,
        "seconds": secs,
        "environment": environment(device=str(device), threads=int(threads)),
        "finished": now(),
    }
    write_json(path, result)
    stamp(f"{run_id}: done -> {path}")
    return result


# ---- command line ----------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Run ONE E0 run (EXP-0). See the module docstring.")
    ap.add_argument("--model", required=True, help="vqc, vqc_lin, vqc_noent, mlp_p64 ... mlp_p3000, mlp_large, "
                                                   "rff, lr, rf, xgb")
    ap.add_argument("--features", default="top8", choices=("top8", "all"))
    ap.add_argument("--task", default="c8", choices=("c8",), help="only 8-class models are trained (D11 part 2)")
    ap.add_argument("--protocol", default="A", choices=("A", "B", "C", "S"),
                    help="C: score the saved protocol A model of this fold and seed on --dataset ciciomt2024; "
                         "S: train and test on ciciomt2024's site split (FED-8, fold 0)")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rows-per-type", "--size", dest="rows_per_type", type=int, default=DEFAULT_ROWS_PER_TYPE,
                    help="N, training rows per attack type (D11 part 2: 5000; 50000 for reference models)")
    ap.add_argument("--layers", type=int, default=3, help="VQC depth (2 and 4: side check)")
    ap.add_argument("--train-shots", type=int, default=0, help="VQC trained with shots (E5 subset: 1024)")
    ap.add_argument("--test-shots", type=int, default=TEST_SHOTS, help="VQC test-time shots (E5); 0 = skip")
    ap.add_argument("--exclude", default="", help="named extra exclude set (protocol B sensitivity check, "
                                                  f"PREREG_E0 section 7): {', '.join(EXCLUDE_SETS)}; "
                                                  "default none (main runs)")
    ap.add_argument("--dataset", default="ciciot2023", choices=sorted(DATASETS))
    ap.add_argument("--data", default=None, help="cleaned file (default: the dataset's v1 parquet)")
    ap.add_argument("--report", default=None, help="cleaning report (default: the dataset's v1 report)")
    ap.add_argument("--inputs", default="auto", choices=INPUT_MODES)
    ap.add_argument("--out-dir", default=None, help="default results/e0 (results/e0_standin with the stand-in "
                                                    "inputs, runs/e0_smoke with --smoke)")
    ap.add_argument("--cache-dir", default=str(CACHE_DIR))
    ap.add_argument("--folds-dir", default=str(FOLDS_DIR))
    ap.add_argument("--models-dir", default=None, help="default runs/<out-dir name>/models")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0 or auto")
    ap.add_argument("--max-seconds", type=float, default=None, help="time limit per training (H-10)")
    ap.add_argument("--force", action="store_true", help="run again even if the result file is finished")
    ap.add_argument("--smoke", action="store_true", help="tiny pipeline check: 200 training and 500 evaluation "
                                                         "rows per type, 2 trials, 3 epochs; written to runs/e0_smoke")
    a = ap.parse_args(argv)

    if a.exclude and a.exclude not in EXCLUDE_SETS:
        raise SystemExit(f"unknown exclude set; allowed: {', '.join(EXCLUDE_SETS)}")
    if a.protocol in ("C", "S") and a.dataset == TRAIN_DATASET:
        a.dataset = "ciciomt2024"                          # protocols C and S test on the independent dataset
    try:
        setting = Setting(a.model, a.features, a.protocol, a.task, a.rows_per_type, a.layers, a.train_shots,
                          a.dataset, a.exclude)
    except ValueError as e:
        if not a.exclude:
            raise
        raise SystemExit(str(e)) from None
    data = Data.load(a.dataset, a.data, a.report)
    device = a.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    mode = a.inputs
    if mode == "auto":
        mode = "data6" if importlib.util.find_spec("fqml.data.preprocess") is not None else "stand-in"
    if mode == "stand-in":
        print("NOTE: DATA-6 preprocessing is not used; inputs come from the stand-in (results are not E0 results).")
    if a.out_dir:
        out_dir = Path(a.out_dir)
    elif a.smoke:
        out_dir = ROOT / "runs/e0_smoke"
    else:
        out_dir = ROOT / ("results/e0_standin" if mode == "stand-in" else "results/e0")
    if setting.protocol == "C":
        return run_c(setting, a.fold, a.seed, data=data, out_dir=out_dir, folds_dir=Path(a.folds_dir),
                     device=device, threads=a.threads, test_shots=a.test_shots, force=a.force,
                     limits=SMOKE if a.smoke else None)
    return run(setting, a.fold, a.seed, data=data, out_dir=out_dir, folds_dir=Path(a.folds_dir),
               models_dir=a.models_dir, cache_dir=Path(a.cache_dir), inputs_mode=mode, device=device,
               threads=a.threads, max_seconds=a.max_seconds, test_shots=a.test_shots, force=a.force,
               limits=SMOKE if a.smoke else None)


if __name__ == "__main__":
    main()
