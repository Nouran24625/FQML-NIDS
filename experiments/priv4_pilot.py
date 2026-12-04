"""PRIV-4 privacy pilot: one DP-SGD run per command (plan: docs/notes/PRIV4_plan.md, fixed before any run). Owner: Nouran.

    python -m experiments.priv4_pilot --model vqc --epsilon 8 --seed 0          # one run, protocol A fold 0
    python -m experiments.priv4_pilot --tune-logreg                             # logreg's non-private tuning, once
    python -m experiments.priv4_pilot --model mlp_p64 --epsilon 1 --seed 0 --smoke   # 2-epoch pipeline check

One run, in order (E0's own pieces from fqml.exp.e0, so rows, inputs and scoring are E0's):
  1. Fold rows from the manifest; DATA-6 inputs (top 8); training sample N = 5,000 per attack type; E0's fixed
     early-stopping sample (2,000 validation rows per type).
  2. The model's non-private tuned setting (D13): from E0's fold-0 tuning file (--tuning-dir), or for `logreg`
     from this script's own tuning (--tune-logreg). The file's path, sha256, chosen trial and the commit that
     wrote it go into the result.
  3. fqml.privacy.dpsgd.dp_fit for every model (D13: Poisson q = 256/n, C = 1, delta = 1e-6, RDP + PRV,
     sigma for 100 epochs; epsilon = inf: no clipping, no noise). Early stopping: patience 10 on the
     early-stopping sample, best weights kept.
  4. Thresholds at 1% / 0.1% FPR from the full validation block; the test block scored once
     (fqml.eval.metrics.evaluate). No shot scoring.
  5. One result file <out>/runs/<run id>.json with "status": "preliminary" until the PRIV-4 PR is merged.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fqml.data.folds import fold_rows, load_manifest
from fqml.data.rows import cap_per_label
from fqml.eval.metrics import evaluate, multiclass
from fqml.exp import e0
from fqml.exp.results import environment, now, read_json, sha256_file, write_json
from fqml.models.classical import TUNING_DIR, load_tuning

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "fqml-priv4/1"
STATUS = "preliminary"                     # until the PRIV-4 PR is merged (plan note, header)
MODELS = ("vqc", "vqc_noent", "rff", "logreg", "mlp_p64", "mlp_p120", "mlp_p128", "mlp_p256", "mlp_p512",
          "mlp_p1000", "mlp_p3000")
EPSILONS = (math.inf, 8.0, 4.0, 1.0)
# D13 (as amended on PR #67: wording of the privacy unit only)
DELTA, CLIP, BATCH, MAX_EPOCHS, PATIENCE = 1e-6, 1.0, 256, 100, 10
D13 = {"delta": DELTA, "clip": CLIP, "expected_batch": BATCH, "sampling": "Poisson, q = B / n",
       "accountant": "RDP (opacus 1.6.0), PRV beside it", "sigma_calibrated_for_epochs": MAX_EPOCHS,
       "privacy_unit": "one row; example-level only, no device- or site-level claim", "decision": "D13 (PR #67)"}
FEATURES, PROTOCOL, DATASET = "top8", "A", "ciciot2023"
DEFAULT_TUNING = Path.home() / "FQML-NIDS-data6/results/e0_preliminary/tuning"
DEFAULT_OUT = ROOT / "results/priv4_preliminary"
SMOKE = e0.Limits(rows_per_type=200, eval_per_type=500, trials=2, max_epochs=2, patience=2)


def eps_tag(eps: float) -> str:
    return "inf" if math.isinf(eps) else f"{eps:g}"


def run_id(model: str, eps: float, fold: int, seed: int) -> str:
    return f"PRIV4-{DATASET}-{model}-c8.{FEATURES}.eps{eps_tag(eps)}-{PROTOCOL}-f{fold}-s{seed}"


def logreg_tuning_path(out_dir: Path, fold: int, smoke: bool = False) -> Path:
    return Path(out_dir) / "tuning" / f"PRIV4-{DATASET}-logreg-c8.{FEATURES}-{PROTOCOL}-f{fold}{'.smoke' if smoke else ''}.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tuned_setting(model: str, fold: int, tuning_dir: Path, out_dir: Path, smoke: bool = False) -> dict:
    """The model's non-private tuned setting and where it came from (path, sha256, trial, commit)."""
    if model == "logreg":
        path = logreg_tuning_path(out_dir, fold, smoke)
        if not path.is_file():
            raise SystemExit(f"{path} is missing: run  python -m experiments.priv4_pilot --tune-logreg --fold {fold}")
        t = read_json(path)
        git = (t.get("environment") or {}).get("git") or {}
        commit_from = str(path)
    else:
        path = Path(tuning_dir) / f"E0-{DATASET}-{model}-c8.{FEATURES}-{PROTOCOL}-f{fold}.json"
        if not path.is_file():
            raise SystemExit(f"{path} is missing: PRIV-4 uses E0's fold-{fold} tuning (D13: non-private tuned lr)")
        t = read_json(path)
        run_file = path.parent.parent / "runs" / f"{t['run_id']}.json"       # E0 tuning files carry no commit
        git = (read_json(run_file).get("environment") or {}).get("git") or {} if run_file.is_file() else {}
        commit_from = str(run_file) if run_file.is_file() else None
    if t.get("fold") not in (None, fold) or t.get("protocol", PROTOCOL) != PROTOCOL:
        raise SystemExit(f"{path} is for fold {t.get('fold')} protocol {t.get('protocol')}, not A fold {fold}")
    return {"file": str(path), "sha256": _sha256(path), "chosen": t["chosen"], "settings": t["chosen_settings"],
            "commit": git.get("commit"), "dirty": git.get("dirty"), "commit_from": commit_from,
            "config": t.get("config"), "config_sha256": t.get("config_sha256")}


def _float(v, default=0.0) -> float:
    return default if v is None else float(v)                 # YAML can hand '1e-05' over as a string


class Fold:
    """Rows, inputs and samples of one fold, read once (E0's choices)."""

    def __init__(self, data: e0.Data, fold: int, *, folds_dir, cache_dir, inputs_mode, limits, log):
        self.data, self.fold = data, fold
        self.manifest = load_manifest(Path(folds_dir) / f"{DATASET}_{PROTOCOL}.json")
        ranges = data.label_ranges
        self.pool = fold_rows(self.manifest, fold, "train")
        self.val_rows = fold_rows(self.manifest, fold, "val")
        self.test_rows_full = fold_rows(self.manifest, fold, "test")
        self.test_rows = self.test_rows_full
        if limits.eval_per_type:
            self.val_rows = cap_per_label(self.val_rows, ranges, limits.eval_per_type)
            self.test_rows = cap_per_label(self.test_rows_full, ranges, limits.eval_per_type)
        self.inputs, self.inputs_source = e0.load_inputs(data, self.manifest, fold, PROTOCOL, inputs_mode,
                                                         cache_dir=cache_dir, log=log)
        self.names = self.inputs.names(FEATURES)
        n_cap = min(e0.DEFAULT_ROWS_PER_TYPE, limits.rows_per_type or e0.DEFAULT_ROWS_PER_TYPE)
        self.train_ids = cap_per_label(self.pool, ranges, n_cap)
        df = data.read(self.train_ids, ["y", *data.input_features])
        self.X, self.y = self.inputs.transform(df, FEATURES), df["y"].to_numpy(np.int64)
        self.es_ids = cap_per_label(self.val_rows, ranges, e0.ES_PER_TYPE)
        df = data.read(self.es_ids, ["y", *data.input_features])
        self.X_es, self.y_es = self.inputs.transform(df, FEATURES), df["y"].to_numpy(np.int64)
        self.counts = np.bincount(self.y, minlength=len(data.families))
        if (self.counts == 0).any():
            raise RuntimeError("protocol A training sample misses a family")

    def rows_block(self) -> dict:
        fams = self.data.families
        return {"train_pool": int(len(self.pool)), "train": int(len(self.train_ids)),
                "train_per_family": {fams[i]: int(self.counts[i]) for i in range(len(fams))},
                "early_stopping_val": int(len(self.es_ids)), "val": int(len(self.val_rows)),
                "test": int(len(self.test_rows))}


# ---- one PRIV-4 run ----------------------------------------------------------------------------------------
def run(model_name: str, eps: float, seed: int, *, data: e0.Data, fold: int = 0, out_dir=DEFAULT_OUT,
        tuning_dir=DEFAULT_TUNING, folds_dir=e0.FOLDS_DIR, cache_dir=e0.CACHE_DIR, inputs_mode="data6",
        threads: int = 1, limits: e0.Limits | None = None, force=False, chunk_rows=e0.CHUNK_ROWS,
        log=e0.log_to_stdout) -> dict:
    import torch
    from fqml.privacy.dpsgd import dp_fit

    if model_name not in MODELS:
        raise SystemExit(f"model {model_name!r} is not in the PRIV-4 run list {MODELS}")
    if not (math.isinf(eps) or eps > 0):
        raise SystemExit("epsilon must be > 0 or inf")
    limits = limits or e0.Limits()
    out_dir = Path(out_dir)
    rid = run_id(model_name, eps, fold, seed) + (".smoke" if limits != e0.Limits() else "")
    path = out_dir / "runs" / f"{rid}.json"
    if path.is_file() and read_json(path).get("status") in (STATUS, "done") and not force:
        log(f"{rid}: already finished ({path}), skipped")
        return read_json(path)
    t0 = time.perf_counter()
    secs = {}

    def stamp(msg):
        log(f"[{time.perf_counter() - t0:7.1f} s] {msg}")

    torch.set_num_threads(int(threads))
    stamp(f"{rid}: start")
    tuning = tuned_setting(model_name, fold, tuning_dir, out_dir, smoke=limits != e0.Limits())   # fails fast
    t = time.perf_counter()
    f = Fold(data, fold, folds_dir=folds_dir, cache_dir=cache_dir, inputs_mode=inputs_mode, limits=limits, log=stamp)
    secs["inputs_and_sample"] = round(time.perf_counter() - t, 1)
    stamp(f"inputs: {f.inputs_source}; training sample {len(f.y):,}, early-stopping {len(f.y_es):,}, "
          f"validation {len(f.val_rows):,}, test {len(f.test_rows):,}")

    _, fixed = load_tuning(model_name)
    settings = {**fixed, **tuning["settings"]}
    model = e0.TorchModel(model_name, len(f.names), len(data.families), seed, settings)
    lr, wd = _float(settings["lr"]), _float(settings.get("weight_decay"))
    max_epochs = min(MAX_EPOCHS, limits.max_epochs or MAX_EPOCHS)
    patience = min(PATIENCE, limits.patience or PATIENCE)
    stamp(f"dp_fit: epsilon {eps_tag(eps)}, lr {lr:g}, weight decay {wd:g} (trial {tuning['chosen']} of "
          f"{tuning['file']}), seed {seed}")
    t = time.perf_counter()
    r = dp_fit(model.net, f.X, f.y, len(data.families), target_epsilon=eps, delta=DELTA, clip=CLIP, batch_size=BATCH,
               max_epochs=max_epochs, lr=lr, weight_decay=wd, seed=seed, X_val=f.X_es, y_val=f.y_es,
               patience=patience, class_weighted=True)
    secs["training"] = round(time.perf_counter() - t, 1)
    stamp(f"trained: {len(r.history)} epochs, best epoch {r.best_epoch} (early-stopping macro-F1 {r.best_score:.4f}), "
          f"{r.stopped_because}; epsilon spent {r.epsilon:.3f} (PRV {r.epsilon_prv}), sigma {r.noise_multiplier:.4f}, "
          f"clipped share {r.clipped_share:.3f}")

    t = time.perf_counter()
    val = e0.score_rows([model], data, f.val_rows, f.inputs, FEATURES, benign_scores_only=True, chunk_rows=chunk_rows,
                        log=stamp, label="validation")
    val_mc = multiclass(val.y, val.p[0], data.families, val.w)
    thresholds = e0.thresholds_from(val.score[0])
    secs["validation"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    twins_full = e0.twin_mask_of_fold(data, f.manifest, fold, PROTOCOL, cache_dir, log=stamp)
    twins = twins_full[np.searchsorted(f.test_rows_full, f.test_rows)] if limits.eval_per_type else twins_full
    test = e0.score_rows([model], data, f.test_rows, f.inputs, FEATURES, keep_rows=True, chunk_rows=chunk_rows,
                         log=stamp, label="test")
    metrics = evaluate(test.y, test.p[0], test.score[0], families=data.families, row_ids=test.row_ids,
                       label_ranges=data.label_ranges, thresholds=thresholds, train_dup_groups=np.ones(1, np.int8),
                       dup_group=twins.astype(np.int8), conflict=test.conflict, w=test.w, dataset=data.dataset)
    secs["test"] = round(time.perf_counter() - t, 1)
    secs["total"] = round(time.perf_counter() - t0, 1)
    primary = {"c8_macro_f1": metrics["all"]["c8"]["macro_f1"],
               "mean_detection_fpr_1pct": metrics["per_type"]["mean_detection_fpr_1pct"],
               "c8_macro_f1_no_twin": metrics["no_twin"]["c8"]["macro_f1"],
               "mean_detection_fpr_0.1pct": metrics["per_type"]["mean_detection_fpr_0.1pct"],
               "c7m_macro_f1": metrics["all"]["c7m"]["macro_f1"]}
    stamp(f"test: 8-class macro-F1 {primary['c8_macro_f1']:.4f}, mean detection at 1% FPR "
          f"{primary['mean_detection_fpr_1pct']:.4f}")
    dp = {k: v for k, v in asdict(r).items() if k != "history"}
    dp["target_epsilon"] = None if math.isinf(eps) else eps
    for k in ("epsilon", "clip"):
        dp[k] = None if dp[k] is None or math.isinf(dp[k]) else dp[k]
    result = {
        "format": FORMAT, "status": STATUS, "task": "PRIV-4", "plan": "docs/notes/PRIV4_plan.md", "run_id": rid,
        "setting": {"model": model_name, "epsilon": eps_tag(eps), "protocol": PROTOCOL, "fold": fold, "seed": seed,
                    "features": FEATURES, "names": f.names, "task": "c8", "rows_per_type": e0.DEFAULT_ROWS_PER_TYPE},
        "model": {**model.describe(), "settings": {k: v for k, v in settings.items()}},
        "tuning": tuning, "d13": D13,
        "training": {"lr": lr, "weight_decay": wd, "max_epochs": max_epochs, "patience": patience,
                     "class_weighted": True, "optimizer": "Adam", "early_stopping": "macro-F1 on the E0 early-stopping "
                     "sample", **dp, "epochs_run": len(r.history),
                     "history": [{k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in h.items()}
                                 for h in r.history]},
        "inputs": {"source": f.inputs_source, "data": data.identity()},
        "rows": {**f.rows_block(), "test_twin_share": float(twins.mean()) if len(twins) else math.nan},
        "limits": asdict(limits) if limits != e0.Limits() else None,
        "validation": {"rows": int(len(val.y)), "c8_macro_f1": val_mc["macro_f1"], "benign_rows": int(len(val.score[0]))},
        "thresholds": thresholds, "primary": primary, "test": metrics, "seconds": secs,
        "environment": environment(device="cpu", threads=int(threads)), "finished": now(),
    }
    write_json(path, result)
    stamp(f"{rid}: done -> {path}")
    return result


# ---- logreg's non-private tuning (same budget and procedure as E0, D11 part 2) -----------------------------------
def tune_logreg(*, data: e0.Data, fold: int = 0, out_dir=DEFAULT_OUT, folds_dir=e0.FOLDS_DIR, cache_dir=e0.CACHE_DIR,
                inputs_mode="data6", threads=1, limits: e0.Limits | None = None, tuning_dir=ROOT / "configs/tuning",
                chunk_rows=e0.CHUNK_ROWS, log=e0.log_to_stdout) -> dict:
    """The 12 trials of configs/tuning/logreg.yaml, each trained non-privately with E0's loop (seed 0), scored on the
    full validation block in one pass; the best 8-class macro-F1 is kept (ties: lower id), as fqml.exp.e0 does."""
    import torch
    limits = limits or e0.Limits()
    torch.set_num_threads(int(threads))
    t0 = time.perf_counter()

    def stamp(msg):
        log(f"[{time.perf_counter() - t0:7.1f} s] {msg}")

    f = Fold(data, fold, folds_dir=folds_dir, cache_dir=cache_dir, inputs_mode=inputs_mode, limits=limits, log=stamp)
    trials, fixed = load_tuning("logreg", tuning_dir)
    ids = list(range(len(trials)))[: limits.trials or None]
    stamp(f"tuning logreg: {len(ids)} trials of {Path(tuning_dir) / 'logreg.yaml'}; {f.inputs_source}")
    pending = []
    for i in ids:
        m = e0.TorchModel("logreg", len(f.names), len(data.families), 0, {**fixed, **trials[i]})
        t = time.perf_counter()
        fit_info = m.train(f.X, f.y, f.X_es, f.y_es, seed=0, families=data.families, allow_absent=False, limits=limits)
        rec = {"id": i, "settings": trials[i], "fit": fit_info, "seconds_train": round(time.perf_counter() - t, 1)}
        stamp(f"  trial {i}: trained ({rec['seconds_train']} s)")
        pending.append((rec, m))
    records = []
    view = type("S", (), {"features": FEATURES})()
    (chosen, _), _ = e0._score_pending(pending, records, None, None, data, f.val_rows, f.inputs, view,
                                        data.families, chunk_rows, stamp)
    path = logreg_tuning_path(out_dir, fold, smoke=limits != e0.Limits())
    out = {"format": "fqml-priv4-tuning/1", "status": STATUS, "model": "logreg", "protocol": PROTOCOL, "fold": fold,
           "seed": 0, "run_id": f"PRIV4-{DATASET}-logreg-c8.{FEATURES}-{PROTOCOL}-f{fold}-tuning",
           "config": str(Path(tuning_dir) / "logreg.yaml"), "config_sha256": sha256_file(Path(tuning_dir) / "logreg.yaml"),
           "rule": "best 8-class macro-F1 on the full validation block; ties: lower trial id (D11 part 2, as E0)",
           "trainer": "fqml.train.loop.fit (E0's loop), non-private", "inputs": f.inputs_source,
           "rows": f.rows_block(), "n_trials": len(ids), "limits": asdict(limits), "trials": records,
           "chosen": chosen["id"], "chosen_settings": chosen["settings"],
           "environment": environment(device="cpu", threads=int(threads)), "finished": now()}
    write_json(path, out)
    stamp(f"tuning logreg: trial {chosen['id']} chosen (validation 8-class macro-F1 {chosen['val_c8_macro_f1']:.4f})"
          f" -> {path}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="One PRIV-4 run (docs/notes/PRIV4_plan.md).")
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--epsilon", type=float, help="8, 4, 1 or inf")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tune-logreg", action="store_true", help="run logreg's non-private tuning (once per fold)")
    ap.add_argument("--tuning-dir", default=str(DEFAULT_TUNING), help="E0 fold tuning files")
    ap.add_argument("--out-dir", default=None, help="default results/priv4_preliminary (runs/priv4_smoke with --smoke)")
    ap.add_argument("--inputs", default="data6", choices=("data6", "stand-in"))
    ap.add_argument("--cache-dir", default=str(e0.CACHE_DIR))
    ap.add_argument("--folds-dir", default=str(e0.FOLDS_DIR))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="200 training and 500 evaluation rows per type, 2 epochs "
                                                         "(2 trials for --tune-logreg)")
    a = ap.parse_args(argv)
    data = e0.Data.load(DATASET)
    limits = SMOKE if a.smoke else None
    out_dir = Path(a.out_dir) if a.out_dir else (ROOT / "runs/priv4_smoke" if a.smoke else DEFAULT_OUT)
    common = dict(data=data, fold=a.fold, out_dir=out_dir, folds_dir=Path(a.folds_dir), cache_dir=Path(a.cache_dir),
                  inputs_mode=a.inputs, threads=a.threads, limits=limits)
    if a.tune_logreg:
        return tune_logreg(**common)
    if a.model is None or a.epsilon is None or a.seed is None:
        ap.error("--model, --epsilon and --seed are required (or --tune-logreg)")
    return run(a.model, a.epsilon, a.seed, tuning_dir=Path(a.tuning_dir), force=a.force, **common)


if __name__ == "__main__":
    main()
