"""Federated runs scored like E0 (FED-1 and FED-4 finals). Owner: Kareem. Reviewers: Sheghaf (EXP-0), Nouran.

    python -m experiments.fed_final --model mlp_p64 --split sites --protocol A --fold 0 --seed 0
    python -m experiments.fed_final --model vqc --split sitesfam --protocol B --fold 2 --seed 1
    python -m experiments.fed_final --model mlp_p64 --split sites --protocol A --fold 0 --seed 0 --smoke

One command = one model, one split, one fold, one seed, and four ways of training it on the same rows:
  fedavg         batched FedAvg (D3) over the split's clients; each client starts a fresh Adam every round
  local          every client alone (FED-7); one model per client, one Adam each for the whole run
  central        every training row pooled, one Adam for the whole run (the upper bound the privacy constraint
                 forbids)
  central_reset  every training row pooled, with FedAvg's optimizer schedule (a fresh Adam every round, the same
                 rounds and local steps): the gap central -> central_reset is what resetting Adam costs, the gap
                 central_reset -> fedavg is what not pooling the rows costs. On EXP-0's stand-in inputs (protocol
                 A fold 0, IID, mlp_p64, lr 0.01, 1,000 validation rows per type) FedAvg 0.43, central 0.51,
                 central_reset 0.44 macro-F1: the IID gap was the optimizer, not the federation.

Everything except the training step is EXP-0's (fqml.exp.e0), so a federated number and an E0 number are comparable:
  - rows: the fold's training pool capped at N rows per attack type (cap_per_label, D11 part 1), the full validation
    block and the test block from the committed manifest;
  - inputs: the fold's DATA-6 preprocessing, or EXP-0's labelled stand-in until DATA-6 is on main (then the files go
    to results/fed_final_standin/, never to results/fed_final/);
  - class weights 1 / sqrt(family count) (D11 part 1);
  - alarm thresholds at 1% and 0.1% FPR from the full validation block's benign rows, per model;
  - the test block scored ONCE with fqml.eval.metrics.evaluate: all rows, rows with no twin in the fold's training
    block, conflict == 0, per attack type, and the unseen types under protocol B;
  - every VQC also scored with 1,024 shots (E5).
The batched loop is checked against the sequential reference on this data before round 1 (Phase 0 amendment 8).

Learning rate: the one EXP-0 chose for the same model and fold (its tuning file in results/e0[_standin]/tuning, or
the protocol A majority for protocol B) when it exists; otherwise a fixed value (0.003 for the VQCs, 0.01 for the
rest, results/FED_FIRST_PASS.md section 1b), recorded in the result file as "lr_from".

Result files (fqml-e0-result/1, INTERFACES 5): <out>/runs/<run ID>.json for fedavg and central, with the run ID's
variant carrying the split and the arm (E0-ciciot2023-mlp_p64-c8.top8.sites.fedavg-A-f0-s0; the pooled arms central
and central_reset do not depend on the split, so they are trained once per fold and seed and stored under "iid":
E0-ciciot2023-mlp_p64-c8.top8.iid.central-A-f0-s0), and
<out>/runs_local/<run ID>.json for local (one score block per client in "clients", plus each client's attack
types in "site_types", so "types this client never held" can be scored from "per_type"). FedAvg and centralised are
scored on the full validation and test blocks, as E0 is; the local clients (10 or 50 models) on at most 20,000 rows
per attack type of each block, spread over time (cap_per_label), recorded under "rows". The results log reads the
runs/ folder: `python -m fqml.exp.results --dirs results/fed_final --out results/results_log_fed.csv`.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.fed3_partitions import native_of
from experiments.fed6_zero_attacker import ALIASES
from fqml.data.folds import fold_rows, load_manifest
from fqml.data.label_maps import load_label_map
from fqml.data.rows import cap_per_label
from fqml.eval.metrics import evaluate, multiclass
from fqml.exp import e0
from fqml.exp.results import RESULT_FORMAT, environment, is_done, now, read_json, write_json
from fqml.fl.batched import predict_proba, run_fedavg
from fqml.fl.equivalence import compare_modes, passed, sqrt_class_weights
from fqml.fl.partition import dirichlet_partition, iid_partition, sites_partition
from fqml.models.classical import VQC_LAYOUT, build, is_torch
from fqml.utils.run_id import make_run_id

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("central", "central_reset", "fedavg", "local")    # the pooled arms first: other tasks of the same fold reuse them
POOLED = ("central", "central_reset")   # independent of the split: stored once per fold and seed, under "iid"


def arm_split(arm, split):
    """The split a result file is named after: the pooled arms do not depend on the split, so every split of a
    fold and seed shares one file (named "iid"); a task of another split finds it and does not train it again."""
    return "iid" if arm in POOLED else split
SPLITS = ("iid", "dir0.5", "sites", "sitesfam")
FIXED_LR = {"vqc": 0.003, "vqc_lin": 0.003, "vqc_noent": 0.003}       # FED_FIRST_PASS section 1b; others 0.01
ROUNDS, LOCAL_STEPS, BATCH = 100, 50, 64
SMOKE = e0.Limits(rows_per_type=200, eval_per_type=500)
LOCAL_EVAL_PER_TYPE = 20_000           # local-only: every client model scored on this sample, not the full blocks


class Weights:
    """One set of weights of a factory model, with EXP-0's model interface (proba, set_shots) for score_rows."""

    def __init__(self, net, params):
        self.net, self.params = net, {n: v.detach() for n, v in params.items()}

    def proba(self, X) -> np.ndarray:
        return predict_proba(self.net, self.params, torch.as_tensor(np.asarray(X), dtype=torch.float32))

    def set_shots(self, shots, seed):
        self.net.shots = int(shots) if shots else None
        self.net.shot_generator = torch.Generator().manual_seed(int(seed)) if shots else None


def make_split(split, native, y, seed):
    """The client partition of experiments.fed6_zero_attacker.splits, built only for the split asked for."""
    if split == "iid":
        return iid_partition(len(y), 50, seed)
    if split == "dir0.5":
        return dirichlet_partition(y, 50, 0.5, seed)
    if split == "sites":
        return sites_partition(native, 10, 8, seed)[0]
    _, fam_of = load_label_map("ciciot2023")
    return sites_partition(native, 10, 3, seed, groups={t: fam_of[t] for t in fam_of if t != "BenignTraffic"})[0]


def run_id(model, split, arm, protocol, fold, seed, features="top8", rows_per_type=e0.DEFAULT_ROWS_PER_TYPE,
           dataset="ciciot2023"):
    v = e0.Setting(model, features, protocol, "c8", rows_per_type, dataset=dataset).variant
    return make_run_id(e0.EXPERIMENT, dataset, model, f"{v}.{split.replace('.', '')}.{arm}", protocol, fold, seed)


def learning_rate(model, protocol, fold, e0_dir: Path, lr=None) -> tuple[float, str]:
    """(lr, where it came from): --lr, else EXP-0's choice for this model and fold, else the fixed value."""
    if lr is not None:
        return float(lr), "command line"
    setting = e0.Setting(model, "top8", protocol)
    try:
        if protocol == "B":
            plan = e0.majority_choice(e0_dir, setting)
        else:
            path = e0.tuning_path(e0_dir, setting, fold)
            t = read_json(path) if path.is_file() else None
            plan = {"settings": t["chosen_settings"], "from": str(path)} if t else None
        if plan and "lr" in plan["settings"]:
            return float(plan["settings"]["lr"]), f"EXP-0 tuning ({plan['from']})"
    except SystemExit:                                  # protocol A tuning files of some folds are missing
        pass
    return FIXED_LR.get(model, 0.01), "fixed (no EXP-0 tuning file yet)"


def test_metrics(models, data, manifest, fold, protocol, inputs, val_rows, test_rows, test_full, twins, families,
                 unseen, shots, seed, chunk_rows, log):
    """Thresholds from the validation block's benign rows (per model), then one pass over the test block.
    `twins`: one mask over `test_rows` for every model, or a list with one mask per model (FED-8: the models were
    trained on different rows)."""
    per_model = twins if isinstance(twins, list) else [twins] * len(models)
    val = e0.score_rows(models, data, val_rows, inputs, "top8", benign_scores_only=True, chunk_rows=chunk_rows,
                        log=log, label="validation")
    thr = [e0.thresholds_from(s) for s in val.score]
    val_mc = [multiclass(val.y, p, families, val.w) for p in val.p]
    test = e0.score_rows(models, data, test_rows, inputs, "top8", keep_rows=True, chunk_rows=chunk_rows, log=log,
                         label="test")
    common = dict(families=families, row_ids=test.row_ids, label_ranges=data.label_ranges,
                  train_dup_groups=np.ones(1, np.int8), conflict=test.conflict,
                  unseen_types=unseen, w=test.w, dataset=e0.TRAIN_DATASET)      # the eight families of both labs
    out = [{"thresholds": thr[i], "validation": {"c8_macro_f1": val_mc[i]["macro_f1"]},
            "test": evaluate(test.y, test.p[i], test.score[i], thresholds=thr[i],
                             dup_group=per_model[i].astype(np.int8), **common)}
           for i in range(len(models))]
    if shots and shots > 0:                             # E5: VQC scored with shots, thresholds from shot scores
        benign_val = e0.rows_in_types(val_rows, data.label_ranges, data.benign_types)
        for i, m in enumerate(models):
            m.set_shots(shots, e0.SHOT_SEED + seed)
        sv = e0.score_rows(models, data, benign_val, inputs, "top8", benign_scores_only=True, chunk_rows=chunk_rows,
                           log=log, label=f"validation benign, {shots} shots")
        ts = e0.score_rows(models, data, test_rows, inputs, "top8", chunk_rows=chunk_rows, log=log,
                           label=f"test, {shots} shots")
        for i, m in enumerate(models):
            st = e0.thresholds_from(sv.score[i])
            out[i]["test_shots"] = {"shots": shots, "shot_seed": e0.SHOT_SEED + seed,
                                    "thresholds_from": "validation benign rows scored with the same shots",
                                    "metrics": evaluate(ts.y, ts.p[i], ts.score[i], thresholds=st,
                                                        dup_group=per_model[i].astype(np.int8), **common)}
            m.set_shots(None, 0)
    return out


def run(model, split, protocol, fold, seed, *, data, out_dir, e0_dir, arms=ARMS, folds_dir=e0.FOLDS_DIR,
        cache_dir=e0.CACHE_DIR, inputs_mode="auto", rounds=ROUNDS, local_steps=LOCAL_STEPS, lr=None,
        test_shots=e0.TEST_SHOTS, limits=None, force=False, chunk_rows=e0.CHUNK_ROWS, log=e0.log_to_stdout):
    """Train and score the requested arms; returns {arm: result}. Finished result files are skipped."""
    model = ALIASES.get(model, model)
    if not is_torch(model) or model == "logreg":
        raise SystemExit(f"{model!r}: federated runs take the PyTorch models of the E0 factory")
    if split not in SPLITS:
        raise SystemExit(f"split must be one of {SPLITS}")
    limits = limits or e0.Limits()
    out_dir = Path(out_dir)
    paths = {arm: out_dir / ("runs_local" if arm == "local" else "runs") /
             f"{run_id(model, arm_split(arm, split), arm, protocol, fold, seed)}.json" for arm in arms}
    todo = [a for a in arms if force or not is_done(paths[a])]
    if not todo:
        log(f"{model} {split} {protocol} f{fold} s{seed}: every arm finished, skipped")
        return {a: read_json(paths[a]) for a in arms}
    t_start = time.perf_counter()

    def stamp(msg):
        log(f"[{time.perf_counter() - t_start:7.1f} s] {msg}")

    manifest = load_manifest(Path(folds_dir) / f"{data.dataset}_{protocol}.json")
    families, ranges, k = data.families, data.label_ranges, len(data.families)
    pool = fold_rows(manifest, fold, "train")
    val_rows = fold_rows(manifest, fold, "val")
    test_full = fold_rows(manifest, fold, "test")
    test_rows = test_full
    if limits.eval_per_type:
        val_rows = cap_per_label(val_rows, ranges, limits.eval_per_type)
        test_rows = cap_per_label(test_full, ranges, limits.eval_per_type)
    unseen = list(manifest["folds"][fold].get("test_types") or []) if protocol == "B" else []
    inputs, source = e0.load_inputs(data, manifest, fold, protocol, inputs_mode, cache_dir=cache_dir, log=stamp)
    names = inputs.names("top8")
    n_cap = min(e0.DEFAULT_ROWS_PER_TYPE, limits.rows_per_type or e0.DEFAULT_ROWS_PER_TYPE)
    train_ids = cap_per_label(pool, ranges, n_cap)
    df = data.read(train_ids, ["y", *data.input_features])
    X_np = np.asarray(inputs.transform(df, "top8"), dtype=np.float32)
    X = torch.as_tensor(X_np)
    y_np = np.array(df["y"].to_numpy(np.int64))          # a writable copy (parquet arrays are read-only)
    y = torch.as_tensor(y_np)
    native = native_of(train_ids, ranges)
    del df
    parts = make_split(split, native, y_np, seed)
    site_types = [sorted(set(native[p].tolist())) for p in parts]
    cpr = min(20, len(parts))
    w = sqrt_class_weights(y_np, k).float()
    rate, lr_from = learning_rate(model, protocol, fold, e0_dir, lr)
    twins_full = e0.twin_mask_of_fold(data, manifest, fold, protocol, cache_dir, log=stamp)
    twins = twins_full[np.searchsorted(test_full, test_rows)] if limits.eval_per_type else twins_full
    stamp(f"{model} {split}: {len(parts)} clients ({cpr} per round), {len(y_np):,} training rows, inputs {source}, "
          f"lr {rate:g} ({lr_from}), test {len(test_rows):,} rows")

    def net():
        return build(model, n_in=len(names), n_classes=k, seed=seed)

    eq = compare_modes(net(), X_np, y_np, parts, class_weights=w.double(), rounds=2, clients_per_round=min(3, len(parts)),
                       local_steps=3, batch_size=8)
    if not passed(eq):
        raise SystemExit(f"batched FedAvg differs from the sequential reference on this data: {eq}")
    shots = test_shots if model in VQC_LAYOUT else 0
    common = dict(rounds=rounds, local_steps=local_steps, batch_size=BATCH, lr=rate, class_weights=w, seed=seed)
    trained = {}
    for arm in todo:
        t = time.perf_counter()
        if arm == "fedavg":
            r = run_fedavg(net(), X, y, parts, clients_per_round=cpr, **common)
            trained[arm] = [Weights(net(), r.params)]
        elif arm == "local":
            r = run_fedavg(net(), X, y, parts, clients_per_round=cpr, mode="local", **common)
            trained[arm] = [Weights(net(), {n: v[c] for n, v in r.client_params.items()}) for c in range(len(parts))]
        elif arm == "central_reset":                      # pooled rows, FedAvg's fresh-Adam-per-round schedule
            r = run_fedavg(net(), X, y, [np.arange(len(y_np))], clients_per_round=1, **common)
            trained[arm] = [Weights(net(), r.params)]
        else:
            r = run_fedavg(net(), X, y, [np.arange(len(y_np))], clients_per_round=1, mode="local", **common)
            trained[arm] = [Weights(net(), {n: v[0] for n, v in r.client_params.items()})]
        trained[arm + "_seconds"] = round(time.perf_counter() - t, 1)
        stamp(f"  {arm}: trained ({trained[arm + '_seconds']} s)")
    del X, y, X_np
    results = {}
    for arm in todo:
        if arm in POOLED and not force and is_done(paths[arm]):    # written by a task of another split meanwhile
            stamp(f"  {arm}: already scored by another task ({paths[arm].name}), kept")
            results[arm] = read_json(paths[arm])
            continue
        t = time.perf_counter()
        v_rows, t_rows, tw = val_rows, test_rows, twins
        if arm == "local" and LOCAL_EVAL_PER_TYPE and not limits.eval_per_type:
            v_rows = cap_per_label(val_rows, ranges, LOCAL_EVAL_PER_TYPE)
            t_rows = cap_per_label(test_rows, ranges, LOCAL_EVAL_PER_TYPE)
            tw = twins[np.searchsorted(test_rows, t_rows)]
        scored = test_metrics(trained[arm], data, manifest, fold, protocol, inputs, v_rows, t_rows, test_full,
                              tw, families, unseen, shots, seed, chunk_rows, stamp)
        rid = run_id(model, arm_split(arm, split), arm, protocol, fold, seed)
        n_par = sum(p.numel() for p in trained[arm][0].net.parameters())
        result = {
            "format": RESULT_FORMAT, "status": "done", "run_id": rid, "experiment": e0.EXPERIMENT,
            "task": "FED-1 / FED-4 final: federated training, scored like E0",
            "setting": {"model": model, "task": "c8", "features": "top8", "protocol": protocol,
                        "rows_per_type": e0.DEFAULT_ROWS_PER_TYPE, "layers": 3, "train_shots": 0,
                        "variant": rid.split("-")[3], "side_check": False,
                        "split": "pooled (the same for every split)" if arm in POOLED else split, "arm": arm,
                        "label_map": f"{data.dataset} (8 families); c7m and binary from the 8-class predictions"},
            "params": {"dataset": data.dataset, "data": data.identity(), "protocol": protocol, "fold": fold,
                       "seed": seed, "features": names, "task": "c8", "model": model, "n_params": int(n_par),
                       "lr": rate, "lr_from": lr_from, "batch_size": BATCH, "optimizer": "Adam, a fresh one every round" if arm in ("fedavg", "central_reset")
                       else "Adam, one for the whole run",
                       "n_clients": 1 if arm.startswith("central") else len(parts),
                       "clients_per_round": cpr if arm == "fedavg" else None,
                       "partition": None if arm in POOLED else split, "rounds": rounds, "local_steps": local_steps},
            "inputs": {"source": source, "feature_set": "top8", "names": names, "exclude": list(e0.EXCLUDE)},
            "rows": {"train_pool": int(len(pool)), "train": int(len(y_np)), "train_per_family": dict(zip(families, map(int, np.bincount(
                         y_np, minlength=k)))), "val": int(len(val_rows)), "test": int(len(test_rows)),
                     "test_twin_share": float(tw.mean()) if len(tw) else math.nan,
                     "scored": "full validation and test blocks" if t_rows is test_rows else
                               f"at most {LOCAL_EVAL_PER_TYPE:,} rows per attack type of each block, spread over time "
                               "(cap_per_label): one pass per client model",
                     "val_scored": int(len(v_rows)), "test_scored": int(len(t_rows)),
                     "per_client": [int(len(p)) for p in parts]},
            "site_types": None if arm in POOLED else site_types,
            "equivalence": eq,
            "limits": asdict(limits) if limits != e0.Limits() else None,
            "unseen_types": unseen,
            "seconds": {"train": trained[arm + "_seconds"], "score": round(time.perf_counter() - t, 1)},
            "environment": environment(device="cpu", threads=torch.get_num_threads()),
            "finished": now(),
        }
        if arm == "local":
            result["clients"] = [{"client": c, **s} for c, s in enumerate(scored)]
        else:
            result.update(scored[0])
        write_json(paths[arm], result)
        a = scored[0]["test"]["all"] if arm != "local" else None
        stamp(f"  {arm}: " + (f"test 8-class macro-F1 {a['c8']['macro_f1']:.4f}, attack recall at 1% FPR "
                              f"{a['binary']['fpr_1pct']['attack_recall']:.4f}" if a else
                              f"{len(scored)} clients scored") + f" -> {paths[arm]}")
        results[arm] = result
    return {a: results[a] if a in results else read_json(paths[a]) for a in arms}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Federated runs scored like E0 (FED-1 / FED-4 finals).")
    ap.add_argument("--model", required=True, help="vqc, vqc_lin, vqc_noent, mlp_p64 (= mlp), mlp_p<N>, rff")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--protocol", default="A", choices=("A", "B"))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--local-steps", type=int, default=LOCAL_STEPS)
    ap.add_argument("--lr", type=float, default=None, help="default: EXP-0's tuned value, else a fixed one")
    ap.add_argument("--test-shots", type=int, default=e0.TEST_SHOTS, help="VQC test-time shots (E5); 0 = skip")
    ap.add_argument("--inputs", default="auto", choices=e0.INPUT_MODES)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cache-dir", default=str(e0.CACHE_DIR))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="200 training and 500 evaluation rows per type, 3 rounds")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    mode = a.inputs
    if mode == "auto":
        mode = "data6" if importlib.util.find_spec("fqml.data.preprocess") is not None else "stand-in"
    tail = "_standin" if mode == "stand-in" else ""
    out_dir = Path(a.out_dir) if a.out_dir else ROOT / ("runs/fed_final_smoke" if a.smoke else f"results/fed_final{tail}")
    data = e0.Data.load("ciciot2023")
    return run(a.model, a.split, a.protocol, a.fold, a.seed, data=data, out_dir=out_dir,
               e0_dir=ROOT / f"results/e0{tail}", arms=tuple(a.arms.split(",")), cache_dir=Path(a.cache_dir),
               inputs_mode=mode, rounds=3 if a.smoke else a.rounds, local_steps=a.local_steps, lr=a.lr,
               test_shots=a.test_shots, limits=SMOKE if a.smoke else None, force=a.force)


if __name__ == "__main__":
    main()
