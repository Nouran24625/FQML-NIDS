"""FED-8: two-lab dry run, CICIoT2023 and CICIoMT2024 as the two sites of one federation. Owner: Kareem.

    python -m experiments.fed8_two_labs --model mlp_p64 --seed 0
    python -m experiments.fed8_two_labs --model vqc --seed 0 --smoke

docs/THREAT_MODEL.md section 4: FedAvg across the two labs, compared with pooled training (the upper bound the
privacy constraint forbids) and with each lab alone. A dry run on one split: CICIoT2023 protocol A fold 0 and
CICIoMT2024 protocol S (DATA-8b spec section 7.2), seeds 0-2.

What both labs share, fixed before training:
  - inputs: CICIoT2023 fold 0's DATA-6 settings (top 8, clipping, scaling), as stored. CICIoMT2024 rows are only
    transformed with them, as under protocol C; nothing is fitted on the second lab;
  - at most 5,000 training rows per attack type in each lab (D11), class weights from the pooled label counts,
    the learning rate E0 tuned on CICIoT2023, and fed_final's rounds and local steps.
CICIoMT2024 has rows of 5 of the 8 families; its 5 MQTT types have no family and are neither trained nor scored.

Every model is scored on BOTH labs' test blocks, each with alarm thresholds from that lab's own validation benign
rows (each lab calibrates its own alarms). Arms, named from the scored lab's point of view:
  fedavg, central, central_reset   as in experiments/fed_final.py, with the two labs as clients
  local                            the lab's own model, trained on its rows only
  other                            the other lab's model
"no_twin" leaves out test rows identical (35 input features) to a row of the training block of a lab the scored model
was trained on: both labs for fedavg, central and central_reset, the lab itself for local, the other lab for other.
The 8-class macro-F1 averages the families present in the test block: all 8 on CICIoT2023, 5 on CICIoMT2024. The two
labs' macro-F1 are not on the same scale and are never compared with each other.

PRELIMINARY until (1) DATA-9 has agreed thresholds and has been run on the real data, showing that the shared features
mean the same in both datasets, and (2) the site split (protocol S, INTERFACES 2.8.0) is approved. Until then every
result file says so under "preliminary" and goes to results/fed8_preliminary/; the numbers are not to be reported, and
the runs are repeated if either changes the features or the split.

Writes results/fed8_preliminary/runs/<run ID>.json, one file per arm and scored lab; the ID's dataset and protocol are the
scored lab's: E0-ciciomt2024-mlp_p64-c8.top8.twolabs.fedavg-S-f0-s0. A finished file is reused only if it was made with
the settings asked for now.
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.fed6_zero_attacker import ALIASES
from experiments.fed_final import BATCH, LOCAL_STEPS, ROUNDS, SMOKE, Weights, learning_rate, test_metrics
from fqml.data.folds import fold_rows, load_manifest
from fqml.data.rows import cap_per_label
from fqml.exp import e0
from fqml.exp.results import RESULT_FORMAT, environment, is_done, now, read_json, write_json
from fqml.fl.batched import run_fedavg
from fqml.fl.equivalence import compare_modes, passed, sqrt_class_weights
from fqml.models.classical import VQC_LAYOUT, build, is_torch
from fqml.utils.run_id import make_run_id

ROOT = Path(__file__).resolve().parents[1]
LABS = (("ciciot2023", "A"), ("ciciomt2024", "S"))
ARMS = ("fedavg", "central", "central_reset", "local", "other")
FOLD = 0
PRELIMINARY = ("not to be reported: DATA-9 (do the shared features mean the same in both datasets?) has no agreed "
               "thresholds and has not been run on the real data, and the site split (protocol S, INTERFACES 2.8.0) is "
               "not approved yet")


def run_id(lab: int, model: str, arm: str, seed: int) -> str:
    dataset, protocol = LABS[lab]
    return make_run_id(e0.EXPERIMENT, dataset, model, f"c8.top8.twolabs.{arm}", protocol, FOLD, seed)


def cross_twins(datas, manifests, i: int, cache_dir, log) -> np.ndarray:
    """Bool per row of lab i's (full) test block: True if an identical row is in the OTHER lab's training block. The
    same key as e0.twin_mask_of_fold; it can be compared across the labs because both use the same features in the
    same order (scripts/data/cross_dataset_twins.py)."""
    j = 1 - i
    tag = "_".join(f"{datas[n].dataset}_{LABS[n][1]}_{datas[n].tag()}_{e0.fold_tag(manifests[n], FOLD)}" for n in (i, j))
    path = Path(cache_dir) / f"twins_across_f{FOLD}_{tag}.npy"
    test = fold_rows(manifests[i], FOLD, "test")
    if path.is_file():
        mask = np.load(path)
        if len(mask) == len(test):
            return mask
    train = np.unique(np.asarray(e0.row_keys(datas[j], cache_dir, log)[fold_rows(manifests[j], FOLD, "train")]))
    mask = np.isin(np.asarray(e0.row_keys(datas[i], cache_dir, log)[test]), train)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, mask)
    os.replace(tmp, path)
    return mask


def _file(identity: dict) -> dict:
    """Which data file, without where it lies: another clone of the same file is the same data."""
    return {k: v for k, v in identity.items() if k != "path"}


def _check_same_run(stored: dict, asked: dict, path):
    """The run ID does not name every setting, so a finished file is reused only if it was made with the settings asked
    for now. SystemExit names each one that differs."""
    have = {**{k: stored["params"].get(k) for k in ("lr", "rounds", "local_steps", "batch_size")},
            "data": _file(stored["params"]["data"]),
            "test_shots": (stored.get("test_shots") or {}).get("shots", 0), "limits": stored.get("limits"),
            "inputs": stored["inputs"]["source"]}
    differ = [f"{k} {have[k]} (asked for {v})" for k, v in asked.items() if have[k] != v]
    if differ:
        raise SystemExit(f"{path} is finished, but with other settings: {', '.join(differ)}. Use another --out-dir, or "
                         "--force to replace it")


def run(model, seed, *, datas, out_dir, e0_dir, folds_dir=e0.FOLDS_DIR, cache_dir=e0.CACHE_DIR, inputs_mode="data6",
        preprocess_dir=e0.PREPROCESS_DIR, rounds=ROUNDS, local_steps=LOCAL_STEPS, lr=None, test_shots=e0.TEST_SHOTS,
        limits=None, force=False, chunk_rows=e0.CHUNK_ROWS, log=e0.log_to_stdout) -> dict:
    """Train the four models once, score them on both labs; returns {(lab index, arm): result}."""
    model = ALIASES.get(model, model)
    if not is_torch(model) or model == "logreg":
        raise SystemExit(f"{model!r}: federated runs take the PyTorch models of the E0 factory")
    if [d.dataset for d in datas] != [name for name, _ in LABS]:
        raise SystemExit(f"datas must be {[name for name, _ in LABS]}")
    limits = limits or e0.Limits()
    paths = {(i, a): Path(out_dir) / "runs" / f"{run_id(i, model, a, seed)}.json" for i in (0, 1) for a in ARMS}
    t0 = time.perf_counter()

    def stamp(msg):
        log(f"[{time.perf_counter() - t0:7.1f} s] {msg}")

    families, k = datas[0].families, len(datas[0].families)
    if datas[1].families != families or datas[1].input_features != datas[0].input_features:
        raise SystemExit("the two cleaning reports must list the same families and input features in the same order")
    manifests = [load_manifest(Path(folds_dir) / f"{d.dataset}_{p}.json") for d, (_, p) in zip(datas, LABS)]
    inputs, source = e0.load_inputs(datas[0], manifests[0], FOLD, "A", inputs_mode, cache_dir=cache_dir,
                                    preprocess_dir=preprocess_dir, log=stamp)
    source = f"{source}, applied to both labs, not refitted"
    names = inputs.names("top8")
    rate, lr_from = learning_rate(model, "A", FOLD, e0_dir, lr)
    shots = test_shots if model in VQC_LAYOUT else 0
    stored = {} if force else {key: read_json(p) for key, p in paths.items() if is_done(p)}
    for (i, a), r in stored.items():
        _check_same_run(r, {"lr": rate, "rounds": rounds, "local_steps": local_steps, "batch_size": BATCH,
                            "data": _file(datas[i].identity()), "test_shots": shots,
                            "limits": asdict(limits) if limits != e0.Limits() else None, "inputs": source},
                        paths[(i, a)])
    if len(stored) == len(paths):
        log(f"{model} s{seed}: every arm finished, skipped")
        return stored
    cap = min(e0.DEFAULT_ROWS_PER_TYPE, limits.rows_per_type or e0.DEFAULT_ROWS_PER_TYPE)
    Xs, ys = [], []
    for d, m in zip(datas, manifests):
        ids = cap_per_label(d.family_rows(fold_rows(m, FOLD, "train")), d.family_ranges, cap)
        df = d.read(ids, ["y", *d.input_features])
        Xs.append(np.asarray(inputs.transform(df, "top8"), dtype=np.float32))
        ys.append(np.array(df["y"].to_numpy(np.int64)))
    X_np, y_np = np.concatenate(Xs), np.concatenate(ys)
    n0 = len(ys[0])
    parts, pooled = [np.arange(n0), np.arange(n0, len(y_np))], [np.arange(len(y_np))]
    w = sqrt_class_weights(y_np, k).float()
    stamp(f"{model}: {len(ys[0]):,} + {len(ys[1]):,} training rows, inputs {source}, lr {rate:g} ({lr_from})")

    def net():
        return build(model, n_in=len(names), n_classes=k, seed=seed)

    eq = compare_modes(net(), X_np, y_np, parts, class_weights=w.double(), rounds=2, clients_per_round=2,
                       local_steps=3, batch_size=8)
    if not passed(eq):
        raise SystemExit(f"batched FedAvg differs from the sequential reference on this data: {eq}")
    X, y = torch.as_tensor(X_np), torch.as_tensor(y_np)
    common = dict(rounds=rounds, local_steps=local_steps, batch_size=BATCH, lr=rate, class_weights=w, seed=seed)
    trained, seconds = {}, {}
    t = time.perf_counter()
    trained["fedavg"] = Weights(net(), run_fedavg(net(), X, y, parts, clients_per_round=2, **common).params)
    seconds["fedavg"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    r = run_fedavg(net(), X, y, parts, clients_per_round=2, mode="local", **common)
    for i in (0, 1):
        trained[f"lab{i}"] = Weights(net(), {n: v[i] for n, v in r.client_params.items()})
        seconds[f"lab{i}"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    r = run_fedavg(net(), X, y, pooled, clients_per_round=1, mode="local", **common)
    trained["central"] = Weights(net(), {n: v[0] for n, v in r.client_params.items()})
    seconds["central"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    trained["central_reset"] = Weights(net(), run_fedavg(net(), X, y, pooled, clients_per_round=1, **common).params)
    seconds["central_reset"] = round(time.perf_counter() - t, 1)
    stamp(f"trained: {seconds}")

    env, done = environment(device="cpu", threads=torch.get_num_threads()), {}
    for i, (d, m) in enumerate(zip(datas, manifests)):
        protocol = LABS[i][1]
        val_rows, test_full = d.family_rows(fold_rows(m, FOLD, "val")), fold_rows(m, FOLD, "test")
        test_rows = d.family_rows(test_full)
        if limits.eval_per_type:
            val_rows = cap_per_label(val_rows, d.family_ranges, limits.eval_per_type)
            test_rows = cap_per_label(test_rows, d.family_ranges, limits.eval_per_type)
        at = np.searchsorted(test_full, test_rows)
        own_twins = e0.twin_mask_of_fold(d, m, FOLD, protocol, cache_dir, log=stamp)[at]
        other_twins = cross_twins(datas, manifests, i, cache_dir, stamp)[at]
        twins = {"local": own_twins, "other": other_twins}
        twins = {a: twins.get(a, own_twins | other_twins) for a in ARMS}
        arm_model = {"fedavg": "fedavg", "central": "central", "central_reset": "central_reset", "local": f"lab{i}",
                     "other": f"lab{1 - i}"}
        t = time.perf_counter()
        scored = test_metrics([trained[arm_model[a]] for a in ARMS], d, m, FOLD, protocol, inputs, val_rows, test_rows,
                              test_full, [twins[a] for a in ARMS], families, [], shots, seed, chunk_rows, stamp)
        for arm, s in zip(ARMS, scored):
            rid = run_id(i, model, arm, seed)
            own = arm in ("local", "other")
            done[(i, arm)] = {
                "format": RESULT_FORMAT, "status": "done", "run_id": rid, "experiment": e0.EXPERIMENT,
                "task": "FED-8: two-lab dry run (one split)", "preliminary": PRELIMINARY,
                "setting": {"model": model, "task": "c8", "features": "top8", "protocol": protocol, "split": "twolabs",
                            "arm": arm, "variant": rid.split("-")[3], "rows_per_type": e0.DEFAULT_ROWS_PER_TYPE,
                            "side_check": False, "scored_on": d.dataset,
                            "trained_on": [datas[int(arm_model[arm][3:])].dataset] if own else [x.dataset for x in datas]},
                "params": {"dataset": d.dataset, "data": d.identity(), "protocol": protocol, "fold": FOLD, "seed": seed,
                           "model": model, "features": names, "task": "c8",
                           "n_params": int(sum(p.numel() for p in net().parameters())), "lr": rate, "lr_from": lr_from,
                           "batch_size": BATCH, "rounds": rounds, "local_steps": local_steps,
                           "n_clients": 2 if arm == "fedavg" else 1, "clients_per_round": 2 if arm == "fedavg" else None,
                           "partition": "twolabs" if arm == "fedavg" else None,
                           "optimizer": "Adam, a fresh one every round" if arm in ("fedavg", "central_reset")
                           else "Adam, one for the whole run"},
                "inputs": {"source": source, "feature_set": "top8",
                           "names": names, "exclude": list(e0.EXCLUDE)},
                "rows": {"train_per_lab": [int(len(v)) for v in ys], "val": int(len(val_rows)),
                         "test": int(len(test_rows)), "test_twin_share": float(twins[arm].mean()),
                         "types_outside_families": sorted(set(d.label_ranges) - set(d.family_ranges))},
                "equivalence": eq, "limits": asdict(limits) if limits != e0.Limits() else None, "unseen_types": [],
                "seconds": {"train": seconds[arm_model[arm]], "score_all_arms": round(time.perf_counter() - t, 1)},
                "environment": env, "finished": now(), **s}
            write_json(paths[(i, arm)], done[(i, arm)])
            a = s["test"]["all"]
            stamp(f"  {d.dataset} {arm:13s} macro-F1 {a['c8']['macro_f1']:.4f}, attack recall at 1% FPR "
                  f"{a['binary']['fpr_1pct']['attack_recall']:.4f}")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description="FED-8: two-lab dry run (CICIoT2023 + CICIoMT2024).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--local-steps", type=int, default=LOCAL_STEPS)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--test-shots", type=int, default=e0.TEST_SHOTS)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cache-dir", default=str(e0.CACHE_DIR))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out_dir) if a.out_dir else ROOT / ("runs/fed8_smoke" if a.smoke else "results/fed8_preliminary")
    return run(a.model, a.seed, datas=[e0.Data.load(name) for name, _ in LABS], out_dir=out,
               e0_dir=ROOT / "results/e0", cache_dir=Path(a.cache_dir), rounds=3 if a.smoke else a.rounds,
               local_steps=a.local_steps, lr=a.lr, test_shots=a.test_shots, limits=SMOKE if a.smoke else None,
               force=a.force)


if __name__ == "__main__":
    main()
