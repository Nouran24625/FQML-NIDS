"""FED-2 / FED-6 finals: label attacks and robust aggregators, scored like E0 on the test block. Owner: Kareem.

    python -m experiments.fed_attacks_final --model mlp_p3000 --split sites --protocol A --fold 0 --seed 0
    python -m experiments.fed_attacks_final --model mlp_p64 --split sites --protocol A --fold 0 --seed 0 --smoke

Replaces the first pass of experiments/fed2_attacks.py, which scored a sample of the VALIDATION block with alarm
thresholds set on the same rows. Here everything except the training labels and the aggregator is
experiments/fed_final.py's: the same rows, DATA-6 inputs, class weights (clean labels, D11), learning rate, client
splits, rounds and scoring (thresholds from the full validation block's benign rows, then the full test block scored
once with fqml.eval.metrics.evaluate). The attacks and the choice of malicious clients are fed2_attacks.poison's
(docs/ATTACKS.md): 20% of the clients, fixed for the whole run, drawn with --attack-seed.

One command = one model, split, protocol, fold and seed; every attack x aggregator (12 runs by default) is trained,
then all of them are scored in one pass over the data. The run (none, fedavg) is the FedAvg arm of fed_final: same
seed, same rows, same schedule.

Each attack x aggregator writes <out>/runs/<run ID>.json, the variant carrying split, attack and aggregator:
E0-ciciot2023-mlp_p3000-c8.top8.sites.cs20web.median-A-f0-s0. A finished file is reused only if it was made with the
settings and the code asked for now (review of #117); otherwise the run stops and names what differs. "code_sha256" holds
the hashes of the files that define the experiment, and "preliminary" says that the results are internal. Validation numbers are stored but must not be reported as results.
Tables: experiments/fed_attacks_summary.py.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.fed2_attacks import ATTACKS, poison
from experiments.fed3_partitions import native_of
from experiments.fed6_zero_attacker import AGGREGATORS, ALIASES
from experiments.fed_final import (BATCH, LOCAL_STEPS, ROUNDS, SMOKE, SPLITS, Weights, learning_rate, make_split,
                                   test_metrics)
from fqml.data.folds import fold_rows, load_manifest
from fqml.data.rows import cap_per_label
from fqml.exp import e0
from fqml.exp.results import RESULT_FORMAT, environment, is_done, now, read_json, write_json
from fqml.fl.batched import run_fedavg
from fqml.fl.equivalence import compare_modes, passed, sqrt_class_weights
from fqml.fl.robust import get_aggregator
from fqml.models.classical import build, is_torch
from fqml.utils.run_id import make_run_id

ROOT = Path(__file__).resolve().parents[1]
CODE = ("experiments/fed_attacks_final.py", "experiments/fed2_attacks.py", "experiments/fed_final.py",
        "fqml/fl/batched.py", "fqml/fl/robust.py", "fqml/fl/partition.py", "fqml/exp/e0.py", "fqml/eval/metrics.py")
FRAC, ATTACK_SEED = 0.2, 100
PRELIMINARY = "internal until the Gate 1 sign-off: docs/SCOPE.md places the attack experiments after Gate 1"


def run_id(model, split, attack, aggregator, protocol, fold, seed):
    v = e0.Setting(model, "top8", protocol, "c8").variant
    return make_run_id(e0.EXPERIMENT, "ciciot2023", model, f"{v}.{split.replace('.', '')}.{attack}.{aggregator}",
                       protocol, fold, seed)


def code_hashes() -> dict:
    # line endings normalised, so a Windows and a Linux checkout of the same commit agree
    return {p: hashlib.sha256((ROOT / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in CODE}


def _file(identity: dict) -> dict:
    """Which data file, without where it lies: another clone of the same file is the same data."""
    return {k: v for k, v in identity.items() if k != "path"}


def _check_same_run(stored: dict, asked: dict, path):
    """The run ID does not name every setting, so a finished file is reused only if it was made with the settings and
    the code asked for now. SystemExit names each one that differs."""
    have = {**{k: stored["params"].get(k) for k in ("lr", "rounds", "local_steps", "batch_size")},
            "attack_seed": stored["attack"].get("attack_seed"), "frac": stored["attack"].get("frac"),
            "data": _file(stored["params"]["data"]), "inputs": stored["inputs"]["source"],
            "limits": stored.get("limits")}
    differ = [f"{k} {have[k]} (asked for {v})" for k, v in asked.items() if k != "code" and have[k] != v]
    code = stored.get("code_sha256") or {}
    differ += [f"code of {p}" for p, h in asked["code"].items() if code.get(p) != h]
    if differ:
        raise SystemExit(f"{path} is finished, but with other settings: {', '.join(differ)}. Use another --out-dir, or "
                         "--force to replace it")


def run(model, split, protocol, fold, seed, *, data, out_dir, e0_dir, attacks=tuple(ATTACKS),
        aggregators=AGGREGATORS, folds_dir=e0.FOLDS_DIR, cache_dir=e0.CACHE_DIR, inputs_mode="data6", rounds=ROUNDS,
        local_steps=LOCAL_STEPS, lr=None, frac=FRAC, attack_seed=ATTACK_SEED, limits=None, force=False,
        chunk_rows=e0.CHUNK_ROWS, log=e0.log_to_stdout) -> dict:
    """Train and score every attack x aggregator; returns {(attack, aggregator): result}."""
    model = ALIASES.get(model, model)
    if not is_torch(model) or model == "logreg":
        raise SystemExit(f"{model!r}: federated runs take the PyTorch models of the E0 factory")
    if split not in SPLITS:
        raise SystemExit(f"split must be one of {SPLITS}")
    if set(attacks) - set(ATTACKS) or set(aggregators) - set(AGGREGATORS):
        raise SystemExit(f"attacks: {tuple(ATTACKS)}; aggregators: {AGGREGATORS}")
    limits = limits or e0.Limits()
    paths = {(a, g): Path(out_dir) / "runs" / f"{run_id(model, split, a, g, protocol, fold, seed)}.json"
             for a in attacks for g in aggregators}
    t0 = time.perf_counter()

    def stamp(msg):
        log(f"[{time.perf_counter() - t0:7.1f} s] {msg}")

    # rows, inputs, weights, clients: as in fed_final.run
    manifest = load_manifest(Path(folds_dir) / f"{data.dataset}_{protocol}.json")
    inputs, source = e0.load_inputs(data, manifest, fold, protocol, inputs_mode, cache_dir=cache_dir, log=stamp)
    rate, lr_from = learning_rate(model, protocol, fold, e0_dir, lr)
    code = code_hashes()
    todo = [key for key in paths if force or not is_done(paths[key])]
    for (attack, agg), p in paths.items():
        if (attack, agg) not in todo:
            _check_same_run(read_json(p), {
                "lr": rate, "rounds": rounds, "local_steps": local_steps, "batch_size": BATCH,
                "attack_seed": attack_seed, "frac": frac if ATTACKS[attack] else 0.0, "data": _file(data.identity()),
                "inputs": source, "limits": asdict(limits) if limits != e0.Limits() else None, "code": code}, p)
    if not todo:
        log(f"{model} {split} {protocol} f{fold} s{seed}: every run finished, skipped")
        return {key: read_json(p) for key, p in paths.items()}
    families, ranges, k = data.families, data.label_ranges, len(data.families)
    pool, val_rows = fold_rows(manifest, fold, "train"), fold_rows(manifest, fold, "val")
    test_full = fold_rows(manifest, fold, "test")
    test_rows = test_full
    if limits.eval_per_type:
        val_rows = cap_per_label(val_rows, ranges, limits.eval_per_type)
        test_rows = cap_per_label(test_full, ranges, limits.eval_per_type)
    unseen = list(manifest["folds"][fold].get("test_types") or []) if protocol == "B" else []
    names = inputs.names("top8")
    train_ids = cap_per_label(pool, ranges, min(e0.DEFAULT_ROWS_PER_TYPE,
                                                limits.rows_per_type or e0.DEFAULT_ROWS_PER_TYPE))
    df = data.read(train_ids, ["y", *data.input_features])
    X_np = np.asarray(inputs.transform(df, "top8"), dtype=np.float32)
    y_clean = np.array(df["y"].to_numpy(np.int64))
    native = native_of(train_ids, ranges)
    del df
    parts = make_split(split, native, y_clean, seed)
    cpr = min(20, len(parts))
    w = sqrt_class_weights(y_clean, k).float()              # clean label counts: the attacker cannot shift them
    twins = e0.twin_mask_of_fold(data, manifest, fold, protocol, cache_dir, log=stamp)
    if limits.eval_per_type:
        twins = twins[np.searchsorted(test_full, test_rows)]
    stamp(f"{model} {split}: {len(parts)} clients ({cpr} per round), {len(y_clean):,} training rows, inputs {source}, "
          f"lr {rate:g} ({lr_from}), test {len(test_rows):,} rows, {len(todo)} runs")

    def net():
        return build(model, n_in=len(names), n_classes=k, seed=seed)

    eq = compare_modes(net(), X_np, y_clean, parts, class_weights=w.double(), rounds=2,
                       clients_per_round=min(3, len(parts)), local_steps=3, batch_size=8)
    if not passed(eq):
        raise SystemExit(f"batched FedAvg differs from the sequential reference on this data: {eq}")

    X = torch.as_tensor(X_np)
    trained, info = [], []
    for attack, agg in todo:
        y, mal, changed = y_clean, np.zeros(len(parts), bool), 0
        if ATTACKS[attack]:
            kind, target = ATTACKS[attack]
            y, mal, changed = poison(y_clean, parts, kind, families.index(target) if target else None, k, frac,
                                     attack_seed)
        t = time.perf_counter()
        r = run_fedavg(net(), X, torch.as_tensor(y), parts, rounds=rounds, clients_per_round=cpr,
                       local_steps=local_steps, batch_size=BATCH, lr=rate, class_weights=w, seed=seed,
                       aggregator=get_aggregator(agg), malicious=mal)
        trained.append(Weights(net(), r.params))
        info.append({"name": attack, "kind": ATTACKS[attack][0] if ATTACKS[attack] else None,
                     "target": ATTACKS[attack][1] if ATTACKS[attack] else None, "frac": frac if ATTACKS[attack] else 0.0,
                     "attack_seed": attack_seed, "malicious": np.flatnonzero(mal).tolist(),
                     "labels_changed": int(changed), "train_seconds": round(time.perf_counter() - t, 1)})
        stamp(f"  {attack} {agg}: trained, {int(mal.sum())} malicious, {changed:,} labels changed "
              f"({info[-1]['train_seconds']} s)")
    t = time.perf_counter()
    scored = test_metrics(trained, data, manifest, fold, protocol, inputs, val_rows, test_rows, test_full, twins,
                          families, unseen, 0, seed, chunk_rows, stamp)
    score_seconds = round(time.perf_counter() - t, 1)
    env = environment(device="cpu", threads=torch.get_num_threads())
    done = {}
    for (attack, agg), s, i in zip(todo, scored, info):
        rid = run_id(model, split, attack, agg, protocol, fold, seed)
        done[(attack, agg)] = {
            "format": RESULT_FORMAT, "status": "done", "run_id": rid, "experiment": e0.EXPERIMENT,
            "task": "FED-2 / FED-6 final: label attacks and robust aggregators, scored like E0",
            "preliminary": PRELIMINARY,
            "setting": {"model": model, "task": "c8", "features": "top8", "protocol": protocol, "split": split,
                        "attack": attack, "aggregator": agg, "variant": rid.split("-")[3],
                        "rows_per_type": e0.DEFAULT_ROWS_PER_TYPE, "side_check": False},
            "params": {"dataset": data.dataset, "data": data.identity(), "protocol": protocol, "fold": fold,
                       "seed": seed, "model": model, "features": names, "task": "c8",
                       "n_params": int(sum(p.numel() for p in net().parameters())), "lr": rate, "lr_from": lr_from,
                       "batch_size": BATCH, "optimizer": "Adam, a fresh one every round", "n_clients": len(parts),
                       "clients_per_round": cpr, "partition": split, "rounds": rounds, "local_steps": local_steps},
            "attack": i,
            "inputs": {"source": source, "feature_set": "top8", "names": names, "exclude": list(e0.EXCLUDE)},
            "rows": {"train_pool": int(len(pool)), "train": int(len(y_clean)), "val": int(len(val_rows)),
                     "test": int(len(test_rows)), "per_client": [int(len(p)) for p in parts]},
            "site_types": [sorted(set(native[p].tolist())) for p in parts], "equivalence": eq,
            "limits": asdict(limits) if limits != e0.Limits() else None, "unseen_types": unseen,
            "seconds": {"train": i["train_seconds"], "score_all_runs": score_seconds}, "code_sha256": code,
            "environment": env, "finished": now(), **s}
        write_json(paths[(attack, agg)], done[(attack, agg)])
        a = s["test"]["all"]
        stamp(f"  {attack:10s} {agg:13s} test macro-F1 {a['c8']['macro_f1']:.4f}, attack recall at 1% FPR "
              f"{a['binary']['fpr_1pct']['attack_recall']:.4f}")
    return {key: done[key] if key in done else read_json(p) for key, p in paths.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="FED-2 / FED-6 finals: attacks and robust aggregators, scored like E0.")
    ap.add_argument("--model", required=True, help="mlp_p3000, mlp_p64, vqc, ...")
    ap.add_argument("--split", required=True, choices=SPLITS)
    ap.add_argument("--protocol", default="A", choices=("A", "B"))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--attacks", default=",".join(ATTACKS))
    ap.add_argument("--aggregators", default=",".join(AGGREGATORS))
    ap.add_argument("--attack-seed", type=int, default=ATTACK_SEED)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--local-steps", type=int, default=LOCAL_STEPS)
    ap.add_argument("--lr", type=float, default=None, help="default: EXP-0's tuned value, else a fixed one")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cache-dir", default=str(e0.CACHE_DIR))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="200 training and 500 evaluation rows per type, 3 rounds")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out_dir) if a.out_dir else ROOT / ("runs/fed_attacks_smoke" if a.smoke else "results/fed_attacks")
    return run(a.model, a.split, a.protocol, a.fold, a.seed, data=e0.Data.load("ciciot2023"), out_dir=out,
               e0_dir=ROOT / "results/e0", attacks=tuple(a.attacks.split(",")),
               aggregators=tuple(a.aggregators.split(",")), cache_dir=Path(a.cache_dir),
               rounds=3 if a.smoke else a.rounds, local_steps=a.local_steps, lr=a.lr, attack_seed=a.attack_seed,
               limits=SMOKE if a.smoke else None, force=a.force)


if __name__ == "__main__":
    main()
