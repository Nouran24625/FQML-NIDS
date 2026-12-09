"""Why IID FedAvg falls behind centralised training on EXP-0's inputs (Kareem, 30 Nov 2026).

    python -m experiments.fed_adam_reset_check            # protocol A fold 0, writes results/fed4/adam_reset_check_A_f0.json

FedAvg (fqml.fl.batched, D3) starts a fresh Adam on every client every round; the centralised arm of FED-4 keeps one
Adam for the whole run. This trains mlp_p64 on the same rows (5,000 per attack type, D11 part 1) three ways, IID
split of 50 clients, 20 per round, 100 rounds x 50 local steps, lr 0.01:
  fedavg         FedAvg
  central        all rows, one Adam for the whole run
  central_reset  all rows, a fresh Adam every round (FedAvg's schedule with one client)
under two input transforms: EXP-0's stand-in (log on heavy-tailed features; fqml.exp.e0.StandIn) and the federated
scripts' first stand-in (experiments.fed6_zero_attacker.fit_inputs). Scored on 1,000 validation rows per type
(8-class macro-F1, rows unweighted). If central_reset ~ fedavg, the gap is the optimizer reset, not the federation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from experiments.fed6_zero_attacker import fit_inputs
from fqml.data.folds import fold_rows, load_manifest
from fqml.data.rows import cap_per_label
from fqml.exp import e0
from fqml.fl.batched import predict_proba, run_fedavg
from fqml.fl.equivalence import sqrt_class_weights
from fqml.fl.partition import iid_partition
from fqml.models.classical import build

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--cache-dir", default=str(e0.CACHE_DIR))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    data = e0.Data.load("ciciot2023")
    m = load_manifest(e0.FOLDS_DIR / "ciciot2023_A.json")
    inputs, _ = e0.load_inputs(data, m, a.fold, "A", "stand-in", cache_dir=Path(a.cache_dir))
    tr = cap_per_label(fold_rows(m, a.fold, "train"), data.label_ranges, 5000)
    va = cap_per_label(fold_rows(m, a.fold, "val"), data.label_ranges, 1000)
    dtr, dva = data.read(tr, ["y", *data.input_features]), data.read(va, ["y", *data.input_features])
    y, yv = np.array(dtr["y"].to_numpy(np.int64)), dva["y"].to_numpy(np.int64)
    F, Fv = dtr[data.input_features].to_numpy(np.float64), dva[data.input_features].to_numpy(np.float64)
    top, tf = fit_inputs(F, y)
    sets = {"exp0_standin": (inputs.names("top8"), inputs.transform(dtr, "top8"), inputs.transform(dva, "top8")),
            "fed_standin": ([data.input_features[i] for i in top], tf(F), tf(Fv))}
    w, parts, all_rows = sqrt_class_weights(y, 8).float(), iid_partition(len(y), 50, 0), [np.arange(len(y))]
    common = dict(rounds=a.rounds, local_steps=50, lr=a.lr, class_weights=w, seed=0)
    out = {"task": "FED-4: optimizer reset check", "protocol": "A", "fold": a.fold, "model": "mlp_p64",
           "split": "iid, 50 clients, 20 per round", **{k: v for k, v in common.items() if k != "class_weights"},
           "val_rows": int(len(yv)), "scores": {}}
    for name, (names, X, Xv) in sets.items():
        Xt = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32))
        Xvt = torch.as_tensor(np.ascontiguousarray(Xv, dtype=np.float32))
        yt = torch.as_tensor(y)
        res = {}
        for arm in ("fedavg", "central", "central_reset"):
            net = build("mlp_p64", n_in=8, n_classes=8, seed=0)
            if arm == "fedavg":
                p = run_fedavg(net, Xt, yt, parts, clients_per_round=20, **common).params
            elif arm == "central_reset":
                p = run_fedavg(net, Xt, yt, all_rows, clients_per_round=1, **common).params
            else:
                r = run_fedavg(net, Xt, yt, all_rows, clients_per_round=1, mode="local", **common)
                p = {k: v[0] for k, v in r.client_params.items()}
            pr = predict_proba(build("mlp_p64", n_in=8, n_classes=8, seed=0), p, Xvt)
            res[arm] = float(f1_score(yv, pr.argmax(1), average="macro"))
        out["scores"][name] = {"features": names, "macro_f1": res}
        print(name, {k: round(v, 3) for k, v in res.items()}, flush=True)
    dest = ROOT / f"results/fed4/adam_reset_check_A_f{a.fold}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"wrote {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
