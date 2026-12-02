"""Benchmark: does a larger scoring batch (or a second thread) make VQC validation scoring faster, with identical
scores? Owner: Nouran. Measurement only; the E0 runner is not changed.

Loads one finished stand-in VQC model (protocol A, fold 0, seed 0), reads 1,000,000 validation rows spread evenly over
the block once (the size of one runner chunk), and times fqml.train.loop.predict_proba on them at several batch sizes and thread counts.
Every result is compared bit for bit with the runner's current setting (batch 8192, 1 thread).

    python -m experiments.bench_val_scoring --model vqc --weights runs/e0_standin/models/E0-...-s0.pt \
        --result results/e0_standin/runs/E0-...-s0.json --out results/e0_standin/bench_val_scoring.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from fqml.exp import e0
from fqml.train.loop import predict_proba

BASE_BATCH, BASE_THREADS = 8192, 1          # what the runner uses today (TorchModel.proba -> predict_proba)


def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        if tp + fp + fn:
            f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vqc")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--result", required=True, help="the finished run's result file (gives the chosen settings)")
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--batches", default="1024,4096,8192,32768,131072")
    ap.add_argument("--threads", default="1,2")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    res = json.loads(Path(a.result).read_text())
    s = res["setting"]
    setting = e0.Setting(s["model"], s["features"], s["protocol"], s["task"], s["rows_per_type"], s["layers"],
                         s["train_shots"], res["params"]["dataset"])
    fold = res["params"]["fold"]
    data = e0.Data.load(setting.dataset)
    manifest = e0.load_manifest(e0.FOLDS_DIR / f"{setting.dataset}_{setting.protocol}.json")
    val_all = np.asarray(e0.fold_rows(manifest, fold, "val"), dtype=np.int64)
    val_rows = val_all[np.linspace(0, len(val_all) - 1, min(a.rows, len(val_all))).astype(np.int64)]   # spread over the block
    inputs, source = e0.load_inputs(data, manifest, fold, setting.protocol, "stand-in", cache_dir=e0.CACHE_DIR)
    t = time.perf_counter()
    df = data.read(np.asarray(val_rows, dtype=np.int64), ["y", *data.input_features])
    X = inputs.transform(df, setting.features)
    y = df["y"].to_numpy(np.int64)
    read_s = time.perf_counter() - t
    k = len(data.families)

    m = e0.make_model(setting, X.shape[1], k, 0, res["params"]["settings"])
    m.net.load_state_dict(torch.load(a.weights, map_location="cpu"))
    print(f"inputs: {source}; {len(y):,} validation rows read and transformed in {read_s:.1f} s", flush=True)

    runs, base = [], None
    combos = [(BASE_BATCH, BASE_THREADS)] + [(int(b), int(n)) for n in a.threads.split(",")
                                             for b in a.batches.split(",") if (int(b), int(n)) != (BASE_BATCH, BASE_THREADS)]
    for b, n in combos:
        torch.set_num_threads(n)
        times = []
        for _ in range(a.repeats):
            t = time.perf_counter()
            proba = predict_proba(m.net, X, batch_size=b)
            times.append(time.perf_counter() - t)
        pred = proba.argmax(axis=1)
        if base is None:
            base = proba
        r = {"batch": b, "threads": n, "seconds": [round(x, 2) for x in times], "best_seconds": round(min(times), 2),
             "rows_per_second": round(len(y) / min(times)),
             "identical_to_base": bool(np.array_equal(proba, base)),
             "max_abs_diff": float(np.max(np.abs(proba - base))),
             "same_predictions": bool(np.array_equal(pred, base.argmax(axis=1))),
             "macro_f1": macro_f1(y, pred, k)}
        runs.append(r)
        print(json.dumps(r), flush=True)

    out = {"model": setting.model, "run_id": res["run_id"], "rows": int(len(y)), "read_and_transform_s": round(read_s, 1),
           "base": {"batch": BASE_BATCH, "threads": BASE_THREADS}, "runs": runs,
           "torch": torch.__version__, "git": res["environment"]["git"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
