"""PRIV-3 check 1 follow-up, eps = 8, seeds 5-24 (Slurm job 705, 3 Dec). Owner: Nouran.

    python -m experiments.priv3_followup.eps8_seeds      # in the image (fqml), about 5 min on 4 CPUs

Part 1 of eps8_gap.py for 20 more seeds (5-24): ours (dp_fit) vs Opacus (opacus_run), same rows and settings as
experiments/priv3_checks.py. With seeds 0-4 from eps8_gap.py this gives the 25-seed result. Writes
results/priv3/eps8_gap_seeds5-24_A_f0.json. Follow-up only: the pre-specified check 1 verdict is not changed by it.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import fqml.privacy.dpsgd as dps
from experiments.priv3_checks import load, macro_f1, opacus_run
from fqml.models.classical import build

EPS, DELTA, CLIP, BATCH, LR, EPOCHS = 8.0, 1e-6, 1.0, 256, 0.01, 5
t0 = time.time()
X, y, Xv, yv, feats = load(2000, 500)
print(f"data: {len(X):,} train, {len(Xv):,} val, {len(feats)} features", flush=True)
out = {"eps": EPS, "delta": DELTA, "clip": CLIP, "batch": BATCH, "lr": LR, "epochs": EPOCHS,
       "n_train": len(X), "n_val": len(Xv)}

# ---- part 1: five seeds ------------------------------------------------------------------------------------
pairs = []
SEEDS = range(5, 25)
for seed in SEEDS:
    m = build("mlp_p256", n_in=X.shape[1], n_classes=8, seed=seed)
    r = dps.dp_fit(m, X, y, 8, target_epsilon=EPS, delta=DELTA, clip=CLIP, batch_size=BATCH, max_epochs=EPOCHS,
                   lr=LR, seed=seed, class_weighted=False)
    mo, sig_o, eps_o = opacus_run(X, y, eps=EPS, delta=DELTA, epochs=EPOCHS, lr=LR, clip=CLIP, batch=BATCH, seed=seed)
    p = {"seed": seed, "f1_ours": macro_f1(m, Xv, yv), "f1_opacus": macro_f1(mo, Xv, yv),
         "sigma_ours": r.noise_multiplier, "sigma_opacus": sig_o, "eps_ours": r.epsilon, "eps_opacus": eps_o}
    p["gap"] = p["f1_ours"] - p["f1_opacus"]
    pairs.append(p)
    print(f"seed {seed}: F1 ours {p['f1_ours']:.3f} opacus {p['f1_opacus']:.3f} gap {p['gap']:+.3f} | "
          f"sigma {p['sigma_ours']:.3f}/{p['sigma_opacus']:.3f} eps {p['eps_ours']:.3f}/{p['eps_opacus']:.3f}",
          flush=True)
gaps = np.array([p["gap"] for p in pairs])
out["part1"] = {"pairs": pairs, "mean_gap": float(gaps.mean()), "sd_gap": float(gaps.std(ddof=1)),
                "ours_higher": int((gaps > 0).sum()),
                "mean_f1_ours": float(np.mean([p["f1_ours"] for p in pairs])),
                "mean_f1_opacus": float(np.mean([p["f1_opacus"] for p in pairs]))}
print(f"mean gap {gaps.mean():+.4f} (sd {gaps.std(ddof=1):.4f}); ours higher on {(gaps > 0).sum()}/{len(gaps)}", flush=True)


out["seconds"] = round(time.time() - t0)
(Path(__file__).resolve().parents[2] / "results/priv3/eps8_gap_seeds5-24_A_f0.json").write_text(json.dumps(out, indent=1, default=float))
print("wrote results/priv3/eps8_gap_seeds5-24_A_f0.json", flush=True)
