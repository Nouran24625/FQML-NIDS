"""PRIV-3 check 1 follow-up: batch sizes of one eps-8 run each, seed 0 (Slurm job 706, 3 Dec). Owner: Nouran.

    python -m experiments.priv3_followup.batch_sizes     # in the image (fqml), about 2 min

Ours: dp_fit's own Poisson batches (generator shared with the noise, so these are the real run's batches). Opacus:
DPDataLoader built from opacus_run's loader (its sampler has its own generator, so iterating it gives the run's
batches). Writes results/priv3/batch_sizes_eps8_A_f0.json: steps, mean, SD, min, max, empty batches, against the
binomial(n, q) mean and SD.
"""
import json, math
from pathlib import Path
import numpy as np
import torch
import fqml.privacy.dpsgd as dps
from experiments.priv3_checks import load
from fqml.models.classical import build
from opacus.data_loader import DPDataLoader

X, y, Xv, yv, _ = load(2000, 500)
n = len(X)
ours = []
orig = dps.poisson_batches
def rec(n_, q_, steps, gen, device="cpu"):
    for idx in orig(n_, q_, steps, gen, device):
        ours.append(len(idx)); yield idx
dps.poisson_batches = rec
m = build("mlp_p256", n_in=X.shape[1], n_classes=8, seed=0)
r = dps.dp_fit(m, X, y, 8, target_epsilon=8.0, delta=1e-6, clip=1.0, batch_size=256, max_epochs=5, lr=0.01, seed=0,
               class_weighted=False)
dps.poisson_batches = orig
ds = torch.utils.data.TensorDataset(torch.as_tensor(X), torch.as_tensor(y))
dl = DPDataLoader.from_data_loader(torch.utils.data.DataLoader(ds, batch_size=256,
                                   generator=torch.Generator().manual_seed(0)))
op = [len(xb) for _ in range(5) for xb, _ in dl]
out = {"n": n}
for name, b, q in (("ours", ours, r.sample_rate), ("opacus", op, dl.sample_rate)):
    b = np.array(b)
    out[name] = {"q": q, "steps": len(b), "mean": float(b.mean()), "sd": float(b.std(ddof=1)), "min": int(b.min()),
                 "max": int(b.max()), "empty": int((b == 0).sum()),
                 "binomial_mean": n * q, "binomial_sd": math.sqrt(n * q * (1 - q)),
                 "dispersion_ratio": float(b.var(ddof=1) / (n * q * (1 - q)))}
    print(name, out[name], flush=True)
(Path(__file__).resolve().parents[2] / "results/priv3/batch_sizes_eps8_A_f0.json").write_text(json.dumps(out, indent=1))
print("wrote results/priv3/batch_sizes_eps8_A_f0.json")
