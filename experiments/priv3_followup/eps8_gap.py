"""PRIV-3 check 1 follow-up, eps = 8 (Slurm job 704, 3 Dec). Owner: Nouran.

    python -m experiments.priv3_followup.eps8_gap        # in the image (fqml), about 10 min on 4 CPUs

Part 1: check 1 at eps 8 for seeds 0-4, ours (dp_fit) vs Opacus (opacus_run), same rows and settings as
experiments/priv3_checks.py. Part 2: one run each (seed 0), instrumented without editing repo code: per-step noise
std, per-sample gradient norms before/after clipping, sample rate, steps, divisor; plus per-sample gradients of both
on one identical batch. Writes results/priv3/eps8_gap_A_f0.json. Reported epsilons come from the RDP accountant.
Follow-up only: the pre-specified check 1 verdict (False at eps 8) is not changed by it.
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
for seed in range(5):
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
print(f"mean gap {gaps.mean():+.4f} (sd {gaps.std(ddof=1):.4f}); ours higher on {(gaps > 0).sum()}/5", flush=True)


# ---- part 2: mechanics, seed 0 -----------------------------------------------------------------------------
def summarise(steps):
    pre = np.concatenate([s["pre"] for s in steps if len(s["pre"])])
    post = np.concatenate([s["post"] for s in steps if len(s["post"])])
    noise_std = np.array([s["noise_std"] for s in steps])
    bs = np.array([len(s["pre"]) for s in steps])
    q = lambda v: {k: float(np.quantile(v, x)) for k, x in (("p10", .1), ("p50", .5), ("p90", .9))}  # noqa: E731
    return {"steps": len(steps), "batch_size_mean": float(bs.mean()), "batch_size_sd": float(bs.std()),
            "empty_batches": int((bs == 0).sum()),
            "noise_std_per_coord_mean": float(noise_std.mean()), "noise_std_per_coord_sd": float(noise_std.std()),
            "preclip_norm": q(pre), "clipped_share": float((pre > CLIP).mean()),
            "postclip_norm": {**q(post), "max": float(post.max())},
            "first_epoch_preclip_p50": float(np.median(np.concatenate([s["pre"] for s in steps[:250]]))),
            "last_epoch_preclip_p50": float(np.median(np.concatenate([s["pre"] for s in steps[-250:]])))}


# ours: wrap clip_and_sum (norms, clipped sums) and Adam.step (noised grad); repo code untouched
ours_steps, last = [], {}
orig_cs = dps.clip_and_sum


def rec_cs(grads, clip):
    sums, norms = orig_cs(grads, clip)
    last["sums"] = {k: v.detach().clone() for k, v in sums.items()}
    last["norms"] = norms.detach()
    return sums, norms


class RecAdam(torch.optim.Adam):
    def step(self, closure=None):
        names = self._names
        sums = last.pop("sums", None)
        norms = last.pop("norms", torch.zeros(0))
        noise = []
        for k, p in zip(names, self._plist):
            s = sums[k] if sums is not None else torch.zeros_like(p)
            noise.append((p.grad.detach() * BATCH - s).flatten())
        pre = norms.numpy()
        post = pre * np.minimum(1.0, CLIP / (pre + 1e-6))
        ours_steps.append({"pre": pre, "post": post, "noise_std": float(torch.cat(noise).std())})
        return super().step(closure)


m = build("mlp_p256", n_in=X.shape[1], n_classes=8, seed=0)
names = [k for k, p in m.named_parameters() if p.requires_grad]
RecAdam._names, RecAdam._plist = names, [dict(m.named_parameters())[k] for k in names]
dps.clip_and_sum, orig_adam, torch.optim.Adam = rec_cs, torch.optim.Adam, RecAdam
try:
    r = dps.dp_fit(m, X, y, 8, target_epsilon=EPS, delta=DELTA, clip=CLIP, batch_size=BATCH, max_epochs=EPOCHS,
                   lr=LR, seed=0, class_weighted=False)
finally:
    dps.clip_and_sum, torch.optim.Adam = orig_cs, orig_adam
ours = summarise(ours_steps)
ours.update({"noise_multiplier": r.noise_multiplier, "expected_noise_std_on_sum": r.noise_multiplier * CLIP,
             "sample_rate": r.sample_rate, "divisor": BATCH, "accountant_steps": r.steps, "epsilon": r.epsilon,
             "val_f1": macro_f1(m, Xv, yv)})

# Opacus: same as opacus_run, with hooks on clip_and_accumulate and add_noise
from opacus import PrivacyEngine  # noqa: E402

op_steps = []
torch.manual_seed(0)
mo = build("mlp_p256", n_in=X.shape[1], n_classes=8, seed=0)
opt = torch.optim.Adam(mo.parameters(), lr=LR)
ds = torch.utils.data.TensorDataset(torch.as_tensor(X), torch.as_tensor(y))
loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, generator=torch.Generator().manual_seed(0))
engine = PrivacyEngine(accountant="rdp")
mo, opt, loader = engine.make_private_with_epsilon(module=mo, optimizer=opt, data_loader=loader, target_epsilon=EPS,
                                                   target_delta=DELTA, epochs=EPOCHS, max_grad_norm=CLIP,
                                                   poisson_sampling=True)
o_clip, o_noise, cur = opt.clip_and_accumulate, opt.add_noise, {}


def h_clip():
    gs = opt.grad_samples
    pre = (torch.stack([g.reshape(len(g), -1).norm(2, dim=-1) for g in gs], 1).norm(2, dim=1).detach().numpy()
           if len(gs[0]) else np.zeros(0))
    cur["pre"], cur["post"] = pre, pre * np.minimum(1.0, CLIP / (pre + 1e-6))
    o_clip()


def h_noise():
    summed = [p.summed_grad.detach().clone() for p in opt.params]
    o_noise()
    noise = torch.cat([(p.grad.detach() - s).flatten() for p, s in zip(opt.params, summed)])
    op_steps.append({"pre": cur["pre"], "post": cur["post"], "noise_std": float(noise.std())})


opt.clip_and_accumulate, opt.add_noise = h_clip, h_noise
skipped_empty = 0
for _ in range(EPOCHS):
    for xb, yb in loader:
        if len(xb) == 0:
            skipped_empty += 1
            continue
        opt.zero_grad()
        F.cross_entropy(mo(xb), yb).backward()
        opt.step()
opac = summarise(op_steps)
opac.update({"noise_multiplier": float(opt.noise_multiplier), "expected_noise_std_on_sum": float(opt.noise_multiplier) * CLIP,
             "sample_rate": float(loader.sample_rate), "divisor": float(opt.expected_batch_size),
             "loader_len": len(loader), "accountant_steps": int(sum(k for *_, k in engine.accountant.history)),
             "skipped_empty_batches": skipped_empty, "epsilon": float(engine.get_epsilon(DELTA)),
             "val_f1": macro_f1(mo, Xv, yv)})

# per-sample gradients on one identical batch and identical weights
from opacus import GradSampleModule  # noqa: E402

m1 = build("mlp_p256", n_in=X.shape[1], n_classes=8, seed=0)
xb, yb = torch.as_tensor(X[:BATCH]), torch.as_tensor(y[:BATCH])
g_ours = dps.per_sample_grads(m1, xb, yb, None)
gsm = GradSampleModule(build("mlp_p256", n_in=X.shape[1], n_classes=8, seed=0), loss_reduction="mean")
F.cross_entropy(gsm(xb), yb).backward()
g_op = {k.removeprefix("_module."): p.grad_sample for k, p in gsm.named_parameters()}
diff = max(float((g_ours[k] - g_op[k]).abs().max()) for k in g_ours)
scale = max(float(g_ours[k].abs().max()) for k in g_ours)
out["part2"] = {"ours": ours, "opacus": opac,
                "same_batch_per_sample_grads": {"max_abs_diff": diff, "max_abs_value": scale,
                                                "norm_ratio_p50": float(np.median(
                                                    (dps.per_sample_norms(g_ours) /
                                                     dps.per_sample_norms(g_op)).numpy()))}}
for k in ("noise_multiplier", "sample_rate", "divisor", "accountant_steps", "steps", "batch_size_mean",
          "noise_std_per_coord_mean", "clipped_share", "epsilon", "val_f1"):
    print(f"{k:26s} ours {ours[k]!s:>22.22} | opacus {opac[k]!s:>22.22}", flush=True)
print(f"preclip p50 ours {ours['preclip_norm']['p50']:.3f} opacus {opac['preclip_norm']['p50']:.3f}; "
      f"postclip max ours {ours['postclip_norm']['max']:.4f} opacus {opac['postclip_norm']['max']:.4f}")
print(f"same batch per-sample grads: max |diff| {diff:.2e} (max |g| {scale:.2e})")
out["seconds"] = round(time.time() - t0)
(Path(__file__).resolve().parents[2] / "results/priv3/eps8_gap_A_f0.json").write_text(json.dumps(out, indent=1, default=float))
print("wrote results/priv3/eps8_gap_A_f0.json", flush=True)
