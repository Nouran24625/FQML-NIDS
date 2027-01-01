"""One-run privacy audit with canaries (task PRIV-3, check 3). Owner: Nouran.

Steinke, Nasr and Jagielski (NeurIPS 2023), "Privacy auditing with one (1) training run": plant m canary rows, include
each one in the training set independently with probability 1/2, train ONCE, then guess for each canary whether it
was included, from how well the trained model fits it. Under epsilon-DP the number of correct guesses among r guesses
is stochastically dominated by Binomial(r, e^eps / (1 + e^eps)). Observing many correct guesses therefore rules out
small epsilons; the largest epsilon ruled out at confidence 1 - beta is an empirical LOWER bound on the epsilon the
training actually spent.

PRIV-3 passes if, for every private run, the empirical lower bound stays below the accountant's epsilon (an empirical
bound above it means the DP-SGD code leaks more than it claims). A non-private run (epsilon = infinity) is audited too,
to show the audit has the power to detect leakage at all.

Canaries: points drawn uniformly in [0, pi]^d with a uniformly random label, so the only way to fit one is to
memorise it. Score: minus the cross-entropy of the trained model on the canary's own label. Guesses: the k highest
scores are called "included", the k lowest "excluded", the rest abstain (k fixed in advance, k = m / 10).
The delta term of the theorem is handled conservatively by testing at beta - m * delta.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def epsilon_lower_bound(correct: int, guesses: int, beta: float = 0.05, delta: float = 0.0, m: int = 0,
                        eps_max: float = 30.0) -> float:
    """Largest epsilon ruled out at confidence 1 - beta by `correct` right guesses out of `guesses`."""
    from scipy.stats import binom

    target = beta - delta * m
    if guesses <= 0 or correct <= 0 or target <= 0:
        return 0.0

    def tail(eps):                                    # P[Binomial(r, p_eps) >= correct]
        p = 1.0 / (1.0 + math.exp(-eps))
        return float(binom.sf(correct - 1, guesses, p))

    if tail(0.0) > target:                            # not even epsilon = 0 can be ruled out
        return 0.0
    if tail(eps_max) <= target:
        return eps_max
    lo, hi = 0.0, eps_max                             # tail(lo) <= target < tail(hi)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if tail(mid) <= target else (lo, mid)
    return lo


def make_canaries(m: int, n_features: int, n_classes: int, seed: int = 0, *, rows=None, labels=None,
                  return_index: bool = False):
    """(X [m, d] float32, y [m] int64, included [m] bool) with P(included) = 1/2, independently.

    rows=None     the primary canaries: points uniform in [0, pi]^d with a uniformly random label.
    rows given    the secondary canaries of PREREG_MIA section 5 (D13 review): m distinct rows drawn without
                  replacement from `rows` [n, d] (already preprocessed; the caller picks the eligible ones, e.g. rows
                  whose dup_group has no other row in the training sample), each with a uniformly random WRONG label
                  (never `labels[i]`, the row's true label). The caller leaves the drawn rows out of the ordinary
                  training data and adds back only the included ones, with their canary label.
    return_index  also return index [m] int64: which entries of `rows` were drawn (rows given only).
    """
    rng = np.random.default_rng(seed)
    if rows is None:
        if labels is not None or return_index:
            raise ValueError("labels and return_index go with rows")
        X = (rng.random((m, n_features)) * np.pi).astype(np.float32)
        y = rng.integers(0, n_classes, m).astype(np.int64)
        included = rng.random(m) < 0.5
        return X, y, included
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != n_features:
        raise ValueError(f"rows must be [n, {n_features}], got {rows.shape}")
    if labels is None:
        raise ValueError("rows need their true labels, so every canary gets a wrong one")
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape != (len(rows),):
        raise ValueError(f"labels must be [{len(rows)}], got {labels.shape}")
    if n_classes < 2 or labels.min() < 0 or labels.max() >= n_classes:
        raise ValueError(f"labels must lie in 0 .. {n_classes - 1} (and n_classes >= 2)")
    if m > len(rows):
        raise ValueError(f"{m} canaries asked from {len(rows)} rows")
    index = np.sort(rng.choice(len(rows), m, replace=False)).astype(np.int64)
    X = rows[index].astype(np.float32, copy=True)
    y = (labels[index] + rng.integers(1, n_classes, m)) % n_classes     # uniform over the n_classes - 1 others
    included = rng.random(m) < 0.5
    return (X, y.astype(np.int64), included, index) if return_index else (X, y.astype(np.int64), included)


@torch.no_grad()
def canary_scores(model, X, y) -> np.ndarray:
    """Minus the cross-entropy of the model on each canary's own label: higher = fits it better = more likely in.
    A finite-shot VQC is scored on exact outputs (E5; PREREG_MIA amendment of 1 Jan 2027); other models as before."""
    from fqml.privacy.mia import exact_outputs

    model.eval()
    dev = next(model.parameters()).device
    with exact_outputs(model):
        logits = model(torch.as_tensor(X, device=dev))
    loss = F.cross_entropy(logits, torch.as_tensor(y, device=dev), reduction="none")
    model.train()
    return (-loss).cpu().numpy()


def guess_and_count(scores: np.ndarray, included: np.ndarray, k: int) -> tuple[int, int]:
    """Top-k scores guessed 'in', bottom-k guessed 'out'. Returns (correct, guesses)."""
    order = np.argsort(scores)
    out_guess, in_guess = order[:k], order[-k:]
    correct = int(included[in_guess].sum() + (~included[out_guess]).sum())
    return correct, 2 * k


def run_audit(build_model, X, y, n_classes: int, *, m: int = 1000, k: int | None = None, target_epsilon: float,
              delta: float = 1e-6, beta: float = 0.05, seed: int = 0, canaries=None, return_model: bool = False,
              **dp_kwargs):
    """Train once with the included canaries added to (X, y), with fqml.privacy.dpsgd.dp_fit; audit the result.

    build_model: callable(seed) -> a fresh model (the same architecture the pilot uses).
    canaries:    None = make_canaries(m, d, n_classes, seed), the primary canaries (unchanged); or a ready
                 (X, y, included) triple, e.g. PREREG_MIA's secondary canaries (make_canaries with rows=).
    return_model: also return the trained model and dp_fit's result, (audit dict, model, DPResult), so the same run
                 serves the membership-inference loss attack (PREREG_MIA Stage 1)."""
    from fqml.privacy.dpsgd import dp_fit

    if canaries is None:
        Xc, yc, inc = make_canaries(m, X.shape[1], n_classes, seed)
    else:
        Xc, yc, inc = (np.asarray(canaries[0], np.float32), np.asarray(canaries[1], np.int64),
                       np.asarray(canaries[2], bool))
        m = len(Xc)
    Xt = np.concatenate([np.asarray(X, np.float32), Xc[inc]])
    yt = np.concatenate([np.asarray(y, np.int64), yc[inc]])
    model = build_model(seed)
    res = dp_fit(model, Xt, yt, n_classes, target_epsilon=target_epsilon, delta=delta, seed=seed, **dp_kwargs)
    k = k or max(1, m // 10)
    correct, guesses = guess_and_count(canary_scores(model, Xc, yc), inc, k)
    eps_low = epsilon_lower_bound(correct, guesses, beta=beta, delta=0.0 if math.isinf(target_epsilon) else delta,
                                  m=m)
    out = {"target_epsilon": target_epsilon, "accountant_epsilon": res.epsilon, "noise_multiplier": res.noise_multiplier,
           "empirical_epsilon_lower_bound": eps_low, "correct": correct, "guesses": guesses,
           "canaries": m, "canaries_included": int(inc.sum()), "beta": beta, "delta": delta, "steps": res.steps,
           "passes": bool(math.isinf(target_epsilon) or eps_low <= res.epsilon)}
    return (out, model, res) if return_model else out
