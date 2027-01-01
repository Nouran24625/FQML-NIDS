"""Membership inference, Stage 1 (docs/PREREG_MIA.md): row sets, the loss-threshold attack, its metrics and the
section 7 comparison rules. Owner: Nouran. Reviewer: Kareem.

Stage 1 is the canary audit (section 5) and the loss attack (section 4.1). LiRA (section 4.2), which alone decides
whether an arm leaks (section 7), is Phase 3: this module computes no leak verdict. What it gives:

  draw_row_sets       members, non-members and reference rows (section 3): disjoint, no twin group (35 input features,
                      fqml.exp.e0.row_keys) in two sets, drawn attack type by attack type with the run's seed
  matched_nonmembers  the curious server's non-members: two per member of client 0, same attack type (section 4.3)
  loss_scores         minus the cross-entropy of a model on each record's own label, from exact outputs
  attack_metrics      AUC with its 95% bootstrap interval over records, TPR at 1% and 0.1% FPR (section 6)
  compare_arms        "leaks less" between two arms at matched validation macro-F1 (section 7)
  compare_point_to_curve  the finite-shot rule of section 7: does an arm sit below a model's curve

How the three sets are drawn (choices the plan leaves open; PREREG_MIA amendment of 1 Jan 2027):
  - Members per attack type: an equal share of the total (E0's per-type cap, D11 part 1). A type with fewer twin
    groups than its share needs (1 + 2 + 2 groups per member) gets what it has; the others take the rest in equal
    shares ("the other types fill the totals in proportion").
  - One row per twin group, so no set holds two copies of one record. Within a type the groups are drawn in
    proportion to their rows (so the sets follow the type's rows), then SHUFFLED before they are cut into members,
    non-members and reference rows. Cutting in draw order would hand the members the large duplicate groups (they
    are drawn first) and bias the attack's AUC away from 0.5 with no leak at all.
  - A twin group whose rows carry more than one attack type (a conflict group, D8) is left out of every set, so the
    "same attack type" pairing of section 3 is well defined. The counts are reported.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import numpy as np

FPRS = {"fpr_1pct": 0.01, "fpr_0.1pct": 0.001}
BOOTSTRAP = 1_000                 # resamples for the 95% interval of the AUC (members and non-members separately)
MATCH_TOL = 0.01                  # section 7, step 1: mean macro-F1 over the 3 seeds within 0.01
CURVE_ORDER = ("dp1", "dp4", "dp8", "exact")      # section 7, step 2: joined in the order of the accountant's eps


# ---------------------------------------------------------------------------------------------------- exact outputs
@contextlib.contextmanager
def exact_outputs(model):
    """Switch a finite-shot VQC to exact <Z> while it is scored, and back after (E5: shots act in the gradients only;
    PREREG_MIA amendment of 1 Jan 2027: every attack reads exact outputs). No effect on other models."""
    shots = getattr(model, "shots", None)
    if shots:
        model.shots = None
    try:
        yield model
    finally:
        if shots:
            model.shots = shots


def loss_scores(model, X, y, batch_size: int = 8192) -> np.ndarray:
    """[n] minus the (unweighted) cross-entropy of `model` on each record's own label: higher = fits it better =
    more likely a member (Yeom et al., 2018). Exact outputs for a finite-shot VQC."""
    import torch
    import torch.nn.functional as F

    X = np.asarray(X, np.float32)
    y = np.asarray(y, np.int64)
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    out = []
    with torch.no_grad(), exact_outputs(model):
        for i in range(0, len(X), batch_size):
            logits = model(torch.as_tensor(X[i:i + batch_size], device=dev, dtype=dtype)).double()
            out.append(-F.cross_entropy(logits, torch.as_tensor(y[i:i + batch_size], device=dev),
                                        reduction="none").cpu().numpy())
    model.train(was_training)
    return np.concatenate(out) if out else np.zeros(0)


# -------------------------------------------------------------------------------------------------------- row sets
@dataclass
class RowSets:
    members: np.ndarray                 # sorted row ids
    nonmembers: np.ndarray
    reference: np.ndarray
    per_type: dict = field(default_factory=dict)
    excluded: dict = field(default_factory=dict)
    seed: int = 0

    def type_of(self, label_ranges: dict, rows: np.ndarray) -> np.ndarray:
        """Attack type index (position in label_ranges) of each row."""
        starts = np.array([a for a, _ in label_ranges.values()])
        order = np.argsort(starts)
        pos = np.searchsorted(starts[order], np.asarray(rows), side="right") - 1
        return order[pos]

    def summary(self) -> dict:
        return {"seed": self.seed, "members": int(len(self.members)), "nonmembers": int(len(self.nonmembers)),
                "reference": int(len(self.reference)), "per_type": self.per_type, "excluded": self.excluded}


def equal_shares(caps: dict, total: int) -> dict:
    """Split `total` into equal integer shares over the keys of `caps`, none above its cap; what a capped key cannot
    take goes to the others in equal shares (water-filling). Remainders go to the keys in their given order."""
    alloc = {k: 0 for k in caps}
    open_ = [k for k in caps if caps[k] > 0]
    left = int(total)
    while left > 0 and open_:
        share, extra = divmod(left, len(open_))
        given = 0
        nxt = []
        for i, k in enumerate(open_):
            want = share + (1 if i < extra else 0)
            take = min(want, caps[k] - alloc[k])
            alloc[k] += take
            given += take
            if alloc[k] < caps[k]:
                nxt.append(k)
        left -= given
        if given == 0:
            break
        open_ = nxt
    return alloc


def draw_row_sets(pool: np.ndarray, keys, label_ranges: dict, *, members: int = 5_000, ratio=(1, 2, 2),
                  seed: int = 0) -> RowSets:
    """Members, non-members and reference rows from `pool` (the fold's training block), PREREG_MIA section 3.

    pool         sorted row ids the sets may use (protocol A fold 0: the training block)
    keys         64-bit twin key of every row of the dataset (fqml.exp.e0.row_keys), indexable by row id
    label_ranges {attack type: (row_start, row_stop)}; types are contiguous row ranges
    members      total members; non-members and reference rows follow `ratio` (1 : 2 : 2) per attack type
    """
    pool = np.sort(np.asarray(pool, dtype=np.int64))
    rng = np.random.default_rng(seed)
    r_m, r_n, r_r = (int(x) for x in ratio)
    need = r_m + r_n + r_r
    types = list(label_ranges)

    # twin groups per type; groups that appear under more than one type are left out of every set
    per_type_rows, per_type_keys = {}, {}
    for t in types:
        a, b = label_ranges[t]
        rows = pool[np.searchsorted(pool, a):np.searchsorted(pool, b)]
        per_type_rows[t] = rows
        per_type_keys[t] = np.asarray(keys[rows]) if len(rows) else np.zeros(0, np.uint64)
    uniq = [np.unique(per_type_keys[t]) for t in types]
    all_keys, n_types = np.unique(np.concatenate(uniq) if uniq else np.zeros(0, np.uint64), return_counts=True)
    shared = all_keys[n_types > 1]

    groups, excluded = {}, {"groups_in_several_types": int(len(shared)), "rows_in_those_groups": 0}
    for t in types:
        k = per_type_keys[t]
        bad = np.isin(k, shared) if len(shared) else np.zeros(len(k), bool)
        excluded["rows_in_those_groups"] += int(bad.sum())
        gk, inv, counts = np.unique(k[~bad], return_inverse=True, return_counts=True)
        groups[t] = (gk, counts, per_type_rows[t][~bad], inv)

    caps = {t: len(groups[t][0]) // need for t in types}
    share_of = equal_shares(caps, members // r_m) if r_m else {t: 0 for t in types}
    nominal = math.ceil(members / r_m / max(1, len(types))) if r_m else 0
    out_m, out_n, out_r, per_type = [], [], [], {}
    for t in types:
        gk, counts, rows, inv = groups[t]
        a = share_of[t]
        n_pick = a * need
        info = {"pool_rows": int(len(per_type_rows[t])), "twin_groups": int(len(gk)), "members": a * r_m,
                "nonmembers": a * r_n, "reference": a * r_r, "short": bool(a == caps[t] and a < nominal)}
        if n_pick:
            # groups in proportion to their rows, without replacement (Efraimidis-Spirakis), then shuffled
            race = rng.exponential(size=len(gk)) / counts
            chosen = np.argpartition(race, n_pick - 1)[:n_pick]
            chosen = rng.permutation(chosen)
            # one random row of each chosen group
            order = rng.permutation(len(rows))
            _, at = np.unique(inv[order], return_index=True)   # first row of each group in the random order
            picked = rows[order[at][chosen]]
            out_m.append(picked[:a * r_m])
            out_n.append(picked[a * r_m:a * (r_m + r_n)])
            out_r.append(picked[a * (r_m + r_n):])
            info["rows_left_out_as_twins"] = int(counts[chosen].sum() - n_pick)   # copies of a drawn row
        else:
            info["rows_left_out_as_twins"] = 0
        per_type[t] = info
    cat = (lambda parts: np.sort(np.concatenate(parts)) if parts else np.zeros(0, np.int64))
    return RowSets(cat(out_m), cat(out_n), cat(out_r), per_type, excluded, seed)


def matched_nonmembers(client_members: np.ndarray, nonmembers: np.ndarray, type_of, *, ratio: int = 2,
                       seed: int = 0) -> tuple[np.ndarray, float]:
    """Non-members matched to one client's members (section 4.3): `ratio` per member of the same attack type, drawn
    with the run's seed. If a type has too few, the ratio is lowered equally for all types. Returns (rows, ratio)."""
    rng = np.random.default_rng(seed)
    tm, tn = type_of(np.asarray(client_members)), type_of(np.asarray(nonmembers))
    need = {t: int((tm == t).sum()) for t in np.unique(tm)}
    have = {t: int((tn == t).sum()) for t in need}
    r = min([float(ratio)] + [have[t] / need[t] for t in need if need[t]])
    out = []
    for t in sorted(need):
        k = int(math.floor(r * need[t] + 1e-9))
        mine = np.asarray(nonmembers)[tn == t]
        if k:
            out.append(rng.choice(mine, k, replace=False))
    return (np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)), r


# --------------------------------------------------------------------------------------------------------- metrics
def auc(s_in, s_out) -> float:
    """P(score of a member > score of a non-member) + P(tie) / 2 (the ROC-AUC)."""
    from scipy.stats import rankdata

    s_in, s_out = np.asarray(s_in, float), np.asarray(s_out, float)
    n1, n0 = len(s_in), len(s_out)
    if not n1 or not n0:
        return math.nan
    ranks = rankdata(np.concatenate([s_in, s_out]))
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tpr_at_fpr(s_in, s_out, fpr: float) -> dict:
    """TPR at a threshold that lets at most floor(fpr * n_out) non-members through (strictly above it)."""
    s_in, s_out = np.asarray(s_in, float), np.asarray(s_out, float)
    allowed = int(math.floor(fpr * len(s_out) + 1e-9))
    top = np.sort(s_out)[::-1]
    thr = top[allowed] if allowed < len(top) else -np.inf
    return {"tpr": float((s_in > thr).mean()) if len(s_in) else math.nan,
            "fpr": float((s_out > thr).mean()) if len(s_out) else math.nan, "false_positives_allowed": allowed}


def attack_metrics(s_in, s_out, *, fprs: dict | None = None, n_boot: int = BOOTSTRAP, seed: int = 0) -> dict:
    """Section 6: AUC with a 95% percentile bootstrap interval over records (members and non-members resampled
    separately, `n_boot` times, fixed seed), its 5th percentile (the one-sided bound section 7 uses for LiRA), and
    the TPR at each FPR in `fprs`."""
    s_in, s_out = np.asarray(s_in, float), np.asarray(s_out, float)
    rng = np.random.default_rng(seed)
    boot = np.array([auc(rng.choice(s_in, len(s_in)), rng.choice(s_out, len(s_out))) for _ in range(n_boot)]) \
        if len(s_in) and len(s_out) and n_boot else np.zeros(0)
    q = (lambda p: float(np.percentile(boot, p)) if len(boot) else math.nan)
    out = {"members": int(len(s_in)), "nonmembers": int(len(s_out)), "auc": auc(s_in, s_out),
           "auc_ci95": [q(2.5), q(97.5)], "auc_p05": q(5.0), "bootstrap": {"resamples": int(n_boot), "seed": seed}}
    for name, f in (FPRS if fprs is None else fprs).items():
        out[f"tpr_{name}"] = tpr_at_fpr(s_in, s_out, f)
    return out


# --------------------------------------------------------------------------------------------- section 7 comparisons
def _verdict(eps_a, eps_b) -> str:
    eps_a, eps_b = np.asarray(eps_a, float), np.asarray(eps_b, float)
    if np.all(eps_a < eps_b):
        return "a leaks less"
    if np.all(eps_b < eps_a):
        return "b leaks less"
    return "no difference shown"


def eps_on_curve(points, f1: float):
    """The empirical eps of one seed's curve at macro-F1 `f1`. points: [(macro_f1, eps)] in CURVE_ORDER; joined by
    straight lines. Returns (eps or None, crossings): None when the curve does not reach `f1` or crosses it more
    than once (then the pair is "not matched")."""
    hits = []
    for (f_a, e_a), (f_b, e_b) in zip(points[:-1], points[1:]):
        lo, hi = min(f_a, f_b), max(f_a, f_b)
        if not (lo <= f1 <= hi):
            continue
        if f_a == f_b:                                  # a flat stretch at exactly f1: infinitely many crossings
            return None, math.inf
        t = (f1 - f_a) / (f_b - f_a)
        hits.append(e_a + t * (e_b - e_a))
    uniq = []
    for h in hits:                                      # a vertex shared by two segments is one crossing
        if not any(abs(h - u) < 1e-12 for u in uniq):
            uniq.append(h)
    return (uniq[0] if len(uniq) == 1 else None), len(uniq)


def compare_curves(curves_a: list, curves_b: list) -> dict:
    """Section 7, step 2. curves_x: one list of (macro_f1, eps) per seed, in CURVE_ORDER. The common macro-F1 range
    of every curve of both models; at its middle, each seed's eps on its own curve; "a/b leaks less" if lower in
    every seed."""
    curves = list(curves_a) + list(curves_b)
    lo = max(min(f for f, _ in c) for c in curves)
    hi = min(max(f for f, _ in c) for c in curves)
    if lo > hi:
        return {"step": 2, "result": "not matched", "why": "no macro-F1 range covered by every curve"}
    mid = (lo + hi) / 2
    read = [eps_on_curve(c, mid) for c in curves]
    if any(e is None for e, _ in read):
        return {"step": 2, "result": "not matched", "macro_f1": mid,
                "why": "a curve crosses the chosen macro-F1 more than once", "crossings": [n for _, n in read]}
    ea = [e for e, _ in read[:len(curves_a)]]
    eb = [e for e, _ in read[len(curves_a):]]
    return {"step": 2, "macro_f1": mid, "range": [lo, hi], "eps_a": ea, "eps_b": eb, "result": _verdict(ea, eb)}


def compare_arms(f1_a, eps_a, f1_b, eps_b, *, curves_a=None, curves_b=None, tol: float = MATCH_TOL) -> dict:
    """Section 7, "leaks less" between arm a and arm b (3 seeds each, same seed order).
    Step 1: the mean macro-F1 over seeds within `tol` -> compare the arms' empirical eps seed by seed.
    Step 2 (only when both models have the central DP arms, i.e. curves are given): compare_curves.
    Otherwise "not matched". Results: "a leaks less", "b leaks less", "no difference shown", "not matched"."""
    gap = abs(float(np.mean(f1_a)) - float(np.mean(f1_b)))
    if gap <= tol + 1e-12:
        return {"step": 1, "mean_f1_gap": gap, "eps_a": list(map(float, eps_a)), "eps_b": list(map(float, eps_b)),
                "result": _verdict(eps_a, eps_b)}
    if curves_a is None or curves_b is None:
        return {"step": 1, "mean_f1_gap": gap, "result": "not matched", "why": "federated arms match by step 1 only"}
    return {"mean_f1_gap": gap, **compare_curves(curves_a, curves_b)}


def compare_point_to_curve(f1_point, eps_point, f1_base, eps_base, curves_base, *, tol: float = MATCH_TOL) -> dict:
    """Section 7, finite shots: is the finite-shot arm below the exact model's curve? Step 1 against the exact arm
    (mean macro-F1 within `tol`); otherwise each seed's shot point is read against the same seed's curve at the
    point's own macro-F1. "supported" only if the shot arm's eps is lower in every seed."""
    gap = abs(float(np.mean(f1_point)) - float(np.mean(f1_base)))
    if gap <= tol + 1e-12:
        v = _verdict(eps_point, eps_base)
        return {"step": 1, "mean_f1_gap": gap, "eps_point": list(map(float, eps_point)),
                "eps_base": list(map(float, eps_base)),
                "result": "supported" if v == "a leaks less" else "not supported"}
    read = [eps_on_curve(c, f) for c, f in zip(curves_base, f1_point)]
    if any(e is None for e, _ in read):
        return {"step": 2, "mean_f1_gap": gap, "result": "not matched",
                "why": "a shot point lies outside its seed's curve, or the curve crosses it more than once"}
    base = [e for e, _ in read]
    v = _verdict(eps_point, base)
    return {"step": 2, "mean_f1_gap": gap, "eps_point": list(map(float, eps_point)), "eps_on_curve": base,
            "result": "supported" if v == "a leaks less" else "not supported"}
