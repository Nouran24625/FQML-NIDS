"""Membership inference, Stage 1: tables and the section 7 "leaks less" comparisons from the run files. Owner: Nouran.

    python -m experiments.mia_stage1_summary                      # reads results/mia_stage1/runs
    python -m experiments.mia_stage1_summary --dir runs/mia_smoke

Writes <dir>/summary.json and <dir>/summary.md. No leak verdict: whether an arm leaks is decided by LiRA alone
(PREREG_MIA section 7), which is Phase 3. What Stage 1 reports (sections 5 to 7):
  - per model, arm and canary kind: validation 8-class macro-F1 and attack recall at 1% FPR, the empirical eps of each
    attacker (primary canaries decide, secondary are reported), the loss attack's AUC with its 95% bootstrap interval
    and its TPR at 1% (and, for the outsider, 0.1%) FPR; mean and every seed;
  - the DP check of section 5: every DP arm's empirical eps below the accountant's eps;
  - "leaks less" between arms (section 7), on the primary canaries' empirical eps:
      central:   vqc vs mlp_p64 and vqc vs vqc_noent, arm by arm (exact, dp8, dp4, dp1): step 1, then the curves
      federated: the same pairs, fed10 and fed50, outsider and curious server: step 1 only
      shots:     the 1,024-shot arm of vqc and vqc_noent against the same model's exact arm and curve
    A bound at the audit's ceiling (4.19) is written "at least 4.19"; two arms at the ceiling give "no difference
    shown" by the rule itself.
The pairs are the ones fixed in PREREG_MIA's amendment of 1 Jan 2027.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments.mia_stage1 import ARMS, DEFAULT_OUT, FED_ARMS, MODELS, SEEDS, SHOT_MODELS
from fqml.privacy import mia

ROOT = Path(__file__).resolve().parents[1]
PAIRS = (("vqc", "mlp_p64"), ("vqc", "vqc_noent"))
CENTRAL = ("exact", "dp8", "dp4", "dp1")


def load(runs_dir: Path) -> dict:
    """{(model, arm, canaries, seed): run}; files of another format are skipped."""
    out = {}
    for f in sorted(Path(runs_dir).glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("format") != "fqml-mia-stage1/1":
            continue
        s = r["setting"]
        out[(s["model"], s["arm"], s["canaries"], s["seed"])] = r
    return out


def _eps(r, who="outsider"):
    a = (r.get("audit") or {}).get(who)
    return None if a is None else a["empirical_epsilon_lower_bound"]


def _f1(r):
    return (r.get("validation") or {}).get("c8_macro_f1")


def _stat(values):
    v = [x for x in values if x is not None]
    return {"mean": float(np.mean(v)) if v else None, "seeds": values}


def tables(runs: dict) -> list[dict]:
    rows = []
    for canaries in ("primary", "secondary"):
        for m in MODELS:
            for arm in ARMS:
                got = [runs.get((m, arm, canaries, s)) for s in SEEDS]
                if not any(got):
                    continue
                row = {"model": m, "arm": arm, "canaries": canaries, "seeds_done": sum(g is not None for g in got)}
                whos = ("outsider", "curious_server") if arm in FED_ARMS else ("outsider",)
                for who in whos:
                    row[f"eps_{who}"] = _stat([_eps(g, who) if g else None for g in got])
                if canaries == "primary":
                    row["val_c8_macro_f1"] = _stat([_f1(g) if g else None for g in got])
                    row["val_attack_recall_fpr_1pct"] = _stat(
                        [(g.get("validation") or {}).get("attack_recall_fpr_1pct") if g else None for g in got])
                    for who in whos:
                        att = [((g.get("attacks") or {}).get(who) if g else None) for g in got]
                        row[f"loss_auc_{who}"] = _stat([a["auc"] if a else None for a in att])
                        row[f"loss_auc_ci95_{who}"] = [a["auc_ci95"] if a else None for a in att]
                        row[f"loss_tpr_fpr_1pct_{who}"] = _stat([a["tpr_fpr_1pct"]["tpr"] if a else None for a in att])
                        if who == "outsider":
                            row["loss_tpr_fpr_0.1pct_outsider"] = _stat(
                                [a["tpr_fpr_0.1pct"]["tpr"] if a else None for a in att])
                if arm.startswith("dp"):
                    row["dp_check"] = [(g.get("audit") or {}).get("passes") if g else None for g in got]
                    row["accountant_epsilon"] = [(g.get("audit") or {}).get("accountant_epsilon") if g else None
                                                 for g in got]
                rows.append(row)
    return rows


def _seeds(runs, model, arm, who="outsider"):
    got = [runs.get((model, arm, "primary", s)) for s in SEEDS]
    if any(g is None for g in got):
        return None
    f1 = [_f1(g) for g in got]
    eps = [_eps(g, who) for g in got]
    if any(x is None for x in f1 + eps):
        return None
    return f1, eps


def curves(runs, model):
    """One curve per seed: (macro-F1, empirical eps) of dp1, dp4, dp8, exact; None if any point is missing."""
    pts = [_seeds(runs, model, arm) for arm in mia.CURVE_ORDER]
    if any(p is None for p in pts):
        return None
    return [[(pts[i][0][s], pts[i][1][s]) for i in range(len(mia.CURVE_ORDER))] for s in range(len(SEEDS))]


def comparisons(runs: dict) -> list[dict]:
    out = []
    for a, b in PAIRS:
        ca, cb = curves(runs, a), curves(runs, b)
        for arm in CENTRAL:
            sa, sb = _seeds(runs, a, arm), _seeds(runs, b, arm)
            base = {"kind": "central", "a": a, "b": b, "arm": arm, "attacker": "outsider"}
            if sa is None or sb is None:
                out.append({**base, "result": "incomplete"})
                continue
            out.append({**base, **mia.compare_arms(sa[0], sa[1], sb[0], sb[1], curves_a=ca, curves_b=cb)})
        for arm in FED_ARMS:
            for who in ("outsider", "curious_server"):
                sa, sb = _seeds(runs, a, arm, who), _seeds(runs, b, arm, who)
                base = {"kind": "federated", "a": a, "b": b, "arm": arm, "attacker": who}
                if sa is None or sb is None:
                    out.append({**base, "result": "incomplete"})
                    continue
                out.append({**base, **mia.compare_arms(sa[0], sa[1], sb[0], sb[1])})
    for m in SHOT_MODELS:
        sp, se, cm = _seeds(runs, m, "shots1024"), _seeds(runs, m, "exact"), curves(runs, m)
        base = {"kind": "shots", "model": m, "arm": "shots1024", "against": "exact and its curve"}
        if sp is None or se is None or cm is None:
            out.append({**base, "result": "incomplete"})
            continue
        out.append({**base, **mia.compare_point_to_curve(sp[0], sp[1], se[0], se[1], cm)})
    return out


def _fmt(x, ceiling=None):
    if x is None:
        return "-"
    if ceiling is not None and x >= ceiling - 1e-9:
        return f"at least {ceiling:.2f}"
    return f"{x:.3f}"


def markdown(summary: dict) -> str:
    ceil = summary["audit_ceiling"]
    lines = ["# Membership inference, Stage 1 (PREREG_MIA): canary audit and loss attack", "",
             f"Status: {summary['status']}. {summary['note']}", "",
             "| Model | Arm | Canaries | Seeds | Val. macro-F1 | Outsider eps | Curious-server eps "
             "| Loss AUC (outsider) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary["tables"]:
        lines.append(f"| {r['model']} | {r['arm']} | {r['canaries']} | {r['seeds_done']} | "
                     f"{_fmt((r.get('val_c8_macro_f1') or {}).get('mean'))} | "
                     f"{_fmt(r['eps_outsider']['mean'], ceil)} | "
                     f"{_fmt((r.get('eps_curious_server') or {}).get('mean'), ceil)} | "
                     f"{_fmt((r.get('loss_auc_outsider') or {}).get('mean'))} |")
    lines += ["", "## Leaks less (section 7, primary canaries)", "", "| Comparison | Arm | Attacker | Step | Result |",
              "|---|---|---|---|---|"]
    for c in summary["comparisons"]:
        name = f"{c['a']} vs {c['b']}" if "a" in c else f"{c['model']} shots vs exact"
        lines.append(f"| {name} | {c['arm']} | {c.get('attacker', 'outsider')} | {c.get('step', '-')} | "
                     f"{c['result']} |")
    return "\n".join(lines) + "\n"


def summarise(out_dir: Path = DEFAULT_OUT) -> dict:
    from experiments.mia_stage1 import audit_ceiling
    runs = load(Path(out_dir) / "runs")
    s = {"format": "fqml-mia-stage1-summary/1", "status": "preliminary", "plan": "docs/PREREG_MIA.md",
         "note": "No leak verdict: LiRA alone decides whether an arm leaks (section 7), and LiRA is Phase 3.",
         "runs": len(runs), "audit_ceiling": audit_ceiling(1_000), "tables": tables(runs),
         "comparisons": comparisons(runs)}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "summary.json").write_text(json.dumps(s, indent=1, default=lambda v: None if (
        isinstance(v, float) and math.isinf(v)) else v) + "\n")
    (Path(out_dir) / "summary.md").write_text(markdown(s))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    s = summarise(Path(a.dir))
    print(markdown(s))


if __name__ == "__main__":
    main()
