"""PRIV-4 summary (experiments/priv4_summary.py): runs keyed by fold, five-fold rows (PRIV4_plan.md Amendment 1)."""
import json
import math

import pytest
from scipy import stats

from experiments import priv4_summary as ps

PAIR_PLAN = {f: ("vqc", "mlp_p64") for f in range(5)}
COUNTS = {0: (3_000_000, 1_000_000), 1: (3_100_000, 1_050_000), 2: (2_900_000, 990_000),
          3: (3_050_000, 1_010_000), 4: (2_950_000, 980_000)}      # (training-block rows, test rows) per fold


def make_run(model, eps, fold, seed, value, counts=None):
    train, test = counts or COUNTS[fold]
    return {"setting": {"model": model, "epsilon": eps, "fold": fold, "seed": seed},
            "model": {"n_params": {"vqc": 64, "mlp_p64": 59}.get(model, 100)},
            "primary": {k: value for k in ps.MEASURES},
            "training": {"epsilon": None, "epochs_run": 3, "clipped_share": 0.5},
            "rows": {"train_pool": train, "test": test}}


def grid(lost, plan=PAIR_PLAN, seeds=range(5)):
    """Every planned run; score at inf = 0.60 + 0.01 * seed, private score = inf score - lost(model, eps, fold)."""
    runs = {}
    for f, models in plan.items():
        for m in models:
            for s in seeds:
                for e in ("inf", "8", "4", "1"):
                    v = 0.60 + 0.01 * s - (0.0 if e == "inf" else lost(m, e, f))
                    runs[(m, e, f, s)] = make_run(m, e, f, s, v)
    return runs


def test_load_runs_keys_by_fold_and_refuses_a_second_file(tmp_path):
    for f, v in ((0, 0.5), (1, 0.3)):
        (tmp_path / f"PRIV4-ciciot2023-vqc-c8.top8.eps8-A-f{f}-s0.json").write_text(
            json.dumps(make_run("vqc", "8", f, 0, v)))
    (tmp_path / "PRIV4-ciciot2023-vqc-c8.top8.eps8-A-f1-s0.smoke.json").write_text("{}")      # smoke: ignored
    runs = ps.load_runs(tmp_path)
    assert set(runs) == {("vqc", "8", 0, 0), ("vqc", "8", 1, 0)}
    assert runs[("vqc", "8", 1, 0)]["primary"]["c8_macro_f1"] == 0.3
    (tmp_path / "PRIV4-copy-of-fold-1.json").write_text(json.dumps(make_run("vqc", "8", 1, 0, 0.9)))
    with pytest.raises(ValueError, match="two result files"):
        ps.load_runs(tmp_path)


def test_folds_are_never_mixed():
    lost = {0: 0.05, 1: 0.20, 2: 0.0, 3: 0.0, 4: 0.0}
    out = ps.summarise(grid(lambda m, e, f: lost[f]), plan=PAIR_PLAN)
    by = {(r["fold"], r["model"], r["epsilon"]): r for r in out["rows"]}
    assert by[(0, "vqc", "8")]["lost_c8_macro_f1"]["mean"] == pytest.approx(0.05)
    assert by[(1, "vqc", "8")]["lost_c8_macro_f1"]["mean"] == pytest.approx(0.20)
    assert len(out["rows"]) == 5 * 2 * 4 and out["missing"] == [] and out["outside_plan"] == []


def test_five_fold_mean_and_corrected_interval():
    lv = {0: 0.03, 1: 0.05, 2: 0.02, 3: 0.04, 4: 0.06}
    lm = {0: 0.02, 1: 0.01, 2: 0.03, 3: 0.02, 4: 0.02}
    out = ps.summarise(grid(lambda m, e, f: (lv if m == "vqc" else lm)[f] * (2 if e == "1" else 1)), plan=PAIR_PLAN)
    ff = out["five_fold"]
    assert ff["folds"] == [0, 1, 2, 3, 4] and ff["models"] == ["vqc", "mlp_p64"]
    row = next(r for r in ff["rows"] if (r["model"], r["epsilon"], r["measure"]) == ("vqc", "8", "lost_c8_macro_f1"))
    d = [lv[f] for f in range(5)]
    mean, sd = sum(d) / 5, stats.tstd(d)
    r = sum(COUNTS[f][1] / COUNTS[f][0] for f in range(5)) / 5
    se = math.sqrt((1 / 5 + r) * sd ** 2)                                # Nadeau and Bengio, as the E0 report
    q = stats.t.ppf(0.975, 4)
    assert row["missing_folds"] == [] and row["K"] == 5
    assert row["mean"] == pytest.approx(mean) and row["sd"] == pytest.approx(sd) and row["r"] == pytest.approx(r)
    assert (row["lo"], row["hi"]) == (pytest.approx(mean - q * se), pytest.approx(mean + q * se))
    base = next(x for x in ff["rows"] if (x["model"], x["epsilon"], x["measure"]) == ("vqc", "inf", "c8_macro_f1"))
    assert base["mean"] == pytest.approx(0.62)                           # seeds averaged within each fold
    diff = next(x for x in ff["difference"] if (x["epsilon"], x["measure"]) == ("1", "lost_mean_detection_fpr_1pct"))
    assert diff["per_fold"] == {f: pytest.approx(2 * (lv[f] - lm[f])) for f in range(5)}
    assert diff["mean"] == pytest.approx(2 * (mean - sum(lm.values()) / 5))
    md = ps.markdown(out)
    assert "## Folds 0–4. Test 8-class macro-F1" in md and "lost `vqc` − lost `mlp_p64`" in md


def test_a_fold_with_a_missing_seed_is_named_not_averaged():
    runs = grid(lambda m, e, f: 0.02)
    del runs[("vqc", "4", 3, 2)]
    runs[("rff", "8", 2, 0)] = make_run("rff", "8", 2, 0, 0.5)                    # not planned on fold 2
    out = ps.summarise(runs, plan=PAIR_PLAN)
    assert "vqc eps 4 fold 3 seed 2" in out["missing"]
    assert out["outside_plan"] == ["rff eps 8 fold 2 seed 0"]
    assert not any(r["model"] == "rff" for r in out["rows"])
    row = next(r for r in out["five_fold"]["rows"] if (r["model"], r["epsilon"], r["measure"]) ==
               ("vqc", "4", "lost_c8_macro_f1"))
    assert row["missing_folds"] == [3] and "mean" not in row and set(row["per_fold"]) == {0, 1, 2, 4}
    diff = next(x for x in out["five_fold"]["difference"] if (x["epsilon"], x["measure"]) == ("4", "lost_c8_macro_f1"))
    assert diff["missing_folds"] == [3] and "mean" not in diff
    assert "folds missing: 3" in ps.markdown(out)


def test_runs_of_one_fold_must_agree_on_its_row_counts():
    runs = grid(lambda m, e, f: 0.02)
    runs[("mlp_p64", "8", 2, 4)]["rows"]["test"] += 1
    with pytest.raises(ValueError, match="fold 2"):
        ps.summarise(runs, plan=PAIR_PLAN)


def test_default_plan_fold_0_pilot_and_fold_1_to_4_pair(tmp_path):
    assert ps.FOLD_PLAN[0] == ps.MODELS and all(ps.FOLD_PLAN[f] == ("vqc", "mlp_p64") for f in (1, 2, 3, 4))
    runs = {}
    for s in range(3):
        for e, f1 in (("inf", 0.50 + 0.01 * s), ("8", 0.45 + 0.01 * s), ("1", 0.30)):
            runs[("mlp_p64", e, 0, s)] = make_run("mlp_p64", e, 0, s, f1)
    out = ps.summarise(runs, seeds=range(3))
    row = next(r for r in out["rows"] if r["model"] == "mlp_p64" and r["epsilon"] == "8")
    assert row["fold"] == 0 and row["lost_c8_macro_f1"]["mean"] == pytest.approx(0.05)
    assert row["lost_c8_macro_f1"]["seeds"] == [0, 1, 2]
    one = next(r for r in out["rows"] if r["model"] == "mlp_p64" and r["epsilon"] == "1")
    assert one["lost_c8_macro_f1"]["mean"] == pytest.approx(0.21)
    assert "mlp_p64 eps 4 fold 0 seed 0" in out["missing"] and "vqc eps inf fold 0 seed 2" in out["missing"]
    assert "vqc eps 8 fold 4 seed 1" in out["missing"] and "rff eps 8 fold 4 seed 1" not in out["missing"]
    md = ps.markdown(out)
    assert "`mlp_p64` | 59" in md and "## Folds 0–4" not in md                # no five-fold table before fold 1 runs
    assert len(ps.figures(out, tmp_path)) == 2
