"""E0 statistics (EVAL-2): the tests of docs/specs/EVAL-2_stats.md section 3, plus the two E0 tables."""
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from fqml.eval.stats import (LADDER, PAIRS, REPORTED, classical_equivalent_size, e0_primary, e0_sizes,
                             fold_scores, holm, main, outcome, paired_test)

FOLDS = range(5)
BASE = {"vqc": 0.55, "mlp_p64": 0.58, "rff": 0.52, "vqc_lin": 0.57, "vqc_noent": 0.56, "mlp_p120": 0.62,
        "mlp_p128": 0.63, "mlp_p256": 0.65, "mlp_p512": 0.66, "mlp_p1000": 0.67, "mlp_p3000": 0.68}


def series(values):
    return pd.Series(values, index=list(range(len(values))), dtype=float)


def counts(n_train, n_test, k=5):
    return series([n_train] * k), series([n_test] * k)


# ---- 1. the correction ---------------------------------------------------------------------------------
def test_correction():
    a = series([0.61, 0.58, 0.63, 0.60, 0.62])
    b = series([0.57, 0.56, 0.60, 0.59, 0.58])
    plain = paired_test(a, b, *counts(100, 0))                 # n_test / n_train = 0: the ordinary paired t-test
    ref = sps.ttest_rel(a, b)
    assert plain["t"] == pytest.approx(ref.statistic) and plain["p"] == pytest.approx(ref.pvalue)
    corrected = paired_test(a, b, *counts(300, 100))           # r = 1/3
    assert corrected["se"] / plain["se"] == pytest.approx(math.sqrt((1 / 5 + 1 / 3) / (1 / 5)))
    assert corrected["p"] > plain["p"] and corrected["mean"] == plain["mean"]


# ---- 2. known values ------------------------------------------------------------------------------------
def test_known_values():
    d = [0.02, 0.03, 0.01, 0.025, 0.015]
    r = paired_test(series(d), series([0.0] * 5), *counts(3, 1))
    # mean 0.02; sd^2 = 2.5e-4 / 4 = 6.25e-5; se = sqrt((1/5 + 1/3) * 6.25e-5) = 0.0057735; t = 2 sqrt(3)
    assert r["mean"] == pytest.approx(0.02) and r["sd"] == pytest.approx(math.sqrt(6.25e-5))
    assert r["se"] == pytest.approx(math.sqrt(8 / 15 * 6.25e-5))
    assert r["t"] == pytest.approx(2 * math.sqrt(3)) and r["df"] == 4
    assert r["p"] == pytest.approx(0.0257214207, rel=1e-6)
    q = sps.t.ppf(0.975, 4)
    assert r["ci95"] == pytest.approx((0.02 - q * r["se"], 0.02 + q * r["se"]))
    qb = sps.t.ppf(1 - 0.05 / 6 / 2, 4)
    assert r["ci_bonf"] == pytest.approx((0.02 - qb * r["se"], 0.02 + qb * r["se"]))
    assert r["d"] == pytest.approx(d) and r["r"] == pytest.approx(1 / 3)


def test_needs_five_folds_and_equal_differences():
    with pytest.raises(ValueError):
        paired_test(series([0.1, 0.2, 0.3, 0.4]), series([0.0] * 4), *counts(3, 1, 4))
    same = paired_test(series([0.5] * 5), series([0.4] * 5), *counts(3, 1))
    assert same["p"] == 0.0 and same["t"] == math.inf
    none = paired_test(series([0.5] * 5), series([0.5] * 5), *counts(3, 1))
    assert none["p"] == 1.0


# ---- 3. Holm --------------------------------------------------------------------------------------------
def test_holm_hand_worked():
    p = {"a": 0.001, "b": 0.01, "c": 0.02, "d": 0.03, "e": 0.04, "f": 0.5}
    h = holm(p)
    # sorted: 6 x 0.001, 5 x 0.01, 4 x 0.02, 3 x 0.03, 2 x 0.04 (kept at the running max), 1 x 0.5
    expected = {"a": 0.006, "b": 0.05, "c": 0.08, "d": 0.09, "e": 0.09, "f": 0.5}
    for k, v in expected.items():
        assert h[k]["p_adjusted"] == pytest.approx(v) and h[k]["p"] == p[k]
    assert [k for k in h if h[k]["reject"]] == ["a"]           # 0.05 is not < 0.05 (PREREG: "adjusted p < 0.05")
    adj = [h[k]["p_adjusted"] for k in sorted(p, key=p.get)]
    assert adj == sorted(adj) and max(adj) <= 1


def test_holm_one_small_five_large():
    h = holm({"x": 0.05 / 6 * 0.9, **{f"y{i}": 0.5 for i in range(5)}})
    assert h["x"]["reject"] and not any(h[f"y{i}"]["reject"] for i in range(5))
    assert all(h[f"y{i}"]["p_adjusted"] == 1.0 for i in range(5))
    with pytest.raises(ValueError):
        holm({"bad": float("nan")})


# ---- 4. outcomes ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("d,expected", [
    ([0.05, 0.06, 0.055, 0.052, 0.058], "wins"),
    ([-0.05, -0.06, -0.055, -0.052, -0.058], "loses"),
    ([0.05, -0.04, 0.03, -0.06, 0.01], "no detectable difference"),
    ([0.004, 0.0041, 0.0039, 0.0040, 0.00405], "wins (negligible)"),
])
def test_outcomes(d, expected):
    t = paired_test(series(d), series([0.0] * 5), *counts(1000, 10))
    adj = holm({"one": t["p"]})["one"]
    assert outcome(t, adj) == expected


# ---- 5. classical-equivalent size -----------------------------------------------------------------------
def ladder_of(scores_by_params, k=1):
    return {p: series([s] * k) for p, s in scores_by_params.items()}


def test_classical_equivalent_size():
    ladder = ladder_of({64: 0.50, 128: 0.60, 256: 0.70})
    assert classical_equivalent_size(ladder, series([0.60]))["median"]["value"] == pytest.approx(128)
    assert classical_equivalent_size(ladder, series([0.65]))["median"]["value"] == pytest.approx(math.sqrt(128 * 256))
    below = classical_equivalent_size(ladder, series([0.45]))
    assert below["median"] == {"value": None, "label": "< 64"}
    assert classical_equivalent_size(ladder, series([0.75]))["median"]["label"] == "> 256"
    # a non-monotone ladder is smoothed first: 128 and 256 become 0.60 each, so 0.60 is first reached at 128
    bumpy = ladder_of({64: 0.50, 128: 0.62, 256: 0.58, 512: 0.70})
    res = classical_equivalent_size(bumpy, series([0.60]))
    assert res["per_fold"][0]["curve"] == pytest.approx([0.50, 0.60, 0.60, 0.70])
    assert res["median"]["value"] == pytest.approx(128)


def test_size_median_and_range_over_folds():
    ladder = ladder_of({64: 0.50, 128: 0.60, 256: 0.70}, k=5)
    res = classical_equivalent_size(ladder, series([0.45, 0.55, 0.60, 0.65, 0.75]))
    assert [e["label"] for e in res["per_fold"]] == ["< 64", "91", "128", "181", "> 256"]
    assert res["median"]["value"] == pytest.approx(128)
    assert res["min"]["label"] == "< 64" and res["max"]["label"] == "> 256"
    named = classical_equivalent_size(ladder, series([0.45, 0.55, 0.60, 0.65, 0.75]), {64.0: "mlp_p64"})
    assert named["per_fold"][0]["label"] == named["min"]["label"] == "below mlp_p64 (64 parameters)"
    assert named["median"]["value"] == pytest.approx(128) and named["max"]["label"] == "> 256"


# ---- 6. missing data ------------------------------------------------------------------------------------
def make_log(models=None, protocol="A", drop=(), nan=(), seed_noise=0.0, score=None):
    """A run log in the results-log format: every model x fold x seed, with made-up scores."""
    models = models or sorted({m for pair in PAIRS for m in pair} | set(LADDER))
    rng = np.random.default_rng(0)
    base = BASE
    params = {"vqc": 64, "vqc_lin": 120, "vqc_noent": 120, "rff": 4104, "mlp_p64": 59, "mlp_p120": 127,
              "mlp_p128": 127, "mlp_p256": 263, "mlp_p512": 518, "mlp_p1000": 994, "mlp_p3000": 3000}
    rows = []
    for m in models:
        for f in range(5):
            for s in range(3):
                rid = f"E0-ciciot2023-{m}-c8.top8-{protocol}-f{f}-s{s}"
                if rid in drop:
                    continue
                v = (score or base)[m] + 0.01 * f + seed_noise * rng.normal()
                rows.append({"run_id": rid, "experiment": 0, "dataset": "ciciot2023", "model": m,
                             "variant": "c8.top8", "protocol": protocol, "fold": f, "seed": s,
                             "all_c8_macro_f1": np.nan if rid in nan else v, "all_c7m_macro_f1": v + 0.03,
                             "train_rows": 150_000, "train_pool_rows": 28_060_000,
                             "test_rows": 9_350_000 if protocol == "A" else 2_000_000,
                             "n_params": params[m]})
    return pd.DataFrame(rows)


def test_missing_fold_or_seed_names_the_runs():
    log = make_log(drop={"E0-ciciot2023-vqc-c8.top8-A-f3-s2", "E0-ciciot2023-vqc-c8.top8-A-f4-s0"})
    with pytest.raises(ValueError, match="E0-ciciot2023-vqc-c8.top8-A-f3-s2.*E0-ciciot2023-vqc-c8.top8-A-f4-s0"):
        fold_scores(log, "vqc", "all_c8_macro_f1", "A")
    with pytest.raises(ValueError, match="NaN"):
        fold_scores(make_log(nan={"E0-ciciot2023-rff-c8.top8-A-f0-s1"}), "rff", "all_c8_macro_f1", "A")
    two = pd.concat([make_log(["vqc"]), make_log(["vqc"]).assign(variant="c8.top8.L2")])
    with pytest.raises(ValueError, match="variant"):
        fold_scores(two, "vqc", "all_c8_macro_f1", "A")
    assert len(fold_scores(two, "vqc", "all_c8_macro_f1", "A", variant="c8.top8")) == 5


def test_fold_scores_average_seeds():
    log = make_log(["vqc"], seed_noise=0.01)
    got = fold_scores(log, "vqc", "all_c8_macro_f1", "A")
    want = log.groupby("fold")["all_c8_macro_f1"].mean()
    assert list(got.index) == list(FOLDS) and np.allclose(got.to_numpy(), want.to_numpy())


# ---- the two E0 tables -----------------------------------------------------------------------------------
def test_e0_primary():
    log = make_log(seed_noise=0.005)
    table = e0_primary(log)
    assert len(table) == 6 and set(table["task"]) == {"c8", "c7m"} and (table["role"] == "decides").all()
    assert (table["p_adjusted"] >= table["p"] - 1e-12).all() and (table["p_adjusted"] <= 1).all()
    assert set(table["outcome"]) <= {"wins", "wins (negligible)", "loses", "no detectable difference"}
    row = table[table["comparison"] == "vqc vs mlp_p64 (c8)"].iloc[0]
    a = fold_scores(log, "vqc", "all_c8_macro_f1", "A")
    b = fold_scores(log, "mlp_p64", "all_c8_macro_f1", "A")
    assert row["mean"] == pytest.approx(float((a - b).mean()))
    assert row["r"] == pytest.approx(9_350_000 / 28_060_000) and (table["n_train"] == "block").all()
    b_table = e0_primary(make_log(protocol="B"), "B")
    assert (b_table["role"] == REPORTED).all()
    sample = e0_primary(log, n_train="sample")                  # comparison only
    assert sample["r"].iloc[0] == pytest.approx(9_350_000 / 150_000)
    assert (sample["mean"] == table["mean"]).all() and (sample["se"] > table["se"]).all()
    with pytest.raises(ValueError):
        e0_primary(log, n_train="rows")


def test_default_n_train_is_the_training_block():
    """Spec test 7: with train_pool_rows three times test_rows, the r column is 1/3."""
    log = make_log().assign(train_pool_rows=3 * 9_350_000)
    assert e0_primary(log)["r"].to_numpy() == pytest.approx([1 / 3] * 6)


def test_sample_counts_could_never_decide():
    """Why the training block (PREREG section 7, 1 Dec): a model ahead by 0.02 on every fold (sd 0.004) wins with
    the block counts (r = 1/3) but shows no detectable difference with the sample counts (r = 62)."""
    d = series([0.02 + x for x in (-0.004, 0.004, 0.0, -0.003, 0.003)])
    zero = series([0.0] * 5)
    block = paired_test(d, zero, *counts(28_050_000, 9_350_000))
    sample = paired_test(d, zero, *counts(150_000, 9_350_000))
    assert block["p"] < 0.05 / 6 and outcome(block, holm({"x": block["p"]})["x"]) == "wins"
    assert sample["p"] > 0.5 and outcome(sample, holm({"x": sample["p"]})["x"]) == "no detectable difference"


def test_e0_sizes_uses_actual_parameter_counts():
    from fqml.models.sizes import matched_hidden, mlp_params
    real = {r: mlp_params(8, matched_hidden(8, 8, int(r[5:])), 8) for r in LADDER}
    assert real["mlp_p120"] == real["mlp_p128"] == 127         # the same network: one point of the curve
    table = e0_sizes(make_log())
    assert len(table) == 6 and set(table["model"]) == {"vqc", "vqc_lin", "vqc_noent"}
    assert table["ladder_params"].iloc[0] == [59, 127, 263, 518, 994, 3000]
    assert "mlp_p120 and mlp_p128" in table["note"].iloc[0]
    vqc = table[(table["model"] == "vqc") & (table["task"] == "c8")].iloc[0]
    below = "below mlp_p64 (59 parameters)"                     # PREREG_E0 section 7, wording row of 3 Dec
    assert vqc["median"] == below                               # vqc (0.55) is below the smallest rung (0.58)
    assert vqc["min"] == below
    lin = table[(table["model"] == "vqc_lin") & (table["task"] == "c8")].iloc[0]
    # fold 2: rungs 59 -> 0.60 and 127 -> mean(0.64, 0.65) = 0.645; vqc_lin 0.59 is below the first rung
    assert lin["per_fold"][2] == below
    assert lin["min"] == below
    mid = e0_sizes(make_log(score={**BASE, "vqc": 0.6025}))
    got = mid[(mid["model"] == "vqc") & (mid["task"] == "c8")].iloc[0]["per_fold"][0]
    assert got == f"{math.exp((math.log(59) + math.log(127)) / 2):.0f}"   # halfway from 0.58 to 0.625 in log


def test_command_line(tmp_path, capsys):
    path = tmp_path / "log.csv"
    make_log().to_csv(path, index=False)
    table = main(["--log", str(path)])
    out = capsys.readouterr().out
    assert len(table) == 6 and "vqc vs rff (c7m)" in out and "vqc_noent" in out
