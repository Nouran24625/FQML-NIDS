"""scripts/data/feature_stability.py (DATA-9): measures, limits and the whole path on toy data."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "feature_stability", Path(__file__).resolve().parents[1] / "scripts/data/feature_stability.py")
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)

LEVEL = {"Benign": 0.0, "DDoS": 10.0, "DoS": 20.0, "Recon": 30.0, "Spoofing": 40.0}
FAM = fs.family_of()


def toy(rng, change=lambda x, t: x, n=600):
    """{type: (n, 1) array}: every family has its own level; `change` alters the values of a type."""
    return {t: change(LEVEL[FAM[t]] + rng.normal(0, 1, (n, 1)), t) for t in fs.PAIRS}


def table(b, seed=0, a_fit=None):
    rng = np.random.default_rng(seed)
    a = toy(rng)
    return fs.stability_table(a, {t: (a[t][:300], a[t][300:]) for t in a}, b,
                              [(a_fit or toy(rng), toy(rng), toy(rng)) for _ in range(2)], ["f"])["f"]


def test_ks_and_median_shift():
    a = np.arange(100.0)
    assert fs.ks_statistic(a, a) == 0.0
    assert fs.ks_statistic(a, a + 1000) == 1.0
    assert fs.median_shift(a, a) == 0.0
    assert fs.median_shift(a, a + 50) > 0.9                      # about 50 / IQR(49.5)
    assert fs.median_shift(np.ones(5), np.ones(5)) == 0.0


def test_outside_share():
    ref = np.arange(10001.0)
    assert fs.outside_share(ref, ref) == pytest.approx(0.02, abs=1e-3)
    assert fs.outside_share(ref, ref + 20000) == 1.0
    assert fs.outside_share(np.ones(50), np.ones(50)) == 0.0     # constant feature: the limit itself is inside


def test_mean_recall_ignores_class_sizes():
    y = np.array(["a"] * 4 + ["b"] * 4)
    pred = np.array(["a", "a", "a", "b"] + ["b"] * 4)
    many = np.concatenate([y, np.repeat(y[4:], 50)]), np.concatenate([pred, np.repeat(pred[4:], 50)])
    assert fs.mean_recall(y, pred) == fs.mean_recall(*many) == 0.875


def test_family_map_matches_d16():
    assert len(FAM) == 13 and set(FAM.values()) == set(LEVEL)
    assert FAM["TCP_IP-DDoS-UDP"] == "DDoS" and FAM["TCP_IP-DoS-UDP"] == "DoS" and FAM["Recon-VulScan"] == "Recon"


def test_same_feature_passes():
    m = table(toy(np.random.default_rng(9)))
    assert m["result"] == "pass" and m["missed"] == []
    assert m["within"] > 0.95 and abs(m["drop"]) < 0.05 and m["type_ks"] < 0.15
    assert len(m["drop_per_fold"]) == 2


def test_rescaled_feature_fails():
    m = table(toy(np.random.default_rng(9), lambda x, t: 100 + 10 * x))
    assert m["result"] == "fail" and m["missed"] == ["type_ks", "benign_ks", "benign_out", "drop"]


def test_benign_shift_alone_is_caught():
    """12 of 13 types unchanged: the median misses it, the two benign limits do not."""
    m = table(toy(np.random.default_rng(9), lambda x, t: x + 3 * (t == "Benign")))
    assert m["type_ks"] < 0.15 and m["result"] == "fail"
    assert m["missed"] == ["benign_ks", "benign_out"] and m["worst_type"] == "Benign"


def test_benign_tail_alone_is_caught():
    """10% of the benign rows far away: a small KS, but five times the 2% expected outside."""
    def tail(x, t):
        x = x.copy()
        if t == "Benign":
            x[::10] += 5
        return x
    m = table(toy(np.random.default_rng(9), tail))
    assert m["benign_ks"] < 0.30 and "benign_out" in m["missed"]


def test_noise_feature_is_not_informative():
    rng = np.random.default_rng(3)

    def noise():
        return {t: rng.normal(0, 1, (600, 1)) for t in fs.PAIRS}
    a = noise()
    m = fs.stability_table(a, {t: (a[t][:300], a[t][300:]) for t in a}, noise(), [(noise(), noise(), noise())], ["f"])["f"]
    assert m["within"] < fs.MIN_WITHIN and m["result"] == "not informative"


def test_limits_are_inclusive_and_ks_sensitivity_is_reported():
    base = {"missing_types": [], "within": 0.6, "type_ks": 0.30, "benign_ks": 0.1 + 0.2, "benign_out": 0.05, "drop": 0.10}
    assert fs.verdict(base) == ("pass", [])
    assert fs.verdict({**base, "type_ks": 0.31}) == ("fail", ["type_ks"])
    assert fs.verdict({**base, "within": 0.2, "drop": 0.9}) == ("not informative", [])
    assert fs.verdict({**base, "within": 0.2, "benign_out": 0.5}) == ("fail", ["benign_out"])
    m = table(toy(np.random.default_rng(9)))
    assert m["result_at_ks"] == {"0.20": "pass", "0.40": "pass"}


def test_both_sides_are_scored_on_the_same_rows_per_type():
    rng = np.random.default_rng(0)
    b = toy(rng)
    b["Recon-Ping_Sweep"] = b["Recon-Ping_Sweep"][:50]
    s = fs.fold_sets(toy(rng), toy(rng), toy(rng), b)
    assert len(s["within"][0]) == len(s["across"][0]) == 12 * 600 + 50
    assert (s["within"][1] == s["across"][1]).all() and len(s["fit"][0]) == 13 * 600


def test_missing_type_is_undecided_and_report_renders():
    b = toy(np.random.default_rng(9))
    b["ARP_Spoofing"] = b["ARP_Spoofing"][:0]
    m = table(b)
    assert m["result"] == "undecided" and m["missing_types"] == ["ARP_Spoofing"]
    meta = {"approved": "#0", "limits": fs.LIMITS, "per_type": 1, "top8": {0: ["f"]}}
    assert "ARP_Spoofing" in fs._md({"f": m}, meta)
    assert "| f | pass |" in fs._md({"f": table(toy(np.random.default_rng(9)))}, meta)


def test_load_reads_the_right_rows(tmp_path):
    """Toy parquet files: every value is its own row_id, so a wrong row shows."""
    import pandas as pd

    from fqml.data.folds import build_time_blocked
    ranges_a = {s: (i * 1000, (i + 1) * 1000) for i, s in enumerate(["Other", *fs.PAIRS.values()])}
    ranges_b = {t: (i * 300, (i + 1) * 300) for i, t in enumerate(["MQTT", *fs.PAIRS])}

    def write(name, ranges):
        n = max(hi for _, hi in ranges.values())
        pd.DataFrame({"f": np.arange(n, dtype=np.float32)}).to_parquet(tmp_path / name, row_group_size=700)
        return {"per_label": {t: {"row_start": lo, "row_stop": hi} for t, (lo, hi) in ranges.items()}}
    ra, rb = write("a.parquet", ranges_a), write("b.parquet", ranges_b)
    man = build_time_blocked(ranges_a, dataset="ciciot2023", n_folds=5, gap=10)
    a_all, blocks, b_all, folds = fs.load(tmp_path / "a.parquet", tmp_path / "b.parquet", ra, rb, man, ["f"], 100)
    assert len(folds) == 5
    for t, s in fs.PAIRS.items():
        lo, hi = ranges_a[s]
        assert len(a_all[t]) == 100 and a_all[t].min() == lo and a_all[t].max() == hi - 1
        assert blocks[t][0].max() < lo + 200 and blocks[t][1].min() >= hi - 200
        assert ranges_b[t][0] <= b_all[t].min() and b_all[t].max() < ranges_b[t][1]
        for k, (fit, test, val) in enumerate(folds):
            assert test[t].min() >= lo + 200 * k and test[t].max() < lo + 200 * (k + 1)
            assert val[t].min() >= lo + 200 * ((k + 1) % 5) and val[t].max() < lo + 200 * ((k + 1) % 5 + 1)
            assert not set(fit[t].ravel()) & (set(test[t].ravel()) | set(val[t].ravel()))


def test_normal_difference_is_measured_inside_ciciot2023():
    same = table(toy(np.random.default_rng(9), lambda x, t: 100 + 10 * x))["normal"]     # CICIoMT2024 is not involved
    assert same["type_ks"] < 0.15 and same["benign_ks"] < 0.15 and same["drop"] < 0.05 and same["benign_out"] < 0.06
    rng = np.random.default_rng(1)
    a = toy(rng)
    m = fs.stability_table(a, {t: (a[t][:300], a[t][300:] + 5) for t in a}, toy(rng), [(toy(rng), toy(rng), toy(rng))],
                           ["f"])["f"]                            # the last block drifted
    assert m["normal"]["type_ks"] > 0.9 and m["normal"]["benign_out"] > 0.9 and m["result"] == "pass"


def test_two_lab_needs_all_inputs_to_pass():
    res = {"a": {"result": "pass"}, "b": {"result": "pass"}, "c": {"result": "not informative"}, "d": {"result": "fail"}}
    assert fs.two_lab(res, ["a", "b"]) == ("comparable", [])
    res["e"] = {"result": "undecided"}
    assert fs.two_lab(res, ["a", "c"]) == ("comparable", [])      # "not informative": limits 1 to 3 are met
    assert fs.two_lab(res, ["a", "c", "d", "e"]) == ("not comparable", ["d", "e"])
    shifted = {"missing_types": [], "within": 0.2, "type_ks": 0.5, "benign_ks": 0.1, "benign_out": 0.02, "drop": 0.0}
    assert fs.verdict(shifted)[0] == "fail"                       # so an uninformative feature that moved never counts


def test_refuses_to_run_without_approved_limits():
    with pytest.raises(SystemExit, match="approved"):
        fs.main([])
