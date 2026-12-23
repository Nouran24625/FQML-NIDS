"""scripts/data/feature_stability.py (DATA-9 draft): shift measures and one-feature models on toy data."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "feature_stability", Path(__file__).resolve().parents[1] / "scripts/data/feature_stability.py")
fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fs)


def test_ks_and_median_shift():
    a = np.arange(100.0)
    assert fs.ks_statistic(a, a) == 0.0
    assert fs.ks_statistic(a, a + 1000) == 1.0
    assert fs.median_shift(a, a) == 0.0
    assert fs.median_shift(a, a + 50) > 0.9                      # about 50 / IQR(49.5)
    assert fs.median_shift(np.ones(5), np.ones(5)) == 0.0


def test_stable_feature_vs_scaled_feature():
    rng = np.random.default_rng(0)
    fam = np.array(["Benign", "DDoS"] * 400)
    base = np.where(fam == "Benign", 0.0, 10.0)
    xa = np.column_stack([base + rng.normal(0, 1, 800), base + rng.normal(0, 1, 800)])
    xb = np.column_stack([base + rng.normal(0, 1, 800), 100 + base * 10 + rng.normal(0, 1, 800)])  # 2nd rescaled
    ta, tb = np.where(fam == "Benign", "BenignTraffic", "DDoS-SYN_Flood"), np.where(fam == "Benign", "Benign", "TCP_IP-DDoS-SYN")
    res = fs.stability_table(xa, ta, fam, xb, tb, fam, ["same", "scaled"],
                             pairs={"Benign": "BenignTraffic", "TCP_IP-DDoS-SYN": "DDoS-SYN_Flood"})
    assert res["same"]["model"]["drop"] < 0.05
    assert res["scaled"]["model"]["drop"] > 0.3                  # works inside, collapses across
    assert res["scaled"]["shift"]["Benign"]["ks"] == 1.0
    assert res["same"]["shift"]["Benign"]["ks"] < 0.2
    assert res["same"]["incomplete"] is False and res["same"]["pairs_measured"] == 2


def test_missing_pair_is_recorded_and_report_still_renders():
    rng = np.random.default_rng(1)
    fam = np.array(["Benign", "DDoS"] * 200)
    x = rng.normal(0, 1, (400, 1)) + np.where(fam == "Benign", 0.0, 5.0)[:, None]
    ta, tb = np.where(fam == "Benign", "BenignTraffic", "DDoS-SYN_Flood"), np.where(fam == "Benign", "Benign", "TCP_IP-DDoS-SYN")
    pairs = {"Benign": "BenignTraffic", "TCP_IP-DDoS-SYN": "DDoS-SYN_Flood", "ARP_Spoofing": "MITM-ArpSpoofing"}
    res = fs.stability_table(x, ta, fam, x, tb, fam, ["f"], pairs=pairs)
    assert fs.missing_pairs(res) == ["ARP_Spoofing"]
    assert res["f"]["incomplete"] is True and res["f"]["missing_pairs"] == ["ARP_Spoofing"]
    assert "_missing" not in res["f"]["shift"]
    assert (res["f"]["pairs_measured"], res["f"]["pairs_total"]) == (2, 3)
    assert "2/3 incomplete" in fs._md(res, {"per_type": 1, "seed": 0})
    assert "ARP_Spoofing" in fs._md(res, {"per_type": 1, "seed": 0})
    # no pair at all: the table must not crash
    none = fs.stability_table(x, ta, fam, x, tb, fam, ["f"], pairs={"ARP_Spoofing": "MITM-ArpSpoofing"})
    assert "n/a" in fs._md(none, {"per_type": 1, "seed": 0})
