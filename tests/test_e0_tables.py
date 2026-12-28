"""EVAL-4: every E0 table and chart from the run log (fqml/eval/e0_tables.py, scripts/make_e0_tables.py)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fqml.eval import e0_tables, stats
from fqml.exp.results import TYPE_FIELDS, TYPE_PREFIX, flatten

ROOT = Path(__file__).resolve().parents[1]
BASE = {"vqc": 0.55, "vqc_lin": 0.57, "vqc_noent": 0.56, "rff": 0.52, "mlp_p64": 0.58, "mlp_p120": 0.62,
        "mlp_p128": 0.63, "mlp_p256": 0.65, "mlp_p512": 0.66, "mlp_p1000": 0.67, "mlp_p3000": 0.68,
        "xgb": 0.74, "rf": 0.72, "lr": 0.50, "mlp_large": 0.70}
PARAMS = {"vqc": 64, "vqc_lin": 120, "vqc_noent": 120, "rff": 4104, "mlp_p64": 59, "mlp_p120": 127,
          "mlp_p128": 127, "mlp_p256": 263, "mlp_p512": 518, "mlp_p1000": 994, "mlp_p3000": 3000,
          "mlp_large": 70664, "xgb": None, "rf": None, "lr": None}
FAMS = ("Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai")
TYPES = {"BenignTraffic": "Benign", "DDoS-ICMP_Flood": "DDoS", "DDoS-SYN_Flood": "DDoS", "DoS-UDP_Flood": "DoS",
         "Recon-PortScan": "Recon", "Recon-PingSweep": "Recon", "SqlInjection": "Web", "XSS": "Web",
         "DictionaryBruteForce": "BruteForce", "MITM-ArpSpoofing": "Spoofing", "Mirai-greeth_flood": "Mirai"}
TWIN_SHARE = {"A": (0.67, 0.70, 0.73, 0.69, 0.71), "B": (0.40, 0.42, 0.45, 0.41, 0.43)}
NO_TWIN_DROP = {"rff": -0.02}           # rff gains on no-twin rows, so vqc vs rff changes sign there (table 10b)


def type_columns(v):
    """Per-type log columns as fqml.exp.results.flatten writes them; detection falls with the type's position."""
    out = {}
    for j, (label, fam) in enumerate(TYPES.items()):
        det = min(1.0, v + 0.3 - 0.04 * j)
        entry = {"rows": 1000 * (j + 1), "family": fam, "is_attack": fam != "Benign", "family_recall": v - 0.01 * j,
                 "most_confused_with": "DoS" if fam == "DDoS" else "Benign", "share_to_it": 0.1,
                 "detection_fpr_1pct": det, "detection_fpr_0.1pct": det - 0.1}
        out.update({f"{TYPE_PREFIX}{label}:{k}": entry[k] for k in TYPE_FIELDS})
    return out


def rows_for(model, variant, protocol, folds=range(5), seeds=range(3), shift=0.0):
    rng = np.random.default_rng(abs(hash((model, variant, protocol))) % 2**32)
    out = []
    for f in folds:
        for s in seeds:
            v = BASE[model] + shift + 0.01 * f + 0.003 * rng.normal()
            r = {"run_id": f"E0-ciciot2023-{model}-{variant}-{protocol}-f{f}-s{s}", "experiment": 0,
                 "dataset": "ciciot2023", "model": model, "variant": variant, "protocol": protocol, "fold": f,
                 "seed": s, "n_params": PARAMS[model], "train_rows": 150_000, "train_pool_rows": 28_060_000,
                 "test_rows": 9_350_000, "val_c8_macro_f1": v + 0.02,
                 "all_c8_macro_f1": v, "all_c7m_macro_f1": v + 0.03,
                 "all_recall_fpr_1pct": v + 0.1, "all_recall_fpr_0.1pct": v, "all_roc_auc": 0.9 + v / 10,
                 "mean_detection_fpr_1pct": v + 0.05, "no_twin_c8_macro_f1": v - 0.05,
                 "no_twin_c7m_macro_f1": v - 0.02, "no_conflict_c8_macro_f1": v + 0.01,
                 "no_conflict_c7m_macro_f1": v + 0.04, "all_default_f1": 0.99,
                 "test_twin_share": TWIN_SHARE[protocol][f], **type_columns(v),
                 **{f"all_f1_{fam}": v - 0.05 + 0.02 * i for i, fam in enumerate(FAMS)}}
            r["no_twin_c8_macro_f1"] = v - NO_TWIN_DROP.get(model, 0.05)
            if protocol == "B":
                r.update({"unseen_detected_fpr_1pct": v - 0.1, "unseen_family_correct": 0.6,
                          "unseen_family_correct_c7m": 0.95})
            if model in stats.VQCS:
                r.update({"shots_c8_macro_f1": v - 0.01, "shots_c7m_macro_f1": v + 0.02,
                          "shots_recall_fpr_1pct": v + 0.08})
            out.append(r)
    return out


def full_log():
    rows = []
    main = [*stats.VQCS, "rff", *stats.LADDER]
    for m in main:
        rows += rows_for(m, "c8.top8", "A")
    for m in (*stats.VQCS, "rff", "mlp_p64", "mlp_p120"):
        rows += rows_for(m, "c8.top8", "B", shift=-0.08)
    for m in ("xgb", "rf"):
        for variant, shift in (("c8.all", 0.0), ("c8.top8", -0.03), ("c8.all.n50k", 0.02)):
            rows += rows_for(m, variant, "A", shift=shift)
    for m in ("lr", "mlp_large"):
        rows += rows_for(m, "c8.all", "A")
    rows += rows_for("vqc", "c8.top8.L2", "A", seeds=[0], shift=-0.02)
    rows += rows_for("vqc", "c8.top8.L4", "A", seeds=[0], shift=0.01)
    rows += rows_for("vqc", "c8.top8.shots1024", "A", seeds=[0], shift=-0.01)
    rows += rows_for("mlp_p64", "c8.top8.n20k", "A", seeds=[0], shift=0.02)
    return pd.DataFrame(rows)


def test_full_log_gives_every_table_and_chart(tmp_path):
    path = tmp_path / "log.csv"
    full_log().to_csv(path, index=False)
    status = e0_tables.build(path, tmp_path / "out")
    assert all(v == "ok" for v in status.values()), status
    out = tmp_path / "out"
    for name in ("t1_primary_A.csv", "t2_primary_B.csv", "t3_models_A.csv", "t3_models_B.csv", "t4_sizes.csv",
                 "t5_gap.csv", "t6_side_checks.csv", "t7_shots.csv", "t9_per_type.csv", "t9_per_family.csv",
                 "t10_twins.csv", "t10b_comparisons_twins.csv", "t11_twin_share.csv"):
        assert (out / name).stat().st_size > 0, name
    for png in ("c1_score_vs_size.png", "c2_comparisons.png"):
        assert (out / png).read_bytes()[:4] == b"\x89PNG"
    t1 = pd.read_csv(out / "t1_primary_A.csv")
    assert len(t1) == 8                                         # the six + the extra vqc_lin vs mlp_p120 (c8, c7m)
    assert t1["role"].iloc[:6].eq("decides").all() and t1["p_adjusted"].iloc[6:].isna().all()
    md = (out / "E0_tables.md").read_text()
    assert "Generated by `scripts/make_e0_tables.py`" in md and "Not available" not in md
    assert "0.955 / 0.997" in md                                # the DATA-4 ceiling beside protocol A scores


def test_gap_and_side_checks_are_computed_from_the_log():
    log = full_log()
    gap = e0_tables.t_gap(log)
    row = gap[(gap["vqc"] == "vqc") & (gap["metric"] == "8-class macro-F1")].iloc[0]
    assert row["best_classical"] == "xgb c8.all.n50k"          # the best tree over models, features and N
    s = e0_tables.summarise(log, e0_tables.METRICS, "A").set_index(["model", "variant"])
    want = s.loc[("xgb", "c8.all.n50k"), "all_c8_macro_f1_mean"] - s.loc[("vqc", "c8.top8"), "all_c8_macro_f1_mean"]
    assert row["gap"] == pytest.approx(want, abs=1e-4)
    side = e0_tables.t_side_checks(log).set_index(["model", "side check"])
    assert set(side.index) == {("vqc", "L2"), ("vqc", "L4"), ("vqc", "shots1024"), ("mlp_p64", "n20k")}
    a = log[(log["protocol"] == "A") & (log["seed"] == 0)]
    l2 = a[(a["model"] == "vqc") & (a["variant"] == "c8.top8.L2")]["all_c8_macro_f1"].to_numpy()
    l3 = a[(a["model"] == "vqc") & (a["variant"] == "c8.top8")].sort_values("fold")["all_c8_macro_f1"].to_numpy()
    assert side.loc[("vqc", "L2"), "8-class macro-F1: diff"] == pytest.approx((l2 - l3).mean(), abs=1e-4)


def test_sensitivity_rows_only_in_table_8(tmp_path):
    """Protocol B sensitivity check (PREREG_E0 section 7): its runs never appear in table 3b, only in table 8."""
    sens = "c8.top8.noTotRate"
    log = pd.concat([full_log(), pd.DataFrame(sum((rows_for(m, sens, "B", shift=-0.05) for m in e0_tables.CORE),
                                                  []))], ignore_index=True)
    _, show = e0_tables.t_models(log, "B")
    assert set(show["variant"]) == {"c8.top8"} and set(e0_tables.CORE) <= set(show["model"])
    t8 = e0_tables.t_sensitivity_B(log).set_index("model")
    assert set(t8.index) == set(e0_tables.CORE) and (t8["folds"] == 5).all()
    col = "unseen types detected at 1% FPR"
    for m in e0_tables.CORE:
        b = log[(log["protocol"] == "B") & (log["model"] == m)]
        main = b[b["variant"] == "c8.top8"]["unseen_detected_fpr_1pct"].mean()
        other = b[b["variant"] == sens]["unseen_detected_fpr_1pct"].mean()
        assert t8.loc[m, f"{col}: main"] == pytest.approx(main, abs=1e-4)
        assert t8.loc[m, f"{col}: noTotRate"] == pytest.approx(other, abs=1e-4)
        assert t8.loc[m, f"{col}: diff"] == pytest.approx(other - main, abs=1e-4)
    path = tmp_path / "log.csv"
    log.to_csv(path, index=False)
    status = e0_tables.build(path, tmp_path / "out", tmp_path / "no_settings")
    assert status["t8"] == "ok" and status["t3B"] == "ok"
    assert sens not in set(pd.read_csv(tmp_path / "out" / "t3_models_B.csv")["variant"])
    # missing settings files are named, not shown as an empty list (Kareem, 28 Dec, on #73)
    section8 = (tmp_path / "out" / "E0_tables.md").read_text().split("## 8.")[1].split("## 9.")[0]
    assert all(f"ciciot2023_B_f{k}.noTotRate.json" in section8 for k in range(5)) and "files missing" in section8
    settings = tmp_path / "settings"
    settings.mkdir()
    for k in range(5):
        for suffix, top in (("", ["Rate", "AVG"]), (".noTotRate", ["AVG", "Tot size"])):
            (settings / f"ciciot2023_B_f{k}{suffix}.json").write_text(json.dumps({"top8": top}))
    e0_tables.build(path, tmp_path / "out2", settings)
    section8 = (tmp_path / "out2" / "E0_tables.md").read_text().split("## 8.")[1].split("## 9.")[0]
    assert "files missing" not in section8 and section8.count("AVG, Tot size") == 5


def test_partial_log_still_gives_what_it_can(tmp_path):
    log = full_log()
    first_pass = log[(log["fold"] == 0) & (log["seed"] == 0)]          # the E0 first pass: fold 0, seed 0
    path = tmp_path / "first_pass.csv"
    first_pass.to_csv(path, index=False)
    status = e0_tables.build(path, tmp_path / "out")
    assert status["t3A"] == "ok" and status["t7"] == "ok"
    assert "missing" in status["t1"] and status["t4"] != "ok"
    md = (tmp_path / "out" / "E0_tables.md").read_text()
    assert "Not available yet" in md and "E0-ciciot2023-vqc-c8.top8-A-f1-s0" in md


def test_the_script_runs_from_the_command_line(tmp_path):
    path = tmp_path / "log.csv"
    full_log().to_csv(path, index=False)
    out = subprocess.run([sys.executable, str(ROOT / "scripts/make_e0_tables.py"), "--log", str(path),
                          "--out", str(tmp_path / "cli")], capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "cli" / "E0_tables.md").is_file() and "t1   ok" in out.stdout


# ---- tables 9-11: per attack type, twins (E0 report tables 4 and 5, section 6) -----------------------------------
def _fold_mean(log, model, variant, col, protocol="A"):
    g = log[(log["protocol"] == protocol) & (log["model"] == model) & (log["variant"] == variant)]
    return float(g.groupby("fold")[col].mean().mean())


def test_per_type_columns_survive_the_log(tmp_path):
    """flatten writes test.per_type.types.<type> as type:<type>:<field>; the tables read them back from the CSV."""
    types = {"DDoS-ICMP_Flood": {"rows": 900, "family": "DDoS", "is_attack": True, "family_recall": 0.8,
                                 "most_confused_with": "DoS", "share_to_it": 0.15, "detection_fpr_1pct": 0.97,
                                 "detection_fpr_0.1pct": 0.9},
             "BenignTraffic": {"rows": 5000, "family": "Benign", "is_attack": False, "family_recall": 0.99,
                               "most_confused_with": None, "share_to_it": 0.0, "detection_fpr_1pct": 0.01,
                               "detection_fpr_0.1pct": float("nan")}}
    r = {"run_id": "E0-ciciot2023-vqc-c8.top8-A-f0-s0", "test": {"per_type": {"types": types}}}
    row = flatten(r)
    assert row["type:DDoS-ICMP_Flood:detection_fpr_1pct"] == 0.97 and row["type:BenignTraffic:is_attack"] is False
    path = tmp_path / "log.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    long = e0_tables.per_type_long(pd.read_csv(path)).set_index("type")
    assert long.loc["DDoS-ICMP_Flood", "rows"] == 900 and long.loc["DDoS-ICMP_Flood", "most_confused_with"] == "DoS"
    assert bool(long.loc["DDoS-ICMP_Flood", "is_attack"]) and not bool(long.loc["BenignTraffic", "is_attack"])
    assert np.isnan(long.loc["BenignTraffic", "detection_fpr_0.1pct"])


def test_per_type_and_per_family_tables():
    log = full_log()
    assert e0_tables.best_variant(log, "xgb") == "c8.all.n50k"          # highest validation 8-class macro-F1
    pt = e0_tables.t_per_type(log).set_index(["model", "variant", "type"])
    v = log[(log["protocol"] == "A") & (log["model"] == "vqc") & (log["variant"] == "c8.top8")]
    want = v.groupby("fold")["type:XSS:detection_fpr_1pct"].mean().mean()
    assert pt.loc[("vqc", "c8.top8", "XSS"), "detection_fpr_1pct_mean"] == pytest.approx(want)
    assert pt.loc[("vqc", "c8.top8", "XSS"), "test_rows"] == 8000 and pt.loc[("vqc", "c8.top8", "XSS"), "folds"] == 5
    fam, models = e0_tables.t_per_family(log)
    assert [m[0] for m in models] == ["vqc", "mlp_p64", "xgb (c8.all.n50k)"]
    fam = fam.set_index("family")
    assert list(fam.index) == list(FAMS)                                # report table 4 order, from the log
    assert fam.loc["DDoS", "vqc lowest type"] == "DDoS-SYN_Flood"      # the later type detects less
    assert fam.loc["DDoS", "xgb (c8.all.n50k) lowest type"] == "DDoS-SYN_Flood"
    assert fam.loc["DDoS", "vqc F1_mean"] == pytest.approx(_fold_mean(log, "vqc", "c8.top8", "all_f1_DDoS"))
    assert pd.isna(fam.loc["Benign", "vqc lowest type"])                # benign is not an attack type
    assert e0_tables.t_per_type(log, "B")["model"].isin(["vqc", "mlp_p64"]).any()


def test_best_xgboost_setting_is_chosen_on_validation_never_on_test():
    """The setting with the best TEST score must not be picked when another one is better on validation."""
    log = full_log()
    xgb = (log["model"] == "xgb") & (log["protocol"] == "A")
    log.loc[xgb & (log["variant"] == "c8.top8"), "val_c8_macro_f1"] = 0.99       # best on validation, worst on test
    test_mean = log[xgb].groupby("variant")["all_c8_macro_f1"].mean()
    assert test_mean.idxmax() == "c8.all.n50k" and test_mean.idxmin() == "c8.top8"
    assert e0_tables.best_variant(log, "xgb") == "c8.top8"
    assert [m[0] for m in e0_tables.t_per_family(log)[1]][-1] == "xgb (c8.top8)"
    assert e0_tables.t_twins(log)["model"].iloc[-1] == "xgb (c8.top8, best on validation)"
    assert e0_tables.best_variant(log, "xgb", "B") is None                        # no protocol B runs of XGBoost
    log.loc[xgb & (log["variant"] == "c8.all"), "val_c8_macro_f1"] = np.nan
    with pytest.raises(ValueError, match="never used instead"):
        e0_tables.best_variant(log, "xgb")


MQTT = [("MQTT-DDoS-Connect_Flood", 600_000, 0.5, 0.25), ("MQTT-Malformed_Data", 400_000, 0.1, 0.0)]


def protocol_c_rows(shift=-0.4):
    """Protocol C rows as flatten writes them: no training rows of their own, all_rows = shared families only."""
    rows = []
    for m in e0_tables.CORE:
        for r in rows_for(m, "c8.top8", "A", shift=shift):
            r.update({"run_id": r["run_id"].replace("ciciot2023", "ciciomt2024").replace("-A-", "-C-"),
                      "dataset": "ciciomt2024", "protocol": "C", "scored_run": r["run_id"], "train_rows": None,
                      "train_pool_rows": None, "test_rows": 9_000_000, "all_rows": 8_000_000, "test_twin_share": None,
                      "no_twin_c8_macro_f1": None, "no_twin_c7m_macro_f1": None, "all_fpr_reached_fpr_1pct": 0.3,
                      "all_fpr_reached_fpr_0.1pct": 0.12,
                      "outside_rows": 1_000_000, "outside_detected_fpr_1pct": 0.4,
                      "outside_detected_fpr_0.1pct": 0.2,
                      **{f"outside:{t}:{f}": v for t, n, hi, lo in MQTT for f, v in
                         (("rows", n), ("detection_fpr_1pct", hi + 0.01 * r["fold"]), ("detection_fpr_0.1pct", lo))}})
            rows.append(r)
    return rows


def test_protocol_c_uses_the_scored_runs_training_block(tmp_path):
    log = pd.concat([full_log(), pd.DataFrame(protocol_c_rows())], ignore_index=True)
    t = stats.e0_primary(log, "C")
    assert t["r"].to_numpy() == pytest.approx(8_000_000 / 28_060_000)      # shared-family rows / A training block
    assert t["role"].eq(stats.REPORTED).all()
    c = log[(log["protocol"] == "C") & log["model"].isin(["vqc", "mlp_p64"])]
    d = c.groupby(["model", "fold"])["all_c8_macro_f1"].mean()
    assert t.iloc[0]["mean"] == pytest.approx((d["vqc"] - d["mlp_p64"]).mean())
    path = tmp_path / "log.csv"
    log.to_csv(path, index=False)
    status = e0_tables.build(path, tmp_path / "out")
    assert all(v == "ok" for v in status.values()) and "t12" in status, status
    models = pd.read_csv(tmp_path / "out" / "t12_models_C.csv")
    assert set(models["model"]) == set(e0_tables.CORE) and (models["runs"] == 15).all()
    assert models["all_fpr_reached_fpr_1pct_mean"].eq(0.3).all()
    assert models["all_fpr_reached_fpr_0.1pct_mean"].eq(0.12).all()
    vqc = models.set_index("model").loc["vqc"]                             # recall at each threshold, not mixed up
    for col in ("all_recall_fpr_1pct", "all_recall_fpr_0.1pct"):
        want = c[c["model"] == "vqc"].groupby("fold")[col].mean().mean()
        assert vqc[f"{col}_mean"] == pytest.approx(want, abs=1e-5)
    text = (tmp_path / "out" / "E0_tables.md").read_text()
    assert "false-alarm rate the 0.1% threshold reaches on CICIoMT2024" in text
    assert "Every fold scores the same CICIoMT2024 rows" in text and "is left out of this table" not in text
    assert models["outside_detected_fpr_0.1pct_mean"].eq(0.2).all()       # MQTT overall at both thresholds
    mqtt = pd.read_csv(tmp_path / "out" / "t12_mqtt_C.csv")                # and per MQTT type (DATA-8b section 7.1)
    assert len(mqtt) == 2 * len(e0_tables.CORE)
    one = mqtt[(mqtt["model"] == "vqc") & (mqtt["MQTT type"] == "MQTT-DDoS-Connect_Flood")].iloc[0]
    assert one["rows"] == 600_000 and one["detected, 1% threshold"].startswith("0.52")
    assert one["detected, 0.1% threshold"].startswith("0.25")
    old = tmp_path / "old_log.csv"                                         # a log built before these columns
    log.drop(columns=[c for c in log.columns if c.startswith("outside:")]).to_csv(old, index=False)
    assert e0_tables.build(old, tmp_path / "old")["t12"] == "ok"
    assert "rebuild it from the result files" in (tmp_path / "old" / "E0_tables.md").read_text().split("## 12.")[1]
    t1 = pd.read_csv(tmp_path / "out" / "t12_report_table1.csv")
    assert len(t1) == 8 and {f"{p}: difference [95% CI]" for p in "ABC"} <= set(t1.columns)
    a = pd.read_csv(tmp_path / "out" / "t1_primary_A.csv")                 # adding C changes nothing under A
    pd.testing.assert_frame_equal(a, e0_tables.t_primary(full_log(), "A")[1].round(4), check_dtype=False)
    with pytest.raises(ValueError, match="missing"):                       # C runs without their protocol A runs
        stats.e0_primary(log[log["protocol"] == "C"], "C")


def test_report_table1_names_a_protocol_it_leaves_out(tmp_path):
    """An unfinished protocol must not look like a finished table: section 12 names it and says what is missing."""
    log = pd.concat([full_log(), pd.DataFrame(protocol_c_rows())], ignore_index=True)
    b_part = log[~((log["protocol"] == "B") & (log["model"] == "rff") & (log["fold"] == 4))]
    table, left_out = e0_tables.t_report_table1(b_part)
    assert list(left_out) == ["B"] and "rff" in left_out["B"]
    assert not any(c.startswith("B:") for c in table) and any(c.startswith("C:") for c in table)
    path = tmp_path / "log.csv"
    b_part.to_csv(path, index=False)
    assert e0_tables.build(path, tmp_path / "out")["t12"] == "ok"
    text = (tmp_path / "out" / "E0_tables.md").read_text()
    assert f"**Protocol B is left out of this table:** {left_out['B']}" in text
    c_part = log[~((log["protocol"] == "C") & (log["model"] == "rff") & (log["fold"] == 4))]
    table, left_out = e0_tables.t_report_table1(c_part)
    assert list(left_out) == ["C"] and not any(c.startswith("C:") for c in table)
    c_part.to_csv(path, index=False)                                       # C itself unfinished: no section 12 tables
    assert "rff" in e0_tables.build(path, tmp_path / "out2")["t12"]
    assert "Not available yet" in (tmp_path / "out2" / "E0_tables.md").read_text().split("## 12.")[1]


def test_protocol_c_result_in_the_log():
    """What flatten keeps of a protocol C result (fqml.exp.e0.run_c): the scored run, the shared-family rows its class
    scores count, and MQTT's detection; no training rows of its own."""
    r = {"run_id": "E0-ciciomt2024-vqc-c8.top8-C-f2-s1", "rows": {"test": 90, "test_shared_families": 70},
         "scored_run": {"run_id": "E0-ciciot2023-vqc-c8.top8-A-f2-s1"}, "test": {"all": {"rows": 70}},
         "outside_families": {"rows": 20, "detected_fpr_1pct": 0.4, "mean_detected_fpr_1pct": 0.3,
                              "per_type": {"MQTT-Malformed_Data": {"rows": 20, "detection_fpr_1pct": 0.4,
                                                                   "detection_fpr_0.1pct": 0.1}}}}
    row = flatten(r)
    assert (row["all_rows"], row["test_rows"], row["train_pool_rows"]) == (70, 90, None)
    assert row["scored_run"] == "E0-ciciot2023-vqc-c8.top8-A-f2-s1"
    assert row["outside_rows"] == 20 == row["outside:MQTT-Malformed_Data:rows"]
    assert row["outside:MQTT-Malformed_Data:detection_fpr_0.1pct"] == 0.1
    assert not any(k.startswith("type:MQTT") for k in row)                 # never mixed with the scored types
    assert (row["outside_detected_fpr_1pct"], row["outside_mean_detected_fpr_1pct"]) == (0.4, 0.3)
    a = flatten({"run_id": "E0-ciciot2023-vqc-c8.top8-A-f0-s0", "rows": {"train_pool": 5}})
    assert a["scored_run"] is None and a["outside_rows"] is None and a["train_pool_rows"] == 5


def test_mqtt_fields_are_the_ones_the_metrics_write():
    """The log reads the field names metrics.per_type gives a type, not names of its own."""
    from fqml.eval.metrics import per_type
    entry = per_type(np.arange(4), np.ones(4, int), np.array([0, 1, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9]),
                     {"MQTT-Malformed_Data": (0, 4)}, {"fpr_1pct": 0.3, "fpr_0.1pct": 0.8})["types"]
    row = flatten({"run_id": "E0-ciciomt2024-vqc-c8.top8-C-f2-s1", "outside_families": {"rows": 4, "per_type": entry}})
    got = [row[f"outside:MQTT-Malformed_Data:{f}"] for f in ("rows", "detection_fpr_1pct", "detection_fpr_0.1pct")]
    assert got == [4, 0.75, 0.25]


def test_no_protocol_c_section_without_its_runs(tmp_path):
    path = tmp_path / "log.csv"
    full_log().to_csv(path, index=False)
    assert "t12" not in e0_tables.build(path, tmp_path / "out")
    assert not (tmp_path / "out" / "t12_primary_C.csv").exists()


def test_twin_tables():
    log = full_log()
    t = e0_tables.t_twins(log).set_index("model")
    assert list(t.index) == [*e0_tables.CORE, "xgb (c8.all.n50k, best on validation)"]
    for col in ("all_c8_macro_f1", "no_twin_c8_macro_f1", "no_conflict_c7m_macro_f1"):
        sub, task = col.rsplit("_", 3)[0], col.split("_")[-3]
        assert t.loc["vqc", f"{task}_{sub}_mean"] == pytest.approx(_fold_mean(log, "vqc", "c8.top8", col))
    c = e0_tables.t_comparisons_by_subset(log).set_index("comparison")
    assert len(c) == 6
    a = log[(log["protocol"] == "A") & (log["variant"] == "c8.top8")]
    diff = (a[a["model"] == "vqc"].groupby("fold")["no_twin_c8_macro_f1"].mean()
            - a[a["model"] == "rff"].groupby("fold")["no_twin_c8_macro_f1"].mean()).mean()
    assert c.loc["vqc vs rff (c8)", "no twin"] == pytest.approx(diff, abs=1e-4)
    assert c.loc["vqc vs rff (c8)", "all test rows"] > 0 > c.loc["vqc vs rff (c8)", "no twin"]
    assert c.loc["vqc vs rff (c8)", "same sign as all rows"] == "NO"
    assert c.loc["vqc vs mlp_p64 (c8)", "same sign as all rows"] == "yes"


def test_twin_share_per_fold_and_disagreement():
    log = full_log()
    t = e0_tables.t_twin_share(log).set_index(["protocol", "fold"])
    for protocol, shares in TWIN_SHARE.items():
        for f, share in enumerate(shares):
            assert t.loc[(protocol, f), "twin share"] == pytest.approx(share)
            assert t.loc[(protocol, f), "spread over runs"] == 0
    md = e0_tables._twin_share_md(t.reset_index())
    assert "Protocol A: 67.0%–73.0%" in md and "Check" not in md
    log.loc[log.index[0], "test_twin_share"] = 0.5                     # one run of A fold 0 disagrees
    md = e0_tables._twin_share_md(e0_tables.t_twin_share(log))
    assert "**Check:**" in md and "A fold 0" in md


def test_log_without_per_type_columns(tmp_path):
    """A log built before 10 Dec: tables 9 say to rebuild it; every other table is still made."""
    log = full_log()
    log = log[[c for c in log.columns if not c.startswith(TYPE_PREFIX)]]
    path = tmp_path / "old.csv"
    log.to_csv(path, index=False)
    status = e0_tables.build(path, tmp_path / "out")
    assert "rebuild" in status["t9"]
    assert all(v == "ok" for k, v in status.items() if k != "t9"), status
