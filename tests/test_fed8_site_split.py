"""FED-8: CICIoMT2024's one-fold site split (protocol S), the E0 runner on it, and the two-lab runner."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from fqml.data.folds import build_site_split, check_manifest, fold_rows, load_manifest, save_manifest
from fqml.exp import e0
from fqml.exp.results import read_json

ROOT = Path(__file__).resolve().parents[1]


# ---- the manifest ----------------------------------------------------------------------------------------------
def test_toy_site_split():
    m = build_site_split({"a": (0, 1000), "b": (1000, 1100)}, {"a": 200, "b": 20}, dataset="x", gap=100)
    f = m["folds"][0]
    # a: 200 test, 800 CIC train -> last 200 validation; smallest block 200 -> gap 20. b: 20 / 60 / 20 -> gap 2
    assert m["labels"]["a"]["gap"] == 20 and m["labels"]["b"]["gap"] == 2
    assert f["test"] == [[0, 200], [1000, 1020]] and f["val"] == [[800, 1000], [1080, 1100]]     # never trimmed
    assert f["train"] == [[220, 780], [1022, 1078]]                                              # both gaps from train


@pytest.mark.parametrize("change, msg", [
    (lambda m: m["folds"][0].__setitem__("val", []), "empty validation"),
    (lambda m: m["folds"][0]["test"][0].__setitem__(1, 190), "expected"),                # a trimmed test block
    (lambda m: m["folds"][0]["train"][0].__setitem__(1, 700), "expected"),               # rows lost before validation
    (lambda m: m["folds"][0]["train"][0].__setitem__(1, 790), "closer than the gap"),
    (lambda m: m["folds"][0]["val"].pop(1), "one range each"),                           # a type with no validation
])
def test_site_split_rule(change, msg):
    m = build_site_split({"a": (0, 1000), "b": (1000, 1100)}, {"a": 200, "b": 20}, dataset="x", gap=100)
    change(m)
    with pytest.raises(ValueError, match=msg):
        check_manifest(m)


def test_bad_arguments():
    with pytest.raises(ValueError, match="test_rows"):
        build_site_split({"a": (0, 100)}, {}, dataset="x")
    with pytest.raises(ValueError, match="empty test"):
        build_site_split({"a": (0, 100)}, {"a": 0}, dataset="x")


def test_committed_manifest_matches_the_cleaning_report():
    m = load_manifest(ROOT / "data/folds/ciciomt2024_S.json")
    r = json.loads((ROOT / "results/data_reports/ciciomt2024_clean_v1.json").read_text())
    test = fold_rows(m, 0, "test")
    assert m["n_rows"] == r["totals"]["rows_written"] and len(test) == r["totals"]["rows_per_cic_split"]["test"]
    for lab, d in r["per_label"].items():
        assert m["labels"][lab]["range"] == [d["row_start"], d["row_stop"]]
        n = ((test >= d["row_start"]) & (test < d["row_stop"])).sum()
        assert n == d["rows_per_cic_split"]["test"]
    ping = m["labels"]["Recon-Ping_Sweep"]                              # spec section 7.2's worked example
    assert ping["gap"] == 18 and [b - a for a, b in ping["blocks"]] == [186, 555, 185]


# ---- the runners on made-up data -------------------------------------------------------------------------------
FILES = [(f"{t}_{s}", n) for t in ("Benign", "TCP_IP-DDoS-UDP", "TCP_IP-DoS-ICMP", "Recon-Port_Scan", "ARP_Spoofing",
                                   "MQTT-Malformed_Data") for s, n in (("train", 120), ("test", 40))]


@pytest.fixture(scope="module")
def labs(tmp_path_factory):
    pytest.importorskip("torch")
    from fqml.data import clean_ciciomt2024_v1 as mt
    from fqml.data.clean_ciciot2023_v1 import ParquetSink
    from test_e0_runner import _build_world, _fit_settings
    from test_protocol_c import FEATS, write_mt_raw
    tmp = tmp_path_factory.mktemp("fed8")
    world = _build_world(tmp / "a", FEATS)
    pre_dir, _ = _fit_settings(world, "A", 0, e0.EXCLUDE, "")
    raw = write_mt_raw(tmp / "raw", files=FILES)
    path = tmp / "mt.parquet"
    sink = ParquetSink(path)
    report = mt.clean(mt.list_files(raw), sink, features=world["data"].report["features"], log=lambda m: None)
    sink.close()
    (tmp / "mt.json").write_text(json.dumps(report))
    ranges = mt.label_ranges(report)
    m = build_site_split(ranges, {t: report["per_label"][t]["rows_per_cic_split"]["test"] for t in ranges},
                         dataset="ciciomt2024", gap=10)
    save_manifest(m, world["folds"] / "ciciomt2024_S.json")
    return {"tmp": tmp, "world": world, "pre": pre_dir, "manifest": m, "report": report, "path": path,
            "data": e0.Data.load("ciciomt2024", path, tmp / "mt.json")}


def test_setting_and_preprocessing_leave_mqtt_out(labs):
    s = e0.Setting("vqc", protocol="S", dataset="ciciomt2024")
    assert s.run_id(0, 1) == "E0-ciciomt2024-vqc-c8.top8-S-f0-s1" and s.scored == e0.Setting("vqc")
    for bad in (dict(protocol="S"), dict(protocol="S", dataset="ciciomt2024", layers=2)):
        with pytest.raises(ValueError):
            e0.Setting("vqc", **bad)
    from fqml.data.preprocess import fit_fold, fitting_rows
    a, b = labs["data"].label_ranges["MQTT-Malformed_Data"]
    rows = fitting_rows(labs["manifest"], 0, labs["report"])
    assert len(rows) and not ((rows >= a) & (rows < b)).any()
    pre = fit_fold(labs["path"], labs["report"], labs["manifest"], 0, max_abs_rho=1.1)
    assert pre.protocol == "S" and set(pre.fit_rows) == {"Benign", "DDoS", "DoS", "Recon", "Spoofing"}


def test_e0_runner_under_protocol_s(labs):
    from fqml.data.preprocess import fit_fold, settings_path
    from test_e0_runner import QUICK
    pre = fit_fold(labs["path"], labs["report"], labs["manifest"], 0, max_abs_rho=1.1)
    pre.to_json(settings_path("ciciomt2024", "S", 0, labs["tmp"] / "pre_s"))
    out = labs["tmp"] / "e0"
    kw = dict(out_dir=out, folds_dir=labs["world"]["folds"], models_dir=out / "models", cache_dir=labs["tmp"] / "c",
              inputs_mode="data6", limits=QUICK, test_shots=0, chunk_rows=500, log=lambda m: None)
    s = e0.Setting("mlp_p64", protocol="S", dataset="ciciomt2024")
    with pytest.raises(SystemExit, match="protocol A tuning"):                      # no new tuning on the second lab
        e0.run(s, 0, 0, data=labs["data"], preprocess_dir=labs["tmp"] / "pre_s", **kw)
    for k in range(5):
        p = e0.tuning_path(out, s.scored, k)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"chosen": 0, "trials": [{"id": 0, "val_c8_macro_f1": 0.5, "settings": {"lr": 0.01}}]}))
    r = e0.run(s, 0, 0, data=labs["data"], preprocess_dir=labs["tmp"] / "pre_s", **kw)
    assert r["status"] == "done" and r["run_id"] == "E0-ciciomt2024-mlp_p64-c8.top8-S-f0-s0"
    assert r["rows"]["types_outside_families"] == ["MQTT-Malformed_Data"]
    assert r["test"]["rows"] == r["rows"]["test"] == 5 * 40
    assert "MQTT-Malformed_Data" not in r["test"]["per_type"]["types"]
    assert set(r["rows"]["families_absent_from_training"]) == {"Web", "BruteForce", "Mirai"}


def test_two_labs(labs):
    from experiments import fed8_two_labs as f8
    out = labs["tmp"] / "fed8"
    kw = dict(datas=[labs["world"]["data"], labs["data"]], out_dir=out, e0_dir=labs["tmp"] / "none",
              folds_dir=labs["world"]["folds"], cache_dir=labs["tmp"] / "c8", preprocess_dir=labs["pre"], rounds=2,
              local_steps=3, chunk_rows=500, log=lambda m: None)
    res = f8.run("mlp_p64", 0, **kw)
    assert set(res) == {(i, a) for i in (0, 1) for a in f8.ARMS} and len(list((out / "runs").glob("*.json"))) == 10
    fed = res[(1, "fedavg")]
    assert fed["run_id"] == "E0-ciciomt2024-mlp_p64-c8.top8.twolabs.fedavg-S-f0-s0" and fed["equivalence"]["equal"]
    assert res[(1, "local")]["setting"]["trained_on"] == ["ciciomt2024"] == res[(0, "other")]["setting"]["trained_on"]
    assert res[(1, "other")]["setting"]["trained_on"] == ["ciciot2023"]
    assert res[(0, "fedavg")]["inputs"]["names"] == fed["inputs"]["names"]
    assert all("DATA-9" in r["preliminary"] for r in res.values())
    assert fed["rows"]["test"] == 5 * 40 and "no_twin" in fed["test"]
    assert set(fed["test"]["all"]["c8"]["skipped"]) == {"Web", "BruteForce", "Mirai"}
    # each lab calibrates its own alarms: the same model has two sets of thresholds
    assert res[(0, "fedavg")]["thresholds"] != fed["thresholds"]
    assert f8.run("mlp_p64", 0, **kw)[(1, "fedavg")]["finished"] == fed["finished"]
    assert read_json(out / "runs" / f"{fed['run_id']}.json")["status"] == "done"


def test_twin_counts():
    spec = importlib.util.spec_from_file_location("sst", ROOT / "scripts/data/site_split_twins.py")
    sst = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sst)
    m = build_site_split({"a": (0, 100), "b": (100, 200)}, {"a": 20, "b": 20}, dataset="x")
    keys = np.arange(200)
    keys[0], keys[1], keys[199] = 50, 130, 50              # test rows equal to a's and b's training, val row of b to a's
    r = sst.counts(keys, m, {"a": (0, 100), "b": (100, 200)})
    assert r["a"] == {"test_rows": 20, "test_twins": 2, "val_rows": 20, "val_twins": 0}
    assert r["b"]["val_twins"] == 1 and r["all"]["test_twins"] == 2 and r["all"]["val_twins"] == 1
