"""FED-8: CICIoMT2024's one-fold site split (protocol S) and the two-lab runner."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from fqml.data.folds import build_site_split, check_manifest, fold_rows, load_manifest, save_manifest
from fqml.exp import e0
from fqml.exp.results import flatten, read_json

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


def test_mqtt_is_outside_the_families_and_the_e0_runner_refuses_s(labs):
    d = labs["data"]
    assert set(d.label_ranges) - set(d.family_ranges) == {"MQTT-Malformed_Data"}
    a, b = d.label_ranges["MQTT-Malformed_Data"]
    rows = d.family_rows(fold_rows(labs["manifest"], 0, "train"))
    assert len(rows) and not ((rows >= a) & (rows < b)).any()
    with pytest.raises(ValueError, match="protocol"):           # CICIoMT2024 alone is the two-lab run's `local` arm
        e0.Setting("vqc", protocol="S", dataset="ciciomt2024")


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
    for other in ({"rounds": 3}, {"local_steps": 4}, {"lr": 0.5}):          # same run ID, other settings: never reused
        with pytest.raises(SystemExit, match=f"other settings: {next(iter(other))} "):
            f8.run("mlp_p64", 0, **{**kw, **other})
    row = flatten(res[(1, "other")])                                        # a preliminary run says so in the log
    assert "DATA-9" in row["preliminary"] and row["trained_on"] == "ciciot2023"
    assert flatten(fed)["trained_on"] == "ciciot2023+ciciomt2024"
    assert read_json(out / "runs" / f"{fed['run_id']}.json")["status"] == "done"


def test_no_twin_follows_the_rows_each_model_was_trained_on(labs, monkeypatch):
    """Two test rows of lab 1 get a twin in lab 0's training block and one in its own, so swapped masks would show."""
    from experiments import fed8_two_labs as f8
    datas = [labs["world"]["data"], labs["data"]]
    folds = [load_manifest(labs["world"]["folds"] / f"{d.dataset}_{p}.json") for d, (_, p) in zip(datas, f8.LABS)]
    keys = {d.dataset: np.arange(d.n_rows, dtype=np.uint64) + 10**6 * i for i, d in enumerate(datas)}
    test = datas[1].family_rows(fold_rows(folds[1], 0, "test"))
    keys["ciciomt2024"][test[[0, 2]]] = keys["ciciot2023"][fold_rows(folds[0], 0, "train")[0]]
    keys["ciciomt2024"][test[1]] = keys["ciciomt2024"][datas[1].family_rows(fold_rows(folds[1], 0, "train"))[0]]
    (labs["tmp"] / "c_twins").mkdir()
    monkeypatch.setattr(e0, "row_keys", lambda d, *a, **k: keys[d.dataset])
    res = f8.run("mlp_p64", 0, datas=datas, out_dir=labs["tmp"] / "fed8_twins", e0_dir=labs["tmp"] / "none",
                 folds_dir=labs["world"]["folds"], cache_dir=labs["tmp"] / "c_twins", preprocess_dir=labs["pre"],
                 rounds=1, local_steps=1, chunk_rows=500, log=lambda m: None)
    twins = {a: round(res[(1, a)]["rows"]["test_twin_share"] * len(test)) for a in f8.ARMS}
    assert twins == {"fedavg": 3, "central": 3, "central_reset": 3, "local": 1, "other": 2}
    left = {a: res[(1, a)]["test"]["no_twin"]["rows"] for a in f8.ARMS}
    assert left == {a: len(test) - n for a, n in twins.items()}
    assert all(res[(0, a)]["rows"]["test_twin_share"] == 0 for a in f8.ARMS)     # none was planted in lab 0's test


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
