"""Protocol C (DATA-8b, spec docs/specs/DATA-8b.md): the CICIoMT2024 cleaner, the protocol C manifest and its
check_manifest rule, the y < 0 rows in evaluate(), and the E0 runner's protocol C scoring path."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from fqml.data import clean_ciciomt2024_v1 as mt
from fqml.data.folds import build_independent, build_time_blocked, check_manifest, load_manifest, save_manifest
from fqml.eval.metrics import evaluate
from fqml.exp import e0

# the 72 file names of the CICIoMT2024 WiFI_and_MQTT attacks CSV folders (DATA-8a)
TEST_NAMES = """ARP_Spoofing_test Benign_test MQTT-DDoS-Connect_Flood_test MQTT-DDoS-Publish_Flood_test
MQTT-DoS-Connect_Flood_test MQTT-DoS-Publish_Flood_test MQTT-Malformed_Data_test Recon-OS_Scan_test
Recon-Ping_Sweep_test Recon-Port_Scan_test Recon-VulScan_test TCP_IP-DDoS-ICMP1_test TCP_IP-DDoS-ICMP2_test
TCP_IP-DDoS-SYN_test TCP_IP-DDoS-TCP_test TCP_IP-DDoS-UDP1_test TCP_IP-DDoS-UDP2_test TCP_IP-DoS-ICMP_test
TCP_IP-DoS-SYN_test TCP_IP-DoS-TCP_test TCP_IP-DoS-UDP_test""".split()
TRAIN_NAMES = ["ARP_Spoofing_train", "Benign_train", "MQTT-DDoS-Connect_Flood_train", "MQTT-DDoS-Publish_Flood_train",
               "MQTT-DoS-Connect_Flood_train", "MQTT-DoS-Publish_Flood_train", "MQTT-Malformed_Data_train",
               "Recon-OS_Scan_train", "Recon-Ping_Sweep_train", "Recon-Port_Scan_train", "Recon-VulScan_train"] + \
    [f"TCP_IP-DDoS-ICMP{i}_train" for i in range(1, 9)] + [f"TCP_IP-DDoS-SYN{i}_train" for i in range(1, 5)] + \
    [f"TCP_IP-DDoS-TCP{i}_train" for i in range(1, 5)] + [f"TCP_IP-DDoS-UDP{i}_train" for i in range(1, 9)] + \
    [f"TCP_IP-DoS-{t}{i}_train" for t in ("ICMP", "SYN", "TCP", "UDP") for i in range(1, 5)]
SHARED_FAMILIES = {"Benign", "DDoS", "DoS", "Recon", "Spoofing"}


# ---- names and the label map -----------------------------------------------------------------------------------
def test_every_file_name_parses():
    names = [n + ".pcap.csv" for n in TEST_NAMES + TRAIN_NAMES]
    assert len(names) == 72 == len(set(names)) and len(TEST_NAMES) == 21
    _, mapping, _ = mt.load_map()
    parsed = [mt.parse_name(n) for n in names]
    assert {lab for lab, _, _ in parsed} == set(mapping) and len(mapping) == 19
    assert mt.parse_name("TCP_IP-DDoS-ICMP3_train.pcap.csv") == ("TCP_IP-DDoS-ICMP", 3, "train")
    assert mt.parse_name("Recon-OS_Scan_test.pcap.csv") == ("Recon-OS_Scan", 0, "test")
    assert mt.parse_name("MQTT-DoS-Publish_Flood_train.pcap.csv") == ("MQTT-DoS-Publish_Flood", 0, "train")
    for bad in ("Benign.pcap.csv", "Benign_valid.pcap.csv", "Benign_train.csv"):
        with pytest.raises(ValueError):
            mt.parse_name(bad)


def test_label_map_mqtt_outside_the_eight_families():
    families, mapping, y_of = mt.load_map()
    assert families == ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]
    mqtt = [lab for lab, fam in mapping.items() if fam == "MQTT"]
    assert len(mqtt) == 5 and y_of["MQTT"] == -1
    assert {fam for fam in mapping.values()} - {"MQTT"} == SHARED_FAMILIES
    assert mapping["TCP_IP-DoS-ICMP"] == "DoS" and y_of["Spoofing"] == 6      # CICIoT2023 indices (D16)
    from fqml.data.label_maps import load_label_map
    fam7, map7 = load_label_map("ciciomt2024", "c7m")                        # the eight-family loader: no MQTT
    assert "MQTT" not in map7.values() and map7["TCP_IP-DDoS-UDP"] == map7["TCP_IP-DoS-UDP"] == "DDoS_DoS"


# ---- the cleaner on made-up files ------------------------------------------------------------------------------
FEATS = ["Header_Length", "Protocol Type", "Rate", "Tot sum", "Min", "Max", "AVG", "Std", "TCP", "UDP", "IAT",
         "Number"]
MT_FILES = [("Benign_train", 60), ("Benign_test", 40), ("TCP_IP-DDoS-UDP2_train", 30), ("TCP_IP-DDoS-UDP1_train", 30),
            ("TCP_IP-DDoS-UDP1_test", 20), ("TCP_IP-DoS-ICMP_train", 40), ("Recon-Port_Scan_test", 25),
            ("Recon-Port_Scan_train", 25), ("ARP_Spoofing_train", 30), ("MQTT-Malformed_Data_test", 20),
            ("MQTT-Malformed_Data_train", 30)]
LOC = {"Benign": 0.0, "DDoS": 2.0, "DoS": 4.0, "Recon": 6.0, "Spoofing": 12.0, "MQTT": 9.0}


def write_mt_raw(root, files=MT_FILES, extra_column=True):
    _, mapping, _ = mt.load_map()
    rng = np.random.default_rng(1)
    for stem, n in files:
        lab, _, split = mt.parse_name(stem + ".pcap.csv")
        X = rng.normal(LOC[mapping[lab]], 1.0, size=(n, len(FEATS))).round(2)
        df = pd.DataFrame(X, columns=FEATS)
        if extra_column:
            df["IGMP"] = 0.0                                  # a CICIoMT2024 column CICIoT2023 v1 does not keep
        if stem == "Benign_train":
            df.loc[3, "Rate"] = np.inf                        # removed and counted
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        df.to_csv(folder / f"{stem}.pcap.csv", index=False)
    return root


def clean_mt(tmp):
    pytest.importorskip("pyarrow")
    from fqml.data.clean_ciciot2023_v1 import ParquetSink
    raw = write_mt_raw(tmp / "raw")
    path = tmp / "ciciomt2024_clean_v1.parquet"
    sink = ParquetSink(path)
    report = mt.clean(mt.list_files(raw), sink, features=FEATS, log=lambda m: None)
    sink.close()
    (tmp / "mt_report.json").write_text(json.dumps(report))
    return path, report


def test_cleaner_order_columns_and_labels(tmp_path):
    path, report = clean_mt(tmp_path)
    df = pd.read_parquet(path)
    assert list(df.columns[:12]) == ["row_id", "file", "file_seq", "row_index", "native_label", "family", "y",
                                     "dup_group", "conflict", "sample_rate", "is_attack", "cic_split"]
    assert list(df.columns[12:]) == FEATS and "IGMP" not in df.columns
    assert (df["row_id"].to_numpy() == np.arange(len(df))).all()
    assert len(df) == sum(n for _, n in MT_FILES) - 1 == report["totals"]["rows_written"]
    assert report["totals"]["rows_removed_nan_inf"] == 1
    # label-map order; inside a type the CIC test files first, then train parts in part order
    files = list(dict.fromkeys(df["file"]))
    assert files[:2] == ["Benign_test.pcap.csv", "Benign_train.pcap.csv"]
    assert files[2:5] == ["TCP_IP-DDoS-UDP1_test.pcap.csv", "TCP_IP-DDoS-UDP1_train.pcap.csv",
                          "TCP_IP-DDoS-UDP2_train.pcap.csv"]
    assert files[-2:] == ["MQTT-Malformed_Data_test.pcap.csv", "MQTT-Malformed_Data_train.pcap.csv"]
    # labels: CICIoT2023 indices; MQTT y = -1, still an attack
    assert (df.loc[df.family == "Benign", "is_attack"] == 0).all() and (df.loc[df.family != "Benign", "is_attack"] == 1).all()
    assert set(df.loc[df.family == "MQTT", "y"]) == {-1} and set(df.loc[df.family == "DoS", "y"]) == {2}
    assert (df["sample_rate"] == 1.0).all() and set(df["cic_split"]) == {"train", "test"}
    # every type is one contiguous row range
    for lab, d in report["per_label"].items():
        rows = df.index[df.native_label == lab]
        assert (rows.min(), rows.max() + 1) == (d["row_start"], d["row_stop"])
    assert report["outside_families"] == {"MQTT": -1}
    assert report["totals"]["rows_per_cic_split"]["test"] == 20 + 40 + 25 + 20


def test_cleaner_stops_on_an_unknown_type(tmp_path):
    raw = write_mt_raw(tmp_path / "raw", files=[("Benign_train", 5)])
    pd.DataFrame(np.zeros((5, len(FEATS))), columns=FEATS).to_csv(raw / "train" / "MQTT-Something_train.pcap.csv",
                                                                  index=False)
    with pytest.raises(SystemExit, match="not in the CICIoMT2024 label map"):
        mt.order_files(mt.list_files(raw), mt.load_map()[1])


# ---- the protocol C manifest -----------------------------------------------------------------------------------
def test_protocol_c_manifest_rule(tmp_path):
    _, report = clean_mt(tmp_path)
    m = build_independent(mt.label_ranges(report), dataset="ciciomt2024", train_from="data/folds/ciciot2023_A.json")
    assert m["protocol"] == "C" and m["n_folds"] == 1 and m["folds"][0]["train"] == m["folds"][0]["val"] == []
    assert m["folds"][0]["test"] == [[0, report["totals"]["rows_written"]]]
    save_manifest(m, tmp_path / "ciciomt2024_C.json")
    assert load_manifest(tmp_path / "ciciomt2024_C.json") == m
    for change, msg in ((lambda x: x.pop("train_from"), "train_from"),
                        (lambda x: x["folds"][0].__setitem__("train", [[0, 5]]), "must be empty"),
                        (lambda x: x["folds"][0].__setitem__("test", [[0, 50]]), "every row")):
        bad = json.loads(json.dumps(m))
        change(bad)
        with pytest.raises(ValueError, match=msg):
            check_manifest(bad)
    # a row missing at the end: the last attack type and the test set both one row short, n_rows unchanged
    bad = json.loads(json.dumps(m))
    last = max(bad["labels"], key=lambda lab: bad["labels"][lab]["range"][1])
    bad["labels"][last]["range"][1] -= 1
    bad["folds"][0]["test"][0][1] -= 1
    with pytest.raises(ValueError, match="cover exactly"):
        check_manifest(bad)
    # an ordinary manifest with an empty train set still fails
    a = build_time_blocked(mt.label_ranges(report), dataset="x", n_folds=3, gap=0)
    a["folds"][0]["train"] = []
    with pytest.raises(ValueError, match="empty train"):
        check_manifest(a)


# ---- evaluate(): rows with y < 0 (DATA-8b Q1) ------------------------------------------------------------------
def test_evaluate_skips_rows_without_a_family_in_class_scores():
    fams = ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]
    y = np.array([0, 0, 1, 1, 2, -1, -1, -1])
    p = np.array([0, 1, 1, 1, 2, 3, 0, 1])
    s = np.array([0.1, 0.6, 0.9, 0.8, 0.95, 0.7, 0.2, 0.99])
    ranges = {"B": (0, 2), "D1": (2, 4), "D2": (4, 5), "MQTT-x": (5, 8)}
    r = evaluate(y, p, s, families=fams, row_ids=np.arange(8), label_ranges=ranges, thresholds={"t": 0.5},
                 train_dup_groups=None, dup_group=None, conflict=None)
    ref = evaluate(y[:5], p[:5], s[:5], families=fams, row_ids=np.arange(5), label_ranges={k: v for k, v in
                   ranges.items() if k != "MQTT-x"}, thresholds={"t": 0.5}, train_dup_groups=None, dup_group=None,
                   conflict=None)
    assert r["all"]["c8"] == ref["all"]["c8"] and r["all"]["c7m"] == ref["all"]["c7m"]
    assert r["all"]["rows_without_family"] == 3
    assert r["all"]["binary"]["attack_rows"] == 6                   # the 3 rows with y = -1 count as attacks
    assert r["all"]["binary"]["t"]["attack_recall"] == pytest.approx(5 / 6)
    e = r["per_type"]["types"]["MQTT-x"]
    assert e["family"] is None and e["is_attack"] and e["detection_t"] == pytest.approx(2 / 3)


# ---- the runner's protocol C path ------------------------------------------------------------------------------
def test_protocol_c_setting():
    s = e0.Setting("vqc", protocol="C", dataset="ciciomt2024")
    assert s.run_id(3, 1) == "E0-ciciomt2024-vqc-c8.top8-C-f3-s1"
    assert s.scored == e0.Setting("vqc") and s.scored.run_id(3, 1) == "E0-ciciot2023-vqc-c8.top8-A-f3-s1"
    for bad in (dict(protocol="C"), dict(protocol="A", dataset="ciciomt2024"),
                dict(protocol="C", dataset="ciciomt2024", layers=2)):
        with pytest.raises(ValueError):
            e0.Setting("vqc", **bad)


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_protocol_c_scores_the_saved_protocol_a_model(tmp_path):
    """A protocol A run on made-up CICIoT2023-like data (DATA-6 inputs), then protocol C on made-up CICIoMT2024 rows:
    the same weights, fold 0's stored DATA-6 settings (not refitted) and the A run's thresholds; the PREREG scores
    count the shared families only, MQTT is binary only."""
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import torch
    from test_e0_runner import QUICK, _build_world, _fit_settings

    world = _build_world(tmp_path / "a", FEATS)
    pre_dir, _ = _fit_settings(world, "A", 0, e0.EXCLUDE, "")
    pre_file = pre_dir / "ciciot2023_A_f0.json"
    before = _sha(pre_file)
    a_out = tmp_path / "a" / "e0"
    s_a = e0.Setting("mlp_p64")
    ra = e0.run(s_a, 0, 0, data=world["data"], out_dir=a_out, folds_dir=world["folds"], models_dir=a_out / "models",
                cache_dir=world["cache"], preprocess_dir=pre_dir, inputs_mode="data6", limits=QUICK, test_shots=0,
                chunk_rows=500, log=lambda m: None)

    path, report = clean_mt(tmp_path)
    folds = world["folds"]
    save_manifest(build_independent(mt.label_ranges(report), dataset="ciciomt2024",
                                    train_from="data/folds/ciciot2023_A.json"), folds / "ciciomt2024_C.json")
    data = e0.Data.load("ciciomt2024", path, tmp_path / "mt_report.json")
    s_c = e0.Setting("mlp_p64", protocol="C", dataset="ciciomt2024")
    rc = e0.run_c(s_c, 0, 0, data=data, out_dir=tmp_path / "c", a_dir=a_out, folds_dir=folds,
                  preprocess_dir=pre_dir, test_shots=0, chunk_rows=50, log=lambda m: None)

    assert rc["status"] == "done" and rc["run_id"] == "E0-ciciomt2024-mlp_p64-c8.top8-C-f0-s0"
    assert rc["scored_run"]["run_id"] == ra["run_id"] and rc["scored_run"]["weights_sha256"] == _sha(ra["weights"])
    assert rc["thresholds"] == ra["thresholds"] and "validation" in rc["thresholds_from"]
    assert rc["inputs"]["names"] == ra["inputs"]["names"] and _sha(pre_file) == before == rc["inputs"]["settings_sha256"]
    n_mqtt = sum(n for stem, n in MT_FILES if stem.startswith("MQTT"))
    assert rc["rows"]["test"] == report["totals"]["rows_written"]
    assert rc["rows"]["test_outside_families"] == n_mqtt == rc["outside_families"]["rows"]
    assert rc["test"]["rows"] == rc["rows"]["test_shared_families"]             # PREREG scores: shared families only
    assert "MQTT-Malformed_Data" not in rc["test"]["per_type"]["types"]
    assert set(rc["outside_families"]["per_type"]) == {"MQTT-Malformed_Data"}
    assert rc["outside_families"]["families"] == ["MQTT"]
    assert "rows_without_family" not in rc["test"]["all"]

    # the same scores straight from the saved model and the stored settings file
    from fqml.data.preprocess import Preprocessor
    model = e0.make_model(s_a, 8, 8, 0, e0.model_settings(s_a, *_settings(s_a, ra)))
    model.net.load_state_dict(torch.load(ra["weights"]))
    inputs = e0.Data6(Preprocessor.from_json(pre_file), data.report["features"], "x")
    rows = np.arange(report["totals"]["rows_written"])
    sc = e0.score_rows([model], data, rows, inputs, "top8")
    t1 = ra["thresholds"]["fpr_1pct"]
    mq = sc.y < 0
    assert rc["outside_families"]["detected_fpr_1pct"] == pytest.approx(float((sc.score[0][mq] > t1).mean()))
    shared_att = sc.y > 0
    assert rc["test"]["all"]["binary"]["fpr_1pct"]["attack_recall"] == pytest.approx(
        float((sc.score[0][shared_att] > t1).mean()))

    # a manifest that passes check_manifest but no longer matches the cleaning report is refused
    stale = json.loads((folds / "ciciomt2024_C.json").read_text())
    labs = sorted(stale["labels"], key=lambda lab: stale["labels"][lab]["range"][0])
    stale["labels"][labs[0]]["range"][1] -= 1
    stale["labels"][labs[1]]["range"][0] -= 1
    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    save_manifest(stale, stale_dir / "ciciomt2024_C.json")
    with pytest.raises(SystemExit, match="does not match the cleaning report"):
        e0.run_c(s_c, 0, 0, data=data, out_dir=tmp_path / "c_stale", a_dir=a_out, folds_dir=stale_dir,
                 preprocess_dir=pre_dir, test_shots=0, log=lambda m: None)

    # finished runs are skipped; a protocol A run without saved weights cannot be scored
    assert e0.run_c(s_c, 0, 0, data=data, out_dir=tmp_path / "c", a_dir=a_out, folds_dir=folds,
                    preprocess_dir=pre_dir, log=lambda m: None)["finished"] == rc["finished"]
    res = json.loads((a_out / "runs" / f"{ra['run_id']}.json").read_text())
    res["weights"] = None
    with pytest.raises(SystemExit, match="no saved weights"):
        e0.load_saved_model(s_a, res, 8, 8)


def _settings(setting, result):
    from fqml.models.classical import load_tuning
    trials, fixed = load_tuning(setting.model)
    return fixed, result["tuning"]["settings"]
