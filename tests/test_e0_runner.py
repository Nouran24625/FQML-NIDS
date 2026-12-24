"""E0 runner (EXP-0) and result files (EVAL-3) on a small made-up dataset written by the real cleaner."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from fqml.data.folds import build_time_blocked, build_unseen_type, fold_rows, load_manifest, save_manifest
from fqml.data.schema import CICIOT2023_FEATURES
from fqml.exp import e0
from fqml.exp.results import RESULT_FORMAT, build_log, flatten, is_done, read_json

FEATS = CICIOT2023_FEATURES[:10] + ["IAT", "Number"]          # IAT and Number are never inputs
FAMS = ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]
TYPES = [("BenignTraffic", "Benign"), ("DDoS-ICMP_Flood", "DDoS"), ("DDoS-SYN_Flood", "DDoS"),
         ("DoS-UDP_Flood", "DoS"), ("Recon-PortScan", "Recon"), ("Recon-OSScan", "Recon"), ("XSS", "Web"),
         ("DictionaryBruteForce", "BruteForce"), ("DNS_Spoofing", "Spoofing"), ("Mirai-udpplain", "Mirai")]
QUICK = e0.Limits(trials=2, max_epochs=2, patience=2)


def _build_world(tmp, feats):
    """300 rows per attack type (two files of 150) with columns `feats`, manifests A and B, the cleaned parquet and
    its report. The first 40 rows of each type's second file copy its first file's first 40 rows, so protocol A
    fold 0 has test rows with an exact twin in training."""
    pytest.importorskip("pyarrow")
    from fqml.data.clean_ciciot2023_v1 import ParquetSink, clean

    rng = np.random.default_rng(0)
    files = []
    for k, (t, fam) in enumerate(TYPES):
        first = None
        for part in ("", "1"):
            X = rng.normal(loc=2.0 * FAMS.index(fam) + 0.3 * k, scale=1.0, size=(150, len(feats))).round(2)
            X[:, 3] = np.abs(X[:, 3]) ** 4                    # heavy-tailed feature
            if first is None:
                first = X.copy()
            else:
                X[:40] = first[:40]
            folder = tmp / "raw" / t
            folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(X, columns=feats).to_csv(folder / f"{t}{part}.pcap.csv", index=False)
            files.append(folder / f"{t}{part}.pcap.csv")
    path = tmp / "clean.parquet"
    sink = ParquetSink(path)
    report = clean(files, sink, per_label_cap=0, log=lambda m: None)
    sink.close()
    (tmp / "report.json").write_text(json.dumps(report))
    ranges = {lab: (d["row_start"], d["row_stop"]) for lab, d in report["per_label"].items() if d["rows_written"]}
    fam = {lab: report["per_label"][lab]["family"] for lab in ranges}
    folds = tmp / "folds"
    save_manifest(build_time_blocked(ranges, dataset="ciciot2023", n_folds=5, gap=10), folds / "ciciot2023_A.json")
    save_manifest(build_unseen_type(ranges, fam, dataset="ciciot2023", n_folds=5, gap=10),
                  folds / "ciciot2023_B.json")
    data = e0.Data.load("ciciot2023", path, tmp / "report.json")
    return {"tmp": tmp, "data": data, "folds": folds, "path": path, "cache": tmp / "cache"}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return _build_world(tmp_path_factory.mktemp("e0"), FEATS)


def kw(world, out, **extra):
    return {"data": world["data"], "out_dir": world["tmp"] / out, "folds_dir": world["folds"],
            "models_dir": world["tmp"] / out / "models", "cache_dir": world["cache"], "inputs_mode": "stand-in",
            "limits": QUICK, "test_shots": 0, "chunk_rows": 500, "log": lambda m: None, **extra}


def run_folds(setting, world, out, folds=range(5), seed=0, **extra):
    return [e0.run(setting, f, seed, **kw(world, out, **extra)) for f in folds]


# ---- names and checks -----------------------------------------------------------------------------------
def test_setting_names():
    assert e0.Setting("vqc").run_id(0, 0) == "E0-ciciot2023-vqc-c8.top8-A-f0-s0"
    assert e0.Setting("xgb", "all", rows_per_type=50_000).variant == "c8.all.n50k"
    assert e0.Setting("vqc", layers=4).variant == "c8.top8.L4"
    assert e0.Setting("vqc", train_shots=1024).variant == "c8.top8.shots1024"
    side = e0.Setting("mlp_p64", rows_per_type=20_000)
    assert side.is_side_check and side.base.variant == "c8.top8" and not side.base.is_side_check
    assert not e0.Setting("rf", "all", rows_per_type=50_000).is_side_check
    for bad in (dict(model="vqc", features="all"), dict(model="lr", layers=2), dict(model="lr", task="c7m"),
                dict(model="vqc", layers=2, protocol="B"), dict(model="logreg"), dict(model="vqc", protocol="C"),
                dict(model="nope")):
        with pytest.raises(ValueError):
            e0.Setting(**bad)


def test_standin_inputs():
    rng = np.random.default_rng(1)
    n = 4000
    y = rng.integers(0, 8, n)
    df = pd.DataFrame({"label_like": y + rng.normal(0, 0.1, n), "heavy": rng.pareto(0.5, n) * 1e3,
                       "flag": (rng.random(n) < 0.3).astype(float), "const": np.full(n, 7.0),
                       **{f"noise{i}": rng.normal(size=n) for i in range(8)}})
    names = list(df.columns)
    pre = e0.StandIn.fit(df, y, names)
    assert pre.top8[0] == "label_like" and "const" not in pre.top8 and len(pre.top8) == 8
    assert pre.settings["heavy"]["log"] and not pre.settings["flag"]["log"] and pre.settings["const"]["constant"]
    odd = df.copy()
    odd.iloc[:10] = 1e9                                       # far outside the training range
    for feature_set in ("top8", "all"):
        X = pre.transform(odd, feature_set)
        assert X.dtype == np.float32 and np.isfinite(X).all() and X.min() >= 0 and X.max() <= np.float32(np.pi)
    assert (pre.transform(df, "all")[:, names.index("const")] == 0).all()
    again = e0.StandIn.from_json(json.loads(json.dumps(pre.to_json())))
    assert np.array_equal(again.transform(df, "top8"), pre.transform(df, "top8"))


# ---- one PyTorch model, end to end --------------------------------------------------------------------------
def test_mlp_run_tuning_seeds_and_skip(world):
    pytest.importorskip("torch")
    import torch

    s = e0.Setting("mlp_p64")
    r0 = e0.run(s, 0, 0, **kw(world, "mlp"))
    out = world["tmp"] / "mlp"
    m = load_manifest(world["folds"] / "ciciot2023_A.json")
    assert r0["format"] == RESULT_FORMAT and r0["status"] == "done" and is_done(out / "runs" / f"{s.run_id(0, 0)}.json")
    assert r0["rows"]["test"] == len(fold_rows(m, 0, "test")) == r0["test"]["rows"]
    assert r0["rows"]["val"] == len(fold_rows(m, 0, "val")) == r0["validation"]["rows"]
    assert len(r0["inputs"]["names"]) == 8 and not {"IAT", "Number"} & set(r0["inputs"]["names"])
    assert r0["inputs"]["source"].startswith("stand-in") and r0["params"]["n_params"] > 0
    tuning = read_json(out / "tuning" / "E0-ciciot2023-mlp_p64-c8.top8-A-f0.json")
    assert len(tuning["trials"]) == 2 and tuning["chosen"] == r0["tuning"]["chosen"]
    assert r0["fit"]["loop"]["max_epochs"] == 2 and r0["params"]["batch_size"] == 256
    assert r0["weights"].endswith(f"{s.run_id(0, 0)}.pt")

    # thresholds come from the validation block's benign rows, scored by the saved model
    model = e0.make_model(s, 8, 8, 0, e0.model_settings(s, *_trial(s, tuning["chosen"])))
    model.net.load_state_dict(torch.load(r0["weights"]))
    inputs, _ = e0.load_inputs(world["data"], m, 0, "A", "stand-in", cache_dir=world["cache"])
    benign = e0.rows_in_types(fold_rows(m, 0, "val"), world["data"].label_ranges, world["data"].benign_types)
    sv = e0.score_rows([model], world["data"], benign, inputs, "top8", benign_scores_only=True)
    assert e0.thresholds_from(sv.score[0]) == pytest.approx(r0["thresholds"], rel=1e-5)

    # seed 1 takes the fold's tuned setting; a finished run is skipped
    r1 = e0.run(s, 0, 1, **kw(world, "mlp"))
    assert r1["tuning"]["from"] == "this fold's tuning" and r1["tuning"]["chosen"] == tuning["chosen"]
    assert r1["weights"] != r0["weights"]
    assert e0.run(s, 0, 0, **kw(world, "mlp"))["finished"] == r0["finished"]

    # a lost seed-0 result is rebuilt from the tuning file, with identical scores (H-10 determinism)
    (out / "runs" / f"{s.run_id(0, 0)}.json").unlink()
    again = e0.run(s, 0, 0, **kw(world, "mlp"))
    assert again["tuning"]["from"] == "this fold's tuning"
    assert again["test"]["all"]["c8"]["macro_f1"] == r0["test"]["all"]["c8"]["macro_f1"]
    assert again["thresholds"] == r0["thresholds"]


def _trial(setting, i):
    from fqml.models.classical import load_tuning
    trials, fixed = load_tuning(setting.model)
    return fixed, trials[i]


def test_seed_1_needs_the_tuning_of_seed_0(world):
    with pytest.raises(SystemExit):
        e0.run(e0.Setting("lr"), 0, 1, **kw(world, "lonely"))


def test_twins_match_a_brute_force_check(world):
    data, m = world["data"], load_manifest(world["folds"] / "ciciot2023_A.json")
    mask = e0.twin_mask_of_fold(data, m, 0, "A", world["cache"])
    full = pd.read_parquet(world["path"])
    cols = data.input_features
    assert len(cols) == 10 and "IAT" not in cols and "Number" not in cols
    train = {tuple(r) for r in full.iloc[fold_rows(m, 0, "train")][cols].to_numpy(np.float32)}
    brute = np.array([tuple(r) in train for r in full.iloc[fold_rows(m, 0, "test")][cols].to_numpy(np.float32)])
    assert brute.any() and np.array_equal(mask, brute)


# ---- the VQC: test-time shots, depth side check, shot-trained subset -----------------------------------------
def test_vqc_shots_and_side_checks(world):
    pytest.importorskip("torch")
    s = e0.Setting("vqc")
    r = e0.run(s, 0, 0, **kw(world, "vqc", test_shots=64))
    assert r["params"]["n_params"] == 64 and r["params"]["entangler"] == "chain" and r["params"]["n_layers"] == 3
    sh = r["test_shots"]
    assert sh["shots"] == 64 and 0 <= sh["metrics"]["all"]["c8"]["macro_f1"] <= 1
    assert sh["metrics"]["rows"] == r["test"]["rows"]
    deep = e0.run(e0.Setting("vqc", layers=2), 0, 0, **kw(world, "vqc"))
    assert deep["tuning"]["from"].startswith("side check") and deep["tuning"]["chosen"] == r["tuning"]["chosen"]
    assert deep["params"]["n_layers"] == 2 and deep["params"]["n_params"] < r["params"]["n_params"]
    shot_trained = e0.run(e0.Setting("vqc", train_shots=32), 0, 0, **kw(world, "vqc"))
    assert shot_trained["setting"]["train_shots"] == 32 and shot_trained["tuning"]["chosen"] == r["tuning"]["chosen"]
    with pytest.raises(SystemExit):                            # side check before its main variant was tuned
        e0.run(e0.Setting("vqc_lin", layers=4), 1, 0, **kw(world, "vqc"))


# ---- protocol B: majority setting, unseen types, families absent from training ----------------------------------
@pytest.mark.parametrize("model,features", [("mlp_p64", "top8"), ("xgb", "all")])
def test_protocol_b(world, model, features):
    pytest.importorskip("torch" if model != "xgb" else "xgboost")
    out = f"b_{model}"
    a = run_folds(e0.Setting(model, features), world, out)
    rb = e0.run(e0.Setting(model, features, "B"), 0, 0, **kw(world, out))
    mb = load_manifest(world["folds"] / "ciciot2023_B.json")
    chosen = [x["tuning"]["chosen"] for x in a]
    assert rb["tuning"]["from"] == "protocol A majority"
    assert chosen.count(rb["tuning"]["chosen"]) == max(chosen.count(c) for c in set(chosen))
    assert rb["unseen_types"] == mb["folds"][0]["test_types"] == rb["test"]["unseen"]["types"]
    assert set(rb["rows"]["families_absent_from_training"]) == {"DDoS", "Recon"}
    if model == "xgb":                                         # absent families get probability 0
        cm = np.array(rb["test"]["all"]["c8"]["confusion"])
        assert cm[:, FAMS.index("DDoS")].sum() == 0 and cm[:, FAMS.index("Recon")].sum() == 0
    with pytest.raises(SystemExit):                            # B needs the A tuning of all five folds
        e0.run(e0.Setting(model, features, "B"), 0, 0, **kw(world, out + "_empty"))


# ---- the results log --------------------------------------------------------------------------------------------
def test_results_log(world, tmp_path):
    out = world["tmp"] / "log"
    run_folds(e0.Setting("lr"), world, "log", folds=(0, 1))
    e0.run(e0.Setting("lr"), 0, 1, **kw(world, "log"))
    (out / "runs" / "half.json").write_text(json.dumps({"format": RESULT_FORMAT, "status": "running"}))
    rows = build_log([out], tmp_path / "log.csv")
    csv = pd.read_csv(tmp_path / "log.csv")
    assert len(rows) == len(csv) == 3 and list(csv["run_id"]) == sorted(csv["run_id"])
    for col in ("all_c8_macro_f1", "all_c7m_macro_f1", "all_recall_fpr_1pct", "no_twin_c8_macro_f1",
                "no_conflict_c8_macro_f1", "mean_detection_fpr_1pct", "val_c8_macro_f1", "git_commit", "fold"):
        assert col in csv.columns
    r = read_json(out / "runs" / "E0-ciciot2023-lr-c8.top8-A-f0-s0.json")
    assert flatten(r)["all_c8_macro_f1"] == r["test"]["all"]["c8"]["macro_f1"]
    assert flatten(r)["train_rows"] == r["rows"]["train"] and flatten(r)["train_pool_rows"] == r["rows"]["train_pool"]
    types = r["test"]["per_type"]["types"]                     # per-type columns (report table 4, EVAL-4 t9)
    assert types and all(flatten(r)[f"type:{t}:rows"] == types[t]["rows"] for t in types)
    assert all(f"type:{t}:detection_fpr_1pct" in csv.columns for t in types)
    dup = tmp_path / "copy" / "runs"
    dup.mkdir(parents=True)
    shutil.copy(out / "runs" / "E0-ciciot2023-lr-c8.top8-A-f0-s0.json", dup / "x.json")
    with pytest.raises(SystemExit):
        build_log([out, dup.parent], tmp_path / "log2.csv")


def test_command_line(world):
    args = ["--model", "lr", "--fold", "2", "--seed", "0", "--data", str(world["path"]),
            "--report", str(world["tmp"] / "report.json"), "--folds-dir", str(world["folds"]),
            "--out-dir", str(world["tmp"] / "cli"), "--models-dir", str(world["tmp"] / "cli_models"),
            "--cache-dir", str(world["cache"]), "--inputs", "stand-in", "--smoke"]
    r = e0.main(args)
    assert r["run_id"] == "E0-ciciot2023-lr-c8.top8-A-f2-s0" and r["limits"]["trials"] == 2
    assert e0.main(args)["finished"] == r["finished"]          # second call: skipped


# ---- protocol B sensitivity check: --exclude noTotRate (PREREG_E0 section 7, docs/specs/E0_exclude_spec.md) ----
SENS = "noTotRate"
FEATS_TOT = CICIOT2023_FEATURES[:10] + ["Tot sum", "IAT", "Number"]   # Rate is in the first 10


def _fake_tuning(out_dir, model, chosen=(0, 0, 1, 0, 1)):
    """Five protocol A tuning files of the main variant (as seed 0 of each fold writes them)."""
    from fqml.models.classical import load_tuning
    trials, _ = load_tuning(model)
    paths = []
    for k, c in enumerate(chosen):
        p = e0.tuning_path(out_dir, e0.Setting(model), k)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"chosen": c, "chosen_settings": trials[c],
                                 "trials": [{"id": i, "settings": trials[i], "val_c8_macro_f1": 0.5 + 0.01 * i}
                                            for i in range(2)]}))
        paths.append(str(p))
    return paths


def _fit_settings(world, protocol, fold, exclude, suffix):
    """Fit and save the fold's DATA-6 settings file on the made-up data (the preprocess command line does the same).
    Every made-up feature follows the family, so all are near-copies of each other: the redundancy rule is switched
    off here (max_abs_rho > 1), or fewer than 8 could be chosen."""
    from fqml.data.preprocess import fit_fold, settings_path
    m = load_manifest(world["folds"] / f"ciciot2023_{protocol}.json")
    pre = fit_fold(world["path"], world["data"].report, m, fold, exclude=exclude, max_abs_rho=1.1)
    pre_dir = world["tmp"] / "preprocess"
    pre.to_json(settings_path("ciciot2023", protocol, fold, pre_dir, suffix))
    return pre_dir, m


# 1
def test_sensitivity_variant_and_run_id():
    from fqml.utils.run_id import parse_run_id
    s = e0.Setting("vqc", protocol="B", extra_exclude=SENS)
    assert s.variant == "c8.top8.noTotRate"
    assert s.run_id(0, 0) == "E0-ciciot2023-vqc-c8.top8.noTotRate-B-f0-s0"
    rid = parse_run_id(s.run_id(0, 0))                         # INTERFACES 5: built and parsed by fqml.utils.run_id
    assert (rid.model, rid.variant, rid.protocol, rid.fold, rid.seed) == ("vqc", "c8.top8.noTotRate", "B", 0, 0)
    assert s.exclude == ("IAT", "Number", "Tot sum", "Rate")
    assert s.without_exclude == e0.Setting("vqc", protocol="B") and s.without_exclude.exclude == e0.EXCLUDE


# 2
@pytest.mark.parametrize("bad", [dict(model="vqc", protocol="A"), dict(model="mlp_p64", protocol="B", features="all"),
                                 dict(model="rf", protocol="B"), dict(model="mlp_p64", protocol="B",
                                                                      rows_per_type=50_000),
                                 dict(model="vqc", protocol="B", layers=2),
                                 dict(model="vqc", protocol="B", extra_exclude="Totsum")])
def test_sensitivity_limits(bad):
    with pytest.raises(ValueError):
        e0.Setting(**{"extra_exclude": SENS, **bad})


def test_sensitivity_unknown_set_on_the_command_line():
    with pytest.raises(SystemExit, match="unknown exclude set; allowed: noTotRate"):
        e0.main(["--model", "vqc", "--protocol", "B", "--fold", "0", "--seed", "0", "--exclude", "Totsum"])


# 3
def test_main_setting_unchanged():
    for s, rid in ((e0.Setting("vqc"), "E0-ciciot2023-vqc-c8.top8-A-f0-s0"),
                   (e0.Setting("vqc", protocol="B"), "E0-ciciot2023-vqc-c8.top8-B-f0-s0"),
                   (e0.Setting("xgb", "all", "B", "c8", 50_000), "E0-ciciot2023-xgb-c8.all.n50k-B-f0-s0"),
                   (e0.Setting("vqc", layers=4), "E0-ciciot2023-vqc-c8.top8.L4-A-f0-s0")):
        assert s.run_id(0, 0) == rid and s.extra_exclude == "" and s.exclude == ("IAT", "Number")
    side = e0.Setting("mlp_p64", rows_per_type=20_000)
    assert side.base == e0.Setting("mlp_p64") and side.base.variant == "c8.top8"


# 4
def test_sensitivity_reads_the_main_protocol_a_tuning(tmp_path):
    files = _fake_tuning(tmp_path, "mlp_p64")
    plan = e0.plan_settings(e0.Setting("mlp_p64", protocol="B", extra_exclude=SENS), 0, 0, tmp_path)
    main = e0.plan_settings(e0.Setting("mlp_p64", protocol="B"), 0, 0, tmp_path)
    assert plan["from"] == "protocol A majority" and plan["files"] == files
    assert all("c8.top8-A-" in f and SENS not in f for f in plan["files"])
    assert plan["chosen"] == main["chosen"] == 0 and plan["settings"] == main["settings"]


# 5
def test_sensitivity_settings_file_with_another_exclude_list_stops(world):
    pytest.importorskip("scipy")
    s = e0.Setting("mlp_p64", protocol="B", extra_exclude=SENS)
    pre_dir, m = _fit_settings(world, "B", 0, e0.EXCLUDE, f".{SENS}")      # fitted without Tot sum/Rate removed
    with pytest.raises(SystemExit, match="excludes"):
        e0.load_inputs(world["data"], m, 0, "B", "data6", cache_dir=world["cache"], preprocess_dir=pre_dir,
                       exclude=s.exclude, suffix=f".{SENS}")
    with pytest.raises(SystemExit, match="--suffix .noTotRate"):          # missing file: the fit command
        e0.load_inputs(world["data"], m, 1, "B", "data6", cache_dir=world["cache"], preprocess_dir=pre_dir,
                       exclude=s.exclude, suffix=f".{SENS}")
    with pytest.raises(SystemExit, match="stand-in"):                      # never on the stand-in
        e0.load_inputs(world["data"], m, 0, "B", "stand-in", cache_dir=world["cache"], exclude=s.exclude,
                       suffix=f".{SENS}")


# 6
def _check_sensitivity_result(r):
    assert r["status"] == "done" and r["setting"]["extra_exclude"] == SENS
    assert r["run_id"] == "E0-ciciot2023-mlp_p64-c8.top8.noTotRate-B-f0-s0"
    assert r["inputs"]["exclude"] == ["IAT", "Number", "Tot sum", "Rate"]
    names = r["inputs"]["names"]
    assert 0 < len(names) <= 8 and not {"IAT", "Number", "Tot sum", "Rate"} & set(names)
    assert r["inputs"]["source"].startswith("DATA-6") and r["inputs"]["source"].endswith(".noTotRate.json)")
    assert r["tuning"]["from"] == "protocol A majority" and r["limits"]["trials"] == e0.SMOKE.trials


@pytest.fixture(scope="module")
def world_tot(tmp_path_factory):
    return _build_world(tmp_path_factory.mktemp("e0_tot"), FEATS_TOT)


def test_sensitivity_smoke_run_synthetic(world_tot):
    """Test 6 on made-up data that has Tot sum and Rate: a smoke run on protocol B fold 0 finishes."""
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    w = world_tot
    pre_dir, _ = _fit_settings(w, "B", 0, e0.EXCLUDE + e0.EXCLUDE_SETS[SENS], f".{SENS}")
    out = w["tmp"] / "sens"
    _fake_tuning(out, "mlp_p64")
    r = e0.run(e0.Setting("mlp_p64", protocol="B", extra_exclude=SENS), 0, 0, data=w["data"], out_dir=out,
               folds_dir=w["folds"], models_dir=out / "models", cache_dir=w["cache"], preprocess_dir=pre_dir,
               inputs_mode="data6", limits=e0.SMOKE, test_shots=0, chunk_rows=500, log=lambda m: None)
    _check_sensitivity_result(r)
    assert {"Tot sum", "Rate"} <= set(w["data"].input_features)            # they were there to choose from


def test_sensitivity_smoke_run_real_data(tmp_path):
    """Test 6 on CICIoT2023 (spec section 8, step 4; run it on the workstation). Needs the cleaned parquet, the
    fold's .noTotRate settings file and the five protocol A tuning files of mlp_p64 in results/e0/tuning. Writes
    only to a temporary directory: a smoke result in results/e0 would mark the real run as finished."""
    pytest.importorskip("torch")
    data_path = e0.DATASETS["ciciot2023"]["data"]
    settings = e0.PREPROCESS_DIR / f"ciciot2023_B_f0.{SENS}.json"
    tunings = [e0.tuning_path(e0.ROOT / "results/e0", e0.Setting("mlp_p64"), k) for k in range(5)]
    missing = [str(p) for p in (data_path, settings, *tunings) if not p.is_file()]
    if missing:
        pytest.skip("needs CICIoT2023 data, its .noTotRate settings file and the protocol A tuning; missing: "
                    + ", ".join(missing[:3]) + (" ..." if len(missing) > 3 else ""))
    for p in tunings:
        dst = e0.tuning_path(tmp_path, e0.Setting("mlp_p64"), int(p.stem[-1]))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, dst)
    r = e0.main(["--model", "mlp_p64", "--protocol", "B", "--fold", "0", "--seed", "0", "--exclude", SENS,
                 "--smoke", "--inputs", "data6", "--test-shots", "0", "--out-dir", str(tmp_path),
                 "--models-dir", str(tmp_path / "models")])
    _check_sensitivity_result(r)
