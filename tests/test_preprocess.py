"""DATA-6 per-fold preprocessing (docs/specs/DATA-6_preprocessing.md section 5, tests 1-9), plus: the fitting
sample is training rows only on a real manifest, and the E0 runner reads the saved settings."""
import json

import numpy as np
import pandas as pd
import pytest

from fqml.data.folds import build_time_blocked, fold_rows, save_manifest
from fqml.data.preprocess import FORMAT, Preprocessor, fit, fit_fold, fitting_rows
from fqml.data.schema import CICIOT2023_FEATURES

PI = np.float32(np.pi)


def noise_frame(n, names, rng):
    return pd.DataFrame({f: rng.normal(size=n) for f in names})


def labelled(n=6000, seed=0):
    """y in 0..7; 'sig' = y + small noise ranks first; n0..n6 pure noise."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 8, n)
    df = noise_frame(n, [f"n{i}" for i in range(7)], rng)
    df.insert(0, "sig", y + rng.normal(scale=0.1, size=n))
    return df, y


def as_json(pre):
    d = pre.to_dict()
    d.pop("commit")
    return json.dumps(d, sort_keys=True)


def in_range(X, k):
    assert X.dtype == np.float32 and X.shape[1] == k
    assert np.isfinite(X).all() and X.min() >= 0 and X.max() <= PI


# ---- 1. range ---------------------------------------------------------------------------------------------------
def test_range_on_training_validation_and_out_of_range_rows():
    df, y = labelled()
    df["heavy"] = np.random.default_rng(1).lognormal(0, 3, len(df))          # gets log1p
    feats = list(df.columns)
    pre = fit(df, y, features=feats, exclude=())
    assert pre.settings["heavy"]["log"]
    val, _ = labelled(seed=5)
    val["heavy"] = np.random.default_rng(6).lognormal(0, 3, len(val))
    wild = pd.DataFrame({f: [-1e12, -5.0, -1.0, 0.0, 1e12, np.inf, -np.inf] for f in feats})
    for frame in (df, val, wild):
        in_range(pre.transform(frame, feature_set="top8"), 8)
        in_range(pre.transform(frame, feature_set="all"), len(feats))
    X = pre.transform(wild, "all")
    assert (X[0] == 0).all() and (X[4] == PI).all()          # below lo -> 0, above hi -> pi
    with pytest.raises(ValueError):
        pre.transform(wild.assign(sig=np.nan), "top8")


# ---- 2. training rows only ------------------------------------------------------------------------------------
FEATS = CICIOT2023_FEATURES[:12] + ["IAT", "Number"]
TYPES = [("BenignTraffic", "Benign"), ("DDoS-ICMP_Flood", "DDoS"), ("DDoS-SYN_Flood", "DDoS"),
         ("DoS-UDP_Flood", "DoS"), ("Recon-PortScan", "Recon"), ("XSS", "Web"), ("DictionaryBruteForce", "BruteForce"),
         ("DNS_Spoofing", "Spoofing"), ("Mirai-udpplain", "Mirai")]
FAMS = ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A cleaned parquet written by the real cleaner (400 rows per attack type), its report and a protocol A
    manifest (5 folds, gap 10)."""
    pytest.importorskip("pyarrow")
    from fqml.data.clean_ciciot2023_v1 import ParquetSink, clean, label_ranges

    tmp = tmp_path_factory.mktemp("data6")
    rng = np.random.default_rng(0)
    files = []
    for k, (t, fam) in enumerate(TYPES):
        X = rng.normal(loc=1.5 * FAMS.index(fam), scale=1.0, size=(400, len(FEATS))).round(3)
        X[:, 4] = np.abs(X[:, 4]) ** 5 * 1000                # Rate: heavy tail
        X[:, 2] = (rng.random(400) < 0.3).astype(float)      # Protocol Type: 0/1 flag
        X[:, 3] = 7.0                                        # Duration: constant
        folder = tmp / "raw" / t
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(X, columns=FEATS).to_csv(folder / f"{t}.pcap.csv", index=False)
        files.append(folder / f"{t}.pcap.csv")
    path = tmp / "clean.parquet"
    sink = ParquetSink(path)
    report = clean(files, sink, per_label_cap=0, log=lambda m: None)
    sink.close()
    manifest = build_time_blocked(label_ranges(report), dataset="ciciot2023", n_folds=5, gap=10)
    save_manifest(manifest, tmp / "folds" / "ciciot2023_A.json")
    return {"tmp": tmp, "path": path, "report": report, "manifest": manifest}


def rewrite(world, name, change):
    """Copy of the cleaned parquet with change(df) applied (same columns and dtypes)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(world["path"])
    df = table.to_pandas()
    change(df)
    out = world["tmp"] / name
    pq.write_table(pa.Table.from_pandas(df, schema=table.schema, preserve_index=False), out, row_group_size=400)
    return out


def test_fit_uses_training_rows_only(world):
    m, rep = world["manifest"], world["report"]
    feats = [f for f in rep["features"] if f not in ("IAT", "Number")]
    base = fit_fold(world["path"], rep, m, 0)
    train, sample = fold_rows(m, 0, "train"), fitting_rows(m, 0, rep)
    assert np.isin(sample, train).all()
    assert base.params["n_fit"] == len(sample) and sum(base.fit_rows.values()) == len(sample)
    assert set(base.fit_rows) == set(FAMS)

    def scramble(rows):
        def change(df):
            df.loc[rows, feats] = df.loc[rows, feats].to_numpy() * -1000 + 12345.0
            df.loc[rows, "y"] = 7
        return change

    other = np.concatenate([fold_rows(m, 0, "val"), fold_rows(m, 0, "test")])
    changed = fit_fold(rewrite(world, "valtest.parquet", scramble(other)), rep, m, 0)
    assert as_json(changed) == as_json(base)                 # validation and test rows change nothing

    gap_rows = np.setdiff1d(np.arange(m["n_rows"]), np.concatenate([train, other]))
    assert len(gap_rows) > 0
    assert as_json(fit_fold(rewrite(world, "gap.parquet", scramble(gap_rows)), rep, m, 0)) == as_json(base)

    # A smaller cap leaves training rows outside the fitting sample: changing those changes nothing either.
    small = fitting_rows(m, 0, rep, per_type=50)
    outside = np.setdiff1d(train, small)
    p_small = fit_fold(world["path"], rep, m, 0, per_type=50)
    assert as_json(fit_fold(rewrite(world, "outside.parquet", scramble(outside)), rep, m, 0, per_type=50)) \
        == as_json(p_small)
    # ...while changing training rows in the fitting sample can.
    assert as_json(fit_fold(rewrite(world, "inside.parquet", scramble(sample)), rep, m, 0)) != as_json(base)


def test_settings_saved_per_fold(world, tmp_path):
    from fqml.data import preprocess
    m, rep = world["manifest"], world["report"]
    data6 = {}
    for k in range(5):
        pre = fit_fold(world["path"], rep, m, k)
        path = pre.to_json(preprocess.settings_path("ciciot2023", "A", k, tmp_path))
        assert path.name == f"ciciot2023_A_f{k}.json"
        d = json.loads(path.read_text())
        assert d["format"] == FORMAT and d["fold"] == k and d["protocol"] == "A" and d["dataset"] == "ciciot2023"
        assert d["commit"] and set(d["exclude"]) == {"IAT", "Number"}
        for s in d["settings"].values():
            assert set(s) == {"log", "lo", "hi", "constant", "mi"}
        data6[k] = d
    assert len({json.dumps(d["settings"], sort_keys=True) for d in data6.values()}) == 5   # one fit per fold
    assert data6[0]["settings"]["Rate"]["log"] is True                                  # heavy column
    assert data6[0]["settings"]["Protocol Type"]["log"] is False                        # 0/1 flag
    assert data6[0]["settings"]["Duration"]["constant"] is True


def test_command_line_writes_every_fold(world, tmp_path, monkeypatch, capsys):
    from fqml.data import preprocess
    monkeypatch.setattr(preprocess, "FOLDS_DIR", world["tmp"] / "folds")
    (world["tmp"] / "report.json").write_text(json.dumps(world["report"]))
    preprocess.main(["--protocol", "A", "--data", str(world["path"]), "--report", str(world["tmp"] / "report.json"),
                     "--out-dir", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"ciciot2023_A_f{k}.json" for k in range(5)]
    assert "Top 8 by mutual information" in capsys.readouterr().out
    preprocess.main(["--protocol", "A", "--fold", "2", "--data", str(world["path"]),
                     "--report", str(world["tmp"] / "report.json"), "--out-dir", str(tmp_path / "one")])
    assert [p.name for p in (tmp_path / "one").iterdir()] == ["ciciot2023_A_f2.json"]


# ---- 3. log rule ------------------------------------------------------------------------------------------------
def test_log_rule():
    rng = np.random.default_rng(0)
    n = 5000
    y = rng.integers(0, 8, n)
    df = pd.DataFrame({"heavy": rng.lognormal(0, 3, n), "uniform": rng.uniform(0, 1000, n),
                       "flag": (rng.random(n) < 0.3).astype(float), "flag_rare": (rng.random(n) < 0.02).astype(float),
                       "zero_median": np.where(rng.random(n) < 0.7, 0.0, rng.uniform(1, 9, n)),
                       "negative": rng.standard_cauchy(n) * 1000})
    for i in range(4):
        df[f"n{i}"] = rng.normal(size=n)
    pre = fit(df, y, features=list(df.columns), exclude=())
    log = {f: pre.settings[f]["log"] for f in df.columns}
    assert log["heavy"] and log["zero_median"]
    assert not log["uniform"] and not log["flag"] and not log["flag_rare"]
    assert not log["negative"]                                   # min < 0: never logged


# ---- 4. constant feature ----------------------------------------------------------------------------------------
def test_constant_feature_maps_to_zero_and_is_never_chosen():
    df, y = labelled()
    df["const"] = 3.0
    df["almost"] = np.where(np.arange(len(df)) < 10, 99.0, 3.0)  # constant between the 1st and 99th percentile
    pre = fit(df, y, features=list(df.columns), exclude=(), top_k=8)
    for f in ("const", "almost"):
        assert pre.settings[f]["constant"] and pre.settings[f]["mi"] == 0.0 and f not in pre.top8
    X = pre.transform(df, "all")
    for f in ("const", "almost"):
        assert (X[:, pre.features.index(f)] == 0).all()
    with pytest.raises(ValueError):                              # 8 asked, only 6 non-constant features left
        fit(df.drop(columns=["n0", "n1"]), y, features=list(df.drop(columns=["n0", "n1"]).columns), exclude=())


# ---- 5. MI ranking ----------------------------------------------------------------------------------------------
def test_mi_ranking():
    df, y = labelled(n=20000)
    pre = fit(df, y, features=list(df.columns), exclude=())
    assert pre.top8[0] == "sig"
    assert pre.settings["sig"]["mi"] > 1.5                       # close to log(8) = 2.08
    for i in range(7):
        assert pre.settings[f"n{i}"]["mi"] < 0.01                # pure noise: near 0
    assert sorted(pre.top8) == sorted(df.columns)


# ---- 6. redundancy --------------------------------------------------------------------------------------------
def test_exact_copy_of_top_feature_is_skipped():
    df, y = labelled()
    df["copy"] = df["sig"]
    df["scaled_copy"] = np.exp(df["sig"])                        # same ranks: rho = 1
    df["extra"] = np.random.default_rng(9).normal(size=len(df))
    pre = fit(df, y, features=list(df.columns), exclude=())
    assert pre.top8[0] == "sig" and "copy" not in pre.top8 and "scaled_copy" not in pre.top8
    skipped = {s["feature"]: s for s in pre.skipped}
    assert skipped["copy"]["duplicates"] == "sig" and skipped["copy"]["rho"] == pytest.approx(1.0)
    assert skipped["scaled_copy"]["duplicates"] == "sig"
    assert len(pre.top8) == 8 and "extra" in pre.top8            # filled up past the skipped ones


def test_skip_record_names_the_most_correlated_chosen_feature():
    rng = np.random.default_rng(3)
    n = 20000
    y = rng.integers(0, 8, n)
    a = y + rng.normal(scale=0.3, size=n)                        # ranks first
    b = rng.normal(size=n) + 0.05 * y                            # weak, independent of a
    df = pd.DataFrame({"a": a, "b": b, "b_near": b + rng.normal(scale=0.01, size=n),
                       **{f"n{i}": rng.normal(size=n) for i in range(8)}})
    pre = fit(df, y, features=list(df.columns), exclude=())
    rec = {s["feature"]: s for s in pre.skipped}
    if "b" in pre.top8:
        assert rec["b_near"]["duplicates"] == "b"
    else:
        assert rec["b"]["duplicates"] == "b_near"
    assert abs(rec.get("b_near", rec.get("b"))["rho"]) >= 0.95


# ---- 7. exclusion -----------------------------------------------------------------------------------------------
def test_exclusion():
    rng = np.random.default_rng(0)
    df, y = labelled()
    df["IAT"] = y * 10.0 + rng.normal(size=len(df))              # would rank high if allowed
    df["Number"] = y * 5.0 + rng.normal(size=len(df))
    feats = list(df.columns)
    pre = fit(df, y, features=feats, exclude=("IAT", "Number"))
    assert not {"IAT", "Number"} & set(pre.features) and not {"IAT", "Number"} & set(pre.top8)
    assert not {"IAT", "Number"} & set(pre.settings)
    assert pre.transform(df.drop(columns=["IAT", "Number"]), "all").shape[1] == len(feats) - 2
    keep = fit(df, y, features=feats, exclude=("IAT",))
    assert "Number" in keep.features and "IAT" not in keep.features and "IAT" not in keep.top8
    with pytest.raises(ValueError):
        fit(df.assign(dup_group=1), y, features=feats + ["dup_group"], exclude=())


# ---- 8. round trip ----------------------------------------------------------------------------------------------
def test_round_trip(tmp_path):
    df, y = labelled()
    df["heavy"] = np.random.default_rng(1).lognormal(0, 3, len(df))
    df["const"] = 1.0
    pre = fit(df, y, features=list(df.columns), exclude=())
    back = Preprocessor.from_json(pre.to_json(tmp_path / "p.json"))
    for fs in ("top8", "all"):
        assert np.array_equal(pre.transform(df, fs), back.transform(df, fs))
    assert back.top8 == pre.top8 and back.exclude == pre.exclude and back.skipped == pre.skipped
    with pytest.raises(ValueError):
        Preprocessor.from_dict({**pre.to_dict(), "format": "fqml-standin/1"})


# ---- 9. determinism ---------------------------------------------------------------------------------------------
def test_determinism():
    df, y = labelled()
    df["copy"] = df["sig"]
    assert as_json(fit(df, y, features=list(df.columns))) == as_json(fit(df.copy(), y.copy(), features=list(df.columns)))


# ---- the E0 runner reads the saved settings ----------------------------------------------------------------------
def test_e0_runner_picks_up_saved_settings(world, tmp_path):
    from fqml.exp import e0
    m, rep = world["manifest"], world["report"]
    fit_fold(world["path"], rep, m, 0).to_json(tmp_path / "pre" / "ciciot2023_A_f0.json")
    data = e0.Data.load("ciciot2023", world["path"], _report_file(world))
    for mode in ("data6", "auto"):
        inputs, source = e0.load_inputs(data, m, 0, "A", mode, cache_dir=tmp_path / "cache",
                                        preprocess_dir=tmp_path / "pre")
        assert source.startswith("DATA-6")
        rows = fold_rows(m, 0, "test")
        df = data.read(rows, ["y", *rep["features"]])
        in_range(inputs.transform(df, "top8"), 8)
        in_range(inputs.transform(df, "all"), len(rep["features"]) - 2)
    with pytest.raises(SystemExit):                              # a fold without saved settings is refused
        e0.load_inputs(data, m, 1, "A", "data6", cache_dir=tmp_path / "cache", preprocess_dir=tmp_path / "pre")


def _report_file(world):
    p = world["tmp"] / "report.json"
    p.write_text(json.dumps(world["report"]))
    return p
