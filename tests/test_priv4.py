"""PRIV-4 pilot script (experiments/priv4_pilot.py) on the small made-up dataset of the E0 runner tests."""
import json
import math

import numpy as np
import pytest

from experiments import priv4_pilot as p4
from fqml.exp import e0
from fqml.exp.results import read_json
from test_e0_runner import QUICK, world  # noqa: F401  (module fixture: the made-up cleaned dataset)

TINY = e0.Limits(trials=2, max_epochs=2, patience=2)


def test_run_list_and_ids():
    assert len(p4.MODELS) == 11 and len(p4.EPSILONS) == 4          # 11 x 4 x 5 seeds = 220 runs (plan section 2)
    assert p4.run_id("vqc", math.inf, 0, 3) == "PRIV4-ciciot2023-vqc-c8.top8.epsinf-A-f0-s3"
    assert p4.run_id("mlp_p64", 8.0, 0, 0) == "PRIV4-ciciot2023-mlp_p64-c8.top8.eps8-A-f0-s0"
    assert (p4.DELTA, p4.CLIP, p4.BATCH, p4.MAX_EPOCHS, p4.PATIENCE) == (1e-6, 1.0, 256, 100, 10)   # D13


def test_tuned_setting_records_file_hash_and_commit(tmp_path):
    tdir, rdir = tmp_path / "e0" / "tuning", tmp_path / "e0" / "runs"
    tdir.mkdir(parents=True)
    rdir.mkdir()
    rid = "E0-ciciot2023-vqc-c8.top8-A-f0-s0"
    (tdir / "E0-ciciot2023-vqc-c8.top8-A-f0.json").write_text(json.dumps(
        {"run_id": rid, "fold": 0, "protocol": "A", "chosen": 3, "chosen_settings": {"lr": 0.02127}}))
    (rdir / f"{rid}.json").write_text(json.dumps({"environment": {"git": {"commit": "903cc56", "dirty": False}}}))
    t = p4.tuned_setting("vqc", 0, tdir, tmp_path / "out")
    assert t["chosen"] == 3 and t["settings"] == {"lr": 0.02127}
    assert t["commit"] == "903cc56" and t["dirty"] is False and len(t["sha256"]) == 64
    with pytest.raises(SystemExit):
        p4.tuned_setting("rff", 0, tdir, tmp_path / "out")                  # no tuning file: fails fast
    with pytest.raises(SystemExit):
        p4.tuned_setting("vqc", 1, tdir, tmp_path / "out")                  # wrong fold


def _kw(world, out):  # noqa: F811
    return dict(data=world["data"], fold=0, out_dir=world["tmp"] / out, folds_dir=world["folds"],
                cache_dir=world["cache"], inputs_mode="stand-in", limits=TINY, chunk_rows=500, log=lambda m: None)


@pytest.fixture(scope="module")
def e0_tuning(world):  # noqa: F811
    """A real E0 tuning file (mlp_p64, fold 0) written by the E0 runner itself."""
    out = world["tmp"] / "e0_for_priv4"
    e0.run(e0.Setting("mlp_p64"), 0, 0, data=world["data"], out_dir=out, folds_dir=world["folds"],
           models_dir=out / "models", cache_dir=world["cache"], inputs_mode="stand-in", limits=QUICK, test_shots=0,
           chunk_rows=500, log=lambda m: None)
    return out / "tuning"


@pytest.mark.parametrize("eps", [8.0, math.inf])
def test_one_run_end_to_end(world, e0_tuning, eps):  # noqa: F811
    r = p4.run("mlp_p64", eps, 0, tuning_dir=e0_tuning, **_kw(world, "priv4"))
    assert r["status"] == "preliminary" and r["format"] == p4.FORMAT
    assert r["tuning"]["file"].endswith("E0-ciciot2023-mlp_p64-c8.top8-A-f0.json")
    assert r["tuning"]["commit"] == read_json(e0_tuning.parent / "runs" / "E0-ciciot2023-mlp_p64-c8.top8-A-f0-s0.json"
                                              )["environment"]["git"]["commit"]
    tr = r["training"]
    assert tr["lr"] == pytest.approx(float(r["tuning"]["settings"]["lr"]))
    assert 1 <= tr["epochs_run"] <= 2 and len(tr["history"]) == tr["epochs_run"]
    assert all(0.0 <= h["clipped_share"] <= 1.0 for h in tr["history"])
    if math.isinf(eps):
        assert tr["noise_multiplier"] == 0.0 and tr["epsilon"] is None and tr["clip"] is None
        assert all(h["clipped_share"] == 0.0 for h in tr["history"])
    else:
        assert tr["noise_multiplier"] > 0 and 0 < tr["epsilon"] <= eps * 1.0001
    for k in ("c8_macro_f1", "mean_detection_fpr_1pct", "c8_macro_f1_no_twin"):
        assert 0.0 <= r["primary"][k] <= 1.0
    assert r["rows"]["train"] > 0 and r["thresholds"]
    path = world["tmp"] / "priv4" / "runs" / f"{r['run_id']}.json"
    assert path.is_file() and r["run_id"].endswith(".smoke")                # limited runs never look like real ones
    assert p4.run("mlp_p64", eps, 0, tuning_dir=e0_tuning, **_kw(world, "priv4"))["finished"] == r["finished"]


def test_logreg_tuned_then_trained(world):  # noqa: F811
    kw = _kw(world, "priv4_lr")
    t = p4.tune_logreg(**kw)
    assert t["n_trials"] == 2 and t["chosen"] in (0, 1) and t["status"] == "preliminary"
    assert all("val_c8_macro_f1" in tr for tr in t["trials"])
    r = p4.run("logreg", 1.0, 0, **kw)
    assert r["tuning"]["chosen"] == t["chosen"] and r["model"]["n_params"] == 8 * len(r["setting"]["names"]) + 8
    assert 0 < r["training"]["epsilon"] <= 1.0001


def test_rejects_models_outside_the_plan(world):  # noqa: F811
    with pytest.raises(SystemExit):
        p4.run("mlp_large", 8.0, 0, **_kw(world, "priv4_bad"))
    assert np.isfinite(p4.DELTA)


def test_summary_pairs_seeds_and_reports_missing(tmp_path):
    from experiments import priv4_summary as ps
    runs = {}
    for s in range(3):
        for e, f1 in (("inf", 0.50 + 0.01 * s), ("8", 0.45 + 0.01 * s), ("1", 0.30)):
            runs[("mlp_p64", e, s)] = {"model": {"n_params": 59},
                                       "primary": {k: f1 for k in ps.MEASURES},
                                       "training": {"epsilon": None, "epochs_run": 3, "clipped_share": 0.5}}
    out = ps.summarise(runs, seeds=range(3))
    row = next(r for r in out["rows"] if r["model"] == "mlp_p64" and r["epsilon"] == "8")
    assert row["lost_c8_macro_f1"]["mean"] == pytest.approx(0.05) and row["lost_c8_macro_f1"]["seeds"] == [0, 1, 2]
    one = next(r for r in out["rows"] if r["model"] == "mlp_p64" and r["epsilon"] == "1")
    assert one["lost_c8_macro_f1"]["mean"] == pytest.approx(0.21)
    assert "mlp_p64 eps 4 seed 0" in out["missing"] and "vqc eps inf seed 2" in out["missing"]
    md = ps.markdown(out)
    assert "`mlp_p64` | 59" in md
    assert len(ps.figures(out, tmp_path)) == 2
