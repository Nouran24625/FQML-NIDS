"""Federated runs scored like E0 (experiments/fed_final.py) on the small made-up dataset of the E0 runner tests."""
import math

import numpy as np
import pytest

from experiments import fed_final
from fqml.exp import e0
from fqml.exp.results import RESULT_FORMAT, build_log, is_done, read_json
from fqml.utils.run_id import parse_run_id
from test_e0_runner import world  # noqa: F401  (pytest fixture: cleaned parquet, report, manifests A and B)


def kw(world, out, **extra):  # noqa: F811
    return {"data": world["data"], "out_dir": world["tmp"] / out, "e0_dir": world["tmp"] / "no_e0",
            "folds_dir": world["folds"], "cache_dir": world["cache"], "inputs_mode": "stand-in", "rounds": 2,
            "local_steps": 3, "limits": e0.Limits(), "test_shots": 0, "chunk_rows": 500, "log": lambda m: None,
            **extra}


def test_run_ids_carry_split_and_arm():
    rid = fed_final.run_id("mlp_p64", "sites", "fedavg", "A", 0, 1)
    assert rid == "E0-ciciot2023-mlp_p64-c8.top8.sites.fedavg-A-f0-s1"
    assert parse_run_id(fed_final.run_id("vqc", "dir0.5", "local", "B", 3, 0)).variant == "c8.top8.dir05.local"


def test_fixed_learning_rate_until_e0_tuned(tmp_path):
    assert fed_final.learning_rate("vqc", "A", 0, tmp_path) == (0.003, "fixed (no EXP-0 tuning file yet)")
    assert fed_final.learning_rate("mlp_p64", "B", 0, tmp_path)[0] == 0.01
    assert fed_final.learning_rate("vqc", "A", 0, tmp_path, lr=0.05) == (0.05, "command line")


def test_learning_rate_from_e0_tuning(tmp_path):
    path = e0.tuning_path(tmp_path, e0.Setting("vqc"), 2)
    path.parent.mkdir(parents=True)
    path.write_text('{"chosen": 3, "chosen_settings": {"lr": 0.02}}')
    lr, src = fed_final.learning_rate("vqc", "A", 2, tmp_path)
    assert lr == 0.02 and src.startswith("EXP-0 tuning")


@pytest.mark.parametrize("protocol", ["A", "B"])
def test_four_arms_scored_like_e0(world, protocol):  # noqa: F811
    out = fed_final.run("mlp_p64", "iid", protocol, 0, 0, **kw(world, f"fed_{protocol}"))
    assert set(out) == {"fedavg", "local", "central", "central_reset"}
    manifest = fed_final.load_manifest(world["folds"] / f"{world['data'].dataset}_{protocol}.json")
    block = len(fed_final.fold_rows(manifest, 0, "train"))      # EVAL-2's n_train: the training block, as in E0
    assert all(out[a]["rows"]["train_pool"] == block >= out[a]["rows"]["train"] for a in out)
    for arm in ("fedavg", "central", "central_reset"):
        r = out[arm]
        assert r["format"] == RESULT_FORMAT and r["status"] == "done"
        assert parse_run_id(r["run_id"]).variant == f"c8.top8.iid.{arm}"
        assert r["equivalence"]["equal"]
        t = r["test"]
        assert t["metrics_version"] == 1 and set(t["thresholds"]) == {"fpr_1pct", "fpr_0.1pct"}
        assert "no_twin" in t and "per_type" in t
        assert ("unseen" in t) == (protocol == "B")
        assert 0.0 <= t["all"]["c8"]["macro_f1"] <= 1.0 or math.isnan(t["all"]["c8"]["macro_f1"])
        assert r["params"]["partition"] == (None if arm in fed_final.POOLED else "iid")
        assert r["params"]["rounds"] == 2
        assert r["params"]["lr_from"].startswith("fixed")
    loc = out["local"]
    assert len(loc["clients"]) == loc["params"]["n_clients"] == len(loc["site_types"])
    assert all("test" in c and "thresholds" in c for c in loc["clients"])
    assert out["fedavg"]["params"]["clients_per_round"] == 20 and out["central"]["params"]["n_clients"] == 1
    reset, central, fedavg = out["central_reset"]["params"], out["central"]["params"], out["fedavg"]["params"]
    assert reset["n_clients"] == 1 and reset["optimizer"] == fedavg["optimizer"] != central["optimizer"]


def test_missing_arm_added_to_a_finished_run(world):  # noqa: F811
    first = fed_final.run("mlp_p64", "iid", "A", 3, 0, **kw(world, "fed_add", arms=("fedavg", "central")))
    both = fed_final.run("mlp_p64", "iid", "A", 3, 0, **kw(world, "fed_add", arms=("fedavg", "central_reset")))
    assert both["fedavg"]["finished"] == first["fedavg"]["finished"]          # kept, not trained again
    assert both["central_reset"]["status"] == "done"


def test_finished_runs_are_skipped_and_logged(world):  # noqa: F811
    first = fed_final.run("mlp_p64", "iid", "A", 1, 0, **kw(world, "fed_skip", arms=("fedavg",)))
    path = world["tmp"] / "fed_skip" / "runs" / f"{first['fedavg']['run_id']}.json"
    assert is_done(path)
    again = fed_final.run("mlp_p64", "iid", "A", 1, 0, **kw(world, "fed_skip", arms=("fedavg",)))
    assert again["fedavg"]["finished"] == first["fedavg"]["finished"]
    rows = build_log([world["tmp"] / "fed_skip"], out=world["tmp"] / "fed_log.csv")
    assert len(rows) == 1 and rows[0]["run_id"] == first["fedavg"]["run_id"]


def test_vqc_scored_with_shots(world):  # noqa: F811
    out = fed_final.run("vqc", "iid", "A", 0, 0, **kw(world, "fed_vqc", arms=("central",), test_shots=256))
    s = out["central"]["test_shots"]
    assert s["shots"] == 256 and s["metrics"]["metrics_version"] == 1
    assert read_json(world["tmp"] / "fed_vqc" / "runs" / f"{out['central']['run_id']}.json")["params"]["lr"] == 0.003
    assert np.isfinite(out["central"]["test"]["all"]["binary"]["fpr_1pct"]["attack_recall"])


def test_local_clients_scored_on_a_per_type_sample(world, monkeypatch):  # noqa: F811
    monkeypatch.setattr(fed_final, "LOCAL_EVAL_PER_TYPE", 20)
    out = fed_final.run("mlp_p64", "iid", "A", 2, 0, **kw(world, "fed_cap", arms=("fedavg", "local")))
    full, loc = out["fedavg"]["rows"], out["local"]["rows"]
    assert full["scored"].startswith("full") and full["test_scored"] == full["test"]
    assert loc["test_scored"] < full["test"] and loc["test_scored"] <= 20 * 10
    assert loc["val_scored"] <= 20 * 10


def test_pooled_arms_shared_by_every_split(world):  # noqa: F811
    first = fed_final.run("mlp_p64", "iid", "A", 4, 0, **kw(world, "fed_pool"))
    other = fed_final.run("mlp_p64", "dir0.5", "A", 4, 0, **kw(world, "fed_pool"))
    for arm in fed_final.POOLED:
        assert other[arm]["run_id"] == first[arm]["run_id"] and other[arm]["finished"] == first[arm]["finished"]
        assert parse_run_id(first[arm]["run_id"]).variant == f"c8.top8.iid.{arm}"
        assert first[arm]["params"]["partition"] is None
    assert parse_run_id(other["fedavg"]["run_id"]).variant == "c8.top8.dir05.fedavg"
