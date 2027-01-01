"""Membership inference Stage 1 (PREREG_MIA): fqml/privacy/mia.py, experiments/mia_stage1.py and its summary.
Synthetic data and the small made-up dataset of the E0 runner tests only; no real run."""
import json
import math

import numpy as np
import pytest
import torch

pytest.importorskip("scipy")
from experiments import mia_stage1 as s1  # noqa: E402
from experiments import mia_stage1_summary as summ  # noqa: E402
from experiments.priv5_fed_audit import run_fed_audit  # noqa: E402
from fqml.exp.results import read_json  # noqa: E402
from fqml.models.mlp import MatchedMLP  # noqa: E402
from fqml.privacy import mia  # noqa: E402
from fqml.privacy.audit import make_canaries, run_audit  # noqa: E402
from fqml.quantum.torch_sim import TorchVQC  # noqa: E402
from test_e0_runner import world  # noqa: E402,F401  (module fixture: the made-up cleaned dataset)


# ---- row sets ---------------------------------------------------------------------------------------------------
def _synthetic(n_types=4, rows_per_type=2_000, seed=0, big_groups=True):
    """Row ids 0..n-1 in contiguous types; keys with many small groups and, optionally, a few very large ones."""
    rng = np.random.default_rng(seed)
    ranges, keys = {}, []
    for t in range(n_types):
        a = t * rows_per_type
        ranges[f"T{t}"] = (a, a + rows_per_type)
        k = rng.integers(0, 1_500, rows_per_type).astype(np.uint64) + np.uint64(t * 10_000)
        if big_groups:
            k[: rows_per_type // 2] = np.uint64(t * 10_000 + 9_000) + rng.integers(0, 3, rows_per_type // 2).astype(
                np.uint64)
        keys.append(k)
    return np.arange(n_types * rows_per_type), np.concatenate(keys), ranges


def test_equal_shares_water_fills():
    assert mia.equal_shares({"a": 100, "b": 100, "c": 100}, 30) == {"a": 10, "b": 10, "c": 10}
    assert mia.equal_shares({"a": 100, "b": 100, "c": 100}, 31) == {"a": 11, "b": 10, "c": 10}
    assert mia.equal_shares({"a": 2, "b": 100, "c": 100}, 30) == {"a": 2, "b": 14, "c": 14}
    assert sum(mia.equal_shares({"a": 1, "b": 1}, 10).values()) == 2        # not enough: every cap reached


def test_row_sets_are_disjoint_one_per_group_and_in_ratio():
    pool, keys, ranges = _synthetic()
    rs = mia.draw_row_sets(pool, keys, ranges, members=400, seed=3)
    m, n, r = rs.members, rs.nonmembers, rs.reference
    assert (len(m), len(n), len(r)) == (400, 800, 800)
    allrows = np.concatenate([m, n, r])
    assert len(np.unique(allrows)) == len(allrows)
    k = keys[allrows]
    assert len(np.unique(k)) == len(k)                      # no twin group in two sets, nor twice in one
    tm, tn, tr = (rs.type_of(ranges, x) for x in (m, n, r))
    for t in range(4):
        assert (tn == t).sum() == 2 * (tm == t).sum() == (tr == t).sum()
    assert mia.draw_row_sets(pool, keys, ranges, members=400, seed=3).members.tolist() == m.tolist()   # seeded
    assert mia.draw_row_sets(pool, keys, ranges, members=400, seed=4).members.tolist() != m.tolist()


def test_short_type_gives_its_share_to_the_others():
    pool, keys, ranges = _synthetic()
    a, b = ranges["T0"]
    keys = keys.copy()
    keys[a:b] = np.uint64(77_000) + (np.arange(b - a) % 50).astype(np.uint64)     # T0: 50 groups -> 10 members
    rs = mia.draw_row_sets(pool, keys, ranges, members=400, seed=0)
    assert rs.per_type["T0"]["members"] == 10 and rs.per_type["T0"]["short"]
    assert len(rs.members) == 400 and {rs.per_type[t]["members"] for t in ("T1", "T2", "T3")} == {130}


def test_groups_in_several_types_are_left_out():
    pool, keys, ranges = _synthetic()
    keys = keys.copy()
    keys[0] = keys[2_000] = np.uint64(123_456_789)           # one group with a row in T0 and in T1
    rs = mia.draw_row_sets(pool, keys, ranges, members=400, seed=0)
    assert rs.excluded["groups_in_several_types"] == 1 and rs.excluded["rows_in_those_groups"] == 2
    used = np.concatenate([rs.members, rs.nonmembers, rs.reference])
    assert 0 not in used and 2_000 not in used


def test_members_and_nonmembers_come_from_the_same_groups_distribution():
    """With a few huge duplicate groups, members drawn first would take them; shuffling before the cut makes the
    two sets exchangeable, so the share of rows from huge groups is the same in both (over many seeds)."""
    pool, keys, ranges = _synthetic(n_types=1, rows_per_type=4_000, big_groups=True)
    big = keys >= np.uint64(9_000)
    share_m, share_n = [], []
    for seed in range(200):
        rs = mia.draw_row_sets(pool, keys, ranges, members=60, seed=seed)
        share_m.append(big[rs.members].mean())
        share_n.append(big[rs.nonmembers].mean())
    assert abs(np.mean(share_m) - np.mean(share_n)) < 0.003
    assert np.mean(share_m) > 0                                  # the big groups are drawn at all


def test_matched_nonmembers_same_type_and_ratio():
    pool, keys, ranges = _synthetic()
    rs = mia.draw_row_sets(pool, keys, ranges, members=400, seed=1)
    tof = (lambda rows: rs.type_of(ranges, rows))
    client = rs.members[::10]
    got, ratio = mia.matched_nonmembers(client, rs.nonmembers, tof, seed=1)
    assert ratio == 2.0 and len(got) == 2 * len(client) and np.isin(got, rs.nonmembers).all()
    for t in range(4):
        assert (tof(got) == t).sum() == 2 * (tof(client) == t).sum()
    few = rs.nonmembers[tof(rs.nonmembers) != 0]
    few = np.concatenate([few, rs.nonmembers[tof(rs.nonmembers) == 0][:5]])    # type 0: 5 non-members only
    got, ratio = mia.matched_nonmembers(client, few, tof, seed=1)
    n0 = (tof(client) == 0).sum()
    assert ratio == pytest.approx(5 / n0) and (tof(got) == 0).sum() == 5
    for t in (1, 2, 3):                                           # lowered equally for every type
        assert (tof(got) == t).sum() == math.floor(ratio * (tof(client) == t).sum() + 1e-9)


# ---- metrics ----------------------------------------------------------------------------------------------------
def test_auc_and_tpr_at_fpr():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    s_in, s_out = rng.normal(0.3, 1, 500), rng.normal(0, 1, 1_000)
    s_in[:20] = s_out[:20]                                         # ties
    want = roc_auc_score(np.r_[np.ones(500), np.zeros(1_000)], np.r_[s_in, s_out])
    assert mia.auc(s_in, s_out) == pytest.approx(want)
    r = mia.tpr_at_fpr(s_in, s_out, 0.01)
    assert r["false_positives_allowed"] == 10 and r["fpr"] <= 0.01
    assert mia.tpr_at_fpr(np.arange(10.0) + 998.5, np.arange(1_000.0), 0.001)["tpr"] == 1.0   # above the 2nd largest
    assert mia.tpr_at_fpr(np.arange(10.0) + 997.5, np.arange(1_000.0), 0.001)["tpr"] == 0.9
    out = mia.attack_metrics(s_in, s_out, n_boot=200, seed=1)
    assert out["auc_ci95"][0] <= out["auc"] <= out["auc_ci95"][1] and out["auc_ci95"][0] <= out["auc_p05"]
    assert set(out) >= {"tpr_fpr_1pct", "tpr_fpr_0.1pct"}
    assert "tpr_fpr_0.1pct" not in mia.attack_metrics(s_in, s_out, fprs={"fpr_1pct": 0.01}, n_boot=10)
    no_leak = mia.attack_metrics(rng.normal(size=2_000), rng.normal(size=4_000), n_boot=200, seed=2)
    assert no_leak["auc_ci95"][0] < 0.5 < no_leak["auc_ci95"][1]


def test_loss_scores_use_exact_outputs_for_a_shot_vqc():
    x = torch.rand(40, 8).numpy() * np.pi
    y = np.random.default_rng(0).integers(0, 8, 40)
    exact = TorchVQC(8, 8, 2, seed=0)
    shot = TorchVQC(8, 8, 2, seed=0, shots=64)
    assert np.allclose(mia.loss_scores(exact, x, y), mia.loss_scores(shot, x, y), atol=1e-6)
    assert shot.shots == 64                                          # switched back on


# ---- section 7 rules ----------------------------------------------------------------------------------------------
def test_eps_on_curve():
    c = [(0.30, 0.0), (0.40, 1.0), (0.50, 2.0), (0.60, 4.0)]
    assert mia.eps_on_curve(c, 0.45) == (pytest.approx(1.5), 1)
    assert mia.eps_on_curve(c, 0.40) == (pytest.approx(1.0), 1)          # a vertex is one crossing
    assert mia.eps_on_curve(c, 0.70) == (None, 0)
    assert mia.eps_on_curve([(0.3, 0.0), (0.5, 1.0), (0.4, 2.0), (0.6, 3.0)], 0.45)[0] is None   # crosses 3 times
    assert mia.eps_on_curve([(0.3, 0.0), (0.4, 1.0), (0.4, 2.0)], 0.4)[0] is None                 # flat at f1


def test_compare_arms_steps():
    r = mia.compare_arms([0.40, 0.41, 0.42], [1.0, 1.1, 1.2], [0.41, 0.41, 0.41], [2.0, 2.0, 2.0])
    assert r["step"] == 1 and r["result"] == "a leaks less"
    r = mia.compare_arms([0.40, 0.41, 0.42], [1.0, 3.1, 1.2], [0.41, 0.41, 0.41], [2.0, 2.0, 2.0])
    assert r["result"] == "no difference shown"
    r = mia.compare_arms([0.40] * 3, [1.0] * 3, [0.45] * 3, [2.0] * 3)
    assert r["result"] == "not matched"                                   # federated: step 1 only
    ca = [[(0.20, 0.1), (0.30, 0.5), (0.35, 1.0), (0.40, 2.0)]] * 3
    cb = [[(0.25, 0.2), (0.33, 1.0), (0.40, 2.5), (0.45, 4.0)]] * 3
    r = mia.compare_arms([0.40] * 3, [2.0] * 3, [0.45] * 3, [4.0] * 3, curves_a=ca, curves_b=cb)
    assert r["step"] == 2 and r["range"] == [0.25, 0.40] and r["macro_f1"] == pytest.approx(0.325)
    assert r["result"] == "a leaks less"
    r = mia.compare_arms([0.40] * 3, [2.0] * 3, [0.60] * 3, [4.0] * 3, curves_a=ca,
                         curves_b=[[(0.5, 1.0), (0.6, 2.0), (0.7, 3.0), (0.8, 4.0)]] * 3)
    assert r["result"] == "not matched"                                   # no common range
    ceil = [4.19] * 3
    assert mia.compare_arms([0.4] * 3, ceil, [0.4] * 3, ceil)["result"] == "no difference shown"


def test_compare_point_to_curve():
    curve = [[(0.20, 0.1), (0.30, 0.5), (0.35, 1.0), (0.40, 2.0)]] * 3
    r = mia.compare_point_to_curve([0.30] * 3, [0.2] * 3, [0.40] * 3, [2.0] * 3, curve)
    assert r["step"] == 2 and r["result"] == "supported"
    r = mia.compare_point_to_curve([0.30] * 3, [0.6] * 3, [0.40] * 3, [2.0] * 3, curve)
    assert r["result"] == "not supported"
    r = mia.compare_point_to_curve([0.395] * 3, [2.5] * 3, [0.40] * 3, [2.0] * 3, curve)
    assert r["step"] == 1 and r["result"] == "not supported"
    assert mia.compare_point_to_curve([0.9] * 3, [0.1] * 3, [0.4] * 3, [2.0] * 3, curve)["result"] == "not matched"


# ---- the audit code paths, extended -------------------------------------------------------------------------------
def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    X = (rng.random((n, 8)) * np.pi).astype(np.float32)
    X[:, 0] = (y + rng.random(n)) * np.pi / 4
    return X, y


def test_run_audit_takes_given_canaries_and_returns_the_model():
    X, y = _data()
    can = make_canaries(50, 8, 4, seed=5)

    def build(s):
        return MatchedMLP(8, 4, target_params=64, seed=s)
    kw = dict(target_epsilon=math.inf, seed=0, m=50, max_epochs=2, batch_size=64, lr=0.01)
    plain = run_audit(build, X, y, 4, **kw)
    same, net, res = run_audit(build, X, y, 4, canaries=make_canaries(50, 8, 4, seed=0), return_model=True, **kw)
    assert plain == same and isinstance(net, MatchedMLP) and res.steps > 0   # default = make_canaries(m, .., seed)
    other = run_audit(build, X, y, 4, canaries=can, **kw)
    assert other["canaries_included"] == int(can[2].sum())


def test_fed_audit_takes_given_canaries_and_returns_both_models():
    X, y = _data()
    parts = [np.sort(p) for p in np.array_split(np.random.default_rng(0).permutation(len(y)), 4)]
    kw = dict(m=40, rounds=2, clients_per_round=4, local_steps=3, batch_size=16, lr=0.01, seed=0)
    plain = run_fed_audit(MatchedMLP(8, 4, target_params=64, seed=0), X, y, parts, 4, **kw)
    same, glob, local = run_fed_audit(MatchedMLP(8, 4, target_params=64, seed=0), X, y, parts, 4,
                                      canaries=make_canaries(40, 8, 4, seed=0), return_models=True, **kw)
    assert plain == same
    assert not torch.allclose(next(glob.parameters()), next(local.parameters()))    # the next update moved on


def test_dp_fit_early_stopping_uses_exact_outputs():
    from fqml.privacy.dpsgd import _macro_f1
    X, y = _data(n=200)
    Xt = torch.as_tensor(X)
    exact, shot = TorchVQC(8, 4, 2, seed=0), TorchVQC(8, 4, 2, seed=0, shots=32)
    assert _macro_f1(exact, Xt, y, 4) == _macro_f1(shot, Xt, y, 4) and shot.shots == 32


# ---- the runner end to end, on the made-up dataset ---------------------------------------------------------------
@pytest.fixture(scope="module")
def tuning(world):  # noqa: F811
    """E0-style fold-0 tuning files for the three models (PRIV-4's reader, experiments.priv4_pilot.tuned_setting)."""
    tdir = world["tmp"] / "mia_e0" / "tuning"
    tdir.mkdir(parents=True)
    for m, lr in (("vqc", 0.02), ("vqc_noent", 0.05), ("mlp_p64", 0.01)):
        (tdir / f"E0-ciciot2023-{m}-c8.top8-A-f0.json").write_text(json.dumps(
            {"run_id": f"E0-ciciot2023-{m}-c8.top8-A-f0-s0", "fold": 0, "protocol": "A", "chosen": 0,
             "chosen_settings": {"lr": lr}}))
    return tdir


def _kw(world, tuning, out="mia"):  # noqa: F811
    return dict(data=world["data"], out_dir=world["tmp"] / out, tuning_dir=tuning, folds_dir=world["folds"],
                cache_dir=world["cache"], inputs_mode="stand-in", sizes=s1.SMOKE, chunk_rows=500, log=lambda m: None)


def test_run_list_and_names():
    assert len(s1.all_runs()) == 120                     # (3 x 6 + 2) arms x 3 seeds x 2 canary kinds
    assert s1.run_id("vqc", "fed10", 2) == "MIA1-ciciot2023-vqc-c8.top8.fed10.primary-A-f0-s2"
    assert s1.audit_ceiling(1_000) == pytest.approx(4.19, abs=0.005)           # section 5
    with pytest.raises(SystemExit):
        s1.check_run("mlp_p64", "shots1024", "primary")


def test_full_run_needs_the_gate1_record(world, tuning):  # noqa: F811
    kw = _kw(world, tuning, "mia_gate")
    kw["sizes"] = None
    with pytest.raises(SystemExit, match="Gate 1"):
        s1.run("mlp_p64", "exact", 0, **kw)
    assert not (world["tmp"] / "mia_gate").exists()


@pytest.mark.parametrize("model,arm,canaries", [("mlp_p64", "exact", "primary"), ("mlp_p64", "dp4", "primary"),
                                                ("mlp_p64", "fed10", "primary"), ("vqc", "fed50", "secondary"),
                                                ("vqc", "shots1024", "primary")])
def test_one_run_end_to_end(world, tuning, model, arm, canaries):  # noqa: F811
    r = s1.run(model, arm, 0, canaries, **_kw(world, tuning))
    assert r["status"] == "preliminary" and r["run_id"].endswith(".smoke") and r["smoke"]
    rs = r["row_sets"]
    assert rs["members"] > 0 and rs["nonmembers"] == 2 * rs["members"] == rs["reference"]
    assert r["canaries"]["kind"] == canaries and 0 < r["canaries"]["included"] < r["canaries"]["m"]
    whos = ("outsider", "curious_server") if arm in s1.FED_ARMS else ("outsider",)
    for who in whos:
        a = r["audit"][who]
        assert a["guesses"] == 2 * r["canaries"]["k"] and 0 <= a["empirical_epsilon_lower_bound"]
    if arm == "dp4":
        assert r["training"]["noise_multiplier"] > 0 and r["audit"]["passes"] in (True, False)
    if arm == "shots1024":
        assert r["training"]["shots"] == 1024 and r["model"]["settings"]["shots"] == 1024
    if canaries == "primary":
        for who in whos:
            att = r["attacks"][who]
            assert 0 <= att["auc"] <= 1 and att["members"] > 0
        assert ("tpr_fpr_0.1pct" in r["attacks"]["outsider"])
        if arm in s1.FED_ARMS:
            cs = r["attacks"]["curious_server"]
            assert "tpr_fpr_0.1pct" not in cs and cs["nonmembers"] == 2 * cs["members"]
        assert 0 <= r["validation"]["c8_macro_f1"] <= 1
    else:
        assert r["attacks"] is None and r["validation"] is None
    again = s1.run(model, arm, 0, canaries, **_kw(world, tuning))
    assert again["finished"] == r["finished"]                              # finished runs are skipped


def test_same_seed_same_records_across_arms(world, tuning):  # noqa: F811
    a = s1.run("mlp_p64", "exact", 1, **_kw(world, tuning, "mia_seed"))
    b = s1.run("vqc", "fed10", 1, **_kw(world, tuning, "mia_seed"))
    for k in ("members_sha256", "nonmembers_sha256", "reference_sha256"):
        assert a["row_sets"][k] == b["row_sets"][k]
    c = s1.run("mlp_p64", "exact", 2, **_kw(world, tuning, "mia_seed"))
    assert c["row_sets"]["members_sha256"] != a["row_sets"]["members_sha256"]


GATE1 = "https://github.com/Nouran24625/FQML-NIDS/pull/132#issuecomment-1234567890"
FULL_SIZES = dict(vars(s1.Sizes()))
SMOKE_SIZES = dict(vars(s1.SMOKE))


def _record(model, arm, seed, f1, eps, *, auc=0.5, smoke=False, dirty=False, gate1=GATE1, commit="a" * 40,
            slurm=True):
    """A run file with the keys the runner writes (provenance included)."""
    fed = arm in s1.FED_ARMS
    aud = {"outsider": {"empirical_epsilon_lower_bound": eps, "correct": 100, "guesses": 200}}
    att = {"outsider": {"auc": auc, "auc_ci95": [auc - 0.01, auc + 0.01], "tpr_fpr_1pct": {"tpr": 0.01},
                        "tpr_fpr_0.1pct": {"tpr": 0.001}}}
    if fed:
        aud["curious_server"] = {"empirical_epsilon_lower_bound": eps + 1, "correct": 100, "guesses": 200}
        att["curious_server"] = {"auc": auc, "auc_ci95": [auc, auc], "tpr_fpr_1pct": {"tpr": 0.01}}
    if arm.startswith("dp"):
        aud.update({"passes": True, "accountant_epsilon": float(arm[2:])})
    rid = s1.run_id(model, arm, seed) + (".smoke" if smoke else "")
    return rid, {"format": s1.FORMAT, "status": "preliminary", "run_id": rid, "smoke": smoke,
                 "sizes": SMOKE_SIZES if smoke else FULL_SIZES,
                 "gate1": None if smoke else s1.gate1_record(gate1) or {"kind": "text", "ref": gate1},
                 "setting": {"model": model, "arm": arm, "canaries": "primary", "seed": seed},
                 "audit": aud, "attacks": att, "validation": {"c8_macro_f1": f1, "attack_recall_fpr_1pct": 0.9},
                 "inputs": {"data": {"sha256_recorded": "d" * 64}},
                 "environment": {"git": {"commit": commit, "dirty": dirty, "changed": ["x.py"] if dirty else []},
                                 "lock_sha256": "e" * 64, "slurm": {"SLURM_JOB_ID": "9001"} if slurm else {}}}


def _write(folder, rid, r, name=None):
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "runs" / f"{name or rid}.json").write_text(json.dumps(r))


CURVE = {"dp1": (0.30, 0.1), "dp4": (0.35, 0.5), "dp8": (0.38, 1.0), "exact": (0.42, 2.0)}


def _clean_grid(folder, seeds=s1.SEEDS, **kw):
    for seed in seeds:
        for arm, (f1, eps) in CURVE.items():
            _write(folder, *_record("vqc", arm, seed, f1, eps, **kw))
            _write(folder, *_record("mlp_p64", arm, seed, f1 + 0.005, eps + 0.5, **kw))
        _write(folder, *_record("vqc", "fed10", seed, 0.40, 1.0, **kw))
        _write(folder, *_record("mlp_p64", "fed10", seed, 0.40, 1.5, **kw))
        _write(folder, *_record("vqc", "shots1024", seed, 0.36, 0.2, **kw))


def test_summary_clean_three_seed_control(tmp_path):
    _clean_grid(tmp_path)
    s = summ.summarise(tmp_path)
    assert s["runs"] == s["runs_in_tables"] == 3 * (4 + 4 + 2 + 1) and s["excluded"] == []
    assert s["status"] == "preliminary" and not s["smoke"]
    assert s["provenance"] == {"commit": "a" * 40, "lock_sha256": "e" * 64, "data_sha256": "d" * 64, "gate1": GATE1}
    by = {(c["kind"], c.get("a", c.get("model")), c.get("b"), c["arm"], c.get("attacker")): c for c in s["comparisons"]}
    assert by[("central", "vqc", "mlp_p64", "exact", "outsider")]["result"] == "a leaks less"
    assert by[("central", "vqc", "vqc_noent", "exact", "outsider")]["result"] == "incomplete"
    assert by[("federated", "vqc", "mlp_p64", "fed10", "outsider")]["result"] == "a leaks less"
    assert by[("federated", "vqc", "mlp_p64", "fed50", "outsider")]["result"] == "incomplete"
    assert by[("shots", "vqc", None, "shots1024", None)]["result"] == "supported"
    md = (tmp_path / "summary.md").read_text()
    assert "No leak verdict" in md and GATE1 in md and "SMOKE" not in md
    dp = [r for r in s["tables"] if r["arm"] == "dp4" and r["model"] == "vqc"][0]
    assert dp["dp_check"] == [True] * 3 and dp["seeds_done"] == 3
    assert read_json(tmp_path / "summary.json")["runs"] == s["runs"]


def test_summary_rejects_a_smoke_file_beside_a_full_one(tmp_path):
    """Kareem's first example: run.smoke.json with the same setting must not replace run.json."""
    rid, r = _record("vqc", "exact", 0, 0.4, 1.0)
    _write(tmp_path, rid, r)
    srid, sr = _record("vqc", "exact", 0, 0.9, 0.0, smoke=True)
    _write(tmp_path, srid, sr)
    with pytest.raises(SystemExit, match="two files for"):
        summ.summarise(tmp_path)


def test_summary_rejects_two_full_seeds_plus_a_smoke_seed(tmp_path):
    """Kareem's second example: two full seeds and a smoke file for the third are not three seeds."""
    for seed in (0, 1):
        _write(tmp_path, *_record("vqc", "exact", seed, 0.4, 1.0))
    _write(tmp_path, *_record("vqc", "exact", 2, 0.4, 1.0, smoke=True))
    with pytest.raises(SystemExit, match="mixes smoke"):
        summ.summarise(tmp_path)


def test_summary_rejects_a_smoke_file_dressed_as_a_full_one(tmp_path):
    srid, sr = _record("vqc", "exact", 0, 0.9, 0.0, smoke=True)
    sr["smoke"] = False                                              # fabricated flag, smoke sizes and name
    _write(tmp_path, srid, sr)
    with pytest.raises(SystemExit, match="smoke markers disagree"):
        summ.summarise(tmp_path)
    rid, r = _record("vqc", "exact", 0, 0.9, 0.0)
    r["sizes"] = SMOKE_SIZES                                          # full flag and name, smoke sizes
    (tmp_path / "runs" / f"{srid}.json").unlink()
    _write(tmp_path, rid, r)
    with pytest.raises(SystemExit, match="smoke markers disagree"):
        summ.summarise(tmp_path)


def test_summary_rejects_a_second_file_for_one_setting(tmp_path):
    """Kareem's third example: a later copy (from a dirty checkout) must not replace the clean run."""
    rid, r = _record("vqc", "exact", 0, 0.4, 1.0)
    _write(tmp_path, rid, r)
    _, dup = _record("vqc", "exact", 0, 0.9, 3.0, dirty=True)
    _write(tmp_path, rid, dup, name=f"{rid}.rerun")                    # another file name, same setting
    with pytest.raises(SystemExit, match="does not match"):
        summ.summarise(tmp_path)
    (tmp_path / "runs" / f"{rid}.rerun.json").unlink()
    dup["setting"]["seed"] = 1                                        # a file whose setting was edited
    _write(tmp_path, s1.run_id("vqc", "exact", 1), dup)
    with pytest.raises(SystemExit, match="does not match"):
        summ.summarise(tmp_path)


def test_summary_keeps_dirty_and_undocumented_runs_out_of_the_tables(tmp_path):
    _clean_grid(tmp_path)
    bad = {"dirty": _record("vqc", "exact", 0, 0.9, 9.0, dirty=True),
           "no_slurm": _record("vqc", "exact", 1, 0.9, 9.0, slurm=False),
           "no_gate1": _record("vqc", "exact", 2, 0.9, 9.0, gate1="Gate 1 signed off")}
    for rid, r in bad.values():
        _write(tmp_path, rid, r)                                      # replaces the clean file of that seed
    s = summ.summarise(tmp_path)
    reasons = {e["run_id"]: e["reasons"] for e in s["excluded"]}
    assert reasons[bad["dirty"][0]] == ["changed checkout"]
    assert reasons[bad["no_slurm"][0]] == ["not a workstation Slurm run (D14)"]
    assert reasons[bad["no_gate1"][0]] == ["no valid Gate 1 record"]
    row = [r for r in s["tables"] if r["model"] == "vqc" and r["arm"] == "exact"]
    assert not row                                                    # no vqc exact run is reportable
    by = {(c["kind"], c.get("a"), c.get("b"), c["arm"]): c for c in s["comparisons"] if c["kind"] == "central"}
    assert by[("central", "vqc", "mlp_p64", "exact")]["result"] == "incomplete"
    assert "Left out" in (tmp_path / "summary.md").read_text()


@pytest.mark.parametrize("field,kw", [("commit", {"commit": "b" * 40}),
                                      ("gate1", {"gate1": GATE1.replace("1234567890", "42")})])
def test_summary_needs_one_commit_and_one_gate1_record(tmp_path, field, kw):
    _clean_grid(tmp_path)
    _write(tmp_path, *_record("vqc", "exact", 0, 0.42, 2.0, **kw))
    with pytest.raises(SystemExit, match=f"differ in {field}"):
        summ.summarise(tmp_path)


def test_smoke_only_summary_is_labelled(tmp_path):
    _clean_grid(tmp_path, seeds=(0,), smoke=True)
    s = summ.summarise(tmp_path)
    assert s["smoke"] and s["status"] == "smoke" and "SMOKE RUNS ONLY" in s["note"]
    assert "SMOKE RUNS ONLY, NOT RESULTS" in (tmp_path / "summary.md").read_text().splitlines()[0]


def test_gate1_record_names_one_record():
    ok = s1.gate1_record(GATE1)
    assert ok == {"kind": "github", "ref": GATE1}
    assert s1.gate1_record(GATE1.replace("Nouran24625/FQML-NIDS", "nouran24625/fqml-nids"))["ref"] == GATE1
    assert s1.gate1_record("https://github.com/Nouran24625/FQML-NIDS/pull/132#pullrequestreview-99")
    line = s1.gate1_record("0123456789abcdef0123456789abcdef01234567:docs/DECISIONS.md#L1010")
    assert line["path"] == "docs/DECISIONS.md" and line["line"] == 1010
    for bad in ("Gate 1 signed off", "yes", "#132", "https://github.com/Nouran24625/FQML-NIDS/pull/132",
                "https://github.com/someone/else/pull/1#issuecomment-1", "0123abc:docs/DECISIONS.md#L3",
                "0123456789abcdef0123456789abcdef01234567:../x#L1", None, ""):
        assert s1.gate1_record(bad) is None, bad


def test_full_run_refuses_a_plain_gate1_string_and_a_dirty_checkout(world, tuning, monkeypatch):  # noqa: F811
    kw = _kw(world, tuning, "mia_gate2")
    kw["sizes"] = None
    with pytest.raises(SystemExit, match="Gate 1"):
        s1.run("mlp_p64", "exact", 0, gate1="signed off", **kw)
    import fqml.exp.results as res
    monkeypatch.setattr(res, "git_state", lambda: {"commit": "a" * 40, "dirty": True, "changed": ["fqml/x.py"]})
    with pytest.raises(SystemExit, match="D14"):
        s1.run("mlp_p64", "exact", 0, gate1=GATE1, **kw)
    assert not (world["tmp"] / "mia_gate2").exists()


def test_runner_never_mixes_smoke_and_full_runs_in_one_folder(world, tuning, tmp_path):  # noqa: F811
    kw = _kw(world, tuning)
    kw["out_dir"] = tmp_path
    _write(tmp_path, *_record("vqc", "exact", 0, 0.4, 1.0))            # a full-size file in the folder
    with pytest.raises(SystemExit, match="never share a folder"):
        s1.run("mlp_p64", "exact", 0, **kw)


def test_mia_ids_stay_out_of_the_e0_results_log():
    """MIA1 files are pilot files: the shared run-ID parser (INTERFACES section 5) does not take them, so
    fqml.exp.results.build_log cannot put them into results_log.csv."""
    from fqml.utils.run_id import parse_run_id
    with pytest.raises(ValueError):
        parse_run_id(s1.run_id("vqc", "fed10", 0))
