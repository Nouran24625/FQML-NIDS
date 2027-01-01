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


def test_summary_tables_and_comparisons(tmp_path):
    """The summary on hand-made run files (the same keys the runner writes)."""
    runs = tmp_path / "runs"
    runs.mkdir()

    def write(model, arm, seed, f1, eps, auc=0.5):
        fed = arm in s1.FED_ARMS
        aud = {"outsider": {"empirical_epsilon_lower_bound": eps, "correct": 100, "guesses": 200}}
        att = {"outsider": {"auc": auc, "auc_ci95": [auc - 0.01, auc + 0.01], "tpr_fpr_1pct": {"tpr": 0.01},
                            "tpr_fpr_0.1pct": {"tpr": 0.001}}}
        if fed:
            aud["curious_server"] = {"empirical_epsilon_lower_bound": eps + 1, "correct": 100, "guesses": 200}
            att["curious_server"] = {"auc": auc, "auc_ci95": [auc, auc], "tpr_fpr_1pct": {"tpr": 0.01}}
        if arm.startswith("dp"):
            aud.update({"passes": True, "accountant_epsilon": float(arm[2:])})
        (runs / f"{s1.run_id(model, arm, seed)}.json").write_text(json.dumps({
            "format": s1.FORMAT, "setting": {"model": model, "arm": arm, "canaries": "primary", "seed": seed},
            "audit": aud, "attacks": att, "validation": {"c8_macro_f1": f1, "attack_recall_fpr_1pct": 0.9}}))

    curve = {"dp1": (0.30, 0.1), "dp4": (0.35, 0.5), "dp8": (0.38, 1.0), "exact": (0.42, 2.0)}
    for seed in s1.SEEDS:
        for arm, (f1, eps) in curve.items():
            write("vqc", arm, seed, f1, eps)
            write("mlp_p64", arm, seed, f1 + 0.005, eps + 0.5)
        write("vqc", "fed10", seed, 0.40, 1.0)
        write("mlp_p64", "fed10", seed, 0.40, 1.5)
        write("vqc", "shots1024", seed, 0.36, 0.2)
    s = summ.summarise(tmp_path)
    assert s["runs"] == 3 * (4 + 4 + 2 + 1)
    by = {(c["kind"], c.get("a", c.get("model")), c.get("b"), c["arm"], c.get("attacker")): c for c in s["comparisons"]}
    assert by[("central", "vqc", "mlp_p64", "exact", "outsider")]["result"] == "a leaks less"
    assert by[("central", "vqc", "vqc_noent", "exact", "outsider")]["result"] == "incomplete"
    assert by[("federated", "vqc", "mlp_p64", "fed10", "outsider")]["result"] == "a leaks less"
    assert by[("federated", "vqc", "mlp_p64", "fed50", "outsider")]["result"] == "incomplete"
    assert by[("shots", "vqc", None, "shots1024", None)]["result"] == "supported"
    assert "No leak verdict" in (tmp_path / "summary.md").read_text()
    dp = [r for r in s["tables"] if r["arm"] == "dp4" and r["model"] == "vqc"][0]
    assert dp["dp_check"] == [True] * 3
    assert read_json(tmp_path / "summary.json")["runs"] == s["runs"]
