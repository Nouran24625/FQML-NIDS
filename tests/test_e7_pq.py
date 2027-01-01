"""E7: federated training in separate processes over the post-quantum channel, and the attacks on its link."""
import json

import numpy as np
import pytest

from fqml.pq.primitives import SignatureError

pytest.importorskip("torch")

from experiments import e7_link_attacks as attacks  # noqa: E402
from experiments import e7_pq_federated as e7  # noqa: E402

try:
    import oqs  # noqa: F401
    PQ = True
except Exception:
    PQ = False
QUICK = dict(split="iid", sites=3, sites_per_round=2, rounds=2, local_steps=2, batch=8, rows_per_type=10,
             log=lambda m: None)


def test_the_server_draws_what_the_batched_loop_draws():
    """From row counts alone the server picks the same sites and rows as run_fedavg, round after round."""
    from fqml.fl.batched import client_batches
    rng = np.random.default_rng(0)
    parts = [np.sort(p) for p in np.array_split(rng.permutation(500), [40, 41, 200])]     # one site has a single row
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(4):
        chosen, pos = e7.draw_round(a, [len(p) for p in parts], 3, 5, 8)
        want = np.sort(b.choice(len(parts), 3, replace=False))                             # run_fedavg's two lines
        batches = np.stack([client_batches(parts[k], 5, 8, b) for k in want])
        assert chosen.tolist() == want.tolist()
        for i, k in enumerate(chosen):
            assert np.array_equal(parts[k][pos[int(k)]], batches[i])


def test_processes_equal_the_batched_loop_and_settings_do_not_change_the_weights(tmp_path):
    protected = "default" if PQ else "classical"
    loop = e7.run("mlp_p64", protected, check_loop=True, out=tmp_path, **QUICK)
    assert loop["against_batched_loop"]["passed"], loop["against_batched_loop"]
    assert 0 <= loop["against_batched_loop"]["max_logit_diff"] <= 1e-7
    none = e7.run("mlp_p64", "none", out=tmp_path, **QUICK)
    safe = e7.run("mlp_p64", protected, out=tmp_path, **QUICK)
    slow = e7.run("mlp_p64", protected, "slow", out=tmp_path, **QUICK)
    assert none["final_sha256"] == safe["final_sha256"] == slow["final_sha256"]
    assert all(r["sites_agree"] for r in (none, safe, slow))
    raw = 2 * 2 * none["params"]["n_params"] * 4
    assert none["bytes"]["raw_weights_per_round"] == raw < none["bytes"]["per_round"] < safe["bytes"]["per_round"]
    assert slow["seconds"]["round_median"] > 0.2                       # one 200 ms round trip at least
    assert e7.run("mlp_p64", "none", out=tmp_path, **QUICK)["finished"] == none["finished"]       # skipped

    for other in ({"local_steps": 3}, {"batch": 9}, {"lr": 0.5}, {"rows_per_type": 11}, {"sites_per_round": 3}):
        name = next(iter(other))                                       # same run ID, other settings: never reused
        with pytest.raises(SystemExit, match=f"other settings: {name} "):
            e7.run("mlp_p64", "none", out=tmp_path, **{**QUICK, **other})

    t = e7.summary(tmp_path)["table"]
    assert t["weights equal to none"].dropna().all() and (t["batched loop check"].dropna() == "PASS").all()
    text = (tmp_path / "E7_tables.md").read_text()
    assert "Synthetic rows" in text and "no packet loss" in text

    path = next(p for p in (tmp_path / "runs").glob("*.json") if ".slow" in p.name)     # a wrong weight is loud
    bad = json.loads(path.read_text())
    bad["final_sha256"] = "0" * 64
    path.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="fail a weight check"):
        e7.summary(tmp_path)


def test_the_loop_check_looks_at_the_logits_too():
    """Weights within the tolerance are not enough: inputs of 1e6 turn a shift of 5e-8 into a visible change of the
    logits (equivalence.compare_modes fails such a pair as well)."""
    import torch
    from fqml.fl.batched import run_fedavg
    rng = np.random.default_rng(0)
    X, y = rng.uniform(0, 1e6, (60, 8)), rng.integers(0, 8, 60)
    parts, w = np.array_split(np.arange(60), 3), torch.ones(8, dtype=torch.float64)
    job = {"model": "logreg", "n_in": 8, "n_classes": 8, "seed": 0, "dtype": "float64", "sites_per_round": 3,
           "rounds": 1, "local_steps": 2, "batch": 8, "lr": 0.01}
    ref = run_fedavg(e7._build(job), X, y, parts, rounds=1, clients_per_round=3, local_steps=2, batch_size=8, lr=0.01,
                     class_weights=w, seed=0, dtype=torch.float64)
    same = {n: p.numpy().copy() for n, p in ref.params.items()}
    good = e7.against_batched_loop(job, X, y, parts, w, same)
    assert good["equal"] and good["weights_moved"] and good["max_logit_diff"] == 0
    off = e7.against_batched_loop(job, X, y, parts, w, {n: v + 5e-8 for n, v in same.items()})
    assert off["max_weight_diff"] <= 1e-7 < off["max_logit_diff"] and not off["equal"]


def test_the_committed_runs_are_reused_only_with_their_own_settings():
    """The files of 24 Dec do not store rows_per_type; they used 5 local steps, and the default is 50."""
    said = []
    r = e7.run("mlp_p64", "none", local_steps=5, log=said.append)
    assert "already finished" in said[0] and "rows_per_type" not in r["setting"]
    with pytest.raises(SystemExit, match=r"local_steps 5 \(asked for 50\)"):
        e7.run("mlp_p64", "none", log=said.append)
    with pytest.raises(SystemExit, match=r"rows_per_type 200 \(asked for 100\)"):
        e7.run("mlp_p64", "none", local_steps=5, rows_per_type=100, log=said.append)


def test_a_model_signed_for_another_run_is_refused():
    with pytest.raises(SignatureError, match="another run"):
        e7._check_run({"run_token": "a"}, "b")
    with pytest.raises(SignatureError):
        e7._check_run({"run_token": "a"}, None)


def test_a_failing_process_stops_the_run_and_says_why(tmp_path):
    with pytest.raises(RuntimeError, match="no_such_model"):
        e7.run("no_such_model", "none", out=tmp_path, **QUICK)
    assert not list(tmp_path.glob("runs/*.json"))


@pytest.mark.parametrize("name", ["none", "classical"] + (["default"] if PQ else []))
def test_attacks_on_the_link(name):
    res = attacks.run_all([name], log=lambda m: None)
    assert res["unexpected"] == [] and len(res["results"]) == len(attacks.ATTACKS)
    assert "| read the weights |" in attacks.to_markdown(res, [name])
    if name == "none":                                       # the check can see both directions when nothing is sealed
        assert res["results"][0]["reason"] == "read the global models and the site's updates"


def test_attacks_on_the_messages_of_a_federated_run(tmp_path, monkeypatch):
    """--keep-messages keeps what the run sent, and the same attacks run on it with the same outcomes."""
    monkeypatch.setattr(attacks, "REAL", {})
    kept = tmp_path / "messages.npz"
    few = {**QUICK, "sites_per_round": 3, "rounds": 3}
    r = e7.run("mlp_p64", "classical", out=tmp_path, keep_messages=kept, **few)
    assert attacks.use_messages(kept) == r["run_id"]
    start = {n: p.detach().numpy() for n, p in e7._build({"model": "mlp_p64", "n_in": 8, "n_classes": 8, "seed": 0,
                                                          "dtype": "float32"}).named_parameters()}
    assert all(np.array_equal(attacks.model(0)[n], v) for n, v in start.items())     # round 0 is the first model
    assert not any(np.array_equal(attacks.model(10)[n], v) for n, v in start.items())
    for name in ("none", "classical"):
        res = attacks.run_all([name], log=lambda m: None)
        assert res["unexpected"] == []
    with pytest.raises(SystemExit, match="every site in every round"):
        e7.run("mlp_p64", "classical", out=tmp_path / "x", keep_messages=kept, **QUICK)


def test_loop_drift_compares_both_modes_and_the_stored_run(tmp_path):
    """experiments.e7_loop_drift: batched against sequential by rounds, and the sequential result against a run file."""
    from experiments import e7_loop_drift as d
    small = dict(model="mlp_p64", rounds=2, local_steps=2, batch=8, rows_per_type=10)
    r = d.drift(**small)
    assert [x["rounds"] for x in r["by_rounds"]] == [1, 2]
    assert all(x["batched_vs_sequential_max_weight_diff"] < 1e-10 for x in r["by_rounds"])
    rid = e7.run_id("mlp_p64", "default", "lan", "synthetic", "sites", "A", 0, 0, 2, 10, "float64")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / f"{rid}.json").write_text(json.dumps(
        {"run_id": rid, "final_sha256": r["sequential_sha256"], "against_batched_loop": {"max_weight_diff": 0.0}}))
    r = d.drift(**small, out=tmp_path)
    assert r["process_run_equals_sequential_bit_for_bit"] is True
    assert "bit for bit" in d.to_markdown(r)
