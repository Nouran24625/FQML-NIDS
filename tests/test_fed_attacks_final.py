"""Attack grid scored like E0 (experiments/fed_attacks_final.py) on the small made-up dataset of the E0 tests."""
import numpy as np
import pytest

from experiments import fed_attacks_final as fa
from experiments import fed_attacks_summary, fed_final
from fqml.exp import e0
from fqml.utils.run_id import parse_run_id
from test_e0_runner import world  # noqa: F401  (pytest fixture)


def kw(world, out, **extra):  # noqa: F811
    return {"data": world["data"], "out_dir": world["tmp"] / out, "e0_dir": world["tmp"] / "no_e0",
            "folds_dir": world["folds"], "cache_dir": world["cache"], "inputs_mode": "stand-in", "rounds": 2,
            "local_steps": 3, "chunk_rows": 500, "log": lambda m: None, **extra}


def test_run_id_carries_split_attack_and_aggregator():
    rid = fa.run_id("mlp_p3000", "dir0.5", "cs20web", "trimmed_mean", "B", 2, 1)
    assert rid == "E0-ciciot2023-mlp_p3000-c8.top8.dir05.cs20web.trimmed_mean-B-f2-s1"
    assert parse_run_id(rid).variant == "c8.top8.dir05.cs20web.trimmed_mean"


@pytest.mark.parametrize("protocol", ["A", "B"])
def test_no_attacker_fedavg_is_the_final_runners_fedavg(world, protocol):  # noqa: F811
    ours = fa.run("mlp_p64", "iid", protocol, 0, 0, **kw(world, f"atk_{protocol}"))
    ref = fed_final.run("mlp_p64", "iid", protocol, 0, 0, arms=("fedavg",), test_shots=0,
                        **kw(world, f"ref_{protocol}"))["fedavg"]
    assert len(ours) == 12
    base = ours[("none", "fedavg")]
    assert base["test"] == ref["test"] and base["thresholds"] == ref["thresholds"]
    assert base["attack"]["malicious"] == [] and base["attack"]["labels_changed"] == 0
    for (attack, _), r in ours.items():
        assert r["status"] == "done" and "no_twin" in r["test"] and ("unseen" in r["test"]) == (protocol == "B")
        if attack == "lf20":
            assert len(r["attack"]["malicious"]) == 10 and r["attack"]["labels_changed"] > 0    # 20% of 50
    # the malicious clients are the same for every aggregator
    assert len({tuple(ours[("lf20", g)]["attack"]["malicious"]) for g in fa.AGGREGATORS}) == 1


def test_finished_runs_are_kept_and_summary_reads_them(world):  # noqa: F811
    some = dict(attacks=("none", "cs20web"), aggregators=("fedavg", "median"))
    first = fa.run("mlp_p64", "iid", "A", 1, 0, **kw(world, "atk_keep", **some))
    more = fa.run("mlp_p64", "iid", "A", 1, 0, **kw(world, "atk_keep"))
    assert all(more[k]["finished"] == first[k]["finished"] for k in first) and len(more) == 12
    recs = fed_attacks_summary.load(world["tmp"] / "atk_keep")
    assert len(recs) == 12
    r = next(x for x in recs if x["attack"] == "cs20web" and x["aggregator"] == "median")
    cm = np.array(more[("cs20web", "median")]["test"]["all"]["c8"]["confusion"], float)
    web = more[("cs20web", "median")]["test"]["families"].index("Web")
    assert cm[web].sum() == 0 and np.isnan(r["benign_Web"]) or r["benign_Web"] == cm[web, 0] / cm[web].sum()
    md = fed_attacks_summary.tables(recs, "x")
    assert "## 4. Defence under attack" in md and "| mlp_p64 | A | iid | cs20web | median | 1 |" in md


def test_smoke_runs_are_not_summarised(world):  # noqa: F811
    fa.run("mlp_p64", "iid", "A", 2, 0, **kw(world, "atk_smoke", limits=e0.Limits(rows_per_type=20, eval_per_type=20),
                                             attacks=("none",), aggregators=("fedavg",)))
    assert fed_attacks_summary.load(world["tmp"] / "atk_smoke") == []


def test_a_finished_run_is_not_reused_for_other_settings_or_code(world, monkeypatch):  # noqa: F811
    some = dict(attacks=("none", "cs20web"), aggregators=("fedavg",))
    first = fa.run("mlp_p64", "iid", "A", 0, 1, **kw(world, "atk_same", **some))
    again = fa.run("mlp_p64", "iid", "A", 0, 1, **kw(world, "atk_same", **some))
    assert [r["finished"] for r in again.values()] == [r["finished"] for r in first.values()]
    for change, named in (({"rounds": 3}, "rounds 2"), ({"local_steps": 4}, "local_steps 3"), ({"lr": 0.5}, "lr "),
                          ({"attack_seed": 7}, "attack_seed 100"), ({"frac": 0.4}, "frac 0.2"),
                          ({"limits": e0.Limits(rows_per_type=20)}, "limits None")):
        with pytest.raises(SystemExit, match=named):
            fa.run("mlp_p64", "iid", "A", 0, 1, **kw(world, "atk_same", **{**some, **change}))
    # one unfinished run among finished ones: the finished ones are still checked
    with pytest.raises(SystemExit, match="rounds 2"):
        fa.run("mlp_p64", "iid", "A", 0, 1, **kw(world, "atk_same", attacks=("none", "lf20"), aggregators=("fedavg",),
                                                 rounds=3))
    hashes = fa.code_hashes()
    monkeypatch.setattr(fa, "code_hashes", lambda: {**hashes, "fqml/fl/robust.py": "other"})
    with pytest.raises(SystemExit, match="code of fqml/fl/robust.py"):
        fa.run("mlp_p64", "iid", "A", 0, 1, **kw(world, "atk_same", **some))
    forced = fa.run("mlp_p64", "iid", "A", 0, 1, **kw(world, "atk_same", force=True, **some))
    assert forced[("none", "fedavg")]["code_sha256"]["fqml/fl/robust.py"] == "other"


def test_results_and_summary_carry_the_internal_mark(world):  # noqa: F811
    r = fa.run("mlp_p64", "dir0.5", "A", 0, 2, **kw(world, "atk_mark", attacks=("none",), aggregators=("fedavg",)))
    assert r[("none", "fedavg")]["preliminary"] == fa.PRELIMINARY
    recs = fed_attacks_summary.load(world["tmp"] / "atk_mark")
    assert f"**Preliminary: {fa.PRELIMINARY}.**" in fed_attacks_summary.tables(recs, "x")
    old = [{k: v for k, v in x.items() if k != "preliminary"} for x in recs]          # a file from before the field
    assert "**Preliminary: " in fed_attacks_summary.tables(old, "x")
    assert "**Preliminary: " not in fed_attacks_summary.tables([{**x, "preliminary": None} for x in recs], "x")
