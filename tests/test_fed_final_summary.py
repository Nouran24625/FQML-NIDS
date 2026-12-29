"""Summary of the federated final runs (experiments/fed_final_summary.py)."""
import json
import math
from pathlib import Path

import pytest

from experiments import fed_final, fed_final_summary as S
from test_e0_runner import world  # noqa: F401  (pytest fixture: cleaned parquet, report, manifests A and B)
from test_fed_final import kw


def test_never_held_counts_each_missing_attack_type_once():
    types = {"BenignTraffic": {"is_attack": False, "family_recall": 0.9, "detection_fpr_1pct": 0.01},
             "A": {"is_attack": True, "family_recall": 1.0, "detection_fpr_1pct": 1.0},
             "B": {"is_attack": True, "family_recall": 0.5, "detection_fpr_1pct": 0.2},
             "C": {"is_attack": True, "family_recall": 0.0, "detection_fpr_1pct": 0.6}}
    assert S.never_held(types, ["BenignTraffic", "A"]) == pytest.approx((0.25, 0.4))   # B and C, benign never counted
    assert all(math.isnan(x) for x in S.never_held(types, ["A", "B", "C"]))           # held everything
    m = S.sites_mean([S.never_held(types, ["A"]), S.never_held(types, ["A", "B", "C"]), S.never_held(types, ["A", "B"])])
    assert m["sites_scored"] == 2 and m["never_family"] == pytest.approx((0.25 + 0.0) / 2)


def test_paired_differences_match_fold_and_seed():
    a = [{"fold": 0, "seed": 0, "x": 0.5}, {"fold": 1, "seed": 0, "x": 0.7}, {"fold": 2, "seed": 0, "x": 0.1}]
    b = [{"fold": 1, "seed": 0, "x": 0.6}, {"fold": 0, "seed": 0, "x": 0.5}]
    d, n = S.paired(a, b, "x")
    assert n == 2 and sorted(d) == pytest.approx([0.0, 0.1])
    assert S.wins(d) == "1/2 higher, 0/2 lower"


@pytest.mark.parametrize("protocol, split", [("A", "sites"), ("B", "sitesfam")])   # the tiny world has few types under B
def test_summary_of_real_runs(world, tmp_path, protocol, split):  # noqa: F811
    args = kw(world, f"fed_{protocol}")
    for s in ("iid", split):
        fed_final.run("mlp_p64", s, protocol, 0, 0, **args)
    out = args["out_dir"]
    old = json.load(open(next((out / "runs").glob("*iid.central-*.json"))))     # a centralised file from before pooling
    old["setting"]["split"], old["params"]["partition"] = "sites", "sites"
    dup = out / "runs" / "E0-ciciot2023-mlp_p64-c8.top8.sites.central-old.json"
    dup.write_text(json.dumps(old))
    records, info = S.load(out)
    assert info["duplicate_pooled"] == 1
    old["test"]["all"]["c8"]["macro_f1"] = 0.123                                 # a duplicate that disagrees stops it
    dup.write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="disagree"):
        S.load(out)
    dup.unlink()
    got = {(r["split"], r["arm"]) for r in records}
    assert got == {(s, a) for s in ("iid", split) for a in S.ARM_ORDER}
    by = {(r["split"], r["arm"]): r for r in records}
    assert by[("iid", "central")]["c8_f1"] == by[(split, "central")]["c8_f1"]     # one pooled model, both splits
    for arm in S.ARM_ORDER:
        r = by[(split, arm)]
        assert 0.0 <= r["c8_f1" if arm != "local" else "sample_c8_f1"] <= 1.0 and r["n_sites"] >= 2
        assert ("c8_f1" in r) == (arm != "local")                                   # not comparable for local-only
        assert r["sites_scored"] >= 1 and 0.0 <= r["never_family"] <= 1.0 and 0.0 <= r["never_detect_1pct"] <= 1.0
    assert math.isnan(by[(split, "fedavg")]["nowhere_family"]) == (protocol == "A")
    runs, md = S.write(records, info, tmp_path / "summary", str(out))
    text = md.read_text()
    assert "## 2. Attack types a site never held" in text and "## 5. Optimizer check" in text
    assert ("## 3. Protocol B" in text) == (protocol == "B")
    assert len(runs.read_text().strip().splitlines()) == len(records) + 1


def test_the_committed_tables_come_back_from_the_committed_csv(tmp_path):
    """docs/REPRODUCE.md: the result files are not in git, so the CSV has to be enough for summary.md."""
    done = Path(__file__).resolve().parents[1] / "results/fed_final/summary"
    S.main(["results/fed_final", "--from-csv", str(done / "summary_runs.csv"), "--out", str(tmp_path)])
    for name in ("summary.md", "summary_runs.csv"):
        assert (tmp_path / name).read_text() == (done / name).read_text()
