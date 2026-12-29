"""Figures of the federated finals (experiments/fed_final_figures.py)."""
import pytest

from experiments import fed_final_figures as F


def test_values_are_the_15_runs_of_one_setting():
    rows = F.load()
    v = F.values(rows, "never_family", model="mlp_p64", protocol="A", split="sites", arm="fedavg")
    assert len(v) == 15 and v.mean() == pytest.approx(0.530, abs=5e-4)      # section 2 of summary.md
    v = F.values(rows, "recall_1pct", model="vqc", protocol="A", split="sitesfam", arm="fedavg")
    assert len(v) == 15 and v.mean() == pytest.approx(0.443, abs=5e-4)


def test_both_figures_are_written(tmp_path):
    F.main(["--out", str(tmp_path)])
    assert all((tmp_path / f"{n}.png").stat().st_size > 20_000 for n in ("never_held", "detected_attacks"))
