"""scripts/data/cross_dataset_twins.py: twin counts on a toy pair of datasets (DATA-8b spec section 10)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from fqml.data.quality import FrameSource, Layout, feature_set_keys

_spec = importlib.util.spec_from_file_location(
    "cross_dataset_twins", Path(__file__).resolve().parents[1] / "scripts/data/cross_dataset_twins.py")
twins = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(twins)


def _keys(rows):
    df = pd.DataFrame(rows, columns=["a", "b"], dtype="float32")
    return feature_set_keys(FrameSource(df), type("L", (), {"n": len(df)})(), ["a", "b"], lambda *x, **k: None)


def test_twin_counts_per_fold_and_family():
    train = _keys([[1, 1], [2, 2], [3, 3], [4, 4]])
    other = _keys([[1, 1], [9, 9], [3, 3], [3, 3], [7, 7]])      # rows 0 and 2, 3 match a CICIoT2023 row
    fam = {"Benign": [(0, 2)], "DDoS": [(2, 4)], "MQTT": [(4, 5)]}
    res = twins.twin_counts({0: train[:2], 1: train[2:]}, other, fam)
    assert res[0]["Benign"] == {"rows": 2, "twins": 1, "share": 0.5}       # fold 0 trains on rows 1 and 2
    assert res[0]["DDoS"]["twins"] == 0
    assert res[1]["DDoS"]["twins"] == 2 and res[1]["DDoS"]["share"] == 1.0
    assert res[1]["Benign"]["twins"] == 0
    assert res[1]["all"] == {"rows": 5, "twins": 2, "share": 0.4}
    assert res[0]["MQTT"]["twins"] == 0


def test_family_ranges_from_report():
    report = {"per_label": {"a": {"family": "Benign", "rows_written": 2, "row_start": 0, "row_stop": 2},
                            "b": {"family": "DDoS", "rows_written": 0, "row_start": 2, "row_stop": 2},
                            "c": {"family": "DDoS", "rows_written": 3, "row_start": 2, "row_stop": 5}}}
    assert twins.family_ranges(report) == {"Benign": [(0, 2)], "DDoS": [(2, 5)]}
