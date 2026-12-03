"""D12's table over folds and seeds (experiments/fed5_trees.py --summary)."""
import json

from experiments import fed5_trees

FAMS = ["Benign", "DoS", "Web"]


def result(central, fed, local_mean, web_recall):
    rec = {"Benign": 0.5, "DoS": 0.5, "Web": web_recall}
    split = {"fed_rf": {"macro_f1": fed, "recall": rec}, "fed_xgb_ens": {"macro_f1": fed + 0.01, "recall": rec},
             "local_rf": {"macro_f1_mean": local_mean, "macro_f1_min": local_mean - 0.1, "macro_f1_max": local_mean}}
    return {"families": FAMS, "inputs": "DATA-6 (results/preprocess/x.json)",
            "central": {"central_xgb": {"macro_f1": central}, "central_rf": {"macro_f1": central}},
            "splits": {"iid": split, "sitesfam": split}}


def test_summary_over_folds_and_seeds(tmp_path):
    files = {"trees_A_f0_xNumber_d6.json": result(0.6, 0.5, 0.3, 0.0),
             "trees_A_f0_s1_xNumber_d6.json": result(0.8, 0.5, 0.6, 0.2),
             "trees_A_f0.json": result(0.0, 0.0, 0.0, 0.0)}           # the 24 Nov run: other inputs, never mixed in
    for name, d in files.items():
        (tmp_path / name).write_text(json.dumps(d))
    text = fed5_trees.summarize("_xNumber_d6", tmp_path)
    assert "## Protocol A (2 runs)" in text and "DATA-6" in text
    row = next(line for line in text.splitlines() if line.startswith("| iid |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[1] == "0.700 ± 0.141"            # central XGBoost over the two runs
    assert cells[4] == "0.500 ± 0.000"            # fed RF
    assert cells[7] == "1/2"                      # fed RF above the mean client by more than 0.01 in one run
    assert "- iid, Web: XGBoost ensemble 1, RF ensemble 1" in text
