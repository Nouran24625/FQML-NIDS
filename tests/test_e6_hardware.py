"""E6 hardware script (experiments/e6_hardware.py, docs/PREREG_E6.md). No test sends anything to IBM: the chips are
qiskit-ibm-runtime's fake backends (calibration snapshots, no account), and the "job" is Qiskit's StatevectorSampler
run on the logical circuit."""
import json
import math
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import e6_hardware as e6


# ---- §3: rows from the allowance -----------------------------------------------------------------------------
def test_n_per_family_rule_matches_prereg_section_3():
    assert e6.n_per_family_rule(600, 0.36) == 100                  # IBM's estimate: the cap
    assert e6.n_per_family_rule(600, 0.36 * 1.6) == 100            # still 100 at 1.6 times
    assert e6.n_per_family_rule(600, 0.36 * 2) == 82               # 82 at twice
    assert e6.n_per_family_rule(10, 0.36) == 1 and e6.n_per_family_rule(3, 0.36) == 0
    assert e6.is_pilot(19) and not e6.is_pilot(20)


def test_s_row_takes_the_fixed_time_off():
    assert e6.s_row_from(5.6) == pytest.approx(0.36)
    with pytest.raises(e6.Hold, match="at most the fixed"):
        e6.s_row_from(1.5)
    with pytest.raises(e6.Hold):
        e6.s_row_from(2.0)                                         # exactly 2 s: no per-row time either
    assert e6.job_seconds(800, 0.36) == Decimal("291.44")


def test_timing_inputs_are_random_vectors_not_rows():
    X = e6.timing_inputs()
    assert X.shape == (10, 8) and X.min() >= 0 and X.max() <= math.pi
    assert np.array_equal(X, np.random.default_rng(6).uniform(0, math.pi, (10, 8)))


def test_check_can_submit():
    clean = {"commit": "abc", "dirty": False}
    with pytest.raises(e6.Hold, match="clean checkout"):
        e6.check_can_submit(n_rows=10, budget_seconds=600, s_row=0.36, git={"commit": "abc", "dirty": True})
    with pytest.raises(e6.Hold, match="budget-seconds"):
        e6.check_can_submit(n_rows=10, budget_seconds=None, s_row=0.36, git=clean)
    with pytest.raises(e6.Hold, match="80%"):
        e6.check_can_submit(n_rows=1000, budget_seconds=600, s_row=0.5, git=clean)
    ok = e6.check_can_submit(n_rows=800, budget_seconds=600, s_row=0.36, git=clean)
    assert Decimal(ok["expected_qpu_seconds"]) <= Decimal(ok["limit_qpu_seconds"]) == 480


# ---- §1: the draw -----------------------------------------------------------------------------------------------
def _block(n_per=30, n_fam=3, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_fam), n_per)
    X = rng.uniform(0, np.pi, (len(y), 8)).astype(np.float32)
    row_ids = np.arange(len(y)) * 3 + 100
    return row_ids, X, y


def test_distinct_inputs_keep_the_lowest_row_id():
    row_ids, X, y = _block()
    X[10] = X[3]                     # row 10 repeats row 3's inputs
    X[2] = X[20]                     # row 2 repeats row 20's: row 2 has the lower row_id and is kept
    keep = e6.distinct_inputs(row_ids[::-1].copy(), X[::-1].copy())    # order of the input must not matter
    kept_ids = set(row_ids[::-1][keep])
    assert row_ids[3] in kept_ids and row_ids[10] not in kept_ids
    assert row_ids[2] in kept_ids and row_ids[20] not in kept_ids
    assert len(keep) == len(row_ids) - 2


def test_draw_is_fixed_equal_per_family_and_shuffled():
    row_ids, X, y = _block()
    picked, order, counts = e6.draw_rows(row_ids, X, y, 3, 5)
    again, order2, _ = e6.draw_rows(row_ids, X, y, 3, 5)
    assert counts == [5, 5, 5]
    assert np.array_equal(picked, again) and np.array_equal(order, order2)
    assert list(np.bincount(y[picked])) == [5, 5, 5]
    assert list(y[picked]) == sorted(y[picked])                    # draw order: families in label-map order
    assert sorted(order) == list(range(15)) and list(order) != list(range(15))
    assert np.array_equal(order, np.random.default_rng(6).permutation(15))
    # one generator for the whole draw: family 1 is drawn with the generator family 0 left behind
    rng = np.random.default_rng(6)
    pools = [np.flatnonzero(y == f) for f in range(3)]
    expect = np.concatenate([p[rng.choice(len(p), 5, replace=False)] for p in pools])
    assert np.array_equal(picked, expect)
    short, _, counts = e6.draw_rows(row_ids, X, y, 3, 31)          # every family short: all 30 of each
    assert counts == [30, 30, 30] and sorted(short) == list(range(90))


def test_rows_digest_detects_an_edit(tmp_path):
    content = {"format": e6.ROWS_FORMAT, "rows": [{"row_id": 1}], "run_order": [1], "n_per_family": 1}
    content["sha256"] = e6.rows_digest(content)
    p = tmp_path / "rows.json"
    p.write_text(json.dumps(content))
    assert e6.read_rows_file(p)["sha256"] == content["sha256"]
    content["rows"][0]["row_id"] = 2
    p.write_text(json.dumps(content))
    with pytest.raises(e6.Hold, match="SHA-256"):
        e6.read_rows_file(p)


# ---- §4 and §5 ---------------------------------------------------------------------------------------------------
def test_wilson_half_widths_match_the_prereg_table():
    for n, p, half in [(160, 0.90, 0.047), (800, 0.90, 0.021), (80, 0.80, 0.087), (400, 0.95, 0.022)]:
        lo, hi = e6.wilson(p * n, n)
        assert (hi - lo) / 2 == pytest.approx(half, abs=0.0015)


@pytest.mark.parametrize("lo,hi,case", [(-0.09, -0.01, "negative"), (-0.02, 0.0, "match"), (0.0, 0.0, "match"),
                                        (-0.01, 0.03, "match"), (0.0, 0.049, "match"), (0.01, 0.04, "small"),
                                        (0.05, 0.09, "large"), (0.06, 0.2, "large"), (-0.01, 0.06, "inconclusive"),
                                        (0.02, 0.07, "inconclusive")])
def test_conclusion_table(lo, hi, case):
    assert e6.conclusion(lo, hi) == case
    assert e6.conclusion(lo, hi, pilot=True) is None


def test_excess_disagreement_is_fixed_and_signed():
    s = np.full(200, 0.98)
    h = np.r_[np.ones(180), np.zeros(20)]
    out = e6.excess_disagreement(s, h, n_boot=2000)
    assert out["D"] == pytest.approx(0.98 - 0.9)
    lo, hi = out["ci95"]
    assert lo < out["D"] < hi and lo > 0
    assert out == e6.excess_disagreement(s, h, n_boot=2000)


def test_readout_correction_inverts_the_readout_model():
    rng = np.random.default_rng(1)
    z_true = rng.uniform(-1, 1, (50, 8))
    a, b = rng.uniform(0.95, 0.99, 8), rng.uniform(0.02, 0.06, 8)
    z_raw = (a - b) * z_true + a + b - 1
    assert np.allclose(e6.correct_readout(z_raw, a, b), z_true)
    with pytest.raises(ValueError):
        e6.correct_readout(z_raw, b, a)


def test_readout_ab_from_calibration_counts():
    # bit 0 reads wrong 10% of the time when prepared 0, bit 7 reads 0 20% of the time when prepared 1
    cal0 = {"00000000": 900, "00000001": 100}
    cal1 = {"11111111": 800, "01111111": 200}
    ab = e6.readout_ab([cal0, cal1], [cal0, cal1])
    assert ab["a"][0] == pytest.approx(0.9) and ab["a"][1:].tolist() == [1.0] * 7
    assert ab["b"][7] == pytest.approx(0.2) and ab["b"][:7].tolist() == [0.0] * 7


def test_head_is_the_e0_output_layer():
    torch = pytest.importorskip("torch")
    from fqml.quantum.torch_sim import TorchVQC
    net = TorchVQC(8, 8, 3, seed=4)
    with torch.no_grad():
        net.scale.copy_(torch.linspace(1, 3, 8))
        net.bias.copy_(torch.linspace(-0.5, 0.5, 8))
    X = np.random.default_rng(0).uniform(0, np.pi, (20, 8)).astype(np.float32)
    from fqml.train.loop import predict_proba
    want = predict_proba(net, X)
    w = e6.model_weights(net)
    p, pred, score = e6.head(e6.exact_expz(net, X), w["scale"], w["bias"])
    assert np.allclose(p, want, atol=1e-5) and np.array_equal(pred, want.argmax(1))
    assert np.allclose(score, 1 - want[:, 0], atol=1e-5)


def test_analyse_arms_when_the_chip_equals_the_simulation():
    pytest.importorskip("torch")
    from fqml.quantum.torch_sim import TorchVQC
    net = TorchVQC(8, 8, 3, seed=2)
    X = np.random.default_rng(3).uniform(0, np.pi, (40, 8)).astype(np.float32)
    w = e6.model_weights(net)
    z = e6.exact_expz(net, X)
    shots = [e6.shot_expz(net, X, s) for s in e6.SHOT_SEEDS[:4]]
    y = np.arange(40) % 8
    perfect = [{"00000000": 1024}, {"11111111": 1024}]
    fams = ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]
    out = e6.analyse_arms(y=y, families=fams, z_exact=z, z_shots=shots, z_raw=z, cal_start=perfect,
                          cal_end=perfect, scale=w["scale"], bias=w["bias"],
                          thresholds={"fpr_1pct": 0.5, "fpr_0.1pct": 0.9}, chip="ibm_fez", n_per_family=5,
                          n_boot=500)
    assert out["primary"]["D"] <= 0 and out["pilot"] and out["conclusion"]["case"] is None
    assert out["reported"]["agreement_with_S-exact"]["H-raw"]["agreement"] == 1.0
    assert out["reported"]["expz_rms_vs_S-exact"]["H-ro"] == pytest.approx(0.0, abs=1e-12)
    assert out["reported"]["expz_slope_through_0"]["H-raw"] == pytest.approx([1.0] * 8)
    assert set(out["reported"]["subset_scores"]) == {"S-exact", "S-1024", "H-raw", "H-ro"}
    n20 = e6.analyse_arms(y=y, families=fams, z_exact=z, z_shots=shots, z_raw=z, cal_start=perfect,
                          cal_end=perfect, scale=w["scale"], bias=w["bias"],
                          thresholds={"fpr_1pct": 0.5, "fpr_0.1pct": 0.9}, chip="ibm_fez", n_per_family=20,
                          n_boot=500)
    assert n20["pilot"] and n20["conclusion"]["case"] is None     # 20 asked, but 40 rows in total: a pilot


# ---- §2: the strict estimate --------------------------------------------------------------------------------------
def _toy_target():
    pytest.importorskip("qiskit")
    from qiskit.circuit import Measure
    from qiskit.circuit.library import XGate
    from qiskit.transpiler import InstructionProperties, Target
    t = Target(num_qubits=2)
    t.add_instruction(XGate(), {(0,): InstructionProperties(error=0.01), (1,): InstructionProperties(error=None)})
    t.add_instruction(Measure(), {(0,): InstructionProperties(error=0.02), (1,): InstructionProperties(error=0.03)})
    return t


def test_strict_estimate_counts_measurements_and_rejects_a_missing_error():
    t = _toy_target()
    from qiskit import QuantumCircuit

    from spikes.s4_hw_transpile import success_estimate
    good = QuantumCircuit(2, 2)
    good.x(0)
    good.barrier()
    good.measure(0, 0)
    assert e6.strict_success(good, t) == pytest.approx(0.99 * 0.98)
    missing = QuantumCircuit(2, 2)
    missing.x(1)                                     # X on qubit 1 has no error value
    missing.measure(1, 0)
    assert e6.strict_success(missing, t) is None
    unknown = QuantumCircuit(2, 2)
    unknown.h(0)                                     # not in the target at all
    assert e6.strict_success(unknown, t) is None
    # the S4 function stays as it was: it skips the missing value (so S4 can be re-run)
    assert success_estimate(missing, SimpleNamespace(target=t)) == pytest.approx(0.97)


def test_best_seed_and_chip_order():
    e = [{"seed": 0, "two_qubit_gates": 22, "est_success": 0.9}, {"seed": 1, "two_qubit_gates": 21, "est_success": 0.5},
         {"seed": 2, "two_qubit_gates": 21, "est_success": 0.6}, {"seed": 3, "two_qubit_gates": 21, "est_success": 0.6},
         {"seed": 4, "two_qubit_gates": 20, "est_success": None}]
    assert e6.best_on_chip(e)["seed"] == 2                 # rejected dropped; fewest 2q; higher estimate; lower seed
    assert e6.best_on_chip([{"seed": 0, "two_qubit_gates": 1, "est_success": None}]) is None
    x = {"est_success": 0.5}
    assert e6.choose_chip({"ibm_fez": x, "ibm_kingston": x}) == "ibm_kingston"
    assert e6.choose_chip({"ibm_fez": x, "ibm_kingston": x, "ibm_marrakesh": x}) == "ibm_marrakesh"
    assert e6.choose_chip({"ibm_fez": {"est_success": 0.51}, "ibm_kingston": x}) == "ibm_fez"
    assert e6.choose_chip({"ibm_fez": None}) is None


class _Status:
    def __init__(self, operational=True, msg="active"):
        self.operational, self.status_msg = operational, msg


def test_skip_reasons():
    ok = SimpleNamespace(status=lambda: _Status())
    assert e6.skip_reason("ibm_fez", ["ibm_fez"], ok) is None
    assert e6.skip_reason("ibm_marrakesh", ["ibm_fez"], None) == "not listed by the instance"
    assert e6.skip_reason("ibm_fez", ["ibm_fez"], SimpleNamespace(status=lambda: _Status(False))) == "offline"
    assert e6.skip_reason("ibm_fez", ["ibm_fez"],
                          SimpleNamespace(status=lambda: _Status(True, "maintenance"))) == "under maintenance"


# ---- counts -> <Z>: Qiskit's bit order --------------------------------------------------------------------------------
def test_counts_bit_order():
    pytest.importorskip("qiskit")
    from qiskit import ClassicalRegister, QuantumCircuit
    from qiskit.primitives import StatevectorSampler
    qc = QuantumCircuit(8)
    creg = ClassicalRegister(8, e6.REGISTER)
    qc.add_register(creg)
    qc.x(2)
    qc.x(7)
    qc.measure(range(8), creg)
    counts = StatevectorSampler(seed=0).run([qc], shots=64).result()[0].data.meas.get_counts()
    z = e6.expz_from_counts(counts)
    assert z.tolist() == [1, 1, -1, 1, 1, 1, 1, -1]


@pytest.mark.parametrize("seed", [0, 1])
def test_counts_to_expz_gives_torchvqc_values(seed):
    """PREREG_E6 §2: the counts-to-<Z> step gives the TorchVQC values on Qiskit's StatevectorSampler."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorSampler
    from qiskit.quantum_info import Statevector

    from fqml.quantum.qiskit_circuit import bind, build_vqc
    from fqml.quantum.torch_sim import TorchVQC
    net = TorchVQC(8, 8, 3, seed=seed).double()
    X = np.random.default_rng(seed).uniform(0, np.pi, (3, 8))
    want = net.expz(torch.as_tensor(X)).detach().numpy()
    theta = net.theta.detach().numpy()
    qc, x = e6.model_circuit(theta)
    values = e6.input_values(qc, x, X)
    res = StatevectorSampler(seed=seed).run([(qc, values)], shots=200_000).result()[0]
    for i in range(len(X)):
        z = e6.expz_from_counts(res.data.meas.get_counts(i))
        assert np.allclose(z, want[i], atol=0.012)            # ~5 sd at 200,000 shots
    # exact: the statevector's probabilities as counts, same little-endian keys
    base, xp, tp = build_vqc(8, 3, "chain", 2)
    probs = Statevector.from_instruction(bind(base, xp, tp, X[0], theta)).probabilities_dict()
    assert np.allclose(e6.expz_from_counts({k: v * 1e12 for k, v in probs.items()}), want[0], atol=1e-8)


# ---- §2 on IBM's fake backends (no account, no job) -------------------------------------------------------------------
@pytest.fixture(scope="module")
def selection():
    pytest.importorskip("qiskit_ibm_runtime")
    torch = pytest.importorskip("torch")  # noqa: F841
    from fqml.quantum.torch_sim import TorchVQC
    theta = TorchVQC(8, 8, 3, seed=0).theta.detach().numpy()
    qc, x = e6.model_circuit(theta)
    backends, listed = e6.fake_backends()
    if set(backends) != set(e6.CANDIDATES):
        pytest.skip("qiskit-ibm-runtime lacks one of FakeFez, FakeKingston, FakeMarrakesh")
    return {"qc": qc, "x": x, "theta": theta, "backends": backends, "listed": listed,
            "sel": e6.select_circuit(qc, backends, listed)}


def test_select_on_fake_backends(selection):
    sel = selection["sel"]
    assert sel["chip"] in e6.CANDIDATES
    assert sel["two_qubit_gates"] == 21                             # S4: chain, no SWAPs
    assert len(set(sel["physical_qubits"])) == 8
    assert e6.strict_success(sel["circuit"], sel["backend"].target) == pytest.approx(sel["est_success"])
    for name in e6.CANDIDATES:
        seeds = sel["candidates"][name]["seeds"]
        assert [s["seed"] for s in seeds] == list(range(10))
    kept = {n: next(s for s in sel["candidates"][n]["seeds"] if s["seed"] == sel["candidates"][n]["kept_seed"])
            for n in e6.CANDIDATES}
    assert sel["est_success"] == max(k["est_success"] for k in kept.values())
    json.dumps(e6.selection_record(sel))                            # the record is plain JSON


def test_unlisted_chip_is_skipped_and_none_left_holds(selection):
    b, qc = selection["backends"], selection["qc"]
    sel = e6.select_circuit(qc, {n: b[n] for n in ("ibm_kingston", "ibm_fez")}, ["ibm_kingston", "ibm_fez"],
                            seeds=(0, 1))
    assert sel["candidates"]["ibm_marrakesh"]["skipped"] == "not listed by the instance"
    assert sel["chip"] in ("ibm_kingston", "ibm_fez")
    with pytest.raises(e6.Hold, match="no candidate chip"):
        e6.select_circuit(qc, {}, [], seeds=(0,))


def test_too_many_two_qubit_gates_holds(selection, monkeypatch):
    b, qc = selection["backends"], selection["qc"]
    monkeypatch.setattr(e6, "MAX_TWO_QUBIT", 20)
    with pytest.raises(e6.Hold, match="two-qubit gates"):
        e6.select_circuit(qc, {"ibm_fez": b["ibm_fez"]}, ["ibm_fez"], seeds=(0,))


def test_calibration_circuits_use_the_model_qubits(selection):
    sel = selection["sel"]
    cals = e6.calibration_circuits(sel["circuit"], sel["backend"].target)
    e6.check_calibration(sel["circuit"], cals)
    assert e6.measured_qubits(cals[0]) == e6.measured_qubits(sel["circuit"])
    assert [i.operation.name for i in cals[1].data].count("x") == 8
    from qiskit import ClassicalRegister, QuantumCircuit
    wrong = QuantumCircuit(sel["circuit"].num_qubits, name="cal_all0")
    creg = ClassicalRegister(8, e6.REGISTER)
    wrong.add_register(creg)
    qs = sel["physical_qubits"]
    for b, q in enumerate([qs[1], qs[0], *qs[2:]]):                # two bits swapped
        wrong.measure(q, creg[b])
    with pytest.raises(e6.Hold):
        e6.check_calibration(sel["circuit"], [wrong, cals[1]])
    with pytest.raises(e6.Hold):
        e6.check_calibration(sel["circuit"], [cals[1], cals[0]])     # all |1> where all |0> belongs


def test_input_values_follow_the_circuit_parameter_order(selection):
    sel, x = selection["sel"], selection["x"]
    X = np.arange(16, dtype=float).reshape(2, 8)
    v = e6.input_values(sel["circuit"], x, X)
    for j, p in enumerate(sel["circuit"].parameters):
        assert np.array_equal(v[:, j], X[:, x.index(p)])


# ---- the whole pipeline on a small made-up dataset, with a stand-in for IBM ------------------------------------------
class _StubJob:
    def __init__(self, result, job_id="stubjob0", fail=False):
        self._result, self._id, self._fail = result, job_id, fail

    def job_id(self):
        return self._id

    def status(self):
        return "ERROR" if self._fail else "DONE"

    def result(self):
        if self._fail:
            raise RuntimeError("the job failed on the stand-in chip")
        return self._result

    def metrics(self):
        return {"usage": {"quantum_seconds": 7.5}}


class _StubSampler:
    """Runs the LOGICAL circuits on StatevectorSampler: a perfect chip, for the pipeline only."""

    def __init__(self, theta, job_id="stubjob0", mode="ok"):
        self.theta, self.sent, self.job_id, self.mode = theta, [], job_id, mode

    def run(self, pubs, shots):
        from qiskit import ClassicalRegister, QuantumCircuit
        from qiskit.primitives import StatevectorSampler
        qc, _ = e6.model_circuit(self.theta)
        new = []
        for pub in pubs:
            c = pub[0]
            if c.name.startswith("cal_all"):
                cal = QuantumCircuit(8)
                creg = ClassicalRegister(8, e6.REGISTER)
                cal.add_register(creg)
                if c.name == "cal_all1":
                    cal.x(range(8))
                cal.measure(range(8), creg)
                new.append((cal,))
            else:
                new.append((qc, pub[1][:-1] if self.mode == "short" else pub[1]))   # "short": one row lost
        self.sent.append(pubs)
        return _StubJob(StatevectorSampler(seed=5).run(new, shots=shots).result(), self.job_id,
                        fail=self.mode == "raise")


class _StubService:
    def __init__(self, backends):
        self.b = backends

    def backends(self):
        return [SimpleNamespace(name=n) for n in self.b]

    def backend(self, name):
        return self.b[name]


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("qiskit_ibm_runtime")
    from test_e0_runner import FEATS, _build_world, kw

    from fqml.exp import e0
    world = _build_world(tmp_path_factory.mktemp("e6"), FEATS)
    r = e0.run(e0.Setting("vqc"), 0, 0, **kw(world, "e0", test_shots=1024))
    assert r["run_id"] == e6.RUN_ID
    e0_path = world["tmp"] / "e0" / "runs" / f"{e6.RUN_ID}.json"
    data, manifest, inputs, origin = e6.load_data(data=world["data"], folds_dir=world["folds"],
                                                  cache_dir=world["cache"], inputs_mode="stand-in")
    res, model, weights = e6.load_e0(e0_path, world["tmp"])
    content = e6.make_rows_file(3, data=data, manifest=manifest, inputs=inputs, origin=origin, e0_result=res,
                                cache_dir=world["cache"])
    rows_path = world["tmp"] / "rows.json"
    e6.write_json(rows_path, content)
    args = ["--e0-result", str(e0_path), "--weights-root", str(world["tmp"]), "--cache-dir", str(world["cache"]),
            "--inputs", "stand-in", "--out-dir", str(world["tmp"] / "e6")]
    return {"world": world, "data": data, "content": content, "rows": rows_path, "args": args, "model": model,
            "res": res, "e0_path": e0_path}


def _patch_data(monkeypatch, pipeline):
    """The command line loads CICIoT2023 by name; point it at the made-up dataset instead."""
    real = e6.load_data
    w = pipeline["world"]
    monkeypatch.setattr(e6, "load_data", lambda **k: real(data=w["data"], folds_dir=w["folds"],
                                                         cache_dir=w["cache"], inputs_mode="stand-in"))


def test_row_list(pipeline):
    c, data = pipeline["content"], pipeline["data"]
    assert c["n_per_family"] == 3 and len(c["rows"]) == 24
    assert [r["family"] for r in c["rows"]] == [f for f in data.families for _ in range(3)]
    assert sorted(c["run_order"]) == sorted(r["row_id"] for r in c["rows"])
    assert e6.read_rows_file(pipeline["rows"])["sha256"] == c["sha256"]
    assert all(isinstance(r["twin"], bool) and r["native_label"] in data.label_ranges for r in c["rows"])
    assert len({r["row_id"] for r in c["rows"]}) == 24
    assert c["rows_per_family"] == {f: 3 for f in data.families} and c["total_rows"] == 24 and c["pilot"] is True


def test_draw_rows_command_never_overwrites(pipeline, monkeypatch):
    _patch_data(monkeypatch, pipeline)
    with pytest.raises(SystemExit, match="never redrawn"):
        e6.main(["draw-rows", "--n-per-family", "3", "--out", str(pipeline["rows"]), *pipeline["args"]])
    out = pipeline["world"]["tmp"] / "rows2.json"
    again = e6.main(["draw-rows", "--n-per-family", "3", "--out", str(out), *pipeline["args"]])
    assert again["sha256"] == pipeline["content"]["sha256"]           # the same draw every time


def _no_ibm(*a, **k):
    raise AssertionError("IBM was contacted")


def test_dry_runs_send_nothing(pipeline, monkeypatch):
    _patch_data(monkeypatch, pipeline)
    a = pipeline["args"]
    out = e6.main(["timing", "--backends", "fake", "--e0-result", str(pipeline["e0_path"]),
                   "--weights-root", str(pipeline["world"]["tmp"])], service_factory=_no_ibm, sampler_factory=_no_ibm)
    assert out["submitted"] is False and out["rows"] == 10
    out = e6.main(["run", "--backends", "fake", "--rows", str(pipeline["rows"]), *a], service_factory=_no_ibm,
                  sampler_factory=_no_ibm)
    assert out["submitted"] is False and out["rows"] == 24
    with pytest.raises(e6.Hold, match="needs --backends ibm"):
        e6.main(["run", "--backends", "fake", "--submit", "--rows", str(pipeline["rows"]), *a],
                service_factory=_no_ibm, sampler_factory=_no_ibm)


def test_submit_refuses_a_dirty_checkout(pipeline, monkeypatch):
    _patch_data(monkeypatch, pipeline)
    backends, _ = e6.fake_backends()
    monkeypatch.setattr(e6, "git_state", lambda: {"commit": "x", "dirty": True})
    with pytest.raises(e6.Hold, match="clean checkout"):
        e6.main(["run", "--backends", "ibm", "--submit", "--budget-seconds", "600", "--s-row", "0.36",
                 "--rows", str(pipeline["rows"]), *pipeline["args"]],
                service_factory=lambda: _StubService(backends), sampler_factory=_no_ibm)


@pytest.mark.parametrize("s_row", ["0", "-1", "nan"])
def test_bad_s_row_stops_before_the_sampler(pipeline, monkeypatch, s_row):
    _patch_data(monkeypatch, pipeline)
    backends, _ = e6.fake_backends()
    monkeypatch.setattr(e6, "git_state", lambda: {"commit": "x", "dirty": False})
    with pytest.raises(e6.Hold, match="s_row"):
        e6.main(["run", "--backends", "ibm", "--submit", "--budget-seconds", "600", "--s-row", s_row,
                 "--rows", str(pipeline["rows"]), *pipeline["args"]],
                service_factory=lambda: _StubService(backends), sampler_factory=_no_ibm)


def _git(repo, *args):
    import subprocess
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True,
                   capture_output=True)


@pytest.fixture
def frozen(pipeline, tmp_path, monkeypatch):
    """A clean Git checkout holding the row list at configs/e6/rows_A_f0.json, committed; e6.ROOT points at it."""
    repo = tmp_path / "repo"
    (repo / "configs/e6").mkdir(parents=True)
    rows = repo / "configs/e6/rows_A_f0.json"
    rows.write_bytes(pipeline["rows"].read_bytes())
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "rows")
    monkeypatch.setattr(e6, "ROOT", repo)
    _patch_data(monkeypatch, pipeline)
    out = tmp_path / "out"
    return {"repo": repo, "rows": rows, "out": out,
            "args": ["run", "--backends", "ibm", "--submit", "--budget-seconds", "600", "--s-row", "0.36",
                     "--rows", str(rows), *pipeline["args"], "--out-dir", str(out)]}


def test_full_run_with_a_stub_chip(pipeline, frozen):
    """--submit with a stand-in service and sampler: the one job holds 2 + 1 + 2 PUBs in that order, the raw file
    and the result are written, and a perfect chip shows no excess disagreement."""
    backends, _ = e6.fake_backends()
    sampler = _StubSampler(e6.model_weights(pipeline["model"].net)["theta"])
    out = e6.main(frozen["args"], service_factory=lambda: _StubService(backends), sampler_factory=lambda b: sampler)
    pubs = sampler.sent[0]
    assert len(sampler.sent) == 1 and [p[0].name for p in pubs[:2]] == ["cal_all0", "cal_all1"]
    assert [p[0].name for p in pubs[3:]] == ["cal_all0", "cal_all1"] and pubs[2][1].shape == (24, 8)
    assert out["format"] == e6.RESULT_FORMAT and out["rows"] == 24 and out["pilot"]
    assert out["conclusion"]["case"] is None
    assert out["checks"]["s_exact_vs_e0_path_prediction_differences"] == 0
    assert len(out["weights"]["theta"]) == 48 and len(out["weights"]["scale"]) == 8
    assert out["hardware"]["usage_qpu_seconds"] == 7.5 and out["hardware"]["job_id"] == "stubjob0"
    # perfect chip: H-raw is 1,024-shot noise, so D is small; perfect readout leaves H-ro = H-raw
    assert abs(out["primary"]["D"]) < 0.2
    assert out["reported"]["readout"]["a"] == [1.0] * 8 and out["reported"]["readout"]["b"] == [0.0] * 8
    raw = frozen["out"] / "raw" / "stubjob0.json"
    again = e6.main(["analyse", "--raw", str(raw), *pipeline["args"]])
    assert again["primary"] == out["primary"]
    rec = json.loads((frozen["out"] / "attempts" / "stubjob0.json").read_text())
    assert rec["status"] == "done" and rec["used_for_analysis"] and rec["usage_qpu_seconds"] == 7.5
    assert rec["rows_sha256"] == pipeline["content"]["sha256"] and len(rec["commit"]) == 40
    assert rec["budget_seconds"] == "600" and rec["s_row"] == "0.36" and rec["attempt"] == 1
    assert out["hardware"]["frozen_rows"]["rows_commit"] == rec["commit"]
    assert "at least 0.05" in e6.CONCLUSIONS["large"].format(chip="c", delta=0.05)


def test_budget_that_cannot_fit_one_row_per_family_holds():
    with pytest.raises(e6.Hold, match="one row per family"):
        e6.main(["n-per-family", "--budget-seconds", "3", "--s-row", "0.36"])
    assert e6.main(["n-per-family", "--budget-seconds", "10", "--s-row", "0.36"]) == 1     # a pilot, not held
    with pytest.raises(e6.Hold, match="at most the fixed"):
        e6.main(["n-per-family", "--budget-seconds", "600", "--usage-seconds", "1.9"])
    row_ids, X, y = _block()
    with pytest.raises(e6.Hold, match="at least 1"):
        e6.draw_rows(row_ids, X, y, 3, 0)


# ---- Kareem's review of #135 (1 Jan 2027): regression tests ---------------------------------------------------------
def _families(per_family, seed=1):
    """Distinct inputs per family: family f gets per_family[f] rows, plus a duplicate of its first row."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([np.full(n + 1, f) for f, n in enumerate(per_family)])
    X = rng.uniform(0, np.pi, (len(y), 8)).astype(np.float32)
    start = 0
    for n in per_family:                                           # the extra row repeats the family's first row
        X[start + n] = X[start]
        start += n + 1
    return np.arange(len(y)) * 2 + 10, X, y


def test_one_short_family_gives_159_rows_and_a_pilot():
    row_ids, X, y = _families([20, 20, 20, 19, 20, 20, 20, 20])
    picked, order, counts = e6.draw_rows(row_ids, X, y, 8, 20)
    assert counts == [20, 20, 20, 19, 20, 20, 20, 20] and len(picked) == 159 and len(order) == 159
    assert e6.is_pilot(20, 159) and not e6.is_pilot(20, 160) and e6.is_pilot(19, 152)
    # the short family gives all its distinct rows and draws nothing; the families after it get the same rows as
    # when no family is short (a family with exactly n gives all of them too, through the draw)
    full_ids, full_X, full_y = _families([20, 20, 20, 21, 20, 20, 20, 20])
    assert set(y[picked]) == set(range(8)) and np.bincount(y[picked]).tolist() == counts
    rows3 = picked[y[picked] == 3]
    assert sorted(row_ids[rows3]) == sorted(row_ids[e6.distinct_inputs(row_ids, X)][y[e6.distinct_inputs(row_ids, X)] == 3])
    full, _, full_counts = e6.draw_rows(full_ids, full_X, full_y, 8, 20)
    assert full_counts == [20] * 8 and len(full) == 160 and not e6.is_pilot(20, len(full))


def test_pilot_uses_the_actual_total_in_the_analysis():
    pytest.importorskip("torch")
    from fqml.quantum.torch_sim import TorchVQC
    net = TorchVQC(8, 8, 3, seed=2)
    w = e6.model_weights(net)
    fams = ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]
    perfect = [{"00000000": 1024}, {"11111111": 1024}]
    for rows, stated in ((159, False), (160, True)):
        X = np.random.default_rng(3).uniform(0, np.pi, (rows, 8)).astype(np.float32)
        z = e6.exact_expz(net, X)
        out = e6.analyse_arms(y=np.arange(rows) % 8, families=fams, z_exact=z, z_shots=[z], z_raw=z,
                              cal_start=perfect, cal_end=perfect, scale=w["scale"], bias=w["bias"],
                              thresholds={"fpr_1pct": 0.5, "fpr_0.1pct": 0.9}, chip="ibm_fez", n_per_family=20,
                              n_boot=200)
        assert out["pilot"] is (not stated) and out["conclusion"]["stated"] is stated
        assert (out["conclusion"]["case"] is None) is (not stated)


def _neg_inputs(good_shots=True):
    torch = pytest.importorskip("torch")  # noqa: F841
    from fqml.quantum.torch_sim import TorchVQC
    net = TorchVQC(8, 8, 3, seed=7)
    X = np.random.default_rng(8).uniform(0, np.pi, (40, 8)).astype(np.float32)
    z = e6.exact_expz(net, X)
    shots = [e6.shot_expz(net, X, s) for s in e6.SHOT_SEEDS] if good_shots else [z] * 20
    raw = {"counts": [{"00000000": 1024}] * 40, "cal_start": [{"0" * 8: 1024}, {"1" * 8: 1024}],
           "cal_end": [{"0" * 8: 1024}, {"1" * 8: 1024}]}
    pred = e6.head(z, *[e6.model_weights(net)[k] for k in ("scale", "bias")])[1]
    return raw, z, shots, pred


def test_negative_interval_is_stated_only_after_the_checks():
    raw, z, shots, pred = _neg_inputs()
    checks = e6.negative_case_checks(raw=raw, z_exact=z, z_shots=shots, e0_path_pred=pred, pred_exact=pred)
    assert all(c["pass"] for c in checks.values()), checks
    ok = e6.conclusion_record("negative", chip="ibm_fez", delta=0.05, n_per_family=20, rows=160, checks=checks)
    assert ok["stated"] and "less often" in ok["text"]
    # a broken shot arm (no shot noise, identical repeats) and a short circuit fail the checks: nothing is stated
    raw_bad = {**raw, "counts": [{"00000000": 1000}] + raw["counts"][1:]}
    _, _, flat, _ = _neg_inputs(good_shots=False)
    bad = e6.negative_case_checks(raw=raw_bad, z_exact=z, z_shots=flat, e0_path_pred=pred, pred_exact=pred)
    assert {k for k, c in bad.items() if not c["pass"]} == {"shots_per_circuit", "shot_arm_noise", "shot_arm_repeats"}
    no = e6.conclusion_record("negative", chip="ibm_fez", delta=0.05, n_per_family=20, rows=160, checks=bad)
    assert not no["stated"] and "did not all pass" in no["text"]
    none = e6.conclusion_record("negative", chip="ibm_fez", delta=0.05, n_per_family=20, rows=160, checks=None)
    assert not none["stated"]
    # a match is stated without those checks
    assert e6.conclusion_record("match", chip="ibm_fez", delta=0.05, n_per_family=20, rows=160)["stated"]


@pytest.mark.parametrize("field,value", [("s_row", 0), ("s_row", -0.3), ("s_row", float("nan")), ("s_row", "nan"),
                                         ("s_row", float("inf")), ("budget_seconds", float("nan")),
                                         ("budget_seconds", 0), ("budget_seconds", -5), ("budget_seconds", "x")])
def test_check_can_submit_needs_finite_positive_inputs(field, value):
    kw = {"n_rows": 160, "budget_seconds": 600, "s_row": 0.36, "git": {"commit": "a", "dirty": False}, field: value}
    with pytest.raises(e6.Hold):
        e6.check_can_submit(**kw)


def test_exact_20_row_boundary_in_decimal():
    """B = 139.85 s and s_row = 0.67 s pay for exactly 160 rows + 4 calibrations (111.88 s = 80% of B)."""
    assert e6.n_per_family_rule(139.85, 0.67) == 20
    assert e6.n_per_family_rule("139.85", "0.67") == 20
    assert e6.main(["n-per-family", "--budget-seconds", "139.85", "--s-row", "0.67"]) == 20
    clean = {"commit": "a", "dirty": False}
    ok = e6.check_can_submit(n_rows=160, budget_seconds=139.85, s_row=0.67, git=clean)
    assert Decimal(ok["expected_qpu_seconds"]) == Decimal(ok["limit_qpu_seconds"]) == Decimal("111.88")
    with pytest.raises(e6.Hold, match="rows are not redrawn"):
        e6.check_can_submit(n_rows=161, budget_seconds=139.85, s_row=0.67, git=clean)
    with pytest.raises(e6.Hold, match="rows are not redrawn"):                  # balance fell after the draw
        e6.check_can_submit(n_rows=160, budget_seconds="139.84", s_row=0.67, git=clean)
    with pytest.raises(e6.Hold, match="at least one row"):
        e6.check_can_submit(n_rows=0, budget_seconds=600, s_row=0.36, git=clean)


# ---- Kareem's second review of #135 (1 Jan 2027): attempt records, frozen row list, small fixes ----------------------
@pytest.mark.parametrize("mode", ["raise", "short"])
def test_failed_job_keeps_its_attempt_record(pipeline, frozen, mode):
    """A job that errors in result(), or returns 23 of 24 rows: the attempt record is written when the job is
    accepted and closed as failed with its QPU seconds; no raw counts are saved, so nothing reaches the analysis."""
    backends, _ = e6.fake_backends()
    sampler = _StubSampler(e6.model_weights(pipeline["model"].net)["theta"], job_id=f"job-{mode}", mode=mode)
    with pytest.raises(e6.Hold, match="sent once more"):
        e6.main(frozen["args"], service_factory=lambda: _StubService(backends), sampler_factory=lambda b: sampler)
    rec = json.loads((frozen["out"] / "attempts" / f"job-{mode}.json").read_text())
    assert rec["status"] == "failed" and rec["used_for_analysis"] is False and rec["usage_qpu_seconds"] == 7.5
    assert rec["chip"] in e6.CANDIDATES and len(rec["commit"]) == 40 and rec["rows"] == 24
    assert rec["rows_sha256"] == pipeline["content"]["sha256"] and rec["error"]
    assert not (frozen["out"] / "raw").exists()


def test_retry_keeps_the_first_record(pipeline, frozen):
    backends, _ = e6.fake_backends()
    theta = e6.model_weights(pipeline["model"].net)["theta"]
    first = _StubSampler(theta, job_id="job-1", mode="raise")
    with pytest.raises(e6.Hold):
        e6.main(frozen["args"], service_factory=lambda: _StubService(backends), sampler_factory=lambda b: first)
    before = (frozen["out"] / "attempts" / "job-1.json").read_bytes()
    second = _StubSampler(theta, job_id="job-2")
    e6.main(frozen["args"], service_factory=lambda: _StubService(backends), sampler_factory=lambda b: second)
    assert (frozen["out"] / "attempts" / "job-1.json").read_bytes() == before
    rec2 = json.loads((frozen["out"] / "attempts" / "job-2.json").read_text())
    assert rec2["attempt"] == 2 and rec2["earlier_attempts"] == ["job-1.json"] and rec2["status"] == "done"
    # a second record for the same job ID is refused, the first stays
    with pytest.raises(e6.Hold, match="already exists"):
        e6.open_attempt(frozen["out"], kind="e6", job_id="job-1", chip="ibm_fez", git={"commit": "a"},
                        rows_sha256="x", budget_seconds=600, s_row=0.36, n_rows=24)
    assert (frozen["out"] / "attempts" / "job-1.json").read_bytes() == before


def test_git_failure_is_never_a_clean_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(e6, "ROOT", tmp_path)                       # not a repository: git exits 128
    with pytest.raises(e6.Hold, match="cannot be established"):
        e6.git_state()
    with pytest.raises(e6.Hold, match="cannot be established"):
        e6.check_can_submit(n_rows=10, budget_seconds=600, s_row=0.36)
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=128, stdout=""))
    with pytest.raises(e6.Hold):
        e6.git_state()


def test_git_state_sees_a_dirty_checkout(frozen):
    st = e6.git_state()
    assert not st["dirty"] and len(st["commit"]) == 40
    (frozen["repo"] / "new.txt").write_text("x")
    assert e6.git_state()["dirty"]


def test_the_frozen_list_must_be_the_committed_one(pipeline, frozen, tmp_path):
    content = e6.read_rows_file(frozen["rows"])
    commit = e6.git_state()["commit"]
    assert e6.verify_frozen_rows(frozen["rows"], content, commit)["rows_sha256"] == content["sha256"]
    # a self-consistent list outside the checkout never reaches the sampler
    backends, _ = e6.fake_backends()
    args = list(frozen["args"])
    args[args.index("--rows") + 1] = str(pipeline["rows"])
    with pytest.raises(e6.Hold, match="of this checkout only"):
        e6.main(args, service_factory=lambda: _StubService(backends), sampler_factory=_no_ibm)
    # edited on disk after the commit (still self-consistent): held before the sampler
    edited = dict(content, rows=content["rows"][::-1])
    edited["sha256"] = e6.rows_digest(edited)
    frozen["rows"].write_text(json.dumps(edited))
    _git(frozen["repo"], "update-index", "--assume-unchanged", "configs/e6/rows_A_f0.json")   # status looks clean
    with pytest.raises(e6.Hold, match="differs from the copy"):
        e6.main(frozen["args"], service_factory=lambda: _StubService(backends), sampler_factory=_no_ibm)


def test_an_untracked_list_is_refused(pipeline, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "configs/e6").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "README").write_text("x")
    _git(repo, "add", "README")
    _git(repo, "commit", "-q", "-m", "x")
    rows = repo / "configs/e6/rows_A_f0.json"
    rows.write_bytes(pipeline["rows"].read_bytes())
    monkeypatch.setattr(e6, "ROOT", repo)
    with pytest.raises(e6.Hold, match="failed|not tracked"):
        e6.verify_frozen_rows(rows, e6.read_rows_file(rows), e6.git_state()["commit"])


def test_token_from_the_environment_only(monkeypatch):
    monkeypatch.delenv(e6.TOKEN_ENV, raising=False)
    with pytest.raises(e6.Hold, match="environment variable only"):
        e6.ibm_service()


def test_small_fixes():
    assert "e6_hardware timing --backends ibm --budget-seconds 600 --submit" in e6.__doc__
    fams = ["Benign", "DDoS", "DoS", "Recon", "Web", "BruteForce", "Spoofing", "Mirai"]
    assert "20 rows in every family" in e6.subset_note(np.repeat(np.arange(8), 20), fams)
    short = e6.subset_note(np.r_[np.repeat(np.arange(8), 20)[:-1]], fams)
    assert "Mirai 19" in short and "short family" in short
    assert e6.conclusion(0.05, 0.08) == "large"
