"""E6: the Phase 1 quantum model on IBM hardware (docs/PREREG_E6.md). Owner: Nouran. Reviewer: Kareem.

Every rule here comes from docs/PREREG_E6.md; the section numbers below are that file's. Nothing is sent to IBM
unless a command is given --submit, and a submission also needs a clean checkout, the committed row list (for
`run`), the QPU seconds left and the timing result (§3). Without --submit, `timing` and `run` build every circuit,
pick the chip and check the calibration circuits, then stop (a dry run that uses no QPU time).

    # 1. which chip and circuit the §2 rule picks today (no job; `--backends fake` uses the IBM fake backends)
    python -m experiments.e6_hardware select --backends ibm
    # 2. timing test (§3), after the Gate 1 sign-off: 10 random inputs from [0, pi]^8, 1,024 shots, one job
    python -m experiments.e6_hardware timing --backends ibm --budget-seconds 600 --submit
    # 3. rows per family from the §3 rule (s_row from step 2, B read on the platform on the day)
    python -m experiments.e6_hardware n-per-family --budget-seconds 600 --s-row 0.36
    # 4. draw the rows once and commit configs/e6/rows_A_f0.json (§1 step 3) before the job
    python -m experiments.e6_hardware draw-rows --n-per-family 100
    # 5. the E6 job (§2), then the analysis of §4 and §5 (runs by itself after the job)
    python -m experiments.e6_hardware run --backends ibm --budget-seconds 600 --s-row 0.36 --submit
    #    (from a clean checkout of the commit that holds the approved script AND the committed row list)
    # 5b. the analysis again from the saved raw counts, without the chip
    python -m experiments.e6_hardware analyse --raw results/e6/raw/<job id>.json

What each part does:
  §1  rows      the fold 0 protocol A test block, one row per distinct 8-feature input vector (lowest row_id kept),
                `n_per_family` rows of each family drawn with numpy.random.default_rng(6) (one generator, families
                in label-map order), then the run order: a shuffle with a new numpy.random.default_rng(6).
  §2  circuit   fqml.quantum.qiskit_circuit.build_vqc(8, 3, "chain", 2), trained angles bound, inputs left as
                parameters, all 8 qubits measured into register "meas" (qubit q -> bit q). Transpiled at
                optimization level 3 with seeds 0-9 on every candidate chip that the instance lists and that is
                operational and not under maintenance; a circuit with any gate or measurement lacking an error value
                is rejected (`strict_success`); per chip the fewest two-qubit gates win, then the higher estimated
                success, then the lower seed; across chips the highest estimated success wins, an exact tie going to
                D7's order (Marrakesh, Kingston, Fez). No chip left, or more than 21 two-qubit gates: the job is held.
      calibration  all |0> and all |1> on the same 8 physical qubits, each measured into the same bit as in the
                model circuit, at the start and at the end of the job (4 circuits), checked before sending.
      execution SamplerV2, 1,024 shots, dynamical decoupling off, gate and measurement twirling off, one job.
  §3  rows from the QPU allowance: n_per_family = min(100, floor(((0.8 B - t_job) / s_row - 4) / 8)), t_job = 2 s;
                s_row = (usage - t_job) / 10 from the timing test, all in decimal arithmetic (seconds are read as
                decimal text, so the rule and the check before sending agree at an exact fit). Held (not a pilot):
                timing usage at most 2 s, or a B that cannot fit one row per family. B and s_row must be finite and
                positive before any sampler is built. A family with fewer distinct rows gives all it has (§1).
  §4  arms      S-exact (TorchVQC, no shots), S-1024 (20 repeats, generators 10,001-10,020), H-raw (the chip's
                counts), H-ro (H-raw with each qubit's readout error removed). Primary: D = mean(s_i - h_i), 95%
                percentile interval from 10,000 bootstrap resamples of rows (numpy.random.default_rng(6)).
  §5  conclusion from the interval of D for H-raw and the margin 0.05, the table read top to bottom: wholly below
                0 (stated only after the script and shot-arm checks pass), match, small, large, inconclusive. None is
                stated in a pilot: under 20 rows per family or under 160 rows in total.

  §6  every accepted job gets an attempt record in results/e6/attempts/<job id>.json at once (job ID, chip, commit,
                row-list digest, B, s_row), updated with its status and QPU seconds when they are known, failed and
                cancelled jobs included. A retry gets its own record; no record is ever overwritten by another job.
                Counts of a failed attempt are never saved for analysis.
  §7  a job is sent only when Git confirms a clean checkout and its commit, and `run` only with the approved
                configs/e6/rows_A_f0.json tracked at that commit, byte for byte, with a matching SHA-256.

The IBM token is read only from the environment variable QISKIT_IBM_TOKEN (§7; never a saved account or a file), and
is never printed or written. Results go to results/e6/ (internal until the Gate 1 sign-off is recorded, §7).
"""
from __future__ import annotations

import argparse
import hashlib
from decimal import Decimal, InvalidOperation
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "E0-ciciot2023-vqc-c8.top8-A-f0-s0"         # §1: the model run (fold 0, seed 0)
PROTOCOL, FOLD, SEED = "A", 0, 0
E0_RESULT = ROOT / "results/e0/runs" / f"{RUN_ID}.json"
ROWS_FILE = ROOT / "configs/e6/rows_A_f0.json"
OUT_DIR = ROOT / "results/e6"
ROWS_FORMAT = "fqml-e6-rows/1"
RAW_FORMAT = "fqml-e6-raw/1"
RESULT_FORMAT = "fqml-e6-result/1"

N_QUBITS, N_LAYERS, ENTANGLER, VERSION = 8, 3, "chain", 2     # §2 circuit
CANDIDATES = ("ibm_fez", "ibm_kingston", "ibm_marrakesh")     # §2 step 1 (Heron, D7)
D7_ORDER = ("ibm_marrakesh", "ibm_kingston", "ibm_fez")       # §2 step 2: an exact tie goes to this order
FAKE_NAMES = {"ibm_fez": "FakeFez", "ibm_kingston": "FakeKingston", "ibm_marrakesh": "FakeMarrakesh"}
OPT_LEVEL = 3                                                 # D7
TRANSPILER_SEEDS = tuple(range(10))                           # §2 step 1
MAX_TWO_QUBIT = 21                                            # §2 step 3 (S4: chain, no SWAPs)
SHOTS = 1_024                                                 # E5
REGISTER = "meas"                                             # classical register of every E6 circuit

DRAW_SEED = 6                                                 # §1 draw, run order, timing inputs, bootstrap
TIMING_ROWS = 10                                              # §3 timing test
T_JOB = 2.0                                                   # §3 fixed seconds per job (IBM's estimate)
SHARE_OF_B = 0.8                                              # §3 at most 80% of B
CAL_CIRCUITS = 4                                              # §3 counted as 4 rows
CAP, MINIMUM = 100, 20                                        # §3 rows per family
SHOT_SEEDS = tuple(10_000 + r for r in range(1, 21))          # §4 S-1024: E0's SHOT_SEED + r, r = 1..20
N_BOOT = 10_000                                               # §4 bootstrap resamples
DELTA = 0.05                                                  # §5 margin
TOKEN_ENV, INSTANCE_ENV = "QISKIT_IBM_TOKEN", "QISKIT_IBM_INSTANCE"
DEFAULT_INSTANCE = "open-instance"                            # docs/ACCOUNTS.md


class Hold(SystemExit):
    """A PREREG_E6 rule says the job is not sent (no chip left, too many two-qubit gates, a failed check)."""


def log(msg: str) -> None:
    print(msg, flush=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj) -> Path:
    from fqml.exp.results import write_json as _write
    return _write(path, obj)


# ---- §3: rows from the QPU allowance --------------------------------------------------------------------------
# Seconds are sized in decimal arithmetic (each value read from its decimal text), so a job that fits exactly under the
# 80% share gives the same answer in the §3 rule and in the check before sending (Kareem's review of #135).
def dec(value, name: str, *, positive: bool = True) -> Decimal:
    """`value` as a Decimal from its decimal text; it must be finite and > 0 (or >= 0 with positive=False)."""
    if value is None or isinstance(value, bool):
        raise Hold(f"{name} is missing")
    try:
        d = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        raise Hold(f"{name} = {value!r} is not a number") from None
    if not d.is_finite() or (d <= 0 if positive else d < 0):
        raise Hold(f"{name} = {value} must be a finite number {'> 0' if positive else '>= 0'}")
    return d


def s_row_from(usage_seconds: float, n_rows: int = TIMING_ROWS, t_job: float = T_JOB) -> float:
    """QPU seconds per row at 1,024 shots: (usage - t_job) / n_rows, so the fixed time per job is not spread."""
    usage, tj = dec(usage_seconds, "timing usage"), dec(t_job, "t_job")
    if not usage > tj:
        raise Hold(f"timing usage {usage_seconds} s is at most the fixed {t_job} s per job: no per-row time can be "
                   "measured, so the job is held and PREREG_E6 amended (§3 Hold)")
    return float((usage - tj) / n_rows)


def n_per_family_rule(budget_seconds: float, s_row: float, *, t_job: float = T_JOB, share: float = SHARE_OF_B,
                      cap: int = CAP, n_cal: int = CAL_CIRCUITS, n_families: int = 8) -> int:
    """§3: min(cap, floor(((share * B - t_job) / s_row - n_cal) / n_families)), in decimal arithmetic; 0 when nothing
    fits (the caller holds the job then, §3 Hold). B and s_row must be finite, s_row > 0 and B >= 0."""
    B, s, sh, tj = dec(budget_seconds, "B", positive=False), dec(s_row, "s_row"), dec(share, "share"), dec(t_job, "t_job")
    n = int((((sh * B - tj) / s - n_cal) / n_families).to_integral_value(rounding="ROUND_FLOOR"))
    return max(0, min(cap, n))


def job_seconds(n_rows: int, s_row, *, t_job=T_JOB, n_cal: int = CAL_CIRCUITS) -> Decimal:
    """Expected QPU seconds of one job, in decimal: the fixed time plus every row and calibration circuit."""
    return dec(t_job, "t_job") + dec(s_row, "s_row") * (int(n_rows) + n_cal)


def is_pilot(n_per_family: int, total_rows: int | None = None, n_families: int = 8) -> bool:
    """§3: a pilot from 1 to 19 rows per family, or fewer than 160 rows in total (a short family, §1)."""
    total = n_per_family * n_families if total_rows is None else total_rows
    return n_per_family < MINIMUM or total < MINIMUM * n_families


def timing_inputs() -> np.ndarray:
    """§3: 10 input vectors drawn uniformly from [0, pi]^8 with numpy.random.default_rng(6); no dataset row."""
    return np.random.default_rng(DRAW_SEED).uniform(0.0, np.pi, size=(TIMING_ROWS, N_QUBITS))


# ---- §1: the rows ---------------------------------------------------------------------------------------------
def distinct_inputs(row_ids: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Positions (into row_ids / X) of one row per distinct input vector, the one with the lowest row_id, sorted by
    row_id. Inputs are compared exactly (the float32 values the circuit receives)."""
    row_ids = np.asarray(row_ids, dtype=np.int64)
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
    order = np.argsort(row_ids, kind="stable")
    keys = X[order].view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
    _, first = np.unique(keys, return_index=True)               # first occurrence in row_id order
    return np.sort(order[first])


def draw_rows(row_ids, X, y, n_families: int, n_per_family: int, seed: int = DRAW_SEED):
    """§1 steps 1-2 and the run order. Returns (positions in draw order, run order as positions into that list,
    rows per family).

    Draw order: families 0..n_families-1 in label-map order, each family's `n_per_family` rows drawn uniformly
    without replacement from its distinct rows (sorted by row_id) with ONE numpy.random.default_rng(seed).
    A family with fewer distinct rows than `n_per_family` gives all of them, in row_id order, and the generator
    draws nothing for it; no other family gets more rows in its place (§1 step 2).
    Run order: a permutation drawn by a NEW numpy.random.default_rng(seed) after the draw."""
    if n_per_family < 1:
        raise Hold("n_per_family must be at least 1: a budget that cannot fit one row per family holds the job")
    row_ids = np.asarray(row_ids, dtype=np.int64)
    y = np.asarray(y, dtype=np.int64)
    keep = distinct_inputs(row_ids, X)
    rng = np.random.default_rng(seed)
    picked, counts = [], []
    for f in range(n_families):
        pool = keep[y[keep] == f]                                 # sorted by row_id
        if len(pool) < n_per_family:                              # short family: all of them, nothing drawn
            take = pool
        else:
            take = pool[rng.choice(len(pool), size=n_per_family, replace=False)]
        picked.append(take)
        counts.append(int(len(take)))
    picked = np.concatenate(picked) if picked else np.zeros(0, np.int64)
    if not len(picked):
        raise Hold("no test row in any family")
    order = np.random.default_rng(seed).permutation(len(picked))
    return picked, order, counts


def rows_digest(content: dict) -> str:
    """SHA-256 of the row list: the canonical JSON of everything in the file except the digest itself."""
    body = {k: v for k, v in content.items() if k != "sha256"}
    return sha256_bytes(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())


def read_rows_file(path=ROWS_FILE) -> dict:
    content = json.loads(Path(path).read_text())
    if content.get("format") != ROWS_FORMAT:
        raise Hold(f"{path}: not an E6 row list ({ROWS_FORMAT})")
    if rows_digest(content) != content.get("sha256"):
        raise Hold(f"{path}: the SHA-256 does not match the list; the row list is never redrawn or edited (§1)")
    return content


# ---- §2: the circuit, its strict success estimate and the chip -----------------------------------------------
def model_circuit(theta):
    """build_vqc(8, 3, "chain", 2) with the trained angles bound, the 8 inputs left as parameters and every qubit q
    measured into bit q of register "meas". Returns (circuit, the 8 input parameters)."""
    from qiskit import ClassicalRegister

    from fqml.quantum.qiskit_circuit import build_vqc
    qc, x, th = build_vqc(N_QUBITS, N_LAYERS, ENTANGLER, VERSION)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    if len(theta) != len(th):
        raise ValueError(f"{len(theta)} angles given, the circuit has {len(th)}")
    qc = qc.assign_parameters(dict(zip(th, theta)))
    creg = ClassicalRegister(N_QUBITS, REGISTER)
    qc.add_register(creg)
    for q in range(N_QUBITS):
        qc.measure(q, creg[q])
    return qc, list(x)


SKIPPED_OPS = ("barrier", "delay")


def strict_success(circ, target) -> float | None:
    """§2: product of (1 - error) over every gate AND every measurement of the transpiled circuit, from `target`
    (the day's calibration). None = rejected: some gate or measurement has no error value (an uncalibrated gate is
    never counted as perfect). spikes/s4_hw_transpile.success_estimate (skips such gates) is kept unchanged."""
    if target is None:
        return None
    logp = 0.0
    for inst in circ.data:
        name = inst.operation.name
        if name in SKIPPED_OPS:
            continue
        qargs = tuple(circ.find_bit(q).index for q in inst.qubits)
        try:
            props = target[name][qargs]
        except KeyError:
            return None
        if props is None or props.error is None:
            return None
        logp += math.log1p(-min(float(props.error), 0.999999))
    return float(math.exp(logp))


def two_qubit_gates(circ) -> int:
    return sum(1 for inst in circ.data if inst.operation.num_qubits == 2 and inst.operation.name not in SKIPPED_OPS)


def measured_qubits(circ) -> list[tuple[int, int]]:
    """(physical qubit, bit of register "meas") of every measurement, sorted by bit."""
    out = []
    for inst in circ.data:
        if inst.operation.name == "measure":
            q = circ.find_bit(inst.qubits[0]).index
            bits = [i for r, i in circ.find_bit(inst.clbits[0]).registers if r.name == REGISTER]
            if not bits:
                raise ValueError(f"a measurement writes outside register {REGISTER!r}")
            out.append((q, bits[0]))
    return sorted(out, key=lambda t: t[1])


def transpile_on_chip(qc, backend, seeds=TRANSPILER_SEEDS) -> list[dict]:
    """§2 step 1 on one chip: transpile at optimization level 3 with every seed; each entry has the circuit, its
    two-qubit gate count, depth and strict success estimate (None = rejected)."""
    from qiskit import transpile
    entries = []
    for s in seeds:
        c = transpile(qc, backend=backend, optimization_level=OPT_LEVEL, seed_transpiler=int(s))
        entries.append({"seed": int(s), "circuit": c, "two_qubit_gates": two_qubit_gates(c), "depth": c.depth(),
                        "est_success": strict_success(c, backend.target)})
    return entries


def best_on_chip(entries: list[dict]) -> dict | None:
    """Rejected circuits dropped; then the fewest two-qubit gates, ties to the higher estimate, then the lower seed."""
    ok = [e for e in entries if e["est_success"] is not None]
    if not ok:
        return None
    return min(ok, key=lambda e: (e["two_qubit_gates"], -e["est_success"], e["seed"]))


def choose_chip(kept: dict) -> str | None:
    """§2 step 2: the chip whose kept circuit has the highest estimate; an exact tie goes to D7's order."""
    names = [n for n, e in kept.items() if e is not None]
    if not names:
        return None
    best = max(kept[n]["est_success"] for n in names)
    tied = [n for n in names if kept[n]["est_success"] == best]
    return min(tied, key=lambda n: D7_ORDER.index(n) if n in D7_ORDER else len(D7_ORDER))


def skip_reason(name: str, listed, backend) -> str | None:
    """§2 step 1: why a candidate is skipped today (not listed by the instance, offline, under maintenance)."""
    if name not in set(listed) or backend is None:
        return "not listed by the instance"
    try:
        st = backend.status()
    except Exception as e:                                    # a status that cannot be read is not "operational"
        return f"status unreadable ({type(e).__name__})"
    if not getattr(st, "operational", False):
        return "offline"
    if "maint" in str(getattr(st, "status_msg", "")).lower():
        return "under maintenance"
    return None


def calibration_time(backend) -> str | None:
    try:
        props = backend.properties()
        when = getattr(props, "last_update_date", None)
        return when.isoformat() if hasattr(when, "isoformat") else (str(when) if when else None)
    except Exception:
        return None


def select_circuit(qc, backends: dict, listed, *, seeds=TRANSPILER_SEEDS) -> dict:
    """The whole §2 rule. `backends`: name -> backend (None when the instance does not list it); `listed`: the
    names the instance lists today. Returns the choice (with the circuit) and a summary of every candidate.
    Raises Hold when no chip is left or the chosen circuit has more than 21 two-qubit gates."""
    summary, kept = {}, {}
    for name in CANDIDATES:
        backend = backends.get(name)
        why = skip_reason(name, listed, backend)
        if why:
            summary[name] = {"skipped": why}
            continue
        entries = transpile_on_chip(qc, backend, seeds)
        best = best_on_chip(entries)
        kept[name] = best
        summary[name] = {"seeds": [{k: e[k] for k in ("seed", "two_qubit_gates", "depth", "est_success")}
                                   for e in entries],
                         "kept_seed": best["seed"] if best else None,
                         "skipped": None if best else "every transpiled circuit rejected (missing error values)"}
    chip = choose_chip(kept)
    if chip is None:
        raise Hold("no candidate chip left by the §2 rule: the job is held and PREREG_E6 is amended first "
                   f"({json.dumps({n: s.get('skipped') for n, s in summary.items()})})")
    best = kept[chip]
    if best["two_qubit_gates"] > MAX_TWO_QUBIT:
        raise Hold(f"{chip}: the chosen circuit has {best['two_qubit_gates']} two-qubit gates (> {MAX_TWO_QUBIT}); "
                   "the job is not sent and the cause is written in PREREG_E6 §9 first")
    circ = best["circuit"]
    layout = [q for q, _ in measured_qubits(circ)]
    return {"chip": chip, "backend": backends[chip], "circuit": circ, "seed": best["seed"],
            "two_qubit_gates": best["two_qubit_gates"], "depth": best["depth"], "est_success": best["est_success"],
            "physical_qubits": layout, "calibration_time": calibration_time(backends[chip]),
            "candidates": summary}


def selection_record(sel: dict) -> dict:
    """What a result file keeps of the selection (everything but the backend and circuit objects)."""
    return {k: v for k, v in sel.items() if k not in ("backend", "circuit")}


# ---- §2: readout calibration circuits on the same physical qubits ---------------------------------------------
def calibration_circuits(circ, target=None):
    """All |0> and all |1> (an X on every measured qubit), on the physical qubits that `circ` measures, each into
    the same bit of register "meas". Built directly for the chip (X and measure are native), not transpiled."""
    from qiskit import ClassicalRegister, QuantumCircuit
    meas = measured_qubits(circ)
    out = []
    for prepared in (0, 1):
        c = QuantumCircuit(circ.num_qubits, name=f"cal_all{prepared}")
        creg = ClassicalRegister(N_QUBITS, REGISTER)
        c.add_register(creg)
        if prepared:
            for q, _ in meas:
                c.x(q)
        for q, b in meas:
            c.measure(q, creg[b])
        out.append(c)
    if target is not None:
        for c in out:
            if strict_success(c, target) is None:
                raise Hold(f"{c.name}: an X or a measurement on the chosen qubits has no calibration error value")
    return out


def check_calibration(circ, cals) -> None:
    """§2: before sending, the calibration circuits measure exactly the physical qubits of `circ`, each into the
    same bit, in the same order, and prepare all |0> (no gate) and all |1> (one X on each of those qubits)."""
    want = measured_qubits(circ)
    if len(want) != N_QUBITS or sorted(b for _, b in want) != list(range(N_QUBITS)):
        raise Hold(f"the model circuit measures {want}, not 8 qubits into bits 0-7")
    if len(cals) != 2:
        raise Hold("expected two calibration circuits (all |0>, all |1>)")
    for prepared, c in enumerate(cals):
        if measured_qubits(c) != want:
            raise Hold(f"{c.name}: measures {measured_qubits(c)}, the model circuit measures {want}")
        meas_order = [(c.find_bit(i.qubits[0]).index) for i in c.data if i.operation.name == "measure"]
        if meas_order != [q for q, _ in want]:
            raise Hold(f"{c.name}: measurements not in the model circuit's bit order")
        gates = [(i.operation.name, c.find_bit(i.qubits[0]).index) for i in c.data
                 if i.operation.name not in ("measure", "barrier")]
        expected = [("x", q) for q, _ in want] if prepared else []
        if sorted(gates) != sorted(expected):
            raise Hold(f"{c.name}: gates {gates}, expected {expected}")


def input_values(circ, x_params, X) -> np.ndarray:
    """Rows of X ([N, 8] inputs) as parameter values in the order of circ.parameters (what SamplerV2 binds)."""
    index = {p: i for i, p in enumerate(x_params)}
    params = list(circ.parameters)
    if set(params) != set(x_params):
        raise Hold(f"the transpiled circuit's parameters {sorted(p.name for p in params)} are not the 8 inputs")
    cols = [index[p] for p in params]
    return np.asarray(X, dtype=float)[:, cols]


# ---- counts -> <Z>, readout correction, the output layer ---------------------------------------------------------
def expz_from_counts(counts: dict, n_bits: int = N_QUBITS) -> np.ndarray:
    """<Z_q> per bit q of register "meas" from a counts dict. Qiskit keys are little-endian (bit 0 is the rightmost
    character); the value of bit q is read as (int(key, 2) >> q) & 1, never from a string position."""
    total, ones = 0, np.zeros(n_bits)
    for key, c in counts.items():
        v = int(str(key).replace(" ", ""), 2) if not str(key).startswith("0x") else int(key, 16)
        total += c
        ones += c * ((v >> np.arange(n_bits)) & 1)
    if total == 0:
        raise ValueError("empty counts")
    return 1.0 - 2.0 * ones / total


def prob_read0(counts: dict, n_bits: int = N_QUBITS) -> np.ndarray:
    return (1.0 + expz_from_counts(counts, n_bits)) / 2.0


def readout_ab(cal_start: list, cal_end: list) -> dict:
    """a = P(read 0 | prepared 0), b = P(read 0 | prepared 1) per qubit, at the start, the end and their mean."""
    a0, b0 = prob_read0(cal_start[0]), prob_read0(cal_start[1])
    a1, b1 = prob_read0(cal_end[0]), prob_read0(cal_end[1])
    return {"a_start": a0, "b_start": b0, "a_end": a1, "b_end": b1, "a": (a0 + a1) / 2, "b": (b0 + b1) / 2}


def correct_readout(z_raw: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """§4 H-ro: <Z> = (<Z>_raw - (a + b - 1)) / (a - b), per qubit (no clipping)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.any(a - b <= 0):
        raise ValueError("a - b <= 0 on some qubit: the calibration circuits cannot be inverted")
    return (np.asarray(z_raw, float) - (a + b - 1.0)) / (a - b)


def head(z: np.ndarray, scale: np.ndarray, bias: np.ndarray):
    """§2 output layer: logits = scale * <Z> + bias; (probabilities, prediction, attack score 1 - P(Benign))."""
    logits = np.asarray(z, float) * np.asarray(scale, float) + np.asarray(bias, float)
    logits = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=-1, keepdims=True)
    return p, p.argmax(axis=-1), 1.0 - p[..., 0]


# ---- §4 statistics, §5 conclusion -------------------------------------------------------------------------------
def wilson(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def excess_disagreement(s: np.ndarray, h: np.ndarray, *, n_boot: int = N_BOOT, seed: int = DRAW_SEED) -> dict:
    """§4 primary: D = mean(s_i - h_i), 95% percentile interval from `n_boot` resamples of rows."""
    d = np.asarray(s, float) - np.asarray(h, float)
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"D": float(d.mean()), "ci95": [float(lo), float(hi)], "rows": int(n), "bootstrap": n_boot,
            "bootstrap_seed": seed, "method": "percentile"}


CONCLUSIONS = {
    "negative": "The chip changes the model's answers detectably less often than 1,024 simulated shots do. The "
                "script and the shot arm were checked for an error; this is stated as found, with no effect of the "
                "hardware beyond shot noise.",
    "match": "On {chip}, the upper bound on the excess disagreement is below {delta}: the model's predictions match "
             "the simulation within {delta}, with no detectable effect of the hardware beyond shot noise.",
    "small": "The hardware changes some predictions, detectably but by less than {delta}.",
    "large": "The hardware changes the model's predictions by at least {delta} beyond shot noise.",
    "inconclusive": "Inconclusive at this number of rows.",
}


def conclusion(lo: float, hi: float, *, delta: float = DELTA, pilot: bool = False) -> str | None:
    """§5 table, read top to bottom. A pilot (§3) states none: None."""
    if pilot:
        return None
    if hi < 0:
        return "negative"
    if lo <= 0 <= hi and hi < delta:
        return "match"
    if lo > 0 and hi < delta:
        return "small"
    if lo >= delta:
        return "large"
    return "inconclusive"


def conclusion_record(case, *, chip, delta, n_per_family, rows, checks=None) -> dict:
    """What the result file says about §5. The interval-below-0 case is stated only after the §5 error checks pass."""
    out = {"case": case, "delta": delta, "stated": case is not None,
           "scope": "one model, one chip, one day (PREREG_E6 §5)"}
    if case is None:
        out["text"] = (f"Pilot ({n_per_family} rows per family asked, {rows} rows in total; a conclusion needs at "
                       f"least {MINIMUM} per family and {MINIMUM * 8} in total): no conclusion is stated "
                       "(PREREG_E6 §3, §5).")
        return out
    if case == "negative":
        passed = bool(checks) and all(c["pass"] for c in checks.values())
        out["checks"] = checks
        out["stated"] = passed
        if not passed:
            failed = sorted(k for k, c in (checks or {}).items() if not c["pass"]) or ["no checks were run"]
            out["text"] = ("The interval of D lies below 0, but the §5 error checks did not all pass "
                           f"({', '.join(failed)}): nothing is stated until the script and the shot arm are fixed.")
            return out
    out["text"] = CONCLUSIONS[case].format(chip=chip, delta=delta)
    return out


def negative_case_checks(*, raw: dict, z_exact, z_shots, e0_path_pred, pred_exact, shots: int = SHOTS) -> dict:
    """§5: before an interval wholly below 0 is stated, the script and the shot arm are checked for an error.
      shots_per_circuit   every row and calibration circuit of the job holds exactly 1,024 shots
      s_exact_e0_path     S-exact's predictions equal the E0 path's (TorchModel.proba, float32)
      shot_arm_noise      S-1024's <Z> error is the size 1,024 shots give: RMS within 0.8-1.25 of
                          sqrt(mean(1 - <Z>^2) / 1,024) over rows, qubits and the 20 repeats
      shot_arm_repeats    the 20 repeats differ from one another (each has its own generator)"""
    totals = [sum(c.values()) for c in raw["counts"]] + [sum(c.values()) for c in raw["cal_start"] + raw["cal_end"]]
    z_exact = np.asarray(z_exact, float)
    expected = float(np.sqrt(np.mean(1.0 - z_exact ** 2) / shots))
    got = rms(np.concatenate(z_shots), np.concatenate([z_exact] * len(z_shots)))
    ratio = got / expected if expected > 0 else math.nan
    distinct = len({np.asarray(z).tobytes() for z in z_shots})
    return {
        "shots_per_circuit": {"pass": all(t == shots for t in totals), "min": int(min(totals)), "max": int(max(totals))},
        "s_exact_e0_path": {"pass": bool(np.array_equal(np.asarray(e0_path_pred), np.asarray(pred_exact))),
                            "differences": int((np.asarray(e0_path_pred) != np.asarray(pred_exact)).sum())},
        "shot_arm_noise": {"pass": bool(0.8 <= ratio <= 1.25), "rms": got, "expected": expected, "ratio": ratio},
        "shot_arm_repeats": {"pass": distinct == len(z_shots), "distinct": distinct, "repeats": len(z_shots)},
    }


def slope_through_zero(z_arm: np.ndarray, z_exact: np.ndarray) -> list[float]:
    """Per qubit: least-squares slope of the arm's <Z> on exact <Z>, fitted through 0."""
    num = (np.asarray(z_arm) * z_exact).sum(axis=0)
    den = (np.asarray(z_exact) ** 2).sum(axis=0)
    return [float(v) for v in num / den]


def rms(z_arm: np.ndarray, z_exact: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(z_arm, float) - z_exact) ** 2)))


def subset_scores(y, pred, score, families, thresholds) -> dict:
    """On the subset (unweighted): 8-class and 7-class macro-F1, attack recall and the false-positive rate reached
    at E0's 1,024-shot thresholds."""
    from fqml.eval.metrics import binary, c7m_index, multiclass
    m7, fam7 = c7m_index(families)
    y, pred = np.asarray(y, np.int64), np.asarray(pred, np.int64)
    b = binary(y, score, thresholds)
    return {"c8_macro_f1": multiclass(y, pred, families)["macro_f1"],
            "c7m_macro_f1": multiclass(m7[y], m7[pred], fam7)["macro_f1"],
            **{t: {"attack_recall": b[t]["attack_recall"], "fpr_reached": b[t]["fpr_reached"],
                   "threshold": b[t]["threshold"]} for t in thresholds},
            "benign_rows": b["benign_rows"]}


def subset_note(y, families) -> str:
    counts = np.bincount(np.asarray(y, np.int64), minlength=len(families)).tolist()
    per = (f"{counts[0]} rows in every family" if len(set(counts)) == 1 else
           "rows per family " + ", ".join(f"{f} {c}" for f, c in zip(families, counts)) + " (a short family, §1)")
    return (f"unweighted scores on the E6 subset ({per}); not E0 scores and never compared with them; with few benign "
            "rows the false-positive rates are coarse")


def _spread(values: list[dict]) -> dict:
    """Mean, min and max over S-1024 repeats of every number in a nested dict of the same shape."""
    first = values[0]
    out = {}
    for k, v in first.items():
        if isinstance(v, dict):
            out[k] = _spread([x[k] for x in values])
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            arr = np.array([x[k] for x in values], float)
            out[k] = {"mean": float(np.nanmean(arr)), "min": float(np.nanmin(arr)), "max": float(np.nanmax(arr))}
        else:
            out[k] = v
    return out


def analyse_arms(*, y, families, z_exact, z_shots: list, z_raw, cal_start, cal_end, scale, bias, thresholds,
                 chip: str, n_per_family: int, delta: float = DELTA, n_boot: int = N_BOOT,
                 checks: dict | None = None) -> dict:
    """§4 and §5 from <Z> arrays of the four arms on the same rows (in the same order). The pilot decision uses the
    actual number of rows (a short family, §1). `checks`: the §5 error checks (`negative_case_checks`); the
    interval-below-0 row is stated only when every check passed."""
    y = np.asarray(y, np.int64)
    _, p_exact, s_exact = head(z_exact, scale, bias)
    shot_preds = [head(z, scale, bias) for z in z_shots]
    s_i = np.mean([pr == p_exact for _, pr, _ in shot_preds], axis=0)
    ab = readout_ab(cal_start, cal_end)
    z_ro = correct_readout(z_raw, ab["a"], ab["b"])
    _, p_raw, sc_raw = head(z_raw, scale, bias)
    _, p_ro, sc_ro = head(z_ro, scale, bias)
    h_raw, h_ro = (p_raw == p_exact).astype(float), (p_ro == p_exact).astype(float)
    pilot = is_pilot(n_per_family, len(y), len(families))
    primary = excess_disagreement(s_i, h_raw, n_boot=n_boot)
    ro = excess_disagreement(s_i, h_ro, n_boot=n_boot)
    verdict = conclusion(*primary["ci95"], delta=delta, pilot=pilot)
    n = len(y)

    def agree(h, mask=None):
        h = h if mask is None else h[mask]
        k, m = float(h.sum()), int(len(h))
        return {"agreement": k / m if m else math.nan, "wilson95": list(wilson(k, m)), "rows": m}

    def shot_agree(mask=None):
        s = s_i if mask is None else s_i[mask]
        m = int(len(s))
        mean = float(s.mean()) if m else math.nan
        # Wilson on the mean share over the rows (n = rows); the 20 repeats share their rows
        return {"agreement": mean, "wilson95": list(wilson(mean * m, m)), "rows": m, "repeats": len(z_shots)}

    per_family = {fam: {"H-raw": agree(h_raw, y == f), "H-ro": agree(h_ro, y == f), "S-1024": shot_agree(y == f)}
                  for f, fam in enumerate(families)}
    scores = {"S-exact": subset_scores(y, p_exact, s_exact, families, thresholds),
              "S-1024": _spread([subset_scores(y, pr, sc, families, thresholds) for _, pr, sc in shot_preds]),
              "H-raw": subset_scores(y, p_raw, sc_raw, families, thresholds),
              "H-ro": subset_scores(y, p_ro, sc_ro, families, thresholds)}
    z_all_shots = np.concatenate(z_shots)
    z_ex_rep = np.concatenate([z_exact] * len(z_shots))
    out = {
        "rows": n, "n_per_family": int(n_per_family), "pilot": pilot,
        "primary": {"arm": "H-raw", **primary},
        "conclusion": conclusion_record(verdict, chip=chip, delta=delta, n_per_family=n_per_family, rows=n,
                                        checks=checks),
        "reported": {
            "D_H-ro": ro,
            "agreement_with_S-exact": {"H-raw": agree(h_raw), "H-ro": agree(h_ro), "S-1024": shot_agree()},
            "agreement_per_family": per_family,
            "expz_rms_vs_S-exact": {"H-raw": rms(z_raw, z_exact), "H-ro": rms(z_ro, z_exact),
                                    "S-1024": rms(z_all_shots, z_ex_rep)},
            "expz_slope_through_0": {"H-raw": slope_through_zero(z_raw, z_exact),
                                     "H-ro": slope_through_zero(z_ro, z_exact),
                                     "S-1024": slope_through_zero(z_all_shots, z_ex_rep)},
            "subset_scores": scores,
            "subset_note": subset_note(y, families),
            "readout": {k: [float(v) for v in val] for k, val in ab.items()},
            "readout_drift": {"a_end_minus_start": [float(v) for v in ab["a_end"] - ab["a_start"]],
                              "b_end_minus_start": [float(v) for v in ab["b_end"] - ab["b_start"]]},
        },
        "per_row": {"s_i": s_i.tolist(), "h_raw": h_raw.astype(int).tolist(), "h_ro": h_ro.astype(int).tolist(),
                    "pred_exact": p_exact.tolist(), "pred_raw": p_raw.tolist(), "pred_ro": p_ro.tolist()},
    }
    return out


# ---- the model and the data (workstation) --------------------------------------------------------------------
def load_e0(e0_result=E0_RESULT, weights_root=ROOT):
    """The E0 run's result and its model (fqml.exp.e0.load_saved_model, as protocol C), checked against §1."""
    from fqml.exp import e0
    from fqml.exp.results import read_json
    path = Path(e0_result)
    if not path.is_file():
        raise SystemExit(f"E0 result not found: {path} (the run {RUN_ID} on the workstation)")
    res = read_json(path)
    if res.get("run_id") != RUN_ID or res.get("status") != "done":
        raise SystemExit(f"{path}: expected the finished run {RUN_ID}, found {res.get('run_id')} ({res.get('status')})")
    model, weights = e0.load_saved_model(e0.Setting("vqc"), res, N_QUBITS, 8, weights_root=weights_root)
    net = model.net
    want = {"entangler": ENTANGLER, "version": VERSION, "readout": "local", "n_layers": N_LAYERS,
            "n_qubits": N_QUBITS, "n_classes": 8}
    got = {k: getattr(net, k) for k in want}
    if got != want:
        raise SystemExit(f"{RUN_ID}: model {got}, PREREG_E6 §1 expects {want}")
    ts = res.get("test_shots") or {}
    if int(ts.get("shots", 0)) != SHOTS:
        raise SystemExit(f"{RUN_ID}: no {SHOTS}-shot test block, so no 1,024-shot thresholds (§4)")
    return res, model, Path(weights)


def model_weights(net) -> dict:
    """The 48 angles, 8 scales and 8 biases (§1: written into the result so the circuit can be rebuilt)."""
    return {"theta": net.theta.detach().double().cpu().numpy().reshape(-1).tolist(),
            "theta_order": "[layer, qubit, (RY, RZ)] as TorchVQC.theta, flat",
            "scale": net.scale.detach().double().cpu().numpy().tolist(),
            "bias": net.bias.detach().double().cpu().numpy().tolist()}


def exact_expz(net, X) -> np.ndarray:
    import torch
    with torch.no_grad():
        return net.expz(torch.as_tensor(np.asarray(X, np.float32))).double().cpu().numpy()


def shot_expz(net, X, seed: int, shots: int = SHOTS) -> np.ndarray:
    import torch
    with torch.no_grad():
        old = net.shot_generator
        net.shot_generator = torch.Generator().manual_seed(int(seed))
        try:
            return net.expz(torch.as_tensor(np.asarray(X, np.float32)), shots=shots).double().cpu().numpy()
        finally:
            net.shot_generator = old


def load_data(*, data=None, folds_dir=None, preprocess_dir=None, cache_dir=None, inputs_mode="data6"):
    """CICIoT2023, its protocol A manifest and fold 0's DATA-6 inputs (as stored, never refitted)."""
    from fqml.data.folds import load_manifest
    from fqml.exp import e0
    data = data or e0.Data.load("ciciot2023")
    manifest = load_manifest(Path(folds_dir or e0.FOLDS_DIR) / "ciciot2023_A.json")
    inputs, origin = e0.load_inputs(data, manifest, FOLD, PROTOCOL, inputs_mode, cache_dir=Path(cache_dir or e0.CACHE_DIR),
                                    preprocess_dir=Path(preprocess_dir or e0.PREPROCESS_DIR), log=lambda m: None)
    return data, manifest, inputs, origin


def read_inputs(data, inputs, rows) -> dict:
    """y, conflict, native label and the 8 inputs of `rows` (sorted, unique), in that order."""
    from fqml.exp import e0
    rows = np.asarray(rows, np.int64)
    cols = ["y", *(["conflict"] if "conflict" in data.columns else []), *data.input_features]
    ys, cs, ids, Xs = [], [], [], []
    for chunk in e0.chunks(rows):
        df = data.read(chunk, cols)
        Xs.append(inputs.transform(df, "top8"))
        ys.append(df["y"].to_numpy(np.int64))
        ids.append(df["row_id"].to_numpy(np.int64))
        cs.append(df["conflict"].to_numpy(np.int64) if "conflict" in df else np.zeros(len(df), np.int64))
    cat = (lambda a, dt: np.concatenate(a) if a else np.zeros(0, dt))
    out = {"row_ids": cat(ids, np.int64), "y": cat(ys, np.int64), "conflict": cat(cs, np.int64),
           "X": np.concatenate(Xs) if Xs else np.zeros((0, N_QUBITS), np.float32)}
    if not np.array_equal(out["row_ids"], rows):
        raise RuntimeError("rows came back in another order")
    return out


def native_label(data, row_id: int) -> str:
    for lab, (a, b) in data.label_ranges.items():
        if a <= row_id < b:
            return lab
    raise KeyError(row_id)


def make_rows_file(n_per_family: int, *, data, manifest, inputs, origin, e0_result: dict, cache_dir=None) -> dict:
    """§1 steps 1-3: the row list as committed in configs/e6/rows_A_f0.json."""
    from fqml.data.folds import fold_rows
    from fqml.exp import e0
    if list(inputs.names("top8")) != list(e0_result["params"]["features"]):
        raise SystemExit(f"inputs {inputs.names('top8')} differ from {RUN_ID}'s {e0_result['params']['features']}")
    test = np.sort(fold_rows(manifest, FOLD, "test"))
    block = read_inputs(data, inputs, test)
    picked, order, counts = draw_rows(block["row_ids"], block["X"], block["y"], len(data.families), n_per_family)
    twins = e0.twin_mask_of_fold(data, manifest, FOLD, PROTOCOL, Path(cache_dir or e0.CACHE_DIR), log=lambda m: None)
    rows = [{"row_id": int(block["row_ids"][i]), "family": data.families[int(block["y"][i])],
             "native_label": native_label(data, int(block["row_ids"][i])), "conflict": int(block["conflict"][i]),
             "twin": bool(twins[i])} for i in picked]
    content = {
        "format": ROWS_FORMAT, "model_run": RUN_ID, "dataset": data.dataset, "protocol": PROTOCOL, "fold": FOLD,
        "block": "test", "n_per_family": int(n_per_family), "families": list(data.families),
        "rows_per_family": dict(zip(data.families, counts)), "total_rows": int(sum(counts)),
        "pilot": is_pilot(int(n_per_family), int(sum(counts)), len(data.families)),
        "draw_seed": DRAW_SEED, "inputs": origin, "features": list(inputs.names("top8")),
        "distinct_test_rows": int(len(distinct_inputs(block["row_ids"], block["X"]))),
        "test_rows": int(len(test)),
        "rule": "PREREG_E6 §1: one row per distinct 8-feature input vector (lowest row_id), n_per_family per family "
                "with one numpy.random.default_rng(6), families in label-map order (a family with fewer gives all "
                "it has, nothing drawn for it, no other family gets more); run order = permutation by a new "
                "numpy.random.default_rng(6)",
        "rows": rows,
        "run_order": [rows[i]["row_id"] for i in order],
        "draw_script": "experiments/e6_hardware.py draw-rows",
    }
    content["sha256"] = rows_digest(content)
    return content


# ---- talking to IBM: only behind --submit --------------------------------------------------------------------------
def fake_backends() -> tuple[dict, list]:
    """IBM's fake backends (calibration snapshots shipped with qiskit-ibm-runtime): no account, no job."""
    import qiskit_ibm_runtime.fake_provider as fp
    out = {}
    for name, cls in FAKE_NAMES.items():
        c = getattr(fp, cls, None)
        if c is not None:
            out[name] = c()
    return out, list(out)


def ibm_service():
    """QiskitRuntimeService with the token from the environment variable QISKIT_IBM_TOKEN only (§7): no saved account
    is read. The token is never printed or stored."""
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not token:
        raise Hold(f"{TOKEN_ENV} is not set: the IBM token comes from an environment variable only (PREREG_E6 §7)")
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                                instance=os.environ.get(INSTANCE_ENV, DEFAULT_INSTANCE))


def ibm_backends(service) -> tuple[dict, list]:
    """The candidates the instance lists today (reading the list sends no job)."""
    listed = [b.name for b in service.backends()]
    return {n: service.backend(n) for n in CANDIDATES if n in listed}, listed


def make_sampler(backend):
    """SamplerV2 with §2's options set explicitly: 1,024 shots, no dynamical decoupling, no twirling."""
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = SHOTS
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    return sampler


def _git(*args, text=True):
    """Run git in the repository; any failure (git missing, not a repository, a non-zero exit) holds the job."""
    try:
        r = subprocess.run(("git", *args), cwd=ROOT, capture_output=True, text=text)
    except OSError as e:
        raise Hold(f"git could not run ({type(e).__name__}): the commit and status cannot be established (§7)") from None
    if r.returncode != 0:
        raise Hold(f"git {' '.join(args)} failed (exit {r.returncode}): the commit and status cannot be established (§7)")
    return r.stdout


def git_state() -> dict:
    """The checkout's commit and whether it is dirty; stops if Git cannot establish either (§7)."""
    commit = _git("rev-parse", "--verify", "HEAD").strip()
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise Hold(f"git gave no commit hash ({commit!r}): the commit cannot be established (§7)")
    status = _git("status", "--porcelain", "--untracked-files=normal")
    return {"commit": commit, "dirty": bool(status.strip())}


def verify_frozen_rows(rows_path, content: dict, commit: str) -> dict:
    """§1 step 3, §7, §8 step 3: a real run uses only the approved configs/e6/rows_A_f0.json of this repository,
    tracked at `commit`, the file on disk identical to it byte for byte, and its SHA-256 matching its list."""
    want = (ROOT / "configs/e6/rows_A_f0.json").resolve()
    if Path(rows_path).resolve() != want:
        raise Hold(f"a real run uses {want.relative_to(ROOT)} of this checkout only, not {rows_path}")
    rel = "configs/e6/rows_A_f0.json"
    tracked = _git("ls-files", "--error-unmatch", rel).strip()
    if tracked != rel:
        raise Hold(f"{rel} is not tracked at {commit[:12]}")
    at_commit = _git("show", f"{commit}:{rel}", text=False)
    if at_commit != want.read_bytes():
        raise Hold(f"{rel} on disk differs from the copy at {commit[:12]}")
    if rows_digest(json.loads(at_commit)) != content["sha256"] or content["sha256"] != json.loads(at_commit)["sha256"]:
        raise Hold(f"{rel} at {commit[:12]} does not match its SHA-256")
    return {"rows_file": rel, "rows_commit": commit, "rows_sha256": content["sha256"],
            "rows_file_sha256": sha256_bytes(at_commit)}


# ---- §6: attempt records ------------------------------------------------------------------------------------------
ATTEMPT_FORMAT = "fqml-e6-attempt/1"


def now_text() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def open_attempt(out_dir, *, kind: str, job_id: str, chip: str, git: dict, rows_sha256, budget_seconds, s_row,
                 n_rows: int) -> Path:
    """Written as soon as IBM accepts a job, before waiting for it. One file per job; an existing record (another
    attempt with the same ID) is never overwritten."""
    folder = Path(out_dir) / "attempts"
    path = folder / f"{job_id}.json"
    if path.exists():
        raise Hold(f"an attempt record for job {job_id} already exists ({path}); it is kept as it is (§6)")
    earlier = sorted(q.name for q in folder.glob("*.json")) if folder.is_dir() else []
    earlier = [n for n in earlier
               if json.loads((folder / n).read_text()).get("rows_sha256") == rows_sha256
               and json.loads((folder / n).read_text()).get("kind") == kind]
    write_json(path, {"format": ATTEMPT_FORMAT, "kind": kind, "attempt": len(earlier) + 1, "earlier_attempts": earlier,
                      "job_id": job_id, "chip": chip, "commit": git.get("commit"), "rows_sha256": rows_sha256,
                      "budget_seconds": None if budget_seconds is None else str(budget_seconds),
                      "s_row": None if s_row is None else str(s_row), "rows": int(n_rows),
                      "status": "accepted", "accepted": now_text(), "usage_qpu_seconds": None, "used_for_analysis": False})
    return path


def close_attempt(path: Path, job, *, status: str, error: str | None = None, raw: str | None = None) -> dict:
    """Status and QPU seconds of an attempt, failed and cancelled jobs included; only `done` is used for analysis."""
    rec = json.loads(Path(path).read_text())
    job_status = None
    try:
        job_status = str(job.status())
    except Exception:
        pass
    rec.update({"status": status, "job_status": job_status, "error": error, "usage_qpu_seconds": job_usage(job),
                "raw_file": raw, "used_for_analysis": status == "done", "closed": now_text()})
    write_json(path, rec)
    return rec


def wait_for(job, record: Path):
    """job.result(), with the attempt record closed as failed (and the error named) when the job does not finish."""
    try:
        return job.result()
    except BaseException as e:
        close_attempt(record, job, status="failed", error=f"{type(e).__name__}: {str(e)[:300]}")
        raise Hold(f"job {job.job_id()} failed ({type(e).__name__}); its attempt record is {record}. Nothing from it "
                   "is used; the same circuits are sent once more (§6)") from None


def check_can_submit(*, n_rows: int, budget_seconds, s_row, git=None) -> dict:
    """Before any job, and before the sampler is built: finite positive B and s_row, at least one row, the expected
    use within 80% of B in the same decimal arithmetic as the §3 rule (§3), and a clean checkout (§7). If the balance
    read just before the job cannot pay for the rows already drawn, the job waits; the rows are not redrawn (§3)."""
    if budget_seconds is None or s_row is None:
        raise Hold("--budget-seconds (B, read on the platform today) and --s-row (the timing test) are needed")
    B, s = dec(budget_seconds, "B (--budget-seconds)"), dec(s_row, "s_row (--s-row)")
    if isinstance(n_rows, bool) or int(n_rows) != n_rows or n_rows < 1:
        raise Hold(f"{n_rows!r} rows: at least one row is needed")
    need, limit = job_seconds(n_rows, s), dec(SHARE_OF_B, "share") * B
    if need > limit:
        raise Hold(f"the job would use about {need} QPU s, over 80% of B ({limit} s): it waits until the 28-day "
                   "window has room, and the rows are not redrawn (§3)")
    git = git if git is not None else git_state()
    if git["dirty"]:
        raise Hold("the checkout has uncommitted changes; the job is sent from a clean checkout of the merged commit (§7)")
    return {**git, "expected_qpu_seconds": str(need), "limit_qpu_seconds": str(limit)}


def job_usage(job) -> float | None:
    try:
        return float(job.metrics()["usage"]["quantum_seconds"])
    except Exception:
        try:
            return float(job.usage())
        except Exception:
            return None


def counts_of(pub_result, n: int | None = None) -> list[dict] | dict:
    bits = getattr(pub_result.data, REGISTER)
    if n is None:
        return dict(bits.get_counts())
    return [dict(bits.get_counts(i)) for i in range(n)]


def calibration_snapshot(sel: dict) -> dict:
    """The day's error values of every instruction the chosen and calibration circuits use (§7)."""
    target = sel["backend"].target
    out = {}
    for inst in sel["circuit"].data:
        name = inst.operation.name
        if name in SKIPPED_OPS:
            continue
        qargs = tuple(sel["circuit"].find_bit(q).index for q in inst.qubits)
        props = target[name][qargs]
        out[f"{name}{list(qargs)}"] = props.error
    for q in sel["physical_qubits"]:
        for name in ("x", "measure"):
            props = target[name][(q,)]
            out[f"{name}[{q}]"] = props.error
    return out


# ---- commands ----------------------------------------------------------------------------------------------------
def _backends(kind: str, service_factory=ibm_service):
    if kind == "fake":
        return fake_backends()
    return ibm_backends(service_factory())


def cmd_select(a, service_factory=ibm_service):
    res, model, weights = load_e0(a.e0_result, a.weights_root)
    qc, x = model_circuit(model_weights(model.net)["theta"])
    backends, listed = _backends(a.backends, service_factory)
    sel = select_circuit(qc, backends, listed)
    rec = {"listed": listed, **selection_record(sel), "backends_from": a.backends}
    log(json.dumps({k: rec[k] for k in ("chip", "seed", "two_qubit_gates", "depth", "est_success",
                                        "physical_qubits", "calibration_time")}, indent=1))
    return rec


def cmd_n_per_family(a):
    s_row = a.s_row if a.s_row is not None else s_row_from(a.usage_seconds)
    n = n_per_family_rule(a.budget_seconds, s_row)
    if n < 1:
        raise Hold(f"B {a.budget_seconds} s cannot fit one row per family at s_row {s_row} s: the job is held and "
                   "PREREG_E6 amended, not run as a pilot (§3 Hold)")
    rows = 8 * n
    log(f"s_row {s_row} s, B {a.budget_seconds} s -> n_per_family {n} ({rows} rows; expected job "
        f"{job_seconds(rows, s_row)} QPU s of {dec(SHARE_OF_B, 'share') * dec(a.budget_seconds, 'B')} allowed)"
        + ("  PILOT: under 20 per family, no §5 conclusion" if is_pilot(n) else ""))
    return n


def cmd_draw_rows(a):
    if Path(a.out).exists() and not a.force:
        raise SystemExit(f"{a.out} exists; the row list is drawn once and never redrawn (§1)")
    res, model, weights = load_e0(a.e0_result, a.weights_root)
    data, manifest, inputs, origin = load_data(cache_dir=a.cache_dir, inputs_mode=a.inputs)
    content = make_rows_file(a.n_per_family, data=data, manifest=manifest, inputs=inputs, origin=origin,
                             e0_result=res, cache_dir=a.cache_dir)
    write_json(a.out, content)
    log(f"{len(content['rows'])} rows -> {a.out}  sha256 {content['sha256']}  (commit it before the job, §1 step 3)")
    return content


def cmd_timing(a, service_factory=ibm_service, sampler_factory=make_sampler):
    res, model, weights = load_e0(a.e0_result, a.weights_root)
    qc, x = model_circuit(model_weights(model.net)["theta"])
    backends, listed = _backends(a.backends, service_factory)
    sel = select_circuit(qc, backends, listed)
    X = timing_inputs()
    values = input_values(sel["circuit"], x, X)
    plan = {"chip": sel["chip"], "rows": TIMING_ROWS, "shots": SHOTS, "inputs": "uniform [0, pi]^8, default_rng(6)"}
    if not a.submit:
        log(f"dry run, nothing sent: {json.dumps(plan)}")
        return {"submitted": False, **plan}
    if a.backends != "ibm":
        raise Hold("--submit needs --backends ibm")
    git = check_can_submit(n_rows=TIMING_ROWS, budget_seconds=a.budget_seconds, s_row=a.s_row_guess)
    sampler = sampler_factory(sel["backend"])
    job = sampler.run([(sel["circuit"], values)], shots=SHOTS)
    record = open_attempt(a.out_dir, kind="timing", job_id=job.job_id(), chip=sel["chip"], git=git, rows_sha256=None,
                          budget_seconds=a.budget_seconds, s_row=None, n_rows=TIMING_ROWS)
    log(f"timing job {job.job_id()} sent to {sel['chip']}; attempt record {record}; waiting")
    wait_for(job, record)                                     # the outputs are not used for anything (§3)
    close_attempt(record, job, status="done")
    usage = job_usage(job)
    out = {"format": "fqml-e6-timing/1", "job_id": job.job_id(), "chip": sel["chip"], "usage_qpu_seconds": usage,
           "t_job": T_JOB, "s_row": s_row_from(usage) if usage is not None else None, "git": git,
           "selection": selection_record(sel), "listed": listed, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json(Path(a.out_dir) / f"timing_{job.job_id()}.json", out)
    log(f"QPU seconds {usage}; s_row {out['s_row']}")
    return out


def cmd_run(a, service_factory=ibm_service, sampler_factory=make_sampler):
    content = read_rows_file(a.rows)
    res, model, weights = load_e0(a.e0_result, a.weights_root)
    if content["model_run"] != RUN_ID:
        raise Hold(f"{a.rows} is for {content['model_run']}")
    data, manifest, inputs, origin = load_data(cache_dir=a.cache_dir, inputs_mode=a.inputs)
    run_ids = np.asarray(content["run_order"], np.int64)
    block = read_inputs(data, inputs, np.sort(run_ids))
    pos = np.searchsorted(block["row_ids"], run_ids)
    X = block["X"][pos]
    qc, x = model_circuit(model_weights(model.net)["theta"])
    backends, listed = _backends(a.backends, service_factory)
    sel = select_circuit(qc, backends, listed)
    cals = calibration_circuits(sel["circuit"], sel["backend"].target)
    check_calibration(sel["circuit"], cals)
    values = input_values(sel["circuit"], x, X)
    pubs = [(cals[0],), (cals[1],), (sel["circuit"], values), (cals[0],), (cals[1],)]
    plan = {"chip": sel["chip"], "rows": len(run_ids), "n_per_family": content["n_per_family"],
            "calibration_circuits": 4, "shots": SHOTS, "physical_qubits": sel["physical_qubits"],
            "two_qubit_gates": sel["two_qubit_gates"], "est_success": sel["est_success"]}
    if not a.submit:
        log(f"dry run, nothing sent: {json.dumps(plan)}")
        return {"submitted": False, **plan}
    if a.backends != "ibm":
        raise Hold("--submit needs --backends ibm")
    git = check_can_submit(n_rows=len(run_ids), budget_seconds=a.budget_seconds, s_row=a.s_row)
    frozen = verify_frozen_rows(a.rows, content, git["commit"])           # before the sampler is built
    sampler = sampler_factory(sel["backend"])
    job = sampler.run(pubs, shots=SHOTS)
    record = open_attempt(a.out_dir, kind="e6", job_id=job.job_id(), chip=sel["chip"], git=git,
                          rows_sha256=content["sha256"], budget_seconds=a.budget_seconds, s_row=a.s_row,
                          n_rows=len(run_ids))
    log(f"E6 job {job.job_id()} sent to {sel['chip']} ({len(run_ids)} rows + 4 calibration circuits); attempt "
        f"record {record}; waiting")
    result = wait_for(job, record)
    try:
        shape = tuple(getattr(result[2].data, REGISTER).shape)
        rows_back = shape[0] if shape else 1
    except Exception as e:
        rows_back, why = 0, f"{type(e).__name__}"
    else:
        why = None
    if rows_back != len(run_ids):
        close_attempt(record, job, status="failed", error=why or f"returned {rows_back} rows of {len(run_ids)}")
        raise Hold(f"the job returned {rows_back} rows of {len(run_ids)} (§6: a technical failure); its attempt record "
                   f"is {record}. Nothing from it is used; the same circuits are sent once more")
    raw = {"format": RAW_FORMAT, "job_id": job.job_id(), "chip": sel["chip"], "usage_qpu_seconds": job_usage(job),
           "rows_file": str(a.rows), "rows_sha256": content["sha256"], "run_order": content["run_order"],
           "counts": counts_of(result[2], len(run_ids)),
           "cal_start": [counts_of(result[0]), counts_of(result[1])],
           "cal_end": [counts_of(result[3]), counts_of(result[4])],
           "selection": selection_record(sel), "listed": listed, "calibration": calibration_snapshot(sel),
           "git": git, "frozen_rows": frozen, "attempt_record": str(record), "budget_seconds": a.budget_seconds,
           "s_row": a.s_row,
           "options": {"shots": SHOTS, "dynamical_decoupling": False, "twirling_gates": False,
                       "twirling_measure": False, "optimization_level": OPT_LEVEL},
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    raw_path = write_json(Path(a.out_dir) / "raw" / f"{job.job_id()}.json", raw)
    close_attempt(record, job, status="done", raw=str(raw_path))
    log(f"raw counts -> {raw_path}")
    a.raw = raw_path
    return cmd_analyse(a)


def analyse_raw(raw: dict, content: dict, *, res: dict, net, weights_path, data, inputs, origin,
                n_boot: int = N_BOOT) -> dict:
    """§4 and §5 from a raw file (the chip's counts) and the committed row list; simulation arms computed here."""
    if raw.get("rows_sha256") != content["sha256"]:
        raise Hold("the raw counts were made from another row list")
    run_ids = np.asarray(raw["run_order"], np.int64)
    if list(run_ids) != list(content["run_order"]):
        raise Hold("the raw file's run order differs from the row list's")
    block = read_inputs(data, inputs, np.sort(run_ids))
    pos = np.searchsorted(block["row_ids"], run_ids)
    X, y = block["X"][pos], block["y"][pos]
    z_raw = np.array([expz_from_counts(c) for c in raw["counts"]])
    z_exact = exact_expz(net, X)
    z_shots = [shot_expz(net, X, s) for s in SHOT_SEEDS]
    w = model_weights(net)
    thresholds = {k: float(v) for k, v in res["test_shots"]["metrics"]["thresholds"].items()}
    # the E0 path (TorchModel.proba, float32) must give S-exact's predictions; any difference is recorded
    from fqml.train.loop import predict_proba
    e0_pred = predict_proba(net, np.asarray(X, np.float32)).argmax(axis=1)
    pred_exact = head(z_exact, w["scale"], w["bias"])[1]
    checks = negative_case_checks(raw=raw, z_exact=z_exact, z_shots=z_shots, e0_path_pred=e0_pred,
                                  pred_exact=pred_exact)
    arms = analyse_arms(y=y, families=list(data.families), z_exact=z_exact, z_shots=z_shots, z_raw=z_raw,
                        cal_start=raw["cal_start"], cal_end=raw["cal_end"], scale=w["scale"], bias=w["bias"],
                        thresholds=thresholds, chip=raw["chip"], n_per_family=content["n_per_family"], n_boot=n_boot,
                        checks=checks)
    arms["checks"] = {"s_exact_vs_e0_path_prediction_differences": checks["s_exact_e0_path"]["differences"],
                      "section5_error_checks": checks}
    arms["rows_per_family"] = content.get("rows_per_family")
    arms["per_row"]["row_id"] = run_ids.tolist()
    return {"format": RESULT_FORMAT, "experiment": "E6", "model_run": RUN_ID,
            "weights": {"file": str(weights_path), "sha256": sha256_file(weights_path), **w},
            "rows_file": raw.get("rows_file"), "rows_sha256": content["sha256"], "inputs": origin,
            "thresholds_1024_shots": thresholds, "thresholds_from": f"{RUN_ID} test_shots (fold 0 validation benign)",
            "hardware": {k: raw.get(k) for k in ("job_id", "chip", "usage_qpu_seconds", "selection", "calibration",
                                                  "options", "listed", "git", "frozen_rows", "attempt_record",
                                                  "budget_seconds", "s_row", "finished")},
            "arms": {"S-exact": "TorchVQC exact <Z>", "S-1024": f"TorchVQC, {SHOTS} shots, generators {SHOT_SEEDS[0]}-"
                     f"{SHOT_SEEDS[-1]}", "H-raw": "chip counts, nothing corrected (primary)",
                     "H-ro": "H-raw with readout error removed (mean of start and end calibration)"},
            **arms, "raw": {"z_raw": z_raw.tolist()}}


def cmd_analyse(a):
    from fqml.exp.results import read_json
    raw = read_json(a.raw)
    if raw.get("format") != RAW_FORMAT:
        raise SystemExit(f"{a.raw}: not an E6 raw file")
    content = read_rows_file(raw.get("rows_file") or a.rows)
    res, model, weights = load_e0(a.e0_result, a.weights_root)
    data, manifest, inputs, origin = load_data(cache_dir=a.cache_dir, inputs_mode=a.inputs)
    out = analyse_raw(raw, content, res=res, net=model.net, weights_path=weights, data=data, inputs=inputs,
                      origin=origin)
    path = write_json(Path(a.out_dir) / f"E6-{RUN_ID}-{raw['chip']}-{raw['job_id']}.json", out)
    c = out["conclusion"]
    log(f"D = {out['primary']['D']:.4f}, 95% interval {out['primary']['ci95']}; {c['text']}  -> {path}")
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="E6 hardware inference (docs/PREREG_E6.md). See the module docstring.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, data=True):
        p.add_argument("--e0-result", default=str(E0_RESULT))
        p.add_argument("--weights-root", default=str(ROOT))
        if data:
            p.add_argument("--cache-dir", default=None)
            p.add_argument("--inputs", default="data6", choices=("data6", "stand-in"),
                           help="data6 (the reported runs); stand-in only for tests")
        p.add_argument("--out-dir", default=str(OUT_DIR))

    p = sub.add_parser("select", help="§2 chip and circuit (no job)")
    common(p, data=False)
    p.add_argument("--backends", choices=("ibm", "fake"), default="fake")
    p = sub.add_parser("n-per-family", help="§3 rule")
    p.add_argument("--budget-seconds", type=str, required=True, help="B: QPU seconds left on the day")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--s-row", type=str)
    g.add_argument("--usage-seconds", type=str, help="the timing job's reported QPU seconds")
    p = sub.add_parser("draw-rows", help="§1 row list (once)")
    common(p)
    p.add_argument("--n-per-family", type=int, required=True)
    p.add_argument("--out", default=str(ROWS_FILE))
    p.add_argument("--force", action="store_true", help="tests only: the committed list is never redrawn")
    p = sub.add_parser("timing", help="§3 timing test (sent only with --submit)")
    common(p, data=False)
    p.add_argument("--backends", choices=("ibm", "fake"), default="fake")
    p.add_argument("--budget-seconds", type=str, default=None)
    p.add_argument("--s-row-guess", type=str, default="0.36", help="for the 80%% check only (IBM's estimate)")
    p.add_argument("--submit", action="store_true", help="send the timing job to IBM")
    p = sub.add_parser("run", help="§2 the E6 job (sent only with --submit), then the analysis")
    common(p)
    p.add_argument("--rows", default=str(ROWS_FILE))
    p.add_argument("--backends", choices=("ibm", "fake"), default="fake")
    p.add_argument("--budget-seconds", type=str, default=None)
    p.add_argument("--s-row", type=str, default=None)
    p.add_argument("--submit", action="store_true", help="send the E6 job to IBM")
    p = sub.add_parser("analyse", help="§4 and §5 from saved raw counts")
    common(p)
    p.add_argument("--raw", required=True)
    p.add_argument("--rows", default=str(ROWS_FILE))
    return ap


def main(argv=None, *, service_factory=ibm_service, sampler_factory=make_sampler):
    a = parser().parse_args(argv)
    if a.cmd == "select":
        return cmd_select(a, service_factory)
    if a.cmd == "n-per-family":
        return cmd_n_per_family(a)
    if a.cmd == "draw-rows":
        return cmd_draw_rows(a)
    if a.cmd == "timing":
        return cmd_timing(a, service_factory, sampler_factory)
    if a.cmd == "run":
        return cmd_run(a, service_factory, sampler_factory)
    return cmd_analyse(a)


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
