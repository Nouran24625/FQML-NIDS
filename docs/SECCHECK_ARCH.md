# seccheck — the security self-test tool: architecture

**Owner:** Sheghaf · **Reviewer:** Kareem (and the owners of the code it drives) · **Status:** design,
proposed. Depends on the security scope in `docs/PHASE2_SECURITY.md` (#141).

`seccheck` runs the project's own attacks against the project's own running system and reports, for each
attack, whether it was handled as expected. It is run whenever the team wants to confirm the security is still
sound, and it is the artifact that shows the security work is real. It is an **orchestrator**: it calls attacks
that already exist and that each member owns (`docs/PHASE2_SECURITY.md`); it adds no new attack of its own and
changes nobody's tasks. It targets only the lab's own hosts, and it never fabricates a result.

## 1. Build on what already exists

The tool is mostly wiring around code that is already in the repository. It invents little.

| Piece | Already in the repo | What `seccheck` adds |
|---|---|---|
| Channel attacks | `experiments/e7_link_attacks.py`: the `ATTACKS` registry (14 attacks, each with its expected outcome written down), `Relay` (in-process man-in-the-middle), `World`, `run_all`, `to_markdown` | a second transport so the same 14 attacks run against a **live** site↔server link in the lab, not only in-process |
| Channel frames | `fqml.pq.link`: `Listener`, `connect`, `_send_frame`, `_recv_frame`, `DATA`, `HANDSHAKE` | a live TCP relay that forwards real frames and applies the same hooks |
| IDS attacks | `demo/lab/attacker/attacks.py`: `DoS`, `Recon`, `BruteForce`, `ModbusWrite`, each logging its start/end as ground truth | runs them through the tool; adds the evasion attacks (Ganna) |
| Live detector | `fqml.live.detect` → `runs/live/detections.jsonl` + `status.json`; `fqml.live.attack_log` → `attack_log.jsonl` (labels) | reads the detections, joins them with the attack log, scores detection at a fixed false-alarm rate |
| Expected-outcome run | `e7_link_attacks.run_all` compares each result to a pre-written expectation and exits non-zero on any mismatch | the same contract, extended to both planes, in one report |

The FL-LAN side of the lab (federated sites and a server talking over `fqml/pq`) does **not** exist yet — the
Docker `demo/lab` is Plant-LAN only (broker, PLC, camera, sensor, HMI, attacker, IDS, dashboard). Standing it
up is part of the work (section 9), and whether to extend `demo/lab` or use EVE-NG is the team's decision
(`docs/PHASE2_SECURITY.md`).

## 2. Two planes and the attacker

The tool drives the two planes of the lab topology from one dual-homed attacker, exactly as in the diagram the
team agreed.

```
   Plant-LAN 10.10.0.0/24                         FL-LAN 10.20.0.0/24
   camera .11  sensor .12                          site-1       site-2      site-3
   PLC .20     HMI .30   broker .40                   \           |          /
        \        |        /                            \          |         /
         \       |       /                              \         |        /
          live IDS (fqml.live.detect)                    server (fqml.pq aggregator)
                  ^                                              ^
                  |  IDS plane                                   |  channel plane
                  |                                              |
        attacker 10.10.0.66  <==== one attacker, two NICs ====>  10.20.0.66
         DoS / Recon / BruteForce / ModbusWrite,        14 link attacks (live MITM),
         and evasion traffic (Ganna)                    from e7_link_attacks.ATTACKS
```

- **Channel plane (FL-LAN).** The attacker is a man-in-the-middle between a site and the server. Each of the 14
  attacks must be rejected with a `SecurityError`, under every protected setting, and must succeed under
  `none` (so the rejection is shown to be the channel's doing).
- **IDS plane (Plant-LAN).** The attacker sends attack traffic at the detector. Each attack is reported
  detected or missed at the 1% and 0.1% false-alarm thresholds. Evasion is the same attack, changed until it is
  missed; its defence is retraining on the changed traffic.

## 3. Core abstractions

One small contract lets every member's attack plug in uniformly. `e7_link_attacks.ATTACKS` already has this
shape — `name → (function, what_it_does, expected_under_none, expected_under_protected)` — so the channel plane
is a thin adapter over it, and the IDS plane is made to match.

```
Attack (one record in the registry)
  name      : str                      # "eavesdrop", "DoS", "evasion:DoS-slow", ...
  plane     : "channel" | "ids"
  owner     : str                      # from docs/PHASE2_SECURITY.md; the tool does not reassign
  setup()   : bring the target to a known state (a clean round; a benign baseline)
  run()     : -> Outcome               # executes the attack against the LIVE target
  expected  : Outcome                  # written down before the run (pre-registration)

Outcome
  verdict   : "BLOCKED" | "SUCCEEDS" | "DETECTED" | "MISSED" | "NO-EFFECT"
  evidence  : str                      # the real SecurityError text, or the measured detection rate
  numbers   : dict                     # e.g. {"fpr": 0.01, "detected": 0.98}
```

- **Registry** — collects channel attacks from `experiments/e7_link_attacks.ATTACKS` and IDS attacks from the
  IDS adapter. Each attack keeps its owner label. Members add attacks in their own module; the registry
  discovers them.
- **Runner** — for each attack: `setup()`, `run()`, compare `run()`'s verdict to `expected`, record
  pass/fail with the real evidence. It never decides an outcome itself; the outcome comes from the system's
  response (a raised `SecurityError`, a detector score).
- **Report** — writes `results/seccheck/report.json` and `report.md`: one row per attack (name, plane, owner,
  setting or threshold, expected, actual, pass/fail), a summary line, and the commit and config used. The run
  exits non-zero if any attack differs from its expected outcome, so it doubles as a regression check — the
  same behaviour as `e7_link_attacks.main`.

## 4. Channel plane

The 14 attack functions in `e7_link_attacks.py` operate through `World.session()` and a `hook(direction, i,
kind, body)`; they do not care whether the link is a loopback socket or two containers. So the work is to
factor the **transport** out:

- `InProcTransport` — today's `Relay` + `World` on `127.0.0.1`. Fast, no lab, no containers.
- `LiveTransport` — a real TCP relay that sits between a site container (10.20.0.x) and the server
  (10.20.0.1), forwards frames with `fqml.pq.link._recv_frame` / `_send_frame`, and applies the same `hook`.
  The site is pointed at the relay (or the relay takes the server's address on the LAN).

The `ATTACKS` registry, `run_all`, the expected outcomes and the markdown table are reused unchanged. The only
new code is `LiveTransport` and the lab wiring. This keeps the in-process suite (which Kareem already reviews)
and the live suite in exact agreement: same attacks, same expectations, two transports.

## 5. IDS plane

The live detector already writes `runs/live/detections.jsonl` (per 2-second window: `pred`, `conf`, `host`,
time) and `fqml.live.attack_log` writes `attack_log.jsonl` (label, attacker, target, start, end) as ground
truth. The tool adds the scoring that turns these into a detection rate at a fixed false-alarm rate, the same
way the offline evaluation does it in `fqml/eval/checkpoint1.py`:

1. **Baseline.** Run a benign capture with no attack; collect the window scores of benign traffic.
2. **Threshold.** Set the alert threshold to the benign quantile, `t = quantile(benign, 1 − fpr)` for
   `fpr ∈ {0.01, 0.001}` — not the fixed `--threshold 0.6` the live dashboard uses.
3. **Attacks.** Run each attack (`demo/lab/attacker/attacks.py`, which logs its window to `attack_log.jsonl`);
   the detector writes `detections.jsonl`.
4. **Score.** Join detections with the attack-log windows; the detection rate is the share of attack windows
   scored above `t`. The expected outcome for an ordinary attack is "detected at 1% FPR".
5. **Evasion.** The same attack, changed (larger packets, slower sending). Report detection **before and
   after** the change; the attack succeeds if detection drops, and the defence (retraining on the changed
   traffic) succeeds if it recovers. Evasion rows run only after the evasion pre-registration (#133) is merged.

## 6. Report, modes and reproducibility

- **Modes.** `--mode inproc` runs the channel plane in-process and the IDS plane from a recorded pcap or
  `fqml.live.synth`; it needs no containers and no fixes, so the harness can be built and tested now.
  `--mode lab` runs both planes against the live containers, for the demo.
- **Planes.** `--plane channel | ids | all`.
- **Reproducibility.** Every report records the git commit and the config (fold, seed, settings, thresholds,
  lab addresses), so a run can be repeated. A `--dirty` guard refuses to label a run from an uncommitted tree,
  as the reported runs elsewhere do (D14).
- **Exit code.** Non-zero on any mismatch, for a scheduled regression run.

## 7. Package layout

Following the repo's conventions (`fqml/` library code, `python -m …` entry points):

```
fqml/seccheck/
  __init__.py      # the Attack contract, the registry, the Outcome type
  runner.py        # run one attack, compare to its expected outcome, collect results
  report.py        # report.json + report.md, the commit/config stamp, the exit code
  channel.py       # adapter over experiments/e7_link_attacks (ATTACKS); InProcTransport, LiveTransport
  ids.py           # drives demo-lab attacks + evasion, reads fqml.live detections, calibrates the FPR threshold
  config.py        # the lab descriptor and the two modes
  __main__.py      # CLI: python -m fqml.seccheck --mode {inproc,lab} --plane {channel,ids,all} --out results/seccheck
tests/test_seccheck.py   # runner/report/registry units; one in-process channel smoke test
```

## 8. Honesty invariants

- An outcome comes only from the live system's response (a raised `SecurityError`, a measured detection rate),
  never from a hard-coded value. "BLOCKED" means a real rejection happened.
- A weakness that the tool finds is reported and fixed, never hidden — following the lab's own rule, never fake
  a detection.
- The expected outcome of every attack is written down before the run; a surprising result fails the run rather
  than being quietly accepted.

## 9. Interfaces, ownership and order

- **No interface change.** The tool uses `fqml/pq` (INTERFACES §4), `fqml.live` and the demo lab as they are.
  If the live relay needs a socket-level test hook that those interfaces do not offer, it is proposed in a
  separate `Interface change:` pull request, not added quietly.
- **Ownership.** The harness (registry, runner, report, `LiveTransport`) is Sheghaf's. The channel attack
  definitions stay in `experiments/e7_link_attacks.py`; the IDS adapter touches `fqml.live` (Nouran) and the
  demo lab (Kareem, Nouran), so those parts carry their owners as reviewers. Ganna runs the channel attacks on
  real messages and owns the evasion attacks. The tool reassigns nothing.
- **Order.** The harness and the channel adapter can be built now in `--mode inproc`, on the existing
  `e7_link_attacks.py`, before the lab and before the five fixes. The "all handled" green run is meaningful only
  after the five channel fixes merge; the evasion rows only after #133 merges; `--mode lab` only after the
  FL-LAN side of the lab is up.

## 10. Testing the tool

Unit tests for the runner, the report shape and the registry. One in-process smoke test that runs `eavesdrop`
against `none` (expect SUCCEEDS) and against `default` (expect BLOCKED) and asserts the report rows — so the
tool itself is covered before it is pointed at the live lab.

## 11. Open decision

The lab environment for `--mode lab` (extend the Docker `demo/lab` with the FL-LAN side, or EVE-NG) is decided
with the team, as noted in `docs/PHASE2_SECURITY.md`. The design above does not depend on which is chosen: the
addresses live in `config.py`.
