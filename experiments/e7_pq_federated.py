"""E7: real federated training over the post-quantum channel, and what it costs. Owner: Sheghaf.
Reviewers: Kareem, Nouran.

    python -m experiments.e7_pq_federated run --model vqc --settings default                 # synthetic rows, LAN
    python -m experiments.e7_pq_federated run --model vqc --settings default --data ciciot2023 --split sites
    python -m experiments.e7_pq_federated run --model vqc --settings default --check-loop    # float64, batched loop
    python -m experiments.e7_pq_federated grid                                               # every setting and model
    python -m experiments.e7_pq_federated summary                                            # tables and chart
    python -m experiments.e7_pq_federated run --data ciciot2023 --keep-messages FILE.npz     # for e7_link_attacks

One `run` starts one server process and one process per site (docs/PQ_BENCHMARK_PLAN.md section 3). Every site has only
its own rows, its own secret key and the server's public key. Each round the server signs and sends the global model,
the chosen sites train on their rows and send back their updates, and the server averages them. All of it goes over
`fqml.pq.link`; nothing else connects the processes.

Same training as the batched loop. The server draws what `run_fedavg` draws, from the same generator in the same order
(which sites train, which of their rows go in each batch) and tells each site its batch positions. Those positions
exist only so that the run can be compared with the batched loop; a real deployment would not send them. They go in a
message of their own, and their bytes are counted apart (`harness_bytes`), never in the cost of the channel.

Two checks (plan, section 3):
  1. processes against the batched loop: `--check-loop` runs both in float64; the final weights, and the logits
     they give on every row, must agree within fqml.fl.equivalence.TOLERANCE;
  2. channel against no channel: runs that differ only in the PQ settings or the link must end with exactly the same
     weights as the `none` run (compared by SHA-256 in `summary`).

Settings: the four files of configs/pq, and two variants that answer D15's open question 1 (are signatures on every
message worth their bytes?): `mldsa44` = default with ML-DSA-44; `sessionupd` = default, but a site's update is not
signed by itself: it is protected by the session, whose handshake the site signed. What `sessionupd` gives up is
provenance: a stored update can no longer be shown to a third party as that site's.

Links: `lan` = loopback TCP; `wan` = 50 ms round trip; `slow` = 200 ms round trip and 1 Mbit/s each way per site. The
last two go through a relay process that delays and paces the bytes. It does not lose packets and does not model TCP's
slow start, so it is not `tc netem`: the plan's 1% loss profile is still to be measured on a kernel that has netem.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import resource
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from fqml.pq.config import PQConfig, load_config
from fqml.pq.keys import generate_identity, save_identity
from fqml.pq.link import Listener, connect, load_server, load_site
from fqml.pq.primitives import SignatureError
from fqml.pq.serialize import dumps_weights, loads_weights, pack, unpack

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/e7"
FORMAT = "fqml-e7-result/1"
SETTINGS = {"none": lambda: load_config("none"), "classical": lambda: load_config("classical"),
            "default": lambda: load_config("default"), "cnsa2": lambda: load_config("cnsa2"),
            "mldsa44": lambda: PQConfig(signature="ML-DSA-44"), "sessionupd": lambda: load_config("default")}
UNSIGNED_UPDATES = ("sessionupd",)
LINKS = {"lan": None, "wan": {"rtt_ms": 50.0, "mbit": None}, "slow": {"rtt_ms": 200.0, "mbit": 1.0}}
MODELS = ("vqc", "mlp_p64", "mlp_p3000", "mlp_large")
LR = {"vqc": 0.003}
KEEP_ROUNDS = 3                           # --keep-messages: the rounds kept
WAIT = 600.0                              # seconds a party waits for the next message: a round of local training


# ---- the rows ---------------------------------------------------------------------------------------------------
def synthetic_rows(rows_per_type=200, seed=0, n_features=8):
    """Made-up rows with CICIoT2023's label structure (its 33 attack types and benign, 8 families): each type is a
    cloud around its own centre in [0, pi]^8. Enough to train on and to exercise the channel; says nothing about
    detection."""
    from fqml.data.label_maps import load_label_map
    families, family_of = load_label_map("ciciot2023")
    rng = np.random.default_rng([seed, 7])
    X, y, native = [], [], []
    for label in family_of:
        centre = rng.uniform(0.4, math.pi - 0.4, n_features)
        X.append(np.clip(centre + rng.normal(0, 0.35, (rows_per_type, n_features)), 0, math.pi))
        y.append(np.full(rows_per_type, families.index(family_of[label])))
        native += [label] * rows_per_type
    return np.concatenate(X), np.concatenate(y).astype(np.int64), np.array(native, dtype=object), len(families)


def real_rows(dataset, protocol, fold, rows_per_type, log):
    """The training rows of the federated finals (experiments.fed_final): the fold's training pool capped per attack
    type, in the fold's DATA-6 top 8."""
    from experiments.fed3_partitions import native_of
    from fqml.data.folds import fold_rows, load_manifest
    from fqml.data.rows import cap_per_label
    from fqml.exp import e0
    data = e0.Data.load(dataset)
    manifest = load_manifest(e0.FOLDS_DIR / f"{dataset}_{protocol}.json")
    inputs, _ = e0.load_inputs(data, manifest, fold, protocol, "data6", cache_dir=e0.CACHE_DIR, log=log)
    ids = cap_per_label(fold_rows(manifest, fold, "train"), data.label_ranges, rows_per_type)
    df = data.read(ids, ["y", *data.input_features])
    return (np.asarray(inputs.transform(df, "top8"), dtype=np.float64), np.array(df["y"].to_numpy(np.int64)),
            native_of(ids, data.label_ranges), len(data.families))


def make_parts(split, native, n_sites, seed):
    from fqml.fl.partition import iid_partition, sites_partition
    if split == "iid":
        return iid_partition(len(native), n_sites, seed)
    return sites_partition(native, n_sites, 8, seed)[0]


# ---- the server's draws: exactly run_fedavg's -----------------------------------------------------------------------
def draw_round(rng, sizes, sites_per_round, steps, batch):
    """(chosen site numbers, {site: batch positions [steps, batch] inside that site's own rows}), consuming `rng` as
    one round of fqml.fl.batched.run_fedavg does. The server needs only how many rows each site has."""
    from fqml.fl.batched import client_batches
    chosen = np.sort(rng.choice(len(sizes), sites_per_round, replace=False))
    return chosen, {int(k): client_batches(np.arange(sizes[k]), steps, batch, rng) for k in chosen}


def weights_sha(weights) -> str:
    return hashlib.sha256(dumps_weights({n: np.asarray(v) for n, v in weights.items()})).hexdigest()


def _site(k):
    return f"site-{k + 1:02d}"


def _usage(cpu0):
    return {"cpu_seconds": time.process_time() - cpu0,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def _build(job):
    import torch
    from fqml.models.classical import build
    torch.set_num_threads(1)
    return build(job["model"], n_in=job["n_in"], n_classes=job["n_classes"], seed=job["seed"]).to(
        dtype=getattr(torch, job["dtype"]))


# ---- the two roles ------------------------------------------------------------------------------------------------
def serve(job_dir: Path):
    import torch
    from fqml.fl.batched import fedavg
    job = json.loads((job_dir / "job.json").read_text())
    cfg = SETTINGS[job["settings"]]()
    me, trust = load_server(cfg, job_dir / "server")
    dtype = getattr(torch, job["dtype"])
    params = {n: p.detach().clone() for n, p in _build(job).named_parameters()}
    rng, sizes = np.random.default_rng(job["seed"]), job["sizes"]
    meta = {"run": job["run_token"]}
    rounds, kept = [], {}
    with Listener(cfg, me, trust, port=0, timeout=WAIT) as lst:
        (job_dir / "port.tmp").write_text(str(lst.address[1]))
        (job_dir / "port.tmp").rename(job_dir / "port")
        by_name = lst.accept_sites(len(sizes), timeout=300)
        links = [by_name[_site(k)] for k in range(len(sizes))]
        cpu0, harness = time.process_time(), 0
        for r in range(job["rounds"]):
            chosen, batches = draw_round(rng, sizes, job["sites_per_round"], job["local_steps"], job["batch"])
            before = sum(x.stats.bytes_sent + x.stats.bytes_received for x in links)
            in_harness, t0 = 0, time.perf_counter()
            for k in chosen:
                link, sent = links[k], links[k].stats.bytes_sent
                link.send(pack({"type": "batches", "round": r, "rows": batches[int(k)].astype("<i4").tobytes()}))
                in_harness += link.stats.bytes_sent - sent
                link.send_model(params, round=r, purpose="global", meta=meta)
            updates = [_recv_update(links[k], job, r) for k in chosen]
            seconds = time.perf_counter() - t0
            if job["keep"] and r < KEEP_ROUNDS:                       # after the clock: the times stay the same
                kept |= {f"global.{r}.{n}": v.numpy().copy() for n, v in params.items()}
                kept |= {f"update.{r}.{n}": np.array(v) for n, v in updates[0].items()}
            stacked = {n: torch.stack([torch.from_numpy(u[n]) for u in updates]) for n in params}
            # weights by the row counts registered for each site, not by a number the site sends along
            params = fedavg(stacked, torch.as_tensor([sizes[k] for k in chosen], dtype=dtype))
            harness += in_harness
            rounds.append({"seconds": seconds, "model_bytes": sum(x.stats.bytes_sent + x.stats.bytes_received
                                                                  for x in links) - before - in_harness})
        for link in links:
            link.send(pack({"type": "done"}))
            link.send_model(params, round=job["rounds"], purpose="final", meta=meta)
        for link in links:
            link.recv()                                               # the site has checked the final model
        out = {**_usage(cpu0), "rounds": rounds, "harness_bytes": harness, "refused": lst.refused,
               "handshake_bytes": [x.stats.handshake_bytes_sent + x.stats.handshake_bytes_received for x in links],
               "crypto_seconds": sum(x.stats.crypto_seconds for x in links), "final_sha256": weights_sha(params)}
        for link in links:
            link.close()
    np.savez(job_dir / "final.npz", **{n: v.numpy() for n, v in params.items()})
    if job["keep"]:
        np.savez(job_dir / "messages.npz", **kept)
    (job_dir / "server.json").write_text(json.dumps(out))


def _check_run(job, msg_run):
    """The signature covers the model's `run`, so a model stored from another run cannot pass as this one's."""
    if msg_run != job["run_token"]:
        raise SignatureError("the model was signed for another run")


def _recv_update(link, job, r):
    if job["settings"] in UNSIGNED_UPDATES:
        f = unpack(link.recv())
        if f.get("type") != "update" or f.get("round") != r:
            raise SignatureError(f"expected the update of round {r}")
        return loads_weights(f["weights"])
    msg = link.recv_model(round=r, purpose="update")
    _check_run(job, msg.meta.get("run"))
    return msg.weights


def site(job_dir: Path, k: int, port: int):
    import torch
    from fqml.fl.batched import _local_sequential
    job = json.loads((job_dir / "job.json").read_text())
    cfg, name = SETTINGS[job["settings"]](), _site(k)
    home = job_dir / name
    me, server = load_site(cfg, home, name)
    dtype = getattr(torch, job["dtype"])
    with np.load(home / "rows.npz") as z:
        X, y = torch.as_tensor(z["X"], dtype=dtype), torch.as_tensor(z["y"])
    w = torch.tensor(job["class_weights"], dtype=torch.float64).to(dtype)
    model, meta = _build(job), {"run": job["run_token"]}
    train_seconds = 0.0
    with connect(cfg, me, server, port=port, timeout=WAIT) as link:
        cpu0 = time.process_time()
        while True:
            order = unpack(link.recv())
            if order["type"] == "done":
                msg = link.recv_model(round=job["rounds"], purpose="final")
                _check_run(job, msg.meta.get("run"))
                break
            r = order["round"]
            msg = link.recv_model(round=r, purpose="global")
            _check_run(job, msg.meta.get("run"))
            idx = np.frombuffer(order["rows"], "<i4").astype(np.int64).reshape(1, job["local_steps"], job["batch"])
            t = time.perf_counter()
            new = _local_sequential(model, {n: torch.from_numpy(v) for n, v in msg.weights.items()}, X, y,
                                    torch.as_tensor(idx), job["lr"], w)
            train_seconds += time.perf_counter() - t
            new = {n: v[0] for n, v in new.items()}
            if job["settings"] in UNSIGNED_UPDATES:
                link.send(pack({"type": "update", "round": r, "weights": dumps_weights(new)}))
            else:
                link.send_model(new, round=r, purpose="update", meta=meta)
        link.send(b"ok")
        s = link.stats
        out = {"site": name, **_usage(cpu0), "train_seconds": train_seconds, "crypto_seconds": s.crypto_seconds,
               "handshake_ms": s.handshake_seconds * 1e3, "final_sha256": weights_sha(msg.weights)}
    (home / "report.json").write_text(json.dumps(out))


# ---- the emulated link ------------------------------------------------------------------------------------------
def relay(job_dir: Path, port: int, rtt_ms: float, mbit: float | None):
    """Forwards every connection to the server: each byte arrives rtt/2 later, at most `mbit` per direction."""
    lst = socket.create_server(("127.0.0.1", 0), backlog=64)
    (job_dir / "relay.tmp").write_text(str(lst.getsockname()[1]))
    (job_dir / "relay.tmp").rename(job_dir / "relay")

    def pump(src, dst):
        q: queue.Queue = queue.Queue()

        def write():
            while True:
                due, chunk = q.get()
                time.sleep(max(0.0, due - time.monotonic()))
                try:
                    if chunk is None:
                        dst.shutdown(socket.SHUT_WR)
                        return
                    dst.sendall(chunk)
                except OSError:
                    return
        threading.Thread(target=write, daemon=True).start()
        free = 0.0
        while True:
            try:
                chunk = src.recv(1448)                                  # one Ethernet segment
            except OSError:
                chunk = b""
            free = max(free, time.monotonic()) + (len(chunk) * 8 / (mbit * 1e6) if mbit else 0.0)
            q.put((free + rtt_ms / 2e3, chunk or None))
            if not chunk:
                return

    def one(conn):
        time.sleep(rtt_ms / 1e3)                                        # TCP's own handshake
        up = socket.create_connection(("127.0.0.1", port))
        for s in (conn, up):
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=pump, args=(up, conn), daemon=True).start()
        pump(conn, up)

    while True:
        conn, _ = lst.accept()
        threading.Thread(target=one, args=(conn,), daemon=True).start()


# ---- one run --------------------------------------------------------------------------------------------------------
def _finished(path: Path) -> bool:
    try:
        r = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return r.get("format") == FORMAT and r.get("status") == "done"


def _check_alive(procs, tmp: Path):
    """RuntimeError with the logs of the processes that failed, if any did."""
    failed = [p for p in procs if p.poll()]
    if failed:
        logs = {f.name: f.read_text() for f in sorted(tmp.glob("*.log"))}
        tails = "\n".join(f"--- {name}\n{text[-1500:]}" for name, text in logs.items() if "Traceback" in text)
        raise RuntimeError(f"{len(failed)} process(es) failed\n{tails}")


def _wait_for(path: Path, procs, seconds=120.0) -> int:
    end = time.monotonic() + seconds
    while not path.exists():
        _check_alive(procs, path.parent)
        if time.monotonic() > end:
            raise TimeoutError(f"{path.name} did not appear")
        time.sleep(0.02)
    return int(path.read_text())


def run_id(model, settings, link, dataset, split, protocol, fold, seed, rounds, sites, dtype):
    from fqml.utils.run_id import make_run_id
    v = f"{settings}.{split}{sites}.r{rounds}.{link}" + (".f64" if dtype == "float64" else "")
    return make_run_id(7, dataset, model, v, protocol, fold, seed)


def _check_same_run(stored, asked, path):
    """The run ID does not name every setting, so a finished file is reused only if it was made with the settings asked
    for now. SystemExit names each one that differs."""
    s, p = stored["setting"], stored["params"]
    have = {k: p[k] for k in asked if k != "rows_per_type"}
    have["rows_per_type"] = s.get("rows_per_type")
    if have["rows_per_type"] is None and s["dataset"] == "synthetic":     # files of 24 Dec: every type has equally many
        from fqml.data.label_maps import load_label_map
        have["rows_per_type"] = p["rows"] // len(load_label_map("ciciot2023")[1])
    differ = [f"{k} {have[k]} (asked for {v})" for k, v in asked.items() if have[k] != v]
    if differ:
        raise SystemExit(f"{path} is finished, but with other settings: {', '.join(differ)}. Use another --out, or "
                         "--force to replace it")


def run(model="vqc", settings="default", link="lan", *, dataset="synthetic", split="sites", protocol="A", fold=0,
        seed=0, sites=10, sites_per_round=None, rounds=20, local_steps=50, batch=64, lr=None, rows_per_type=None,
        dtype="float32", check_loop=False, out=OUT, force=False, keep_messages=None, log=print) -> dict:
    """`keep_messages`: a file for the weights that the first KEEP_ROUNDS rounds carried to and from site-01, which
    experiments.e7_link_attacks can attack. Needs every site in every round."""
    from fqml.exp.results import environment, now, read_json, write_json
    from fqml.fl.equivalence import sqrt_class_weights
    if settings not in SETTINGS or link not in LINKS:
        raise SystemExit(f"settings: {', '.join(SETTINGS)}; links: {', '.join(LINKS)}")
    if check_loop:
        dtype = "float64"
    rid = run_id(model, settings, link, dataset, split, protocol, fold, seed, rounds, sites, dtype)
    path = Path(out) / "runs" / f"{rid}.json"
    rows_per_type = rows_per_type or (200 if dataset == "synthetic" else 5000)
    sites_per_round = sites_per_round or sites
    lr = lr or LR.get(model, 0.01)
    if keep_messages and (sites_per_round < sites or rounds < KEEP_ROUNDS):
        raise SystemExit(f"--keep-messages needs every site in every round, and at least {KEEP_ROUNDS} rounds")
    if _finished(path) and not force:
        if keep_messages:
            raise SystemExit(f"{path} is finished; --keep-messages needs a new run: use another --out, or --force")
        stored = read_json(path)
        _check_same_run(stored, {"local_steps": local_steps, "batch": batch, "lr": lr, "rows_per_type": rows_per_type,
                                 "sites_per_round": sites_per_round}, path)
        log(f"{rid}: already finished, skipped")
        return stored
    X, y, native, k = (synthetic_rows(rows_per_type, seed) if dataset == "synthetic" else
                       real_rows(dataset, protocol, fold, rows_per_type, log))
    parts = make_parts(split, native, sites, seed)
    w = sqrt_class_weights(y, k)
    cfg = SETTINGS[settings]()
    job = {"model": model, "settings": settings, "n_in": X.shape[1], "n_classes": k, "seed": seed, "dtype": dtype,
           "sizes": [len(p) for p in parts], "sites_per_round": sites_per_round, "rounds": rounds,
           "local_steps": local_steps, "batch": batch, "lr": lr, "class_weights": w.tolist(),
           "run_token": f"{rid}/{secrets.token_hex(8)}", "keep": bool(keep_messages)}
    tmp = Path(tempfile.mkdtemp(prefix="e7-"))
    procs, relay_proc = [], None
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(ROOT)}

    def spawn(*args):
        with open(tmp / f"{'-'.join(args[:2]) if args[0] == 'site' else args[0]}.log", "w") as f:
            return subprocess.Popen([sys.executable, "-m", "experiments.e7_pq_federated", *args, "--job", str(tmp)],
                                    cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    try:
        (tmp / "job.json").write_text(json.dumps(job))
        names = [_site(i) for i in range(sites)]
        for d in ("server", *names):
            (tmp / d).mkdir()
        if cfg.encrypted:                                                # each party's folder: its own secret only
            server = generate_identity("server", cfg)
            save_identity(server, tmp / "server")
            for n in names:
                me = generate_identity(n, cfg)
                save_identity(me, tmp / n)
                shutil.copy(tmp / n / f"{n}.pub", tmp / "server")
                shutil.copy(tmp / "server" / "server.pub", tmp / n)
        for n, p in zip(names, parts):
            np.savez(tmp / n / "rows.npz", X=X[p], y=y[p])
        t0 = time.perf_counter()
        procs.append(spawn("server"))
        port = _wait_for(tmp / "port", procs)
        if LINKS[link]:
            relay_proc = spawn("relay", "--port", str(port), "--rtt-ms", str(LINKS[link]["rtt_ms"]),
                               "--mbit", str(LINKS[link]["mbit"] or 0))
            port = _wait_for(tmp / "relay", [*procs, relay_proc])
        procs += [spawn("site", str(i), "--port", str(port)) for i in range(sites)]
        while any(p.poll() is None for p in procs):
            _check_alive(procs, tmp)
            time.sleep(0.05)
        _check_alive(procs, tmp)
        wall = time.perf_counter() - t0
        srv = json.loads((tmp / "server.json").read_text())
        reports = [json.loads((tmp / n / "report.json").read_text()) for n in names]
        with np.load(tmp / "final.npz") as z:
            final = {n: z[n] for n in z.files}
        if keep_messages:
            Path(keep_messages).parent.mkdir(parents=True, exist_ok=True)
            with np.load(tmp / "messages.npz") as z:
                np.savez(keep_messages, run_id=rid, **{n: z[n] for n in z.files})
    finally:
        for p in [*procs, *([relay_proc] if relay_proc else [])]:
            if p.poll() is None:
                p.kill()
            p.wait()
        shutil.rmtree(tmp, ignore_errors=True)
    n_params = int(sum(v.size for v in final.values()))
    raw = 2 * job["sites_per_round"] * n_params * final[next(iter(final))].itemsize
    per_round = [r["model_bytes"] for r in srv["rounds"]]
    med = (lambda xs: float(np.median(xs)))
    loop = None
    if check_loop:
        loop = against_batched_loop(job, X, y, parts, w, final)
        loop["passed"] = loop["equal"] and loop["weights_moved"]
    result = {
        "format": FORMAT, "status": "done", "run_id": rid, "experiment": 7,
        "setting": {"model": model, "pq": settings, "describe": cfg.describe(),
                    "updates_signed": cfg.encrypted and settings not in UNSIGNED_UPDATES, "link": link,
                    "link_profile": LINKS[link], "split": split, "dataset": dataset, "protocol": protocol,
                    "fold": fold, "seed": seed, "dtype": dtype, "rows_per_type": rows_per_type},
        "params": {k_: job[k_] for k_ in ("sites_per_round", "rounds", "local_steps", "batch", "lr", "sizes")}
        | {"sites": sites, "n_params": n_params, "rows": int(len(y))},
        "bytes": {"per_round": med(per_round), "per_round_min": min(per_round), "per_round_max": max(per_round),
                  "raw_weights_per_round": raw, "ratio_to_raw": med(per_round) / raw,
                  "handshake_per_site": med(srv["handshake_bytes"]),
                  "total": int(sum(per_round) + sum(srv["handshake_bytes"])), "harness_bytes": srv["harness_bytes"]},
        "seconds": {"wall": wall, "round_median": med([r["seconds"] for r in srv["rounds"]]),
                    "handshake_ms_site_median": med([r["handshake_ms"] for r in reports]),
                    "server_cpu": srv["cpu_seconds"], "server_crypto": srv["crypto_seconds"],
                    "site_cpu_median": med([r["cpu_seconds"] for r in reports]),
                    "site_crypto_median": med([r["crypto_seconds"] for r in reports]),
                    "site_train_median": med([r["train_seconds"] for r in reports])},
        "memory_mb": {"server_peak": srv["peak_rss_mb"], "site_peak_median": med([r["peak_rss_mb"] for r in reports])},
        "final_sha256": srv["final_sha256"],
        "sites_agree": all(r["final_sha256"] == srv["final_sha256"] for r in reports),
        "against_batched_loop": loop,
        "environment": environment(device="cpu", threads=1), "finished": now()}
    write_json(path, result)
    log(f"{rid}: {per_round[0]:,} B per round ({result['bytes']['ratio_to_raw']:.2f} x the bare weights), round "
        f"{result['seconds']['round_median'] * 1e3:.0f} ms"
        + (f", batched loop: max weight difference {loop['max_weight_diff']:.1e}, "
           f"max logit difference {loop['max_logit_diff']:.1e}, {'PASS' if loop['passed'] else 'FAIL'}" if loop else ""))
    return result


def against_batched_loop(job, X, y, parts, w, final) -> dict:
    """The final weights against run_fedavg's, and the outputs both give on all the rows, by the same rule as
    fqml.fl.equivalence.compare_modes."""
    import torch
    from torch.func import functional_call
    from fqml.fl.batched import run_fedavg
    from fqml.fl.equivalence import TOLERANCE
    model = _build(job)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    ref = run_fedavg(_build(job), X, y, parts, rounds=job["rounds"], clients_per_round=job["sites_per_round"],
                     local_steps=job["local_steps"], batch_size=job["batch"], lr=job["lr"], class_weights=w,
                     seed=job["seed"], dtype=getattr(torch, job["dtype"]))
    got = {n: torch.from_numpy(final[n]) for n in final}
    rows = torch.as_tensor(np.asarray(X), dtype=getattr(torch, job["dtype"]))
    with torch.no_grad():
        logit_diff = float((functional_call(model, ref.params, (rows,))
                            - functional_call(model, got, (rows,))).abs().max())
    weight_diff = max(float(np.abs(ref.params[n].numpy() - final[n]).max()) for n in final)
    return {"max_weight_diff": weight_diff, "max_logit_diff": logit_diff,
            "weights_moved": any(not np.allclose(final[n], start[n].numpy()) for n in final),
            "equal": weight_diff <= TOLERANCE and logit_diff <= TOLERANCE}


# ---- tables ------------------------------------------------------------------------------------------------------
def summary(out=OUT) -> dict:
    """results/e7/E7_tables.md, e7_cost.csv and e7_overhead.png from the result files; nothing typed by hand."""
    import pandas as pd
    out = Path(out)
    runs = [json.loads(p.read_text()) for p in sorted((out / "runs").glob("*.json"))]
    if not runs:
        raise SystemExit(f"no E7 runs in {out / 'runs'}")
    rows = []
    for r in runs:
        s, b, t = r["setting"], r["bytes"], r["seconds"]
        same = [q for q in runs if q["setting"]["pq"] == "none" and q["setting"]["link"] == "lan"
                and q["params"] == r["params"]
                and all(q["setting"][x] == s[x] for x in ("model", "split", "dataset", "protocol", "fold", "seed",
                                                          "dtype"))]
        exact = None if not same or same[0] is r else r["final_sha256"] == same[0]["final_sha256"] and r["sites_agree"]
        rows.append({"data": s["dataset"], "model": s["model"], "parameters": r["params"]["n_params"],
                     "settings": s["pq"], "link": s["link"], "dtype": s["dtype"],
                     "bytes per round": int(b["per_round"]),
                     "x bare weights": round(b["ratio_to_raw"], 2),
                     "handshake bytes per site": int(b["handshake_per_site"]),
                     "total bytes": b["total"], "round ms": round(t["round_median"] * 1e3, 1),
                     "handshake ms (site)": round(t["handshake_ms_site_median"], 1),
                     "server crypto ms per round": round(t["server_crypto"] * 1e3 / r["params"]["rounds"], 2),
                     "server CPU s": round(t["server_cpu"], 2), "site CPU s": round(t["site_cpu_median"], 2),
                     "server peak MB": round(r["memory_mb"]["server_peak"]),
                     "site peak MB": round(r["memory_mb"]["site_peak_median"]),
                     "machine": r["environment"]["machine"],
                     "weights equal to none": exact,
                     "batched loop max diff": (r["against_batched_loop"] or {}).get("max_weight_diff"),
                     "batched loop max logit diff": (r["against_batched_loop"] or {}).get("max_logit_diff"),
                     "batched loop check": {None: None, True: "PASS", False: "FAIL"}[
                         (r["against_batched_loop"] or {}).get("passed")]})
    order = {n: i for i, n in enumerate(SETTINGS)}
    df = pd.DataFrame(rows).sort_values(["data", "dtype", "link", "parameters", "settings"],
                                        key=lambda c: c.map(order) if c.name == "settings" else c, ignore_index=True)
    df.to_csv(out / "e7_cost.csv", index=False)
    cost = df[df["batched loop check"].isna()]
    from fqml.eval.e0_tables import md_table
    p = runs[0]["params"]

    def where(group):
        on = sorted({f"{r['environment']['machine']} ({r['environment']['platform']})" for r in group})
        return f"{len(group)} runs on {', '.join(on)}"
    checks = [r for r in runs if r["against_batched_loop"]]
    costs = [r for r in runs if not r["against_batched_loop"]]
    parts = ["# E7: cost of the post-quantum channel on real federated messages\n\nGenerated by `python -m "
             "experiments.e7_pq_federated summary`. Do not edit: re-run it.\n\n"
             f"Cost tables: {where(costs)}. " + (f"Batched-loop checks: {where(checks)}. " if checks else "")
             + f"Data: {', '.join(sorted(df['data'].unique()))}. "
             "Bytes are exact and the same on every machine; times are for the machine named here only, and with more "
             f"processes than cores the round time is mostly local training ({p['local_steps']} steps) and waiting: "
             "read the crypto column for the channel's own cost.\n"]
    if (df["data"] == "synthetic").any():
        parts.append("\n**Synthetic rows:** these runs measure the channel, not detection. No score is reported.\n")
    parts.append(f"\nEach round: {p['sites_per_round']} of {p['sites']} sites, global model down and update up.\n")
    parts.append("\n## 1. Checks\n\n"
                 f"- Weights identical to the `none` run on `lan`: {int(cost['weights equal to none'].eq(True).sum())} of "
                 f"{int(cost['weights equal to none'].notna().sum())} other runs.\n")
    for _, r in df[df["batched loop check"].notna()].iterrows():
        parts.append(f"- Processes against the batched loop (`{r['model']}`, `{r['settings']}`, float64): largest "
                     f"weight difference {r['batched loop max diff']:.1e}, largest logit difference "
                     f"{r['batched loop max logit diff']:.1e}, {r['batched loop check']}.\n")
    cols = ["model", "parameters", "settings", "bytes per round", "x bare weights", "handshake bytes per site",
            "total bytes", "round ms", "handshake ms (site)", "server crypto ms per round", "server CPU s",
            "site CPU s", "server peak MB", "site peak MB"]
    for link, g in cost.groupby("link", sort=False):
        prof = LINKS[link]
        label = "loopback" if not prof else (f"{prof['rtt_ms']:g} ms round trip"
                                             + (f", {prof['mbit']:g} Mbit/s per site" if prof["mbit"] else "")
                                             + ", emulated by a relay, no packet loss")
        show = g[cols].copy()
        for c in ("parameters", "bytes per round", "handshake bytes per site", "total bytes"):
            show[c] = show[c].map("{:,}".format)
        parts.append(f"\n## Link `{link}` ({label})\n\n" + md_table(show))
    lan = cost[cost["link"] == "lan"]
    if lan["parameters"].nunique() > 1:
        overhead_chart(lan, out / "e7_overhead.png")
        parts.append("\n![bytes per round against the bare weights](e7_overhead.png)\n")
    (out / "E7_tables.md").write_text("".join(parts))
    print(f"-> {out / 'E7_tables.md'}")
    bad = df[df["weights equal to none"].eq(False) | df["batched loop check"].eq("FAIL")]
    if len(bad):
        raise SystemExit(f"{len(bad)} run(s) fail a weight check:\n{bad[['model', 'settings', 'link']]}")
    return {"runs": len(runs), "table": df}


def overhead_chart(lan, path):
    """Bytes per round as a multiple of the bare weights: three settings side by side for each model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = [("classical", "#257de0", "classical (X25519, Ed25519)"),
              ("default", "#f47230", "post-quantum default (ML-KEM-768 + X25519, ML-DSA-65)"),
              ("sessionupd", "#00b894", "post-quantum, updates not signed one by one")]
    models = lan.sort_values("parameters").drop_duplicates("model")[["model", "parameters"]]
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    width = 0.24
    for i, (name, color, label) in enumerate(series):
        v = lan[lan["settings"] == name].set_index("model")["x bare weights"].reindex(models["model"])
        x = np.arange(len(models)) + (i - 1) * (width + 0.02)
        ax.bar(x, v, width, color=color, label=label)
        for a, b in zip(x, v):
            if not math.isnan(b):
                ax.text(a, b + 0.2, f"{b:.1f}×" if b >= 1.95 else f"{b:.2f}×", ha="center", va="bottom", fontsize=8,
                        color="#191919")
    ax.axhline(1, color="#666666", lw=1.5, dashes=(6, 4))
    ax.text(len(models) - 0.55, 1.95, "1× = the bare weights", ha="right", fontsize=8, color="#666666")
    ax.set_xticks(range(len(models)), [f"{m}\n{n:,} parameters" for m, n in models.to_numpy()], fontsize=9)
    ax.set_ylabel("bytes per round ÷ bare weights", color="#666666")
    ax.set_title("The smaller the model, the more the signatures weigh", loc="left", fontsize=12, color="#191919")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6", lw=1)
    ax.tick_params(length=0, colors="#191919")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m experiments.e7_pq_federated", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "grid"):
        p = sub.add_parser(cmd)
        if cmd == "run":
            p.add_argument("--model", default="vqc")
            p.add_argument("--settings", default="default", choices=tuple(SETTINGS))
            p.add_argument("--link", default="lan", choices=tuple(LINKS))
            p.add_argument("--check-loop", action="store_true", help="float64, compared with run_fedavg")
            p.add_argument("--keep-messages", default=None, metavar="NPZ",
                           help="keep the weights sent to and from site-01 in the first rounds, for e7_link_attacks")
        else:
            p.add_argument("--models", default=",".join(MODELS))
            p.add_argument("--settings", default=",".join(SETTINGS))
            p.add_argument("--links", default="lan")
        p.add_argument("--data", dest="dataset", default="synthetic", 
                       help="synthetic, or ciciot2023 (needs the parquet)")
        p.add_argument("--split", default="sites", choices=("sites", "iid"))
        p.add_argument("--protocol", default="A", choices=("A", "B"))
        p.add_argument("--fold", type=int, default=0)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--sites", type=int, default=10)
        p.add_argument("--rounds", type=int, default=20)
        p.add_argument("--local-steps", type=int, default=50)
        p.add_argument("--rows-per-type", type=int, default=None)
        p.add_argument("--out", default=str(OUT))
        p.add_argument("--force", action="store_true")
    p = sub.add_parser("summary")
    p.add_argument("--out", default=str(OUT))
    for role in ("server", "site", "relay"):                             # started by `run`
        p = sub.add_parser(role)
        p.add_argument("--job", type=Path, required=True)
        if role == "site":
            p.add_argument("k", type=int)
        if role != "server":
            p.add_argument("--port", type=int, required=True)
        if role == "relay":
            p.add_argument("--rtt-ms", type=float, required=True)
            p.add_argument("--mbit", type=float, required=True)
    a = vars(ap.parse_args(argv))
    cmd = a.pop("cmd")
    if cmd == "server":
        serve(a["job"])
    elif cmd == "site":
        site(a["job"], a["k"], a["port"])
    elif cmd == "relay":
        relay(a["job"], a["port"], a["rtt_ms"], a["mbit"] or None)
    elif cmd == "summary":
        summary(a["out"])
    elif cmd == "run":
        run(**a)
    else:
        models, settings, links = (a.pop(x).split(",") for x in ("models", "settings", "links"))
        for link in links:
            for m in models:
                for s in settings:
                    run(m, s, link, **a)


if __name__ == "__main__":
    main()
