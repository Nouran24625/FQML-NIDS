"""E7: "record now, decrypt later". Which recordings of a federated session can be opened years later? Owner: Sheghaf.
Reviewer: Kareem.

    python -m experiments.e7_record_decrypt_later run                       # all settings -> results/e7/
    python -m experiments.e7_record_decrypt_later record --settings classical --to runs/hndl/classical    # the demo:
    python -m experiments.e7_record_decrypt_later open runs/hndl/classical                       # today: closed
    python -m experiments.e7_record_decrypt_later open runs/hndl/classical --with quantum        # later: open

1. **Record.** One federated run of experiments.e7_pq_federated (a server process and one process per site) goes through
   a tap that copies every byte and changes none. The recording holds only what the tap saw: two byte streams per
   connection.
2. **Later.** The attacker works from the files of the recording alone, knows this code, and is given extra keys, one
   case at a time (CASES). It succeeds if it gets the exact weights the honest parties sent (compared by SHA-256).

How the keys get out. No quantum computer is run here. The honest processes write each secret they make to a sealed
folder next to the recording (`secrets/`), and `later` hands the attacker only those of the case: under `quantum`, the
X25519 and Ed25519 private keys, which Shor's algorithm would compute from the public keys in the recording and in
the .pub files. The attacker looks an X25519 key up by the public key it reads in the recording, as that computer would.

What a "closed" shows, and what it does not. The attacker is then short of at least one 32-byte secret, tries to do
without it (`_guesses`), and every attempt fails the recording's own key confirmation. That shows the secret really is
part of the key: a channel that forgot to mix it in would open here, though its handshake would look fine. That ML-KEM
itself cannot be broken is not shown: it rests on FIPS 203. The case `everything` gives the ML-KEM keys too; it must
open every recording, which shows that the attacker's code works and what alone was missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

from experiments import e7_pq_federated as e7
from fqml.pq import channel
from fqml.pq import primitives as P
from fqml.pq.config import load_config
from fqml.pq.keys import generate_identity, save_identity
from fqml.pq.link import DATA, FRAME_HEADER
from fqml.pq.serialize import FormatError, dumps_weights, loads_weights, pack, unpack

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "fqml-e7-record-decrypt-later/1"
SETTINGS = ("none", "classical", "default", "cnsa2")
SITE, SERVER = "site_to_server", "server_to_site"
OPEN, CLOSED = "OPENS", "stays closed"
# case: (kinds of secret the attacker holds, who that is, the expected outcome per setting: written before any run)
CASES = {
    "today": ((), "has the recording and nothing else", (OPEN, CLOSED, CLOSED, CLOSED)),
    "stolen": (("identity",), "stole the identity keys (.key files) of the server and of every site",
               (OPEN, CLOSED, CLOSED, CLOSED)),
    "quantum": (("x25519", "ed25519"), "has a quantum computer: every X25519 and Ed25519 private key",
                (OPEN, OPEN, CLOSED, CLOSED)),
    "mlkem": (("mlkem",), "can break ML-KEM, but has no quantum computer: every ML-KEM private key",
              (OPEN, CLOSED, CLOSED, OPEN)),
    "everything": (("x25519", "ed25519", "mlkem"), "control: both of the last two", (OPEN, OPEN, OPEN, OPEN)),
}


# ---- the honest side: the processes of e7_pq_federated, which also note their secrets and what they sent ----
def party(folder: Path, job: Path, role: str, k: int | None, port: int | None):
    """One process of the run. The runner and the channel are the project's own; this only listens in on the functions
    that make keys and send models."""
    from fqml.pq.link import Link
    note = open(folder / f"{role}{'' if k is None else k}.jsonl", "w")

    def write(**entry):
        note.write(json.dumps(entry) + "\n")
        note.flush()

    def noting(fn, kind):
        def make(*a):
            pair = fn(*a)
            write(kind=kind, public=pair.public.hex(), secret=pair.secret.hex())
            return pair
        return make
    P.x25519_keypair = noting(P.x25519_keypair, "x25519")
    P.kem_keypair = noting(P.kem_keypair, "mlkem")
    send_model = Link.send_model

    def sent(self, weights, *, round, purpose, meta=None):
        write(kind="sent", sha=hashlib.sha256(dumps_weights(weights)).hexdigest(), round=int(round), purpose=purpose,
              signer=channel._name(self.me), to=self.peer)
        return send_model(self, weights, round=round, purpose=purpose, meta=meta)
    Link.send_model = sent
    e7.serve(job) if role == "server" else e7.site(job, k, port)


class Tap:
    """A passive recorder between the sites and the server: copies the bytes of every connection to files."""

    def __init__(self, target: int, folder: Path):
        self.target, self.folder, self.threads = target, folder, []
        self.sock = socket.create_server(("127.0.0.1", 0), backlog=64)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        n = 0
        while True:
            try:
                a, _ = self.sock.accept()
            except OSError:
                return
            b = socket.create_connection(("127.0.0.1", self.target))
            for s in (a, b):
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            for src, dst, way in ((a, b, SITE), (b, a, SERVER)):
                t = threading.Thread(target=self._pump, args=(src, dst, self.folder / f"{n:02d}.{way}"), daemon=True)
                t.start()
                self.threads.append(t)
            n += 1

    @staticmethod
    def _pump(src, dst, path):
        with open(path, "wb") as f:
            while True:
                try:
                    chunk = src.recv(65536)
                except OSError:
                    chunk = b""
                f.write(chunk)
                try:
                    dst.sendall(chunk) if chunk else dst.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                if not chunk:
                    return

    def close(self):
        for t in self.threads:
            t.join(timeout=30)
        self.sock.close()


def record(settings, folder, *, model="vqc", split="sites", sites=10, rounds=20, local_steps=5, batch=64,
           rows_per_type=200, seed=0) -> dict:
    """One federated run on synthetic rows through the tap. Writes `folder`/recording (the attacker's), and
    `folder`/secrets (what a later break would give, and what was really sent)."""
    from fqml.fl.equivalence import sqrt_class_weights
    folder, cfg = Path(folder), load_config(settings)
    if folder.exists():
        raise SystemExit(f"{folder} exists already: give another folder, or delete it")
    rec, sec = folder / "recording", folder / "secrets"
    rec.mkdir(parents=True)
    sec.mkdir(mode=0o700)
    X, y, native, k = e7.synthetic_rows(rows_per_type, seed)
    parts = e7.make_parts(split, native, sites, seed)
    job = {"model": model, "settings": settings, "n_in": X.shape[1], "n_classes": k, "seed": seed, "dtype": "float32",
           "sizes": [len(p) for p in parts], "sites_per_round": sites, "rounds": rounds, "local_steps": local_steps,
           "batch": batch, "lr": e7.LR.get(model, 0.01), "class_weights": sqrt_class_weights(y, k).tolist(),
           "run_token": secrets.token_hex(8)}
    names = [e7._site(i) for i in range(sites)]
    tmp, procs, tap = Path(tempfile.mkdtemp(prefix="hndl-")), [], None
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(ROOT)}

    def spawn(role, *args):
        with open(tmp / f"{role}{args[0] if args else ''}.log", "w") as f:
            return subprocess.Popen([sys.executable, "-m", "experiments.e7_record_decrypt_later", "party", role, *args,
                                     "--job", str(tmp), "--secrets", str(sec.resolve())],
                                    cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    try:
        (tmp / "job.json").write_text(json.dumps(job))
        for d in ("server", *names):
            (tmp / d).mkdir()
        if cfg.encrypted:
            ids = {n: generate_identity(n, cfg) for n in ("server", *names)}
            for n, me in ids.items():
                save_identity(me, tmp / n)
            for n in names:
                shutil.copy(tmp / n / f"{n}.pub", tmp / "server")
                shutil.copy(tmp / "server" / "server.pub", tmp / n)
            (sec / "identities.jsonl").write_text("".join(json.dumps(
                {"kind": "identity", "name": n, "alg": me.alg, "public": me.public.hex(), "secret": me.secret.hex()})
                + "\n" for n, me in ids.items()))
        for n, p in zip(names, parts):
            np.savez(tmp / n / "rows.npz", X=X[p], y=y[p])
        procs.append(spawn("server"))
        tap = Tap(e7._wait_for(tmp / "port", procs), rec)
        procs += [spawn("site", str(i), "--port", str(tap.port)) for i in range(sites)]
        while any(p.poll() is None for p in procs):
            e7._check_alive(procs, tmp)
            time.sleep(0.05)
        e7._check_alive(procs, tmp)
        tap.close()
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        shutil.rmtree(tmp, ignore_errors=True)
    return {"model": model, "split": split, "sites": sites, "rounds": rounds, "local_steps": local_steps,
            "batch": batch, "lr": job["lr"], "rows_per_type": rows_per_type, "seed": seed}


# ---- later: what a break hands over ----
def _notes(folder):
    for f in sorted((Path(folder) / "secrets").glob("*.jsonl")):
        yield from map(json.loads, f.read_text().splitlines())


def later(folder, case) -> dict:
    """The secrets the attacker holds in this case: {kind: {public key: private key}}, nothing about what they protect
    and nothing else from the sealed folder."""
    kinds, out = CASES[case][0], {}
    for e in _notes(folder):
        kind = e["kind"]
        if kind == "identity" and "identity" not in kinds and e["alg"] == "Ed25519":
            kind = "ed25519"                                      # Shor's algorithm takes these from the .pub files
        if kind in kinds:
            out.setdefault(kind, {})[bytes.fromhex(e["public"])] = bytes.fromhex(e["secret"])
    return out


def truth(folder) -> list[tuple]:
    """What the honest parties really sent, for scoring the attacker. Never shown to it."""
    return sorted((e["signer"], e["to"], e["purpose"], e["round"], e["sha"]) for e in _notes(folder)
                  if e["kind"] == "sent")


# ---- the attacker: files of the recording, plus the keys of the case ----
def frames(stream: bytes):
    """[(kind, body), ...] of one direction of a recorded connection."""
    out, at = [], 0
    while at < len(stream):
        n, kind = int.from_bytes(stream[at:at + 4], "big"), stream[at + 4:at + 5]
        if at + FRAME_HEADER + n > len(stream):
            raise ValueError("the recording ends in the middle of a frame")
        out.append((kind, stream[at + FRAME_HEADER:at + FRAME_HEADER + n]))
        at += FRAME_HEADER + n
    return out


def _guesses(kem, x25519, held):
    """Key material to try, as (what it is, bytes). With both parts known (or not used) there is one candidate. When a
    part is missing: leave it out, take it as zeros, or put any key that is held in its place."""
    if None not in (kem, x25519):
        yield "the key exchange", kem + x25519
        return
    fill = [b"", bytes(32), *(s[:32] for pairs in held.values() for s in pairs.values())]
    for f in fill:
        yield "a guess for the missing part", (f if kem is None else kem) + (f if x25519 is None else x25519)


def open_connection(up: bytes, down: bytes, held: dict) -> dict:
    """Attack one recorded connection. Returns what is visible to anyone, and the payloads if a key was found."""
    up, down = frames(up), frames(down)
    hello, reply = unpack(up[0][1]), unpack(down[0][1])
    cfg = next(c for c in map(load_config, SETTINGS) if c.fingerprint() == hello["settings"])
    sealed = {SITE: [b for k, b in up if k == DATA], SERVER: [b for k, b in down if k == DATA]}
    out = {"site": hello["site"], "server": reply["server"], "settings": cfg.describe(), "tried": 0, "missing": [],
           "messages": sum(map(len, sealed.values())), "payloads": None,
           "sizes": {way: [len(b) for b in sealed[way]] for way in sealed}}
    if not cfg.encrypted:
        out["payloads"] = {way: [b[channel.SEQ_BYTES:] for b in sealed[way]] for way in sealed}
        return out
    kem = x25519 = b""
    if cfg.uses_kem:
        sk = held.get("mlkem", {}).get(hello["kem_pk"])
        kem = P.kem_decap(cfg.kem, sk, reply["kem_ct"]) if sk else None
    if cfg.uses_x25519:                                                    # either side's private key is enough
        a, b = (held.get("x25519", {}).get(m["x25519_pk"]) for m in (hello, reply))
        x25519 = P.x25519_shared(a, reply["x25519_pk"]) if a else P.x25519_shared(b, hello["x25519_pk"]) if b else None
    out["missing"] = [n for n, v in (("ML-KEM secret", kem), ("X25519 secret", x25519)) if v is None]
    th = channel._transcript(cfg, up[0][1], pack({k: v for k, v in reply.items() if k not in ("sig", "confirm")}))
    for _, ikm in _guesses(kem, x25519, held):
        out["tried"] += 1
        keys = channel._session_keys(cfg, ikm, th)
        if P.mac_verify(cfg.kdf_hash, keys["server_confirm"], th, reply["confirm"]):    # the recording says if it fits
            out["payloads"] = {way: [P.aead_open(keys[way], b[channel.SEQ_BYTES:],
                                                 channel.LABEL + b" data" + b[:channel.SEQ_BYTES]) for b in sealed[way]]
                               for way in sealed}
            break
    return out


def attack(recording, held: dict) -> dict:
    """Attack every connection of a recording. `models`: (signer, receiver, purpose, round, SHA-256 of the weights)."""
    recording, conns, models, final = Path(recording), [], [], None
    for f in sorted(recording.glob(f"*.{SITE}")):
        c = open_connection(f.read_bytes(), f.with_suffix(f".{SERVER}").read_bytes(), held)
        for way, payloads in (c["payloads"] or {}).items():
            for p in payloads:
                try:
                    m = unpack(p)
                except FormatError:                                        # the site's plain "ok" at the end
                    continue
                if m.get("type") == "model":
                    to = c["server"] if way == SITE else c["site"]
                    models.append((m["signer"], to, m["purpose"], m["round"], hashlib.sha256(m["weights"]).hexdigest()))
                    if m["purpose"] == "final":
                        final = loads_weights(m["weights"])
        conns.append(c)
    if not conns:
        raise SystemExit(f"no recorded connection in {recording}")
    return {"connections": conns, "models": sorted(models), "final": final}


# ---- the experiment ----
def judge(folder, case) -> dict:
    """Run the attacker on one recording with the keys of one case, and score it against what was really sent."""
    held, sent = later(folder, case), truth(folder)
    res = attack(Path(folder) / "recording", held)
    conns = res["connections"]
    opened = [c for c in conns if c["payloads"] is not None]
    exact = res["models"] == sent
    partial = bool(opened) and not exact
    return {"case": case, "outcome": OPEN if exact else "PARTLY OPENS" if partial else CLOSED,
            "keys_held": {k: len(v) for k, v in held.items()}, "connections": len(conns),
            "connections_opened": len(opened), "models_sent": len(sent),
            "models_read_exactly": len(set(res["models"]) & set(sent)),
            "missing": sorted({m for c in conns for m in c["missing"]}), "keys_tried": sum(c["tried"] for c in conns)}


def visible(folder) -> dict:
    """What the recording shows without any key: names, settings, how many messages and how long they are."""
    conns = attack(Path(folder) / "recording", {})["connections"]
    return {"sites": sorted(c["site"] for c in conns), "server": conns[0]["server"], "settings": conns[0]["settings"],
            "messages": sum(c["messages"] for c in conns),
            "bytes": sum(f.stat().st_size for f in (Path(folder) / "recording").iterdir()),
            "update_message_bytes": sorted({n for c in conns for n in c["sizes"][SITE][:-1]})}


def run(out=e7.OUT, settings=SETTINGS, keep=None, log=print, **kw) -> dict:
    from fqml.exp.results import environment, now, write_json
    base = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="hndl-rec-"))
    results, wrong, params, seen = [], [], None, {}
    try:
        for s in settings:
            t = time.perf_counter()
            params = record(s, base / s, **kw)
            seen[s] = visible(base / s)
            log(f"{s}: recorded {seen[s]['bytes']:,} bytes of {len(seen[s]['sites'])} connections in "
                f"{time.perf_counter() - t:.0f} s")
            for case, (_, _, expected) in CASES.items():
                r = {"settings": s, **judge(base / s, case), "expected": expected[SETTINGS.index(s)]}
                results.append(r)
                if r["outcome"] != r["expected"]:
                    wrong.append(f"{s} / {case}: {r['outcome']}, expected {r['expected']}")
                log(f"  {case:11s} {r['outcome']:13s} {r['models_read_exactly']}/{r['models_sent']} models read"
                    + (f"; missing: {', '.join(r['missing'])}" if r["missing"] else ""))
    finally:
        if not keep:
            shutil.rmtree(base, ignore_errors=True)
    res = {"format": FORMAT, "status": "done", "params": params, "data": "synthetic", "visible": seen,
           "results": results, "unexpected": wrong, "environment": environment(device="cpu", threads=1),
           "finished": now()}
    write_json(Path(out) / "record_decrypt_later.json", res)
    (Path(out) / "record_decrypt_later.md").write_text(to_markdown(res))
    if wrong:
        raise SystemExit("unexpected outcomes:\n" + "\n".join(wrong))
    log(f"every outcome as expected -> {Path(out) / 'record_decrypt_later.md'}")
    return res


def to_markdown(res) -> str:
    by, p = {(r["settings"], r["case"]): r for r in res["results"]}, res["params"]
    names = list(res["visible"])
    n = by[names[0], "today"]["models_sent"]
    git = res["environment"].get("git") or {}
    lines = ["# E7: record now, decrypt later\n",
             "Generated by `python -m experiments.e7_record_decrypt_later run`. Do not edit: re-run it.\n",
             f"One federated session was recorded for each setting: a server and {p['sites']} sites, {p['rounds']} "
             f"rounds, `{p['model']}`, synthetic rows. Each session carries {n:,} models (global models, updates "
             "and the final model). Later, an attacker gets the recording and the keys named in the row. **OPENS** "
             "means that it read every model exactly, compared by SHA-256.\n",
             "| The attacker | " + " | ".join(f"`{s}`" for s in names) + " |", "|" + "---|" * (1 + len(names))]
    for case, (_, who, _) in CASES.items():
        cells = [f"**{o}**" if (o := by[s, case]["outcome"]) != CLOSED else o for s in names]
        lines.append(f"| {who} | " + " | ".join(cells) + " |")
    lines += ["\n## What was missing\n", "| Setting | The attacker | Models read | Missing | Keys tried |",
              "|---|---|---|---|---|"]
    for s in names:
        for case in CASES:
            r = by[s, case]
            if s != "none":
                lines.append(f"| `{s}` | {case} | {r['models_read_exactly']:,} of {r['models_sent']:,} | "
                             f"{', '.join(r['missing']) or 'nothing'} | {r['keys_tried']:,} |")
    lines += ["\n## What a recording shows without any key\n",
              "| Setting | Bytes recorded | Messages | Length of a site's update message |", "|---|---|---|---|"]
    for s in names:
        v = res["visible"][s]
        lengths = v["update_message_bytes"]
        size = f"{lengths[0]:,}" if len(lengths) == 1 else f"{lengths[0]:,} to {lengths[-1]:,}"
        lines.append(f"| `{s}` | {v['bytes']:,} | {v['messages']:,} | {size} B |")
    lines.append("\nThe site and server names and the settings are also readable in every handshake.\n\n"
                 "## How to read this\n\n"
                 "- **No quantum computer was run.** The honest processes wrote their private keys to a sealed folder, "
                 "and the attacker was handed the ones that Shor's algorithm would compute from the public keys.\n"
                 "- **\"Stays closed\" is not a proof that ML-KEM is safe.** It shows that the attacker lacks a secret "
                 "that really is part of the session key, and that doing without it fails. That this secret cannot be "
                 "computed rests on FIPS 203.\n"
                 "- **The last row is the control.** With the ML-KEM keys as well, the same attacker opens every "
                 "recording, so under `default` and `cnsa2` the ML-KEM secret was the only thing in its way.\n"
                 "- **Why `default` is a hybrid:** it stays closed if only one of its two key exchanges breaks, "
                 "whichever one. `cnsa2` rests on ML-KEM alone.\n"
                 "- **Stolen identity keys open nothing old,** because every connection makes new key-exchange keys. "
                 "They do let a thief pose as that party from then on.\n\n"
                 f"Commit `{git.get('commit')}`{' with uncommitted changes' if git.get('dirty') else ''}, "
                 f"{res['finished']}. A trial run before the Gate 1 sign-off: internal, not reported.")
    return "\n".join(lines) + "\n"


def show(folder, case):
    """The demo: one recording, one case, in a few lines."""
    held = later(folder, case)
    res = attack(Path(folder) / "recording", held)
    conns = res["connections"]
    print(f"recording: {len(conns)} connections, {sum(c['messages'] for c in conns):,} messages\n"
          f"settings:  {conns[0]['settings']}\nattacker:  {CASES[case][1]}")
    if not res["models"]:
        print(f"result:    STAYS CLOSED. Missing: {', '.join(conns[0]['missing'])}. "
              f"{sum(c['tried'] for c in conns):,} keys tried, none fits.")
        return
    exact = len(set(res["models"]) & set(truth(folder)))
    print(f"result:    OPENS. {exact:,} models read, exactly as they were sent. The final model starts with:")
    for name, v in res["final"].items():
        print(f"           {name} {list(v.shape)}: {np.array2string(v.ravel()[:4], precision=4)} ...")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m experiments.e7_record_decrypt_later",
                                 description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "record"):
        p = sub.add_parser(cmd)
        p.add_argument("--model", default="vqc", choices=e7.MODELS)
        p.add_argument("--sites", type=int, default=10)
        p.add_argument("--rounds", type=int, default=20)
        p.add_argument("--local-steps", type=int, default=5, help="5, as in the runs of results/e7/")
        if cmd == "run":
            p.add_argument("--out", default=str(e7.OUT))
            p.add_argument("--keep", default=None, help="keep the recordings and the sealed keys in this folder")
        else:
            p.add_argument("--settings", default="classical", choices=SETTINGS)
            p.add_argument("--to", required=True, help="a new folder, e.g. runs/hndl/classical")
    p = sub.add_parser("open")
    p.add_argument("folder")
    p.add_argument("--with", dest="case", default="today", choices=tuple(CASES))
    p = sub.add_parser("party")                                             # started by `record`
    p.add_argument("role", choices=("server", "site"))
    p.add_argument("k", type=int, nargs="?")
    p.add_argument("--port", type=int)
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--secrets", type=Path, required=True)
    a = vars(ap.parse_args(argv))
    cmd = a.pop("cmd")
    if cmd == "run":
        run(**a)
    elif cmd == "record":
        to = a.pop("to")
        record(a.pop("settings"), to, **a)
        print(f"recorded -> {to}")
    elif cmd == "open":
        show(a["folder"], a["case"])
    else:
        party(a["secrets"], a["job"], a["role"], a["k"], a["port"])


if __name__ == "__main__":
    main()
