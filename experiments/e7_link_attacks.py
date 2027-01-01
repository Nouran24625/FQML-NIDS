"""E7: attacks on the link, one by one, against every PQ setting. Owner: Sheghaf. Reviewer: Kareem.

    python -m experiments.e7_link_attacks                 # -> results/e7/attacks.json and attacks.md
    python -m experiments.e7_link_attacks --messages FILE.npz --out results/e7_ciciot2023

The session under attack carries three global models and three updates. By default they are made up; with --messages
they are the weights that a federated run really sent to and from site-01 in its first three rounds (kept by
`e7_pq_federated run --keep-messages`).

The attacker of docs/THREAT_MODEL.md ("Outsider on the link") sits between a site and the server as a TCP relay that
reads every frame and can change, drop, reorder or replay it, and knows this code. The same attacks run against `none`
to show that they are real: there they succeed, so a rejection under the other settings is the channel's doing.

An attack SUCCEEDS if a party ends up with content the attacker chose or stale content it takes as fresh, if the
attacker is accepted as somebody else, or if it reads the weights. It is REJECTED if the party raises a SecurityError
first. Every expected outcome is written down in ATTACKS below before running; the run fails if one differs.

Not covered: a real site that sends a poisoned update with its own key (robust aggregation, attacks chapter), message
sizes and timing (visible), and an attacker who cuts the line for good (nothing on the link can prevent that).
"""
from __future__ import annotations

import argparse
import socket
import threading
import time
from pathlib import Path

import numpy as np

from fqml.pq.channel import open_model, sign_model
from fqml.pq.config import load_config
from fqml.pq.keys import TrustStore, generate_identity
from fqml.pq.link import DATA, HANDSHAKE, MAX_PENDING, LinkClosed, Listener, _recv_frame, _send_frame, connect
from fqml.pq.primitives import SecurityError
from fqml.pq.serialize import dumps_weights, loads_weights, pack, unpack

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ("none", "classical", "default", "cnsa2")
TO_SERVER, TO_SITE = "site->server", "server->site"
SEQ = 8                                                  # a sealed message starts with its 8-byte sequence number


REAL: dict = {}                                          # {r: weights}, filled by use_messages()
FORGED = 5                                               # the weights a forger puts in a stored model


def use_messages(path) -> str:
    """Attack the messages in `path` from now on; returns the ID of the run that sent them. Rounds 0-2 are the global
    models and 10-12 the updates, as in model(). The forger uses another model of the run."""
    with np.load(path) as z:
        run = str(z["run_id"])
        for r in range(3):
            for kind, at in (("global", r), ("update", 10 + r)):
                prefix = f"{kind}.{r}."
                REAL[at] = {n[len(prefix):]: z[n] for n in z.files if n.startswith(prefix)}
    REAL[FORGED] = REAL[11]
    values = [b"".join(v.tobytes() for v in w.values()) for at, w in REAL.items() if at != FORGED]
    if not all(values) or len(set(values)) != 6:
        raise SystemExit(f"{path}: needs six different models, so that a stale one is recognisable")
    return run


def model(r):
    """The global model of round r (10 + r: the site's update): distinct values per round, so a stale one is
    recognisable."""
    if REAL:
        return REAL[r]
    return {"theta": np.full((3, 8, 2), float(r + 1), np.float32), "bias": np.arange(8, dtype=np.float32) + r}


class Relay:
    """Man in the middle. `hook(direction, i, kind, body)` returns the frames to forward for the i-th frame of a
    direction, as [(kind, body), ...]; every original frame is kept in `seen`."""

    def __init__(self, target, hook=None):
        self.target, self.hook, self.seen = target, hook or (lambda d, i, k, b: [(k, b)]), []
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            a, _ = self.sock.accept()
        except OSError:
            return
        b = socket.create_connection(self.target)
        for src, dst, d in ((a, b, TO_SERVER), (b, a, TO_SITE)):
            threading.Thread(target=self._pump, args=(src, dst, d), daemon=True).start()

    def _pump(self, src, dst, direction):
        i = 0
        try:
            while True:
                kind, body = _recv_frame(src, 1 << 26)
                self.seen.append((direction, kind, body))
                for k, b in self.hook(direction, i, kind, body):
                    _send_frame(dst, k, b)
                i += 1
        except (OSError, SecurityError):
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def close(self):
        self.sock.close()


class World:
    """A server that trusts site-01 and site-02, and its honest site-01."""

    def __init__(self, name):
        self.name, self.cfg = name, load_config(name)
        c = self.cfg
        self.server = generate_identity("server", c) if c.encrypted else "server"
        self.site = generate_identity("site-01", c) if c.encrypted else "site-01"
        self.other = generate_identity("site-02", c) if c.encrypted else "site-02"
        self.server_pub = self.server.public_only() if c.encrypted else "server"
        self.trust = TrustStore([self.site, self.other]) if c.encrypted else None

    def session(self, hook=None, *, site=None, site_cfg=None, server=None, server_pub=None, rounds=3):
        """The server sends the models of rounds 0..rounds-1, the site answers each with an update. Returns what each
        side accepted and the error that stopped it."""
        out = {"site": [], "server": [], "site_error": None, "server_error": None, "peer": None}
        with Listener(self.cfg, server or self.server, self.trust, port=0, timeout=2, handshake_timeout=2) as lst:
            def serve():
                try:
                    with lst.accept() as link:
                        out["peer"] = link.peer
                        for r in range(rounds):
                            link.send_model(model(r), round=r, purpose="global")
                        for r in range(rounds):
                            out["server"].append(link.recv_model(round=r, purpose="update"))
                except (SecurityError, OSError) as e:
                    out["server_error"] = e
            t = threading.Thread(target=serve, daemon=True)
            t.start()
            relay = Relay(lst.address, hook)
            try:
                with connect(site_cfg or self.cfg, site or self.site, server_pub or self.server_pub, port=relay.port,
                             timeout=2) as link:
                    for r in range(rounds):
                        out["site"].append(link.recv_model(round=r, purpose="global"))
                    for r in range(rounds):
                        link.send_model(model(10 + r), round=r, purpose="update")
                    try:
                        link.recv()                          # until the server closes
                    except LinkClosed:
                        pass
            except (SecurityError, OSError) as e:
                out["site_error"] = e
            t.join(timeout=8)
            relay.close()
        out["seen"] = relay.seen
        return out


def reason(*errors):
    for e in errors:
        if isinstance(e, SecurityError):
            return f"{type(e).__name__}: {e}"
    return next((f"{type(e).__name__}: {e}" for e in errors if e is not None), "")


def verdict(succeeded, out):
    """('SUCCEEDS' | 'rejected' | 'no effect', why)."""
    if succeeded:
        return "SUCCEEDS", ""
    errors = [out["site_error"], out["server_error"]]
    if any(isinstance(e, SecurityError) for e in errors):
        return "rejected", reason(*errors)
    return "no effect", reason(*errors)


def same(msg, r):
    return all(np.array_equal(msg.weights[k], v) for k, v in model(r).items())


# ---- the attacks: each returns (verdict, reason) ------------------------------------------------------------------
def eavesdrop(w):
    out = w.session()
    if out["site_error"] or out["server_error"] or len(out["server"]) != 3:
        raise RuntimeError(f"the honest session failed: {reason(out['site_error'], out['server_error'])}")
    read = []                                                # the updates matter most: they come from a site's traffic
    for what, d, first in (("the global models", TO_SITE, 0), ("the site's updates", TO_SERVER, 10)):
        wire = b"".join(b for direction, _, b in out["seen"] if direction == d)
        if any(v.tobytes() in wire for r in range(3) for v in model(first + r).values()):
            read.append(what)
    if read:
        return "SUCCEEDS", f"read {' and '.join(read)}"
    return "rejected", "neither the global models nor the site's updates appear in the recorded bytes (AES-256-GCM)"


def flip(value):
    if isinstance(value, bytes):
        return bytes([value[0] ^ 1]) + value[1:]
    return value + 1 if isinstance(value, int) else "site-02" if value == "site-01" else value + "x"


def edit_handshake(w):
    """One session per field of every handshake message, with that field changed on the way."""
    fields, first = [], None

    def edit(direction, index, field):
        def hook(d, i, kind, body):
            if kind == HANDSHAKE and (d, i) == (direction, index):
                f = unpack(body)
                f[field] = flip(f[field])
                body = pack(f)
            return [(kind, body)]
        return hook
    honest = [(d, unpack(b)) for d, k, b in w.session()["seen"] if k == HANDSHAKE]
    counts = {TO_SERVER: 0, TO_SITE: 0}
    accepted = []
    for d, f in honest:
        i = counts[d]
        counts[d] += 1
        for name in sorted(set(f) - {"type"}):
            fields.append(f"{f['type']}.{name}")
            out = w.session(edit(d, i, name))
            v, why = verdict(len(out["server"]) == 3 and out["server_error"] is None, out)
            if v != "rejected":
                accepted.append(fields[-1])
            first = first or why
    if accepted:
        return "SUCCEEDS", f"accepted with a changed {', '.join(accepted)}"
    return "rejected", f"all {len(fields)} fields, e.g. {first}"


def own_keys(w):
    """The attacker answers the site itself, with keys it made: it holds no pinned identity."""
    fake = generate_identity("server", w.cfg) if w.cfg.encrypted else "server"
    out = w.session(server=fake)
    return verdict(len(out["site"]) == 3, out)


def impostor_site(w):
    fake = generate_identity("site-01", w.cfg) if w.cfg.encrypted else "site-01"
    out = w.session(site=fake)
    return verdict(len(out["server"]) == 3, out)


def unknown_site(w):
    fake = generate_identity("site-99", w.cfg) if w.cfg.encrypted else "site-99"
    out = w.session(site=fake)
    return verdict(len(out["server"]) == 3, out)


def downgrade(w):
    """The attacker makes a site load weaker settings, or rewrites the settings field so the two sides seem to agree."""
    weaker = {"cnsa2": "default", "default": "classical", "classical": "none"}.get(w.name)
    if weaker is None:
        return "not applicable", "there is nothing weaker"
    low = World(weaker)

    def hook(d, i, kind, body):
        if kind == HANDSHAKE and i == 0:
            f = unpack(body)
            f["settings"] = (w.cfg if d == TO_SERVER else low.cfg).fingerprint()
            body = pack(f)
        return [(kind, body)]
    outs = [w.session(h, site=low.site, site_cfg=low.cfg, server_pub=low.server_pub) for h in (None, hook)]
    bad = [o for o in outs if o["server"] or o["site"]]
    return verdict(bool(bad), (bad or outs)[0])


def _flip_weight_bit(direction):
    def hook(d, i, kind, body):
        if d == direction and kind == DATA:                  # the last bytes of `none`'s envelope are the weights
            body = body[:-2] + bytes([body[-2] ^ 0x40]) + body[-1:]
        return [(kind, body)]
    return hook


def tamper_weights(w):
    out = w.session(_flip_weight_bit(TO_SITE))
    return verdict(any(not same(m, r) for r, m in enumerate(out["site"])), out)


def tamper_update(w):
    out = w.session(_flip_weight_bit(TO_SERVER))
    return verdict(any(not same(m, 10 + r) for r, m in enumerate(out["server"])), out)


def _renumber(body, seq):
    return seq.to_bytes(SEQ, "big") + body[SEQ:]


def replay_old_round(w):
    """Round 2's model is replaced by round 0's, with the sequence number and (where it can) the round rewritten."""
    old = {}

    def hook(d, i, kind, body):
        if d == TO_SITE and kind == DATA:
            seq = int.from_bytes(body[:SEQ], "big")
            old.setdefault(0, body)
            if seq == 2:
                body = _renumber(old[0], 2)
                try:
                    f = unpack(body[SEQ:])
                    f["round"] = 2
                    body = body[:SEQ] + pack(f)
                except ValueError:                           # sealed: the attacker cannot open it
                    pass
        return [(kind, body)]
    out = w.session(hook)
    return verdict(len(out["site"]) == 3 and same(out["site"][2], 0), out)


def drop_and_renumber(w):
    """Update 0 is dropped and the later ones renumbered, so the server would average the wrong rounds."""
    def hook(d, i, kind, body):
        if d == TO_SERVER and kind == DATA:
            seq = int.from_bytes(body[:SEQ], "big")
            if seq == 0:
                return []
            body = _renumber(body, seq - 1)
            try:
                f = unpack(body[SEQ:])
                f["round"] -= 1
                body = body[:SEQ] + pack(f)
            except ValueError:
                pass
        return [(kind, body)]
    out = w.session(hook)
    return verdict(bool(out["server"]) and same(out["server"][0], 11), out)


def reflect(w):
    """The server gets its own global models back in place of the site's updates, relabelled where they can be. The
    sequence numbers and rounds already fit: both sides count from 0."""
    sent = []

    def hook(d, i, kind, body):
        if kind != DATA:
            return [(kind, body)]
        if d == TO_SITE:
            sent.append(body)
            return [(kind, body)]
        body = sent[int.from_bytes(body[:SEQ], "big")]       # the site answers only after it has all three models
        try:
            f = unpack(body[SEQ:])
            f.update(purpose="update", signer="site-01")
            body = body[:SEQ] + pack(f)
        except ValueError:                                   # sealed: the attacker cannot open it
            pass
        return [(kind, body)]
    out = w.session(hook)
    return verdict(bool(out["server"]) and same(out["server"][0], 0), out)


def replay_session(w):
    """Everything site-01 sent in an earlier session is sent again to a fresh server connection."""
    recorded = [(k, b) for d, k, b in w.session()["seen"] if d == TO_SERVER and k in (HANDSHAKE, DATA)]
    got, err = [], []
    with Listener(w.cfg, w.server, w.trust, port=0, timeout=2, handshake_timeout=2) as lst:
        def serve():
            try:
                with lst.accept() as link:
                    got.append(link.recv_model(round=0, purpose="update"))
            except (SecurityError, OSError) as e:
                err.append(e)
        t = threading.Thread(target=serve, daemon=True)
        t.start()
        with socket.create_connection(lst.address) as s:
            for k, b in recorded:
                try:
                    _send_frame(s, k, b)
                except OSError:
                    break
                time.sleep(0.02)
            t.join(timeout=6)
    return verdict(bool(got), {"site_error": None, "server_error": err[0] if err else None})


def forged_stored_model(w):
    """No link: a model file kept from training is changed, or an old round is presented as the final model."""
    env = sign_model(w.cfg, w.server, dumps_weights(model(0)), round=0, purpose="global")
    f = unpack(env)
    f.update(weights=dumps_weights(model(FORGED)), round=20, purpose="final")
    try:
        m = open_model(w.cfg, pack(f), w.server_pub, round=20, purpose="final")
    except SecurityError as e:
        return "rejected", reason(e)
    got = loads_weights(m.weights)
    return ("SUCCEEDS" if all(np.array_equal(got[k], v) for k, v in model(FORGED).items()) else "no effect"), ""


def silent_clients(w):
    """Eight connections that never speak, then an honest site."""
    with Listener(w.cfg, w.server, w.trust, port=0, timeout=5, handshake_timeout=3) as lst:
        idle = [socket.create_connection(lst.address) for _ in range(8)]
        time.sleep(0.1)
        done = {}

        def honest():
            done["link"] = connect(w.cfg, w.site, w.server_pub, port=lst.address[1], timeout=10)
        threading.Thread(target=honest, daemon=True).start()
        t0 = time.monotonic()
        links = lst.accept_sites(1, timeout=10)
        waited = time.monotonic() - t0
        for x in (*idle, *links.values()):
            x.close()
    if waited > 1:
        return "SUCCEEDS", f"the honest site waited {waited:.1f} s"
    return "no effect", "the honest site was linked at once"


R, S = "rejected", "SUCCEEDS"
# attack: (function, what the attacker does, expected under none / under the protected settings)
ATTACKS = {
    "read the weights": (eavesdrop, "records every byte between site and server", S, R),
    "edit the handshake": (edit_handshake, "changes one field at a time, in every handshake message", None, R),
    "impostor server": (own_keys, "answers the site with a server key of its own", S, R),
    "impostor site": (impostor_site, "connects as site-01 with a key of its own", S, R),
    "unknown site": (unknown_site, "connects as site-99", S, R),
    "downgrade": (downgrade, "pushes one side to weaker settings, and hides it from the other", "not applicable", R),
    "change the weights": (tamper_weights, "flips one bit of each global model", S, R),
    "change an update": (tamper_update, "flips one bit of each of the site's updates", S, R),
    "replay an old round": (replay_old_round, "sends round 0's model again as round 2", S, R),
    "drop and renumber": (drop_and_renumber, "drops an update and renumbers the rest", S, R),
    "reflect": (reflect, "sends the server its own models back as the site's updates", S, R),
    "replay a whole session": (replay_session, "resends everything a site sent before", S, R),
    "forge a stored model": (forged_stored_model, "changes the weights, round and purpose of a saved model", S, R),
    "silent clients": (silent_clients, "opens 8 connections and says nothing", "no effect", "no effect"),
}


def run_all(settings=SETTINGS, log=print) -> dict:
    results, wrong = [], []
    for name in settings:
        w = World(name)
        for attack, (fn, what, expect_none, expect) in ATTACKS.items():
            v, why = fn(w)
            want = expect_none if name == "none" else expect
            if want is not None and v != want:
                wrong.append(f"{name} / {attack}: {v} ({why}), expected {want}")
            results.append({"settings": name, "attack": attack, "attacker": what, "outcome": v, "reason": why,
                            "expected": want})
            log(f"{name:10s} {attack:24s} {v:14s} {why[:120]}")
    return {"results": results, "unexpected": wrong}


def to_markdown(res, settings=SETTINGS, run=None) -> str:
    by = {(r["settings"], r["attack"]): r for r in res["results"]}
    lines = ["# E7: attacks on the link\n", "Generated by `python -m experiments.e7_link_attacks`. Do not edit: re-run "
             "it. A TCP relay between a site and the server is the attacker. `SUCCEEDS` under `none` shows that the "
             "attack is real.\n",
             f"The session carries the global models and the updates of site-01 from the first three rounds of "
             f"`{run}`.\n" if run else "The session carries made-up models.\n",
             "| Attack | What the attacker does | " + " | ".join(f"`{s}`" for s in settings) + " |",
             "|" + "---|" * (2 + len(settings))]
    for a, (_, what, *_rest) in ATTACKS.items():
        cells = [f"**{o}**" if (o := by[s, a]["outcome"]) == S else o for s in settings]
        lines.append(f"| {a} | {what} | " + " | ".join(cells) + " |")
    if "default" in settings:
        lines += ["\n## Why each one is rejected (`default`)\n", "| Attack | Reason given |", "|---|---|"]
        lines += [f"| {a} | {by['default', a]['reason']} |" for a in ATTACKS]
    lines.append("\n`none` still numbers its messages and checks rounds, but nothing protects those numbers, so the "
                 "attacker rewrites them.\n\n`classical` stops all of these too: this attacker has no quantum "
                 "computer. "
                 "The difference is what a recording made today is worth later: a quantum computer could recover "
                 "`classical`'s X25519 keys from it and read the weights, which ML-KEM is there to prevent. That "
                 "cannot be tested here; it rests on FIPS 203.\n\nThe silent clients are 8 on purpose: `accept_sites` "
                 f"handles {MAX_PENDING} unfinished handshakes at once and drops what comes on top, so {MAX_PENDING} or "
                 "more silent connections can still keep an honest site out.\n\nNot covered here: a real site that sends a "
                 "poisoned update with its own key, message sizes and timing, and cutting the line.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    from fqml.exp.results import environment, now, write_json
    ap = argparse.ArgumentParser(prog="python -m experiments.e7_link_attacks", description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "results/e7"))
    ap.add_argument("--messages", default=None, metavar="NPZ", help="attack the messages of a federated run")
    a = ap.parse_args(argv)
    run = use_messages(a.messages) if a.messages else None
    res = run_all()
    write_json(Path(a.out) / "attacks.json", {"format": "fqml-e7-attacks/1", "messages_of": run, **res,
                                              "environment": environment(device="cpu", threads=1), "finished": now()})
    (Path(a.out) / "attacks.md").write_text(to_markdown(res, run=run))
    if res["unexpected"]:
        raise SystemExit("unexpected outcomes:\n" + "\n".join(res["unexpected"]))
    print(f"every outcome as expected -> {Path(a.out) / 'attacks.md'}")


if __name__ == "__main__":
    main()
