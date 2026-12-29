"""E7: our channel against TLS 1.3, the standard secure channel, in classical and post-quantum form. Owner: Sheghaf.
Reviewer: Kareem.

    python -m experiments.e7_tls_compare                    # -> results/e7/tls_compare.{json,md,png}

The question is "why not use normal TLS?". Both channels do the same job here: server and site prove who they are,
agree on fresh keys, and encrypt with AES-256-GCM. Each of the LEVELS uses the same key exchange and the same
signatures on both sides, so what differs is the protocol, not the cryptography.

TLS is Python's own `ssl` module on OpenSSL 3.5 or newer, which has ML-KEM and ML-DSA built in. It is set up to be as
close to our channel as it can be, and as small: TLS 1.3 only, one key-exchange group, one signature algorithm, both
sides authenticated, no session tickets. Two ways to trust the other side:
  pinned  each side already has the other's self-signed certificate (our channel's trust model);
  ca      each side trusts a private root; the other sends its certificate and the intermediate one (usual practice).

Bytes: everything both sides send until both have finished the handshake, without TCP/IP headers. They do not depend on
the machine. A certificate can vary by a few bytes with its random serial number, so every repeat makes new ones.
Certificate compression (RFC 8879) is switched off: only some builds of OpenSSL have it (the project image's does), so
the bytes would depend on the build. What zlib would save is calculated and reported.
Times: a server process and a client process per system on loopback TCP. One repeat is one new connection, from opening
it to the first byte from the server, which the server sends only once it has checked the client. The systems take turns
in a new random order each repeat. OpenSSL is compiled C; our handshake is Python that calls liboqs and OpenSSL.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import ssl
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from datetime import datetime, timedelta
from pathlib import Path

from fqml.pq import primitives as P
from fqml.pq.channel import ClientHandshake, ServerHandshake, sign_model
from fqml.pq.config import load_config
from fqml.pq.keys import TrustStore, generate_identity, save_identity
from fqml.pq.link import FRAME_HEADER, Listener, connect, demo_weights, load_server, load_site
from fqml.pq.serialize import dumps_weights

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "fqml-e7-tls-compare/1"
SERVER, SITE = "server", "site-01"
# level: (our settings file, TLS group, TLS signature algorithm, the group's number on the wire)
LEVELS = {"classical": ("classical", "X25519", "ed25519", 0x001D),
          "post-quantum": ("default", "X25519MLKEM768", "mldsa65", 0x11EC),
          "post-quantum, higher": ("cnsa2", "MLKEM1024", "mldsa87", 0x0202)}
TRUST = ("pinned", "ca")
SYSTEMS = [("none", None)] + [(level, kind) for level in LEVELS for kind in ("ours", *TRUST)]
LABEL = {"ours": "our channel", "pinned": "TLS 1.3, pinned certificates", "ca": "TLS 1.3, private CA"}


# ---- certificates and TLS settings ------------------------------------------------------------------------------
def _private_key(alg):
    from cryptography.hazmat.primitives.asymmetric import ed25519, mldsa
    return {"ed25519": ed25519.Ed25519PrivateKey, "mldsa65": mldsa.MLDSA65PrivateKey,
            "mldsa87": mldsa.MLDSA87PrivateKey}[alg].generate()


def _certificate(name, key, issuer=None, issuer_key=None, ca=False):
    """The smallest certificate that TLS accepts here: names, dates, key, and the one or two extensions needed."""
    from cryptography import x509
    from cryptography.x509.oid import NameOID
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    start = datetime(2026, 1, 1)
    b = (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer.subject if issuer else subject)
         .public_key(key.public_key()).serial_number(x509.random_serial_number())
         .not_valid_before(start).not_valid_after(start + timedelta(days=3650)))
    b = b.add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True) if ca else \
        b.add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
    return b.sign(issuer_key or key, None)


def make_tls_files(folder, level, trust) -> dict:
    """Keys, certificates and the OpenSSL settings of one system. Returns the DER sizes of what each side sends."""
    from cryptography.hazmat.primitives import serialization as S
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _, group, alg, _ = LEVELS[level]
    (folder / "openssl.cnf").write_text(
        "openssl_conf = d\n[d]\nssl_conf = s\n[s]\nsystem_default = x\n[x]\n"
        f"Groups = {group}\nSignatureAlgorithms = {alg}\nClientSignatureAlgorithms = {alg}\n"
        "Options = -TxCertificateCompression,-RxCertificateCompression\n")

    def pem(cert):
        return cert.public_bytes(S.Encoding.PEM)

    def der(cert):
        return cert.public_bytes(S.Encoding.DER)
    if trust == "ca":
        root_key, mid_key = _private_key(alg), _private_key(alg)
        root = _certificate("root", root_key, ca=True)
        mid = _certificate("intermediate", mid_key, root, root_key, ca=True)
    sent = spki = zipped = 0
    for name in (SERVER, SITE):
        key = _private_key(alg)
        cert = _certificate(name, key, mid, mid_key) if trust == "ca" else _certificate(name, key)
        chain = [cert, mid] if trust == "ca" else [cert]
        (folder / f"{name}.pem").write_bytes(
            key.private_bytes(S.Encoding.PEM, S.PrivateFormat.PKCS8, S.NoEncryption()) + b"".join(map(pem, chain)))
        (folder / f"{name}.trust").write_bytes(pem(root if trust == "ca" else cert))       # what the OTHER side loads
        ders = b"".join(map(der, chain))
        sent += len(ders)
        zipped += min(len(ders), len(zlib.compress(ders, 9)))
        spki += len(key.public_key().public_bytes(S.Encoding.DER, S.PublicFormat.SubjectPublicKeyInfo))
    return {"certificates": sent, "public_keys": spki, "compression_saves": sent - zipped}


def tls_context(folder, role) -> ssl.SSLContext:
    """Needs OPENSSL_CONF to point at the folder's openssl.cnf before the process starts (Python has no call for it)."""
    folder, server = Path(folder), role == "server"
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(folder / f"{SERVER if server else SITE}.pem")
    ctx.load_verify_locations(folder / f"{SITE if server else SERVER}.trust")
    if server:
        ctx.num_tickets = 0
    return ctx


def tls_ready() -> str | None:
    """None if this Python can do post-quantum TLS, else why not."""
    if ssl.OPENSSL_VERSION_INFO < (3, 5):
        return f"post-quantum TLS needs OpenSSL 3.5 or newer; this Python has {ssl.OPENSSL_VERSION}"
    return None


# ---- bytes: both sides in one process, over memory ----------------------------------------------------------------
def group_of(server_flight: bytes) -> int:
    """The key-exchange group the server chose, read from its ServerHello (sent in the clear)."""
    body = server_flight[5 + 4:]                                         # record header, handshake header
    at = 2 + 32 + 1 + body[34] + 2 + 1                                   # version, random, session id, cipher, zero
    end = at + 2 + int.from_bytes(body[at:at + 2], "big")
    at += 2
    while at < end:
        kind, n = int.from_bytes(body[at:at + 2], "big"), int.from_bytes(body[at + 2:at + 4], "big")
        if kind == 51:                                                   # key_share
            return int.from_bytes(body[at + 4:at + 6], "big")
        at += 4 + n
    raise ValueError("no key_share in the ServerHello")


class TLSPair:
    """A TLS client and server joined by memory; `flights` holds what was sent, in order."""

    def __init__(self, folder):
        self.wires = {r: (ssl.MemoryBIO(), ssl.MemoryBIO()) for r in ("client", "server")}      # (in, out)
        self.client = tls_context(folder, "client").wrap_bio(*self.wires["client"], server_hostname=SERVER)
        self.server = tls_context(folder, "server").wrap_bio(*self.wires["server"], server_side=True)
        self.flights = []

    def _move(self, sender):
        data = self.wires[sender][1].read()
        if data:
            self.wires["server" if sender == "client" else "client"][0].write(data)
            self.flights.append((sender, data))
        return len(data)

    def handshake(self):
        done, turns = set(), 0
        while len(done) < 2:
            for role in ("client", "server"):
                if role not in done:
                    try:
                        getattr(self, role).do_handshake()
                        done.add(role)
                    except ssl.SSLWantReadError:
                        pass
                self._move(role)
            turns += 1
            if turns > 10:
                raise RuntimeError("the TLS handshake does not finish")
        return self

    def send(self, sender, payload):
        getattr(self, sender).write(payload)
        n = self._move(sender)
        other, got = getattr(self, "server" if sender == "client" else "client"), b""
        while len(got) < len(payload):
            got += other.read(1 << 20)
        assert got == payload
        return n


def tls_bytes(folder) -> dict:
    """Run in a process of its own (`bytes`): one handshake, and one message of each size in both directions."""
    folder = Path(folder)
    job = json.loads((folder / "job.json").read_text())
    pair = TLSPair(folder).handshake()
    sent = {r: sum(len(d) for who, d in pair.flights if who == r) for r in ("client", "server")}
    group = group_of(next(d for who, d in pair.flights if who == "server"))
    return {"client": sent["client"], "server": sent["server"], "group": group, "cipher": pair.client.cipher()[0],
            "version": pair.client.version(),
            "messages": {n: pair.send("server", bytes(size)) for n, size in job["messages"].items()}}


def our_bytes(level, messages) -> dict:
    cfg = load_config(LEVELS[level][0] if level != "none" else "none")
    if cfg.encrypted:
        me, site = generate_identity(SERVER, cfg), generate_identity(SITE, cfg)
        c, s = ClientHandshake(cfg, site, me.public_only()), ServerHandshake(cfg, me, TrustStore([site]))
    else:
        c, s = ClientHandshake(cfg, SITE, SERVER), ServerHandshake(cfg, SERVER, None)
    hello = c.hello()
    reply = s.respond(hello)
    finish, _ = c.finish(reply)
    session = s.complete(finish)
    return {"client": len(hello) + len(finish) + 2 * FRAME_HEADER, "server": len(reply) + FRAME_HEADER,
            "messages": {n: len(session.seal(bytes(size))) + FRAME_HEADER for n, size in messages.items()}}


def parts(level, kind, total, files) -> dict:
    """Where the handshake's bytes go. The first three are sizes fixed by the standards (or read from the certificates);
    `other` is the rest: names, nonces, extensions, framing, confirmations."""
    if level == "none":
        return {"key exchange": 0, "signatures": 0, "certificates": 0, "other": total}
    cfg = load_config(LEVELS[level][0])
    kex = (64 if cfg.uses_x25519 else 0)
    if cfg.uses_kem:
        z = P.kem_sizes(cfg.kem)
        kex += z["public_key"] + z["ciphertext"]
    sig = 2 * P.sig_sizes(cfg.sig_alg)["signature"]
    cert = files["certificates"] if kind != "ours" else 0
    return {"key exchange": kex, "signatures": sig, "certificates": cert, "other": total - kex - sig - cert}


# ---- times: a server and a client process per system ----------------------------------------------------------------
def _serve(level, kind, folder):
    """Accepts one connection after another; each gets one byte once the client is checked."""
    if kind in TRUST:
        ctx = tls_context(folder, "server")
        lst = socket.create_server(("127.0.0.1", 0))
        _say(lst.getsockname()[1])
        while True:
            conn, _ = lst.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with ctx.wrap_socket(conn, server_side=True) as s:
                s.sendall(b"x")
                s.recv(1)
    cfg = load_config(LEVELS[level][0] if level != "none" else "none")
    me, trust = load_server(cfg, folder)
    with Listener(cfg, me, trust, port=0) as lst:
        _say(lst.address[1])
        while True:
            with lst.accept() as link:
                link.send(b"x")
                try:
                    link.recv()
                except ConnectionError:
                    pass


def _client(level, kind, folder, port):
    """One connection per line read on stdin; prints seconds until the server's first byte, and this side's CPU."""
    ctx = tls_context(folder, "client") if kind in TRUST else None
    cfg = None if ctx else load_config(LEVELS[level][0] if level != "none" else "none")
    me, server = (None, None) if ctx else load_site(cfg, folder, SITE)
    _say("ready")
    for _ in sys.stdin:
        cpu, t = time.process_time(), time.perf_counter()
        if ctx:
            sock = socket.create_connection(("127.0.0.1", port))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            end = ctx.wrap_socket(sock, server_hostname=SERVER)
        else:
            end = connect(cfg, me, server, port=port)
        got = end.recv(1) if ctx else end.recv()
        seconds, cpu = time.perf_counter() - t, time.process_time() - cpu
        assert got == b"x"
        end.close()
        _say([seconds, cpu])


def _role(role, level, kind, folder, *extra, **popen):
    env = {**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
    if kind in TRUST:
        env["OPENSSL_CONF"] = str(Path(folder).resolve() / "openssl.cnf")
    return subprocess.Popen([sys.executable, "-m", "experiments.e7_tls_compare", "--role", role, "--level", level,
                             "--kind", str(kind), "--folder", str(folder), *extra], cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, **popen)


def _say(value):
    print("@" + json.dumps(value), flush=True)


def _hear(p, what):
    """The next value a child process said. Libraries may print lines of their own: those have no @."""
    for line in p.stdout:
        if line.startswith("@"):
            return json.loads(line[1:])
    raise RuntimeError(f"the {what} stopped (exit code {p.wait()}); its error is printed above")


def measure_times(folders, repeats, warmup, seed=0) -> dict:
    procs, clients, out = [], {}, {s: [] for s in folders}
    try:
        for (level, kind), folder in folders.items():
            srv = _role("serve", level, kind, folder)
            procs.append(srv)
            port = str(_hear(srv, f"server of {level} / {kind}"))
            c = _role("client", level, kind, folder, "--port", port, stdin=subprocess.PIPE)
            procs.append(c)
            _hear(c, f"client of {level} / {kind}")
            clients[level, kind] = c
        rng = random.Random(seed)
        for r in range(warmup + repeats):
            for s in rng.sample(list(folders), len(folders)):
                clients[s].stdin.write("go\n")
                clients[s].stdin.flush()
                got = _hear(clients[s], f"client of {s[0]} / {s[1]}")
                if r >= warmup:
                    out[s].append(got)
    finally:
        for p in procs:
            p.kill()
            p.wait()
    return out


# ---- the experiment ----
def message_sizes() -> dict:
    """One model message of the smallest and of the largest tuned model, bare and signed with ML-DSA-65."""
    import torch
    from fqml.models.classical import build
    torch.manual_seed(0)
    big = {n: p.detach().numpy() for n, p in build("mlp_p3000", n_in=8, n_classes=8, seed=0).named_parameters()}
    out, signer = {}, generate_identity(SERVER, load_config("default"))
    for name, w in (("vqc", demo_weights()), ("mlp_p3000", big)):
        enc = dumps_weights(w)
        out[f"{name}, not signed"] = len(sign_model(load_config("none"), SERVER, enc, round=0, purpose="global"))
        out[f"{name}, signed"] = len(sign_model(load_config("default"), signer, enc, round=0, purpose="global"))
    return out


def spread(values) -> dict:
    q = statistics.quantiles(values, n=4)
    return {"median": statistics.median(values), "q1": q[0], "q3": q[2], "min": min(values), "max": max(values)}


def run(out=ROOT / "results/e7", repeats=30, warmup=5, systems=None, log=print) -> dict:
    from fqml.exp.results import environment, now, write_json
    if (why := tls_ready()):
        raise SystemExit(why)
    systems = [tuple(s) for s in (systems or SYSTEMS)]
    sizes, results, folders = message_sizes(), [], {}
    with tempfile.TemporaryDirectory(prefix="e7-tls-") as tmp:
        for level, kind in systems:
            folder, seen, files = Path(tmp) / f"{level}-{kind}".replace(" ", ""), [], None
            for _ in range(repeats if kind in TRUST else 1):           # ours: no field of varying length
                if kind in TRUST:
                    files = make_tls_files(folder, level, kind)
                    (folder / "job.json").write_text(json.dumps({"messages": sizes}))
                    p = _role("bytes", level, kind, folder)
                    b = _hear(p, f"byte count of {level} / {kind}")
                    p.wait()
                    if b["group"] != LEVELS[level][3] or b["version"] != "TLSv1.3" or "AES_256_GCM" not in b["cipher"]:
                        raise RuntimeError(f"{level} / {kind}: TLS chose something else: {b}")
                else:
                    b = our_bytes(level, sizes)
                total = b["client"] + b["server"]
                seen.append({**b, "total": total, "parts": parts(level, kind, total, files),
                             "raw_public_keys": total - files["certificates"] + files["public_keys"]
                             if kind == "pinned" else None,
                             "compression_saves": files["compression_saves"] if files else None})
            if kind not in TRUST:
                cfg = load_config(LEVELS[level][0] if level != "none" else "none")
                folder.mkdir()
                if cfg.encrypted:
                    for n in (SERVER, SITE):
                        save_identity(generate_identity(n, cfg), folder)
            folders[level, kind] = folder
            seen.sort(key=lambda b: b["total"])
            results.append({"level": level, "system": kind, "bytes": seen[len(seen) // 2],
                            "bytes_min": seen[0]["total"], "bytes_max": seen[-1]["total"]})
            log(f"{level:22s} {LABEL.get(kind, 'no protection'):30s} {seen[len(seen) // 2]['total']:>7,} B")
        log(f"timing: {repeats} repeats after {warmup} to warm up")
        times = measure_times(folders, repeats, warmup)
    for r in results:
        got = times[r["level"], r["system"]]
        r["seconds"], r["client_cpu_seconds"] = spread([g[0] for g in got]), spread([g[1] for g in got])
        r["raw_seconds"] = [g[0] for g in got]
        log(f"{r['level']:22s} {LABEL.get(r['system'], 'no protection'):30s} {r['seconds']['median'] * 1e3:7.2f} ms")
    res = {"format": FORMAT, "status": "done", "repeats": repeats, "warmup": warmup, "message_payloads": sizes,
           "results": results, "openssl_tls": ssl.OPENSSL_VERSION, "environment": environment(device="cpu", threads=1),
           "finished": now()}
    out = Path(out)
    write_json(out / "tls_compare.json", res)
    chart(res, out / "tls_compare.png")
    (out / "tls_compare.md").write_text(to_markdown(res))
    log(f"-> {out / 'tls_compare.md'}")
    return res


def chart(res, path):
    """Where each handshake's bytes go: one stacked bar per channel, grouped by level."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"key exchange": ("#1f5fa8", ""), "signatures": ("#7fb2e5", "///"), "certificates": ("#e07b39", ""),
             "other": ("#b8b8b8", "")}
    names = {"key exchange": "key exchange", "signatures": "two signatures", "certificates": "certificates",
             "other": "everything else"}
    with plt.rc_context({"font.size": 9, "hatch.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(7.2, 4.0), layout="constrained")
        y, ticks, labels = 0.0, [], []
        for level in dict.fromkeys(r["level"] for r in res["results"] if r["level"] != "none"):
            rows = [r for r in res["results"] if r["level"] == level]
            for i, r in enumerate(rows):
                left = 0
                for part, n in r["bytes"]["parts"].items():
                    color, hatch = style[part]
                    ax.barh(y, n / 1000, left=left / 1000, height=0.72, color=color, hatch=hatch, edgecolor="white",
                            lw=0.6, label=names[part] if not ticks else None)
                    left += n
                ax.text(left / 1000 + 0.4, y, f"{left / 1000:.1f}", va="center", fontsize=8)
                ticks.append(y)
                labels.append(LABEL[r["system"]])
                y += 1
            ax.text(-0.01, y - len(rows) - 0.72, level, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontweight="bold")
            y += 1.1
        ax.set_yticks(ticks, labels)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.08)
        ax.set_xlabel("handshake, both directions (kB)")
        ax.set_title("Certificates account for most of what TLS adds to the handshake", loc="left", fontsize=10)
        fig.legend(loc="outside lower center", ncols=4, frameon=False, fontsize=8)
        fig.savefig(path, dpi=200)
        plt.close(fig)


def to_markdown(res) -> str:
    by = {(r["level"], r["system"]): r for r in res["results"]}
    git, env = res["environment"].get("git") or {}, res["environment"]

    def ms(s):
        return f"{s['median'] * 1e3:.2f} ({s['q1'] * 1e3:.2f} to {s['q3'] * 1e3:.2f})"
    total = {k: r["bytes"]["total"] for k, r in by.items()}
    levels = [lv for lv in LEVELS if (lv, "ours") in by and (lv, "pinned") in by]
    lines = ["# E7: our channel against TLS 1.3\n",
             "Generated by `python -m experiments.e7_tls_compare`. Do not edit: re-run it.\n",
             "Each pair uses the same key exchange and the same signatures, with both sides authenticated and "
             f"AES-256-GCM for the messages. TLS is {res['openssl_tls']} through Python's `ssl`.\n",
             "## 1. The handshake\n",
             "| Level | Channel | Bytes | Against ours | Time in ms, median (quartiles) |", "|---|---|---|---|---|"]
    for (level, kind), r in by.items():
        ratio = f"{total[level, kind] / total[level, 'ours']:.2f}×" if kind in TRUST and level in levels else ""
        lines.append(f"| {level} | {LABEL.get(kind, 'no protection')} | {total[level, kind]:,} | {ratio} | "
                     f"{ms(r['seconds'])} |")
    vary = max(r["bytes_max"] - r["bytes_min"] for r in res["results"])
    lines += [f"\nTimes: {res['repeats']} new connections each, after {res['warmup']} to warm up, on "
              f"`{env['machine']}` over loopback, from opening the connection to the server's first "
              "byte. Bytes: the median of as many "
              f"TLS handshakes, each with new certificates; they differ by at most {vary} bytes.\n",
              "## 2. Where the bytes go\n",
              "| Level | Channel | Key exchange | Two signatures | Certificates | Other |", "|---|---|---|---|---|---|"]
    for (level, kind), r in by.items():
        if level != "none":
            lines.append(f"| {level} | {LABEL[kind]} | "
                         + " | ".join(f"{n:,}" for n in r["bytes"]["parts"].values()) + " |")
    lines.append("\n![where the handshake's bytes go](tls_compare.png)\n")
    certs = {lv: by[lv, "pinned"]["bytes"]["parts"]["certificates"] for lv in levels}
    share = ", ".join(f"{certs[lv] / (total[lv, 'pinned'] - total[lv, 'ours']):.0%} ({lv})" for lv in levels)
    raw = ", ".join(f"{(n := by[lv, 'pinned']['bytes']['raw_public_keys']):,} bytes, {n / total[lv, 'ours']:.2f}× ours "
                    f"({lv})" for lv in levels)
    lines.append(f"With pinned certificates, the certificates are {share} of what TLS adds. A TLS side sends its "
                 "public key in a signed certificate in every handshake; our sides have pinned each other's keys and "
                 "send none. TLS can also send bare public keys (RFC 7250), which Python's `ssl` cannot switch on. "
                 f"**Calculated from the sizes above, not run:** {raw}.\n")
    zipped = ", ".join(f"{by[lv, k]['bytes']['compression_saves']:,} ({lv}, {LABEL[k].split(', ')[1]})"
                       for lv, k in by if k in TRUST)
    lines.append("Certificate compression (RFC 8879) is off, because only some builds of OpenSSL have it. It would not "
                 "change the picture, since keys and signatures do not compress. Bytes that zlib would save, "
                 f"calculated: {zipped}.\n")
    kinds = [k for k in ("ours", "pinned") if any(x == k for _, x in by)]
    lines += ["## 3. After the handshake: one model message\n",
              "| Message | Its own bytes | " + " | ".join(LABEL[k].split(",")[0] for k in kinds) + " |",
              "|" + "---|" * (2 + len(kinds))]
    for name, size in res["message_payloads"].items():
        cells = []
        for k in kinds:
            seen = {r["bytes"]["messages"][name] for (_, x), r in by.items() if x == k}
            cells.append(" or ".join(f"{n:,}" for n in sorted(seen)))
        lines.append(f"| {name} | {size:,} | " + " | ".join(cells) + " |")
    lines.append("\nThe same at every level, because all of them encrypt with AES-256-GCM. Ours counts the message's "
                 "length and number; over TLS the program still has to send the length itself, about 4 bytes. The "
                 "large part is the ML-DSA-65 signature on the model. TLS has nothing like it: it protects the "
                 "connection, not the model, so a model stored after a TLS session cannot be checked later "
                 "unless it is signed as well.\n\n"
                 "## How to read this\n\n"
                 "- **Our handshake is smaller because of what it assumes, not because of better cryptography.** Every "
                 "site's key has to be exchanged by hand beforehand. That fits a few known sites, not the open "
                 "internet.\n"
                 "- **The handshake's bytes matter once per connection,** and a site makes one connection per training "
                 "run.\n"
                 "- **The times are not a contest between protocols.** OpenSSL's TLS is compiled C, our handshake is "
                 "Python around compiled libraries, and both ran on one machine without a network.\n"
                 "- **TLS has what ours lacks:** years of public analysis, many independent implementations, and "
                 "certificates that expire and can be replaced. For a product, post-quantum TLS 1.3 with signed models "
                 "on top would be the first thing to consider.\n\n"
                 f"Commit `{git.get('commit')}`{' with uncommitted changes' if git.get('dirty') else ''}, "
                 f"{res['finished']}. A trial run before the Gate 1 sign-off: internal, not reported.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m experiments.e7_tls_compare", description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(ROOT / "results/e7"))
    ap.add_argument("--repeats", type=int, default=30)
    for hidden in ("--role", "--level", "--kind", "--folder", "--port"):                         # processes of `run`
        ap.add_argument(hidden, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.role == "bytes":
        _say(tls_bytes(a.folder))
    elif a.role == "serve":
        _serve(a.level, a.kind, a.folder)
    elif a.role == "client":
        _client(a.level, a.kind, a.folder, int(a.port))
    else:
        run(a.out, a.repeats)


if __name__ == "__main__":
    main()
