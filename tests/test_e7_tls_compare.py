"""E7: our channel against TLS 1.3. The TLS side must really be what the table says it is."""
import json
import socket
import threading

import pytest

pytest.importorskip("torch")

from experiments import e7_tls_compare as t  # noqa: E402

try:
    import oqs  # noqa: F401
    PQ = True
except Exception:
    PQ = False
WHY = t.tls_ready()
needs_tls = pytest.mark.skipif(WHY is not None, reason=str(WHY))
needs_pq = pytest.mark.skipif(not PQ, reason="liboqs is not installed")
SIZES = {"small": 100, "large": 40_000}


def tls(folder, level, trust="pinned"):
    files = t.make_tls_files(folder, level, trust)
    (folder / "job.json").write_text(json.dumps({"messages": SIZES}))
    p = t._role("bytes", level, trust, folder)
    b = t._hear(p, "byte count")
    p.wait()
    return b, files


@needs_tls
@pytest.mark.parametrize("level", list(t.LEVELS))
def test_tls_uses_the_group_and_signatures_of_its_level(tmp_path, level):
    b, files = tls(tmp_path, level)
    assert b["group"] == t.LEVELS[level][3] and b["version"] == "TLSv1.3" and "AES_256_GCM" in b["cipher"]
    assert b["messages"]["small"] == 100 + 22                              # one TLS record: 5 + 1 + 16
    if level != "classical" and not PQ:
        return
    p = t.parts(level, "pinned", b["client"] + b["server"], files)
    assert sum(p.values()) == b["client"] + b["server"]
    assert 300 < p["other"] < 1000                                         # so the named parts really were sent
    if level == "post-quantum":                                            # FIPS 203 and 204
        assert p["key exchange"] == 1184 + 1088 + 2 * 32 and p["signatures"] == 2 * 3309


@needs_tls
def test_a_private_ca_sends_two_certificates_and_still_works(tmp_path):
    one, two = tls(tmp_path / "a", "classical"), tls(tmp_path / "b", "classical", "ca")
    assert two[1]["certificates"] > 1.5 * one[1]["certificates"]
    grew = sum(two[0][r] - one[0][r] for r in ("client", "server"))
    # each certificate has 5 bytes of its own around it; compressed ones (the image's OpenSSL can) would fall short
    assert 0 <= grew - (two[1]["certificates"] - one[1]["certificates"]) < 20
    assert 0 <= two[1]["compression_saves"] < two[1]["certificates"] / 2


@needs_tls
@pytest.mark.parametrize("wrong", [t.SERVER, t.SITE])
def test_tls_refuses_a_certificate_that_is_not_the_pinned_one(tmp_path, wrong):
    """Both sides are checked, so the comparison is with mutual TLS."""
    t.make_tls_files(tmp_path / "a", "classical", "pinned")
    t.make_tls_files(tmp_path / "b", "classical", "pinned")
    (tmp_path / "a" / f"{wrong}.pem").write_bytes((tmp_path / "b" / f"{wrong}.pem").read_bytes())
    with pytest.raises(t.ssl.SSLError):
        t.TLSPair(tmp_path / "a").handshake()


@needs_tls
def test_the_bytes_counted_in_memory_are_the_bytes_on_tcp(tmp_path):
    t.make_tls_files(tmp_path, "classical", "pinned")
    pair = t.TLSPair(tmp_path).handshake()
    want = {r: sum(len(d) for who, d in pair.flights if who == r) for r in ("client", "server")}
    got, lst, relay = {"client": 0, "server": 0}, *(socket.create_server(("127.0.0.1", 0)) for _ in range(2))
    ready = threading.Barrier(2)

    def serve():
        conn, _ = lst.accept()
        with t.tls_context(tmp_path, "server").wrap_socket(conn, server_side=True):
            ready.wait(5)
            ready.wait(5)

    def pump(src, dst, who):
        while data := src.recv(65536):
            got[who] += len(data)
            dst.sendall(data)

    def middle():
        a, _ = relay.accept()
        b = socket.create_connection(lst.getsockname())
        threading.Thread(target=pump, args=(a, b, "client"), daemon=True).start()
        pump(b, a, "server")
    for f in (serve, middle):
        threading.Thread(target=f, daemon=True).start()
    with t.tls_context(tmp_path, "client").wrap_socket(socket.create_connection(relay.getsockname()),
                                                       server_hostname=t.SERVER):
        ready.wait(5)                                                      # both sides have finished
        assert all(abs(got[r] - want[r]) <= 4 for r in want), (got, want)
        ready.wait(5)


@pytest.mark.parametrize("level", ["none", "classical"] + (["post-quantum"] if PQ else []))
def test_our_bytes_are_those_of_a_real_connection(level):
    from fqml.pq.keys import TrustStore, generate_identity
    from fqml.pq.link import Listener, connect
    cfg = t.load_config(t.LEVELS[level][0] if level != "none" else "none")
    me, site = (generate_identity(n, cfg) if cfg.encrypted else n for n in (t.SERVER, t.SITE))
    with Listener(cfg, me, TrustStore([site]) if cfg.encrypted else None, port=0, timeout=10) as lst:
        links = {}
        th = threading.Thread(target=lambda: links.update(lst.accept_sites(1, timeout=10)))
        th.start()
        link = connect(cfg, site, me.public_only() if cfg.encrypted else me, port=lst.address[1], timeout=10)
        th.join()
        b = t.our_bytes(level, SIZES)
        assert (link.stats.handshake_bytes_sent, link.stats.handshake_bytes_received) == (b["client"], b["server"])
        link.send(bytes(100))
        assert link.stats.bytes_sent == b["messages"]["small"]
        links[t.SITE].close()
        link.close()


@needs_tls
@needs_pq
def test_a_short_run_writes_the_report(tmp_path):
    systems = [("none", None), ("classical", "ours"), ("classical", "pinned"), ("post-quantum", "ours"),
               ("post-quantum", "pinned")]
    res = t.run(tmp_path, repeats=3, warmup=1, systems=systems, log=lambda m: None)
    by = {(r["level"], r["system"]): r for r in res["results"]}
    assert all(len(r["raw_seconds"]) == 3 and r["seconds"]["min"] > 0 for r in by.values())
    assert by["post-quantum", "ours"]["bytes"]["total"] == 9439              # results/e7/E7_tables.md
    assert by["post-quantum", "pinned"]["bytes"]["total"] > 2 * 9439
    text = (tmp_path / "tls_compare.md").read_text()
    assert "| post-quantum | our channel | 9,439 |" in text and "Calculated" in text
    assert (tmp_path / "tls_compare.png").stat().st_size > 10_000
