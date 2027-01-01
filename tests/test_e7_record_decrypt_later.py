"""E7, "record now, decrypt later": the attacker opens what it should, and would notice a channel that forgot ML-KEM."""
import json

import pytest

pytest.importorskip("torch")

from experiments import e7_pq_federated as e7  # noqa: E402
from experiments import e7_record_decrypt_later as h  # noqa: E402
from fqml.pq import channel  # noqa: E402
from fqml.pq import primitives as P  # noqa: E402
from fqml.pq.config import load_config  # noqa: E402
from fqml.pq.keys import TrustStore, generate_identity  # noqa: E402
from fqml.pq.serialize import unpack  # noqa: E402

try:
    import oqs  # noqa: F401
    PQ = True
except Exception:
    PQ = False
needs_pq = pytest.mark.skipif(not PQ, reason="liboqs is not installed")
QUICK = dict(split="iid", sites=2, rounds=2, local_steps=2, batch=8, rows_per_type=10)


def connection(name, keys=None):
    """The two streams of one connection made in this process, and every key pair it used. `keys` replaces the honest
    side's key derivation, to stand for a bug in the channel."""
    cfg, held = load_config(name), {"x25519": {}, "mlkem": {}}
    real = {"x25519": P.x25519_keypair, "mlkem": P.kem_keypair, "derive": channel._session_keys}

    def noted(kind):
        def make(*a):
            pair = real[kind](*a)
            held[kind][pair.public] = pair.secret
            return pair
        return make
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(P, "x25519_keypair", noted("x25519"))
        mp.setattr(P, "kem_keypair", noted("mlkem"))
        if keys:
            mp.setattr(channel, "_session_keys", lambda c, ikm, th: real["derive"](c, keys(ikm), th))
        server, site = generate_identity("server", cfg), generate_identity("site-01", cfg)
        c = channel.ClientHandshake(cfg, site, server.public_only())
        s = channel.ServerHandshake(cfg, server, TrustStore([site]))
        hello = c.hello()
        reply = s.respond(hello)
        finish, a = c.finish(reply)
        b = s.complete(finish)
        up, down = [a.seal(b"update 0"), a.seal(b"update 1")], [b.seal(b"global 0")]

    def stream(*frames):
        return b"".join(len(x).to_bytes(4, "big") + k + x for k, x in frames)
    return (stream((b"H", hello), (b"H", finish), *((b"D", x) for x in up), (b"C", b"")),
            stream((b"H", reply), *((b"D", x) for x in down)), held)


def opens(up, down, held, *kinds):
    c = h.open_connection(up, down, {k: held[k] for k in kinds})
    if c["payloads"] is None:
        assert c["missing"] and c["tried"] >= 2
        return False
    assert c["payloads"] == {h.SITE: [b"update 0", b"update 1"], h.SERVER: [b"global 0"]}
    return True


@pytest.mark.parametrize("name, opened_by", [
    ("classical", [("x25519",)]),
    pytest.param("default", [("x25519", "mlkem")], marks=needs_pq),
    pytest.param("cnsa2", [("mlkem",), ("x25519", "mlkem")], marks=needs_pq)])
def test_only_the_right_keys_open_a_recorded_connection(name, opened_by):
    up, down, held = connection(name)
    for kinds in ((), ("x25519",), ("mlkem",), ("x25519", "mlkem")):
        want = any(set(k) <= set(kinds) for k in opened_by)
        assert opens(up, down, held, *kinds) == want, (name, kinds)
    other = connection(name)[2]                              # the keys of another connection open nothing
    assert not opens(up, down, other, "x25519", "mlkem")


def test_one_x25519_private_key_is_enough_whichever_side_it_is():
    up, down, held = connection("classical")
    for public, secret in held["x25519"].items():
        assert opens(up, down, {"x25519": {public: secret}}, "x25519")


@needs_pq
@pytest.mark.parametrize("bug", [lambda ikm: ikm[32:],                     # ML-KEM's secret never reaches the key
                                 lambda ikm: bytes(32) + ikm[32:]])        # it is overwritten with zeros
def test_a_channel_that_forgets_ml_kem_is_caught(bug):
    """The handshake of such a channel still works on both sides, so only an attacker's eye sees the bug."""
    up, down, held = connection("default", keys=bug)
    assert opens(up, down, held, "x25519")
    up, down, held = connection("default")
    assert not opens(up, down, held, "x25519")


def test_the_experiment_on_a_small_run(tmp_path):
    names = ("none", "classical") + (("default",) if PQ else ())
    res = h.run(out=tmp_path / "out", settings=names, keep=tmp_path / "rec", log=lambda m: None, **QUICK)
    assert res["unexpected"] == [] and len(res["results"]) == len(names) * len(h.CASES)
    by = {(r["settings"], r["case"]): r for r in res["results"]}
    sent = 2 * (2 * 2 + 1)                                                 # sites x (rounds x down and up + final)
    assert by["classical", "quantum"]["models_read_exactly"] == by["none", "today"]["models_read_exactly"] == sent
    assert by["classical", "today"]["models_read_exactly"] == 0
    assert by["classical", "stolen"]["keys_held"] == {"identity": 3}
    assert by["classical", "quantum"]["keys_held"] == {"x25519": 4, "ed25519": 3}
    text = (tmp_path / "out" / "record_decrypt_later.md").read_text()
    assert "| has a quantum computer: every X25519 and Ed25519 private key | **OPENS** | **OPENS** |" in text
    assert "No quantum computer was run" in text and "not a proof" in text

    # the recording holds what the tap saw, and the tap changed nothing: same final weights as a run without it
    rec = tmp_path / "rec" / "classical"
    assert {p.suffix for p in (rec / "recording").iterdir()} == {f".{h.SITE}", f".{h.SERVER}"}
    blob = b"".join(p.read_bytes() for p in (rec / "recording").iterdir())
    private = [bytes.fromhex(e["secret"]) for e in h._notes(rec) if "secret" in e]
    assert len(private) == 7 and not any(s in blob for s in private)
    plain = e7.run("vqc", "classical", out=tmp_path / "e7", log=lambda m: None, **QUICK)
    finals = {t[4] for t in h.truth(rec) if t[2] == "final"}
    assert finals == {plain["final_sha256"]}
    with pytest.raises(SystemExit, match="exists already"):
        h.record("classical", rec)

    # a wrong expectation is loud: a recording that opens when it should not
    case = h.CASES["quantum"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(h.CASES, "quantum", (*case[:2], (h.OPEN, h.CLOSED, h.CLOSED, h.CLOSED)))
        with pytest.raises(SystemExit, match="classical / quantum: OPENS, expected stays closed"):
            h.run(out=tmp_path / "out2", settings=("classical",), log=lambda m: None, **QUICK)
    assert json.loads((tmp_path / "out2" / "record_decrypt_later.json").read_text())["unexpected"]


def test_the_demo_says_what_happened(tmp_path, capsys):
    h.record("classical", tmp_path / "c", **QUICK)
    h.main(["open", str(tmp_path / "c")])
    assert "STAYS CLOSED. Missing: X25519 secret" in capsys.readouterr().out
    h.main(["open", str(tmp_path / "c"), "--with", "quantum"])
    out = capsys.readouterr().out
    assert "OPENS. 10 models read, exactly as they were sent" in out and "theta [3, 8, 2]" in out
    assert unpack(h.frames(next((tmp_path / "c/recording").glob(f"*.{h.SITE}")).read_bytes())[0][1])["site"]
