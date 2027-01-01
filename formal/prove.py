"""Runs ProVerif on the channel model and on weakened copies of it. Owner: Sheghaf. Reviewer: Kareem.

    docker build -t fqml-proverif formal
    docker run --rm -v "$PWD":/workspace --user "$(id -u):$(id -g)" fqml-proverif python3 formal/prove.py

Writes results/e7/proof.json and proof.md. Each query of channel.pv has a name here (QUERIES, in the order of the
file). The script fails if an answer is not the expected one; formal/README.md says what was changed after the
first runs.

Why weakened copies: a proof of a model with a mistake in it can succeed for the wrong reason. Each copy removes one
protection, by editing the text of channel.pv, and ProVerif must then find the attack.
"""
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "formal/channel.pv"
OUT = ROOT / "results/e7"
TIMEOUT = 600

# name: what it says. R1 is the sanity check: "false" there means that an honest run reaches its end.
QUERIES = {
    "S1": "the global model stays secret",
    "S2": "the site's update stays secret",
    "S3": "the key for updates that a site accepts stays secret",
    "S4": "the key for global models that a site accepts stays secret",
    "S5": "the key for updates that the server accepts with an honest site stays secret",
    "S6": "the key for global models that the server accepts with an honest site stays secret",
    "A1": "a site that accepts is talking to the server: same handshake, same keys, once",
    "A2": "a server that accepts an honest site is talking to that site: same handshake, same keys, once",
    "M1": "a global model that a site takes was sent by the server in this session, once",
    "M2": "an update that the server takes from an honest site was sent by it in this session, once",
    "R1": "(check) an honest run reaches its end",
}
PROVED = {q: q != "R1" for q in QUERIES}

# The fields of each handshake message in the model, for tests/test_formal_model.py to compare with channel.py.
FIELDS = {"client_hello": {"protocol", "settings", "site", "nonce", "kem_pk", "x25519_pk"},
          "server_hello": {"settings", "server", "nonce", "kem_ct", "x25519_pk", "sig", "confirm"},
          "client_finish": {"sig", "confirm"}}

# The other post-quantum setting: cnsa2 has no X25519, so its secret is the ML-KEM secret alone.
CNSA2 = [("ikm(decap(kem_sk, ct), exp(y_pk, x))", "ikm(decap(kem_sk, ct), g)"),
         ("ikm(kem_ss(kem_pk, r), exp(x_pk, y))", "ikm(kem_ss(kem_pk, r), g)")]

# copy: (what is removed, the edits, the queries that must fail; the others may go either way)
WEAK = {
    "site does not check the server's signature": (
        [("  if verify(server_pk, L_SERVER, th, sig) = true then\n", "")], ["S2", "S3", "S4", "A1"]),
    "server does not check the site's signature": (
        [("  if verify(site_pk, L_SITE, thf, site_sig) = true then\n", "")], ["S1", "S5", "S6", "A2"]),
    "session keys made without the exchanged secrets": (
        [("let ms = ikm(decap(kem_sk, ct), exp(y_pk, x)) in", "let ms = ikm(nonce, g) in"),
         ("let ms = ikm(kem_ss(kem_pk, r), exp(x_pk, y)) in", "let ms = ikm(nonce_c, g) in")],
        ["S1", "S2", "S3", "S4", "S5", "S6"]),
    "site's name left out of the signed handshake": (
        [("let th = H(hello, core) in\n  if verify", "let th = H((SETTINGS, nonce, kpk(kem_sk), exp(g, x)), core) in\n  if verify"),
         ("let thf = H(hello, (core, sig, confirm)) in\n  let k_up",
          "let thf = H((SETTINGS, nonce, kpk(kem_sk), exp(g, x)), (core, sig, confirm)) in\n  let k_up"),
         ("let th = H(hello, core) in\n  let k_up", "let th = H((SETTINGS, nonce_c, kem_pk, x_pk), core) in\n  let k_up"),
         ("let thf = H(hello, (core, sig, confirm)) in\n  if verify",
          "let thf = H((SETTINGS, nonce_c, kem_pk, x_pk), (core, sig, confirm)) in\n  if verify")], ["A1"]),
    "models sent without encryption": (
        [("reduc forall k: key, n: gnonce, q: bitstring, m: bitstring; number_of(seal(k, n, q, m)) = q.",
          "reduc forall k: key, n: gnonce, q: bitstring, m: bitstring; number_of(seal(k, n, q, m)) = (q, m).")],
        ["S1", "S2"]),
}


def edit(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"formal/channel.pv changed: this text is there {text.count(old)} times, not once:\n{old}")
        text = text.replace(old, new)
    return text


def answers(output):
    """ProVerif's final answers, in the order of the queries: True, False, or None for "cannot be proved"."""
    summary = output.partition("Verification summary:")[2]
    found = re.findall(r"^Query .*?(is true|is false|cannot be proved)\.$", summary, re.M)
    if len(found) != len(QUERIES):
        raise SystemExit(f"expected {len(QUERIES)} answers, ProVerif gave {len(found)}:\n{output[-3000:]}")
    return dict(zip(QUERIES, ({"is true": True, "is false": False}.get(x) for x in found)))


def prove(text):
    with tempfile.NamedTemporaryFile("w", suffix=".pv") as f:
        f.write(text)
        f.flush()
        t = time.time()
        p = subprocess.run(["proverif", f.name], capture_output=True, text=True, timeout=TIMEOUT)
    if p.returncode:
        raise SystemExit(f"ProVerif failed:\n{(p.stdout + p.stderr)[-3000:]}")
    return answers(p.stdout), round(time.time() - t, 1)


def run():
    text = MODEL.read_text()
    jobs = {("as built", "default"): text, ("as built", "cnsa2"): edit(text, CNSA2)}
    jobs |= {("weakened", name): edit(text, pairs) for name, (pairs, _) in WEAK.items()}
    with concurrent.futures.ThreadPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
        done = dict(zip(jobs, pool.map(prove, jobs.values())))
    results, wrong = [], []
    for (kind, name), (got, seconds) in done.items():
        if kind == "as built":
            bad = [q for q in QUERIES if got[q] is not PROVED[q]]
            caught = None
        else:
            bad = [q for q in WEAK[name][1] if got[q] is not False]
            caught = [q for q in QUERIES if q != "R1" and got[q] is False]
        if bad:
            wrong.append(f"{name}: {', '.join(bad)} not as expected")
        results.append({"kind": kind, "name": name, "answers": got, "attack_found_on": caught, "seconds": seconds})
    return results, wrong


def to_markdown(results):
    word = {True: "proved", False: "attack found", None: "not decided"}
    built = {r["name"]: r["answers"] for r in results if r["kind"] == "as built"}
    lines = ["# E7: formal proof of the channel, part 1\n",
             "Generated by `formal/prove.py` (ProVerif 2.05) from `formal/channel.pv`. Do not edit: re-run it. What is "
             "assumed and what is not covered: `formal/README.md`.\n",
             "## The channel as built\n", "| | Property | `default` | `cnsa2` |", "|---|---|---|---|"]
    for q, what in QUERIES.items():
        cells = [("yes" if built[s][q] is False else "NO") if q == "R1" else word[built[s][q]] for s in ("default", "cnsa2")]
        lines.append(f"| {q} | {what} | {cells[0]} | {cells[1]} |")
    lines += ["\n## Weakened copies\n", "Each copy of the `default` model loses one protection. ProVerif must find the attack.\n",
              "| Removed | Attack found on |", "|---|---|"]
    lines += [f"| {r['name']} | {', '.join(r['attack_found_on']) or 'NOTHING'} |" for r in results if r["kind"] == "weakened"]
    return "\n".join(lines) + "\n"


def main():
    results, wrong = run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "proof.json").write_text(json.dumps({"format": "fqml-e7-proof/1", "prover": "ProVerif 2.05", "part": 1,
                                                "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                                                "queries": QUERIES, "results": results, "unexpected": wrong}, indent=1) + "\n")
    (OUT / "proof.md").write_text(to_markdown(results))
    print(to_markdown(results))
    print("seconds:", {r["name"]: r["seconds"] for r in results})
    if wrong:
        sys.exit("unexpected answers:\n" + "\n".join(wrong))


if __name__ == "__main__":
    main()
