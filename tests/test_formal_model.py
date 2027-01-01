"""The formal model (formal/channel.pv) has the same handshake fields as fqml/pq/channel.py. ProVerif itself is not run
here: it has its own image (formal/README.md)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from fqml.pq.channel import _expected
from fqml.pq.config import load_config

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prove", ROOT / "formal/prove.py")
prove = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prove)


@pytest.mark.parametrize("message", ["client_hello", "server_hello", "client_finish"])
def test_the_model_has_the_fields_of_the_code(message):
    """If this fails, the handshake changed: update channel.pv and prove.FIELDS, and run the proof again. `protocol` and
    `type` are constants, so the model has them inside SETTINGS."""
    assert _expected(load_config("default"), message) == prove.FIELDS[message]
    assert _expected(load_config("cnsa2"), message) == prove.FIELDS[message] - {"x25519_pk"}


def test_every_edit_of_a_weakened_copy_still_applies():
    text = prove.MODEL.read_text()
    copies = [prove.edit(text, pairs) for pairs, _ in prove.WEAK.values()] + [prove.edit(text, prove.CNSA2)]
    assert len(set(copies)) == len(copies) and text not in copies


def test_the_committed_proof_is_complete_and_as_expected():
    r = json.loads((ROOT / "results/e7/proof.json").read_text())
    assert r["model_sha256"] == hashlib.sha256(prove.MODEL.read_bytes()).hexdigest()      # the proof of this model
    assert r["unexpected"] == [] and list(r["queries"]) == list(prove.QUERIES)
    assert {x["name"] for x in r["results"]} == {"default", "cnsa2", *prove.WEAK}
    built = [x["answers"] for x in r["results"] if x["kind"] == "as built"]
    assert all(a[q] is prove.PROVED[q] for a in built for q in prove.QUERIES)


def test_answers_are_read_from_the_summary():
    lines = [f"Query event(x{i}) is {'false' if q == 'R1' else 'true'}." for i, q in enumerate(prove.QUERIES)]
    output = "RESULT event(x0) is false.\nVerification summary:\n\n" + "\n\n".join(lines)
    assert prove.answers(output) == prove.PROVED
    with pytest.raises(SystemExit):
        prove.answers("\n".join(lines))                     # no summary: ProVerif stopped early
