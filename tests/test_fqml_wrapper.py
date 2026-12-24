"""scripts/workstation/fqml: local copies of the datasets and the image, with a stand-in `singularity`."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

WRAPPER = Path(__file__).resolve().parents[1] / "scripts/workstation/fqml"
pytestmark = pytest.mark.skipif(os.name == "nt" or not (shutil.which("bash") and shutil.which("flock")),
                                reason="needs bash and flock")
REL = "interim/ciciot2023_v1/ciciot2023_clean_v1.parquet"


@pytest.fixture
def ws(tmp_path):
    repo, local, bin_ = tmp_path / "repo", tmp_path / "local", tmp_path / "bin"
    data = repo / "data" / REL
    data.parent.mkdir(parents=True)
    data.write_bytes(b"dataset" * 1000)
    sums = {"g": {"files": {REL: hashlib.sha256(data.read_bytes()).hexdigest()}}}
    (repo / "data/checksums.json").write_text(json.dumps(sums))
    sif = tmp_path / "img.sif"
    sif.write_bytes(b"image" * 1000)
    local.mkdir()
    bin_.mkdir()
    fake = bin_ / "singularity"
    fake.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "USER": "nobody-test", "FQML_REPO": str(repo),
           "FQML_SIF": str(sif), "FQML_LOCAL": str(local)}
    env.pop("FQML_NO_STAGE", None)
    return {"repo": repo, "local": local / "fqml", "data": data, "sif": sif, "env": env,
            "copy": local / "fqml/ciciot2023_v1/ciciot2023_clean_v1.parquet", "sif_copy": local / "fqml/images/img.sif"}


def fqml(ws, **env):
    r = subprocess.run(["bash", str(WRAPPER), "python", "-V"], env={**ws["env"], **env}, capture_output=True, text=True)
    return r.returncode, r.stdout.splitlines(), r.stderr


def bound(ws):
    return f"{ws['copy']}:/workspace/data/{REL}"


def test_first_run_copies_and_later_runs_reuse(ws):
    code, args, err = fqml(ws)
    assert code == 0 and bound(ws) in args and str(ws["sif_copy"]) in args and args[-2:] == ["python", "-V"]
    assert err.count("copying") == 2
    assert ws["copy"].read_bytes() == ws["data"].read_bytes() and ws["sif_copy"].read_bytes() == ws["sif"].read_bytes()
    code, args, err = fqml(ws)
    assert code == 0 and bound(ws) in args and str(ws["sif_copy"]) in args and err == ""


@pytest.mark.parametrize("name", ["copy", "sif_copy"])
def test_a_file_removed_by_the_21_day_cleanup_is_copied_again(ws, name):
    fqml(ws)
    ws[name].unlink()                                                    # its marker is still there
    code, args, err = fqml(ws)
    assert code == 0 and err.count("copying") == 1 and ws[name].is_file() and bound(ws) in args


def test_a_truncated_copy_is_replaced(ws):
    fqml(ws)
    ws["copy"].write_bytes(b"short")
    assert "copying" in fqml(ws)[2] and ws["copy"].read_bytes() == ws["data"].read_bytes()


def test_a_new_image_is_copied(ws):
    fqml(ws)
    ws["sif"].write_bytes(b"newer" * 1000)                                # same size, later time
    os.utime(ws["sif"], (2_000_000_000, 2_000_000_000))
    assert fqml(ws)[2].count("copying") == 1 and ws["sif_copy"].read_bytes() == ws["sif"].read_bytes()


def test_wrong_checksum_falls_back_to_the_source(ws):
    ws["data"].write_bytes(b"changed" * 1000)
    code, args, err = fqml(ws)
    assert code == 0 and "failed, reading from /pool" in err and bound(ws) not in args
    assert not ws["copy"].exists() and not Path(f"{ws['copy']}.part").exists()


def test_staging_can_be_turned_off(ws):
    code, args, err = fqml(ws, FQML_NO_STAGE="1")
    assert code == 0 and str(ws["sif"]) in args and bound(ws) not in args and not ws["local"].exists()


def test_repo_must_be_named(ws):
    code, args, err = fqml(ws, FQML_REPO="")
    assert code == 1 and args == [] and "set FQML_REPO" in err
