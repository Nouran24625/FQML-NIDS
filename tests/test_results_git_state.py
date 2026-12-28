"""D14: a run is "dirty" when a tracked file is modified or an uncommitted file sits under the code folders."""
import shutil
import subprocess

import pytest

from fqml.exp.results import CODE_DIRS, git_state

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def git(repo, *args):
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
           "HOME": str(repo), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args], check=True, capture_output=True, env=env)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "fqml").mkdir()
    (tmp_path / "fqml" / "model.py").write_text("x = 1\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.md").write_text("notes\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "first")
    return tmp_path


def test_clean_checkout(repo):
    s = git_state(repo)
    assert s["dirty"] is False and s["changed"] == [] and len(s["commit"]) == 40


def test_uncommitted_script_makes_it_dirty(repo):
    """The case Kareem's review found: a new script that is not committed was recorded as clean."""
    (repo / "experiments").mkdir()
    (repo / "experiments" / "new_run.py").write_text("print(1)\n")
    s = git_state(repo)
    assert s["dirty"] is True and s["changed"] == ["experiments/new_run.py"]


def test_new_results_and_logs_stay_clean(repo):
    for folder in ("results/e0/runs", "runs/e0_smoke", "data/interim/e0_cache"):
        (repo / folder).mkdir(parents=True)
        (repo / folder / "x.json").write_text("{}\n")
    assert git_state(repo)["dirty"] is False


def test_modified_tracked_file_anywhere_makes_it_dirty(repo):
    (repo / "docs" / "notes.md").write_text("changed\n")
    s = git_state(repo)
    assert s["dirty"] is True and s["changed"] == ["docs/notes.md"]


def test_every_code_folder_counts(repo):
    for d in CODE_DIRS:
        (repo / d).mkdir(exist_ok=True)
        (repo / d / "new.txt").write_text("x\n")
    s = git_state(repo)
    assert s["dirty"] is True and s["changed"] == sorted(f"{d}/new.txt" for d in CODE_DIRS)


def test_not_a_repository(tmp_path):
    s = git_state(tmp_path)
    assert s["dirty"] is None and s["commit"] == "unknown"


def test_dirty_flag_reaches_the_log():
    from fqml.exp.results import flatten
    r = {"run_id": "E0-ciciot2023-lr-c8.top8-A-f0-s0",
         "environment": {"git": {"commit": "abc", "dirty": True, "changed": ["experiments/x.py"]}}}
    row = flatten(r)
    assert row["git_commit"] == "abc" and row["git_dirty"] is True
