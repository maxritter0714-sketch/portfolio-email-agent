"""Which holdings file the workflows pick from the data repo."""
import os
import subprocess

import pytest

from tools.newest_holdings import newest_holdings

FF, PORTFOLIO = "finanzfluss_export.csv", "portfolio.csv"


def _commit(repo, day, *names):
    for name in names:
        (repo / name).write_text(f"{name} {day}", encoding="utf-8")
    stamp = f"2026-01-{day:02d}T12:00:00+00:00"
    env = {**os.environ, "GIT_AUTHOR_DATE": stamp, "GIT_COMMITTER_DATE": stamp}
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-c", "commit.gpgsign=false", "commit", "-qm", "x"], check=True, env=env)


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "data_repo"
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def test_the_last_upload_wins_in_both_directions(repo):
    _commit(repo, 1, FF)
    assert newest_holdings(repo) == FF
    _commit(repo, 2, PORTFOLIO)
    assert newest_holdings(repo) == PORTFOLIO
    _commit(repo, 3, "history.csv")  # the daily snapshot changes nothing
    assert newest_holdings(repo) == PORTFOLIO
    _commit(repo, 4, FF)
    assert newest_holdings(repo) == FF


def test_the_only_file_wins(repo):
    _commit(repo, 1, PORTFOLIO)
    assert newest_holdings(repo) == PORTFOLIO


def test_both_in_one_commit_prefers_the_export(repo):
    _commit(repo, 1, FF, PORTFOLIO)
    assert newest_holdings(repo) == FF


def test_no_holdings_file_is_an_error(repo):
    _commit(repo, 1, "history.csv")
    with pytest.raises(SystemExit, match="none of"):
        newest_holdings(repo)


def test_a_shallow_checkout_is_an_error(repo, tmp_path):
    _commit(repo, 1, FF)
    _commit(repo, 2, PORTFOLIO)
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", repo.as_uri(), str(shallow)], check=True)
    with pytest.raises(SystemExit, match="fetch-depth"):
        newest_holdings(shallow)
