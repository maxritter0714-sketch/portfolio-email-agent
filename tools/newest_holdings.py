"""Print which holdings file in the data repo is the newest, by last commit.

The workflows use it to choose between the Finanzfluss export and portfolio.csv
(written by the Trade Republic import or by hand), so switching brokers only
takes an upload. File dates are useless here: a checkout gives every file the
same one. For the same reason the checkout needs the full history.

Usage: python tools/newest_holdings.py _data
"""
import subprocess
import sys
from pathlib import Path

# On a tie (both uploaded in one commit) the first one wins.
CANDIDATES = ("finanzfluss_export.csv", "portfolio.csv")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
    ).stdout.strip()


def newest_holdings(repo: Path) -> str:
    present = [name for name in CANDIDATES if (repo / name).exists()]
    if not present:
        raise SystemExit(f"Error: the data repo has none of {', '.join(CANDIDATES)}.")
    if len(present) == 1:
        return present[0]
    if _git(repo, "rev-parse", "--is-shallow-repository") == "true":
        raise SystemExit("Error: the data repo checkout needs fetch-depth: 0 to date its files.")
    return max(present, key=lambda name: int(_git(repo, "log", "-1", "--format=%ct", "--", name)))


if __name__ == "__main__":
    print(newest_holdings(Path(sys.argv[1])))
