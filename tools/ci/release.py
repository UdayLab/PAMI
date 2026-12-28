"""The steps of the workflow release.yml that need more than a line: decide on a release, and set its version.

    python tools/ci/release.py plan                  # wait for the tests of this commit; write version=... or version=
    python tools/ci/release.py stamp 2026.12.28.1    # write the version into the files that name it

A release is the newest commit of main whose tests have passed and whose package differs from the last release. Its
version is the date in Japan and a running number, such as 2026.12.28.1.
"""

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ("PAMI", "setup.py", "README.md", "LICENSE")                 # what the package on PyPI contains
WORKFLOWS = ("ci.yml", "correctness-benchmark.yml")                    # what has to pass before a release
STAMPS = {"setup.py": r"(version=')[^']+(')", "PAMI/__init__.py": r'(__version__ = ")[^"]+(")',
          "CITATION.cff": r'(?m)(^version: ")[^"]+(")'}
TAG = "PAMI"


def _run(*command):
    return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def number(version):
    """The version as a tuple of integers, or None if it has another form."""
    return tuple(map(int, version.split("."))) if re.fullmatch(r"\d+(\.\d+)+", version) else None


def nextVersion(used, today):
    """The first version of the day ``today`` that is greater than every version in ``used``."""
    day = (today.year, today.month, today.day)
    numbers = [found for found in map(number, used) if found]
    if any(found[:3] > day for found in numbers):
        raise SystemExit(f"A version later than {today:%Y-%m-%d} exists: {max(numbers)}")
    running = max((found[3] if len(found) > 3 else 0 for found in numbers if found[:3] == day), default=0)
    return ".".join(map(str, (*day, running + 1)))


def state(runs):
    """What the runs of the workflows on a commit mean: ``'wait'``, ``'passed'``, ``'cancelled'`` or ``'failed'``."""
    latest = {}
    for run in sorted(runs, key=lambda run: run["id"]):
        name = run["path"].split("@")[0].rsplit("/", 1)[-1]
        if name in WORKFLOWS and run["event"] in ("push", "workflow_dispatch"):
            latest[name] = run
    ended = [run["conclusion"] for run in latest.values() if run["status"] == "completed"]
    bad = [conclusion for conclusion in ended if conclusion != "success"]
    if bad:
        return "cancelled" if set(bad) == {"cancelled"} else "failed"
    return "passed" if len(ended) == len(WORKFLOWS) else "wait"


def _api(path):
    return json.loads(_run("gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"))


def _published(index):
    try:
        with urlopen(f"https://{index}/pypi/pami/json", timeout=60) as reply:
            return list(json.load(reply)["releases"])
    except HTTPError as error:
        if error.code == 404:
            return []
        raise


def _changed():
    """Whether the package differs from that of the last release, which is the last tag before this commit."""
    _run("git", "fetch", "--quiet", "--tags", "--force", "origin")
    try:
        last = _run("git", "describe", "--tags", "--abbrev=0", f"--match={TAG}[0-9]*")
    except subprocess.CalledProcessError:
        return True                                                    # no release yet
    files = _run("git", "diff", "--name-only", last, "HEAD", "--", *PACKAGE).splitlines()
    print(f"{len(files)} files of the package have changed since {last}")
    return bool(files)


def _wait(commit, minutes=120):
    """Wait until the tests of the commit have ended; False if a newer commit takes its place."""
    for _ in range(minutes):
        try:
            found = state(_api(f"actions/runs?head_sha={commit}&per_page=100")["workflow_runs"])
        except subprocess.CalledProcessError as error:                 # GitHub did not answer: ask again
            print(error.stderr)
            found = "wait"
        if found == "passed":
            return True
        if found == "cancelled" and _api("commits/main")["sha"] != commit:
            print("The tests were cancelled for a newer commit, whose own run makes the release.")
            return False
        if found != "wait":
            raise SystemExit(f"No release: the tests of {commit} have {found}.")
        time.sleep(60)
    raise SystemExit("No release: the tests have not ended in time.")


def plan():
    """The version to release, or an empty text."""
    commit = _run("git", "rev-parse", "HEAD")
    if not _changed() or not _wait(commit) or not _changed():          # again: another release may have ended meanwhile
        return ""
    tags = [tag[len(TAG):] for tag in _run("git", "tag", "--list", f"{TAG}[0-9]*").splitlines()]
    source = re.search(STAMPS["setup.py"].replace("[^']+", "([^']+)"), (ROOT / "setup.py").read_text(encoding="utf-8"))
    return nextVersion([*tags, *_published("pypi.org"), *_published("test.pypi.org"), source.group(2)],
                       datetime.now(timezone(timedelta(hours=9))))


def stamp(version, root=ROOT):
    """Write the version into every file that names it."""
    if number(version) is None:
        raise SystemExit(f"{version!r} is not a version")
    for name, pattern in STAMPS.items():
        path = Path(root) / name
        text, count = re.subn(pattern, rf"\g<1>{version}\g<2>", path.read_text(encoding="utf-8"))
        if count != 1:
            raise SystemExit(f"{name} names the version {count} times")
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["plan"]:
        chosen = plan()
        print(f"Release {chosen}" if chosen else "Nothing to release")
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write(f"version={chosen}\n")
    elif len(sys.argv) == 3 and sys.argv[1] == "stamp":
        stamp(sys.argv[2])
    else:
        raise SystemExit(__doc__)
