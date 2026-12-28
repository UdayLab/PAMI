"""The decisions of the release workflow (tools/ci/release.py)."""

import re
import shutil
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/ci"))
import release  # noqa: E402

TODAY = date(2026, 12, 28)


@pytest.mark.parametrize("used, expected", [
    ([], "2026.12.28.1"),
    (["2026.11.30", "2026.12.26.1", "0.9.post1"], "2026.12.28.1"),
    (["2026.12.28"], "2026.12.28.1"),
    (["2026.12.28.2", "2026.12.28.10"], "2026.12.28.11"),
])
def test_next_version(used, expected):
    assert release.nextVersion(used, TODAY) == expected


def test_a_version_is_never_smaller_than_a_published_one():
    with pytest.raises(SystemExit, match="later than 2026-12-28"):
        release.nextVersion(["2027.01.02.1"], TODAY)
    assert release.nextVersion(["2026.12.28.1"], date(2027, 1, 2)) == "2027.1.2.1"      # as PyPI writes it


def _run(name, conclusion="success", number=1, event="push"):
    return {"id": number, "path": f".github/workflows/{name}", "event": event, "conclusion": conclusion,
            "status": "completed" if conclusion else "in_progress"}


@pytest.mark.parametrize("runs, expected", [
    ([], "wait"),
    ([_run("ci.yml")], "wait"),
    ([_run("ci.yml"), _run("correctness-benchmark.yml", None)], "wait"),
    ([_run("ci.yml"), _run("correctness-benchmark.yml")], "passed"),
    ([_run("ci.yml"), _run("correctness-benchmark.yml", "failure")], "failed"),
    ([_run("ci.yml", "timed_out"), _run("correctness-benchmark.yml", None)], "failed"),
    ([_run("ci.yml", "cancelled"), _run("correctness-benchmark.yml")], "cancelled"),
    ([_run("ci.yml", "failure"), _run("ci.yml", number=2), _run("correctness-benchmark.yml")], "passed"),
    ([_run("ci.yml", number=1), _run("ci.yml", None, 2), _run("correctness-benchmark.yml")], "wait"),
    # the nightly run and other workflows decide nothing
    ([_run("ci.yml"), _run("correctness-benchmark.yml"), _run("ci.yml", "failure", 3, "schedule"),
      _run("website.yml", "failure", 4)], "passed"),
])
def test_only_a_commit_with_passed_tests_is_released(runs, expected):
    assert release.state(runs) == expected


def test_the_version_is_written_into_every_file(tmp_path):
    versions = set()
    for name, pattern in release.STAMPS.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
        versions.add(re.search(pattern.replace("+(", "+?(", 1), (ROOT / name).read_text(encoding="utf-8")).group(0)
                     .split("'" if name == "setup.py" else '"')[1])
    assert len(versions) == 1                                          # the files of the repository agree
    release.stamp("2026.12.28.3", tmp_path)
    for name in release.STAMPS:
        old, new = (ROOT / name).read_text(encoding="utf-8"), (tmp_path / name).read_text(encoding="utf-8")
        assert new == old.replace(*versions, "2026.12.28.3", 1) and "2026.12.28.3" in new
    with pytest.raises(SystemExit):
        release.stamp("latest", tmp_path)


def test_the_workflows_exist():
    for name in release.WORKFLOWS:
        assert (ROOT / ".github/workflows" / name).exists()
