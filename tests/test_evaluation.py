"""The questions and answers of evaluation/: complete, consistent, and compared rightly by check.py."""
import gzip
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import check  # noqa: E402

pytestmark = pytest.mark.pami_group("general")
ROWS = check.questions()


def test_every_question_has_its_database_and_every_complete_one_its_answer():
    from PAMI.agent._registry import registry
    sets = [row["set"] for row in ROWS.values()]
    assert {name: sets.count(name) for name in set(sets)} == {"1-definitions": 33, "2-everyday": 67, "3-new": 55}
    answers = {path.name for path in (ROOT / "evaluation" / "answers").iterdir()}
    assert answers == {row["id"] + ".txt" for row in ROWS.values() if row["complete"]}
    for row in ROWS.values():
        assert row["algorithm"] in registry() and row["question"].strip()
        assert gzip.decompress((ROOT / "evaluation" / row["database"]).read_bytes())
        if row["complete"]:
            text = (ROOT / "evaluation" / row["answer"]).read_text()
            assert len(check.patterns(text)) == row["patterns"] == len(text.splitlines())
        else:
            assert row["missing"] and row["missing"] not in row["parameters"] and row["answer"] is None


@pytest.mark.parametrize("name", ["frequent-retail", "clear06-closed-retail", "new26-partialPeriodic-loans",
                                  "new37-highUtilityFrequent-orders"])
def test_the_algorithms_find_the_answer(name, tmp_path):
    found = check.solve(ROWS[name], tmp_path)
    assert check.compare(found, check.patterns((ROOT / "evaluation" / ROWS[name]["answer"]).read_text())) == ([], [], [])


def test_wrong_patterns_are_named(tmp_path, capsys):
    lines = (ROOT / "evaluation" / "answers" / "frequent-retail.txt").read_text().splitlines()
    items = lines[1].rsplit(":", 1)[0]
    (tmp_path / "patterns.txt").write_text("\n".join(["none:7", items + ":1", *lines[2:]]))
    assert check.main(["frequent-retail", str(tmp_path / "patterns.txt")]) == 1
    assert "1 missing, 1 extra, 1 with a wrong value" in capsys.readouterr().out
