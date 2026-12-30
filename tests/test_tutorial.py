"""The tutorial (tutorial/): its examples run, its outputs are real, and its links lead somewhere.

The pictures of the documentation, which are drawn from the docstrings, are tested as well.
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL = ROOT / "tutorial"
sys.path[:0] = [str(ROOT / "tools" / "docs"), str(ROOT / "finalSphinxDocs" / "_ext")]
import tutorial  # noqa: E402
from families import FAMILIES, algorithms, modules  # noqa: E402
from pami_drawing import picture  # noqa: E402

ALGORITHMS = [".".join(file.relative_to(ROOT).with_suffix("").parts) + "." + name for family in FAMILIES
              for file in modules(ROOT / "PAMI" / family, recursive=True) for name in algorithms(file)]


@pytest.mark.pami_group("general")
@pytest.mark.parametrize("name", tutorial.PAGES)
def test_the_outputs_and_the_notebook_are_those_of_the_present_code(name):
    stale = [str(path.relative_to(ROOT)) for path, text in tutorial.files([name]).items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert not stale, "run python tools/docs/tutorial.py"


@pytest.mark.pami_group("general")
@pytest.mark.parametrize("line", sorted({line for _, line in tutorial.commands()}))
def test_the_command_runs(line):
    done = tutorial.execute(line)
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.pami_group("general")
def test_the_practice_data_can_be_made_again(tmp_path):
    before = {file.name: file.read_bytes() for file in (TUTORIAL / "data").iterdir()}
    subprocess.run([sys.executable, ROOT / "tools/docs/tutorial_data.py", tmp_path], check=True, timeout=60)
    assert {file.name: file.read_bytes() for file in tmp_path.iterdir()} == before


def _slug(heading):
    heading = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


@pytest.mark.pami_group("general")
@pytest.mark.parametrize("path", [ROOT / "README.md", *sorted(TUTORIAL.glob("*.md"))], ids=lambda path: path.stem)
def test_the_links_and_images_exist(path):
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    missing = []
    for target in re.findall(r"\]\(([^)\s]+)", text):
        own = re.match(r"https://(?:colab\.research\.google\.com/github|github\.com)/UdayLab/PAMI/blob/main/([^#?]+)", target)
        if own:
            target = str(ROOT / own.group(1))
        elif re.match(r"(https?|mailto):", target):
            continue
        name, _, anchor = target.partition("#")
        file = path.parent / name if name else path
        if not file.exists():
            missing.append(target)
        elif anchor and file.suffix == ".md":
            headings = re.findall(r"^#+ (.*)$", file.read_text(encoding="utf-8"), flags=re.M)
            if anchor not in map(_slug, headings):
                missing.append(target)
    assert not missing


@pytest.mark.pami_group("general")
def test_the_images_of_the_documentation_exist():
    missing = [f"{path.name}: {target}" for path in (ROOT / "finalSphinxDocs").rglob("*.rst") if "_build" not in path.parts
               for target in re.findall(r"(?:figure::|image::|:img-bottom:) (\S+\.(?:jpg|png|gif))", path.read_text(encoding="utf-8"))
               if not ((ROOT / "finalSphinxDocs" / target[1:]) if target.startswith("/") else path.parent / target).exists()
               and path.name != "docstrings.rst"]
    assert not missing
    assert {file.stem for file in (ROOT / "finalSphinxDocs/images/patterns").glob("*.jpg")} == set(FAMILIES)


@pytest.mark.pami_group("general")
def test_every_algorithm_has_a_picture(capsys):
    assert len(ALGORITHMS) >= 158
    without = [name for name in ALGORITHMS if "pami-rules" not in (picture(name) or "")]
    assert not without
    assert "no picture" not in capsys.readouterr().out


@pytest.mark.pami_group("general")
def test_the_picture_marks_the_transactions_of_a_pattern():
    drawn = picture("PAMI.frequentPattern.basic.FPGrowth.FPGrowth")
    found = [re.sub(r"<[^>]*>", " ", item).split() for item in re.findall(r"<li>(.*?)</li>", drawn)]
    rows = [row.split() for row in re.findall(r'<tr data-in="([^"]*)"', drawn)]
    assert ["bread", "+", "butter", "3"] in found
    for number, words in enumerate(found):
        assert sum(str(number) in row for row in rows) == int(words[-1])
