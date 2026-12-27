"""The website (docs/): its worked examples are what PAMI returns, and its links lead somewhere."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "tools" / "docs"))
import generate_samples as samples  # noqa: E402

from PAMI.agent import _execute, _validate  # noqa: E402
from PAMI.agent._registry import registry  # noqa: E402

PAGES = {page.name: page for page in samples.PAGES}


def test_the_pages_are_up_to_date():
    stale = [str(path.relative_to(ROOT)) for path, text in samples.files().items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert not stale, "run python tools/docs/generate_samples.py"


@pytest.mark.parametrize("name", PAGES)
def test_the_patterns_satisfy_the_independent_definition(name, tmp_path):
    page = PAGES[name]
    entry = registry()[f"PAMI.{page.algorithm}.{page.algorithm.rsplit('.', 1)[1]}"]
    names = [p["name"] for p in entry["parameters"]][1:]
    parameters = dict(zip(names, (str(DOCS / "samples" / file) for file in page.files[1:])), **page.arguments)
    database = DOCS / "samples" / page.files[0]
    result = _execute.run(entry["id"], database, parameters, tmp_path / "patterns.jsonl", "\t", 120, 4096)
    assert result["status"] == "ok", result

    def noRun(*arguments):
        raise AssertionError("a small database is compared with the result itself")

    checked = _validate.validate(entry, result, database, parameters, tmp_path, noRun, sep="\t")
    assert checked["status"] == "validated", checked
    with open(result["output"]) as file:
        patterns = [json.loads(line)["items"] for line in file]
    assert f"PAMI finds {len(patterns)} patterns" in (DOCS / f"{name}.md").read_text(encoding="utf-8")
    assert max(map(len, patterns)) >= 2                       # an example with single items only teaches nothing


def _slug(heading):
    return re.sub(r"[^\w\- ]", "", re.sub(r"<[^>]+>", "", heading).strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("path", sorted(DOCS.rglob("*.md")), ids=lambda path: str(path.relative_to(DOCS)))
def test_the_links_within_the_repository_exist(path):
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    targets = re.findall(r"\]\(([^)\s]+)", text) + re.findall(r"(?:href|src)=\"([^\"]+)\"", text)
    missing = []
    for target in targets:
        target = re.sub(r"^https://udaylab\.github\.io/PAMI/(.*)\.html", rf"{DOCS}/\1.md", target)
        # a notebook or a file of the main branch, also when it is opened in Google Colab
        found = re.match(r"https://(?:colab\.research\.google\.com/github|github\.com)/UdayLab/PAMI/blob/main/([^#?]+)",
                         target)
        target = str(ROOT / found.group(1)) if found else target
        if re.match(r"(https?|mailto):", target):
            continue
        name, _, anchor = target.partition("#")
        file = (path.parent / name).resolve() if name else path
        # GitHub Pages publishes docs/ only, so that a relative link must not leave this folder
        if not file.exists() or not found and DOCS not in file.parents and file != DOCS:
            missing.append(target)
        elif anchor and file.suffix == ".md":
            headings = re.findall(r"^#+ (.*)$", file.read_text(encoding="utf-8"), flags=re.M)
            if anchor not in map(_slug, headings):
                missing.append(target)
    assert not missing


def test_no_page_holds_a_template():
    # GitHub Pages renders {{ }} and {% %} as Liquid templates; an error in one page stops the build of the website
    for path in DOCS.rglob("*.md"):
        text = re.sub(r"\{% raw %\}.*?\{% endraw %\}", "", path.read_text(encoding="utf-8"), flags=re.S)
        assert "{{" not in text and "{%" not in text, path
