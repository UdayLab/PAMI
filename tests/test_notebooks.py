"""The notebooks of the algorithms and tools: they agree with the docstrings, run without errors, and are in the menus."""
import json
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "docs"))
import notebooks  # noqa: E402

pytestmark = pytest.mark.pami_group("general")
ENTRIES, TOOLS = notebooks.algorithmEntries(), notebooks.toolEntries()
PARTS = 8


def test_there_is_one_notebook_for_every_algorithm():
    from PAMI.agent._registry import registry
    assert {f"{entry.module}.{entry.cls}" for entry in ENTRIES} == set(registry())
    names = [str(entry.path).lower() for entry in ENTRIES + TOOLS]
    assert len(set(names)) == len(names)                       # also on a computer that ignores the case of a letter


def test_the_notebooks_and_menus_are_up_to_date():
    assert not notebooks.stale(), "run python tools/docs/notebooks.py"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the notebooks are run in forked processes")
@pytest.mark.parametrize("part", range(PARTS))
def test_the_notebooks_run(part):
    # those of Spark have their own tests; they start a cluster for every notebook
    chosen = [entry for entry in (ENTRIES + TOOLS)[part::PARTS] if notebooks.runnable(entry) and entry.needs != "pyspark"]
    books = [["".join(cell["source"]) for cell in json.loads(entry.path.read_text(encoding="utf-8"))["cells"] if cell["cell_type"] == "code"]
             for entry in chosen]
    failed = {entry.name: result for entry, result in zip(chosen, notebooks.run(books)) if isinstance(result, str)}
    assert not failed


def test_a_stand_in_for_a_missing_package_is_not_a_package(monkeypatch):
    import types
    before = [notebooks.runnable(entry) for entry in ENTRIES]
    for name in ("pyspark", "numba"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    assert [notebooks.runnable(entry) for entry in ENTRIES] == before


def test_the_notebooks_are_valid_and_say_where_they_were_not_run():
    for entry in ENTRIES + TOOLS:
        book = json.loads(entry.path.read_text(encoding="utf-8"))
        text = "".join("".join(cell["source"]) for cell in book["cells"])
        printed = [cell for cell in book["cells"] if cell.get("outputs")]
        assert (book["nbformat"], book["nbformat_minor"]) == (4, 5)
        assert len({cell["id"] for cell in book["cells"]}) == len(book["cells"])
        assert f"{notebooks.COLAB}/{entry.path.relative_to(ROOT).as_posix()}" in text
        assert not re.search(r":(?:math|class|meth|func|mod|ref|doc):`|^\.\. \w+::|\0", text, re.M), entry.name
        gpu = entry.needs in ("cudf", "cupy", "pycuda")
        assert ("were not run there" in text) == gpu
        assert not (gpu and printed)
        assert printed or gpu or entry.family is None, entry.name


def test_the_menu_has_a_button_for_every_notebook():
    readme = (ROOT / "notebooks/README.md").read_text(encoding="utf-8")
    assert all(f"{notebooks.COLAB}/{entry.path.relative_to(ROOT).as_posix()}" in readme for entry in ENTRIES + TOOLS)
    assert "(notebooks/README.md)" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_markdown_of_a_docstring():
    text = "As in :class:`~PAMI.a.B` [1]_, ``x``  is :math:`|X| \\cap Y`.\n\n.. math::\n\n   a_1 = b\n\nEnd.\n\n.. code-block:: console\n\n   $ ls\n"
    assert notebooks.markdown(text) == ("As in `B` [1], `x`  is $|X| \\cap Y$.\n\n$$\na_1 = b\n$$\n\nEnd.\n\n```shell\n$ ls\n```")
