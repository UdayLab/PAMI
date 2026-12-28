"""The code of the chapter "Learn in pictures" gives the output that its pages show, and its images exist."""
import doctest
import re
from pathlib import Path

import pytest

LEARN = Path(__file__).resolve().parents[1] / "finalSphinxDocs" / "learn"


@pytest.mark.parametrize("page", sorted(LEARN.glob("*.rst")), ids=lambda page: page.stem)
def test_the_page(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                                        # the examples write files
    result = doctest.testfile(str(page), module_relative=False, optionflags=doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS)
    assert not result.failed
    for image in re.findall(r"^\.\. figure:: (\S+)", page.read_text(encoding="utf-8"), re.M):
        assert (page.parent / image).is_file(), image
