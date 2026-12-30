"""The two rules of PAMI._transactionRules, for every algorithm: a transaction without items is not part of the database,
and an item occurs at most once in a transaction."""
import contextlib
import importlib
import io
import warnings
from pathlib import Path

import pandas as pd
import pytest

import PAMI
from PAMI import _transactionRules as rules
from PAMI.extras.inputOutputExamples import databases, registry, run
from PAMI.frequentPattern.basic.Apriori import Apriori
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth

ALGORITHMS = [a for a in registry.ALGORITHMS if a.kind not in databases.TEXT_ONLY_KINDS]
IDS = [a.name for a in ALGORITHMS]


def without(*layouts):
    """The algorithms whose databases have none of the layouts; the modules are not loaded."""
    def layout(algorithm):
        parts = algorithm.module.split(".")
        return "binary" if parts[1:3] == ["frequentPattern", "binary"] else rules._LAYOUTS[parts[1]]
    return [pytest.param(a, id=a.name) for a in ALGORITHMS if layout(a) not in layouts]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("databases")
    found = {(kind, "txt"): str(folder / f"{kind}.txt") for kind in databases.KINDS}
    for (kind, _), path in found.items():
        databases.writeDatabase(kind, path)
    return found


def layoutOf(algorithm):
    return rules.layoutOf(object.__new__(registry.load(algorithm)))


def mined(algorithm, files, database, folder):
    """The patterns and the messages of the warnings of the first rule."""
    _, companions, sep = run.inputFor(algorithm, files, "txt")
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        miner = run.mine(run.construct(algorithm, database, companions, sep, str(folder / "stream.txt")))
    messages = [str(w.message) for w in given if issubclass(w.category, PAMI.EmptyTransactionWarning)]
    return run.patterns(miner, algorithm), messages


def linesOf(algorithm, files):
    with open(files[algorithm.kind, "txt"], encoding="utf-8") as file:
        return file.read().splitlines()


@pytest.mark.parametrize("algorithm", ALGORITHMS, ids=IDS)
def testEmptyTransactionsDoNotChangeTheResult(algorithm, files, tmp_path):
    layout, temporal = layoutOf(algorithm)
    lines = linesOf(algorithm, files)
    empty = ["", "   ", ""]
    if temporal:
        last = lines[-1].split(":")[0].split("\t")[0]
        empty = ["", "3", str(int(last) + 500)]
    if layout == "binary":
        empty = ["", "\t".join(["0"] * len(lines[1].split("\t"))), ""]
    first = 1 if layout in ("binary", "strings") else 0
    changed = [*lines[:first], empty[0], *lines[first:12], empty[1], *lines[12:], empty[2]]
    name = tmp_path / "with.txt"
    name.write_text("\n".join(changed) + "\n", encoding="utf-8")
    expected, none = mined(algorithm, files, files[algorithm.kind, "txt"], tmp_path)
    found, messages = mined(algorithm, files, str(name), tmp_path)
    assert expected and not none
    assert found == expected
    assert len(messages) == 1 and f"3 empty transactions, the first in line {first + 1}." in messages[0]


# an item may occur again in a sequence, and cannot occur twice in a row of a 0/1 matrix
@pytest.mark.parametrize("algorithm", without("sequence", "strings", "binary"))
def testARepeatedItemIsAnError(algorithm, files, tmp_path):
    layout, temporal = layoutOf(algorithm)
    lines = linesOf(algorithm, files)
    if layout == "timed":
        sections = [["2", "3", "2"], ["f", "f", "f"], ["1", "2", "3"]]
    elif layout == "items":
        sections = [lines[6].split("\t")]
        sections[0].append(sections[0][temporal])
    else:
        sections = [section.split("\t") for section in lines[6].split(":")]
        count = len(sections[0]) - temporal
        for k, section in enumerate(sections):                   # the first item again, with its values
            if len(section) == (len(sections[0]) if k == 0 else count):
                section.append(section[temporal if k == 0 else 0])
    lines[6] = ":".join("\t".join(section) for section in sections)
    name = tmp_path / "with.txt"
    name.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(PAMI.RepeatedItemError) as error:
        mined(algorithm, files, str(name), tmp_path)
    assert error.value.lines == [(7, lines[6])]
    assert "line 7" in str(error.value) and lines[6][:200] in str(error.value)


def frameOf(algorithm, files):
    """The example database as a data frame with the columns that the miner of the algorithm asks for."""
    layout, temporal = layoutOf(algorithm)
    if layout != "sections" or "(" in linesOf(algorithm, files)[0]:
        return databases.dataFrame(algorithm.kind)
    rows = [[section.split("\t") for section in line.split(":")] for line in linesOf(algorithm, files)]
    frame = pd.DataFrame({"Transactions": [row[0][temporal:] for row in rows]})
    if temporal:
        frame.insert(0, "TS", [int(row[0][0]) for row in rows])
    numbers = [[[float(x) if "." in x else int(x) for x in section] for section in row[1:]] for row in rows]
    if len(rows[0]) == 2:
        for name in ("uncertain", "fuzzyValues", "Utilities", "Weights"):
            frame[name] = [row[0] for row in numbers]
    else:
        frame["UtilitySum"] = [row[0][0] for row in numbers]
        frame["Utilities"] = [row[1] for row in numbers]
        if len(rows[0]) > 3:
            frame["PMUs"] = [row[2] for row in numbers]
    return frame


# the other layouts have no data frame of named columns; they are tested with files
@pytest.mark.parametrize("algorithm", without("sequence", "strings", "timed", "binary"))
def testEmptyRowsOfADataFrame(algorithm, files, tmp_path):
    frame = frameOf(algorithm, files)
    row = {name: [] if isinstance(frame[name].iloc[0], list) else "" if isinstance(frame[name].iloc[0], str)
           else frame[name].iloc[-1] for name in frame.columns}
    longer = pd.concat([frame.iloc[:5], pd.DataFrame([row]), frame.iloc[5:]], ignore_index=True)
    before = longer.copy(deep=True)
    expected, none = mined(algorithm, files, frame, tmp_path)
    found, messages = mined(algorithm, files, longer, tmp_path)
    assert expected and not none
    assert found == expected and len(messages) == 1 and "row 6" in messages[0]
    pd.testing.assert_frame_equal(longer, before)


def testProportionsReferToTheTransactionsWithItems(tmp_path):
    name = tmp_path / "d.csv"
    name.write_text("a\tb\n\n\n\na\n")
    miner = FPGrowth(str(name), 1.0)
    with pytest.warns(PAMI.EmptyTransactionWarning, match="imaginary item"):
        miner.mine()
    assert miner.getPatterns() == {("a",): 2}
    assert miner._iFile == str(name) and miner.getParameters()["iFile"] == str(name)
    with pytest.warns(PAMI.EmptyTransactionWarning):                 # a second run checks again
        miner.mine()
    assert miner.getPatterns() == {("a",): 2}


def testAnImaginaryItemMakesAnEmptyLineCount(tmp_path):
    name = tmp_path / "d.csv"
    name.write_text("a\tb\nnothing\na\nnothing\n")
    miner = FPGrowth(str(name), 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PAMI.EmptyTransactionWarning)
        miner.mine()
    assert miner.getPatterns() == {("a",): 2, ("nothing",): 2}


def testTheErrorShowsTheFirstFiveLines(tmp_path):
    name = tmp_path / "d.csv"
    name.write_text("a\tb\n" + "x\ty\tx \n" * 7)
    with pytest.raises(PAMI.RepeatedItemError, match="7 lines with a repeated item") as error:
        Apriori(str(name), 1).mine()
    assert [number for number, _ in error.value.lines] == [2, 3, 4, 5, 6]
    assert "and 2 more lines" in str(error.value) and "item 'x'" in str(error.value)
    assert isinstance(error.value, ValueError)


def testARepeatedItemInADataFrame():
    frame = pd.DataFrame({"TS": [1, 2], "Transactions": [["a"], ["b", "a", "b"]]})
    with pytest.raises(PAMI.RepeatedItemError, match="row 2, item 'b'"):
        PFPGrowth(frame, 1, 2).mine()


def testAnUnreadableUrlIsLeftToTheMiner(tmp_path, monkeypatch):
    monkeypatch.setattr(rules.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(rules._dbIO, "openUrl", lambda url, sep: io.BytesIO(b"\x80\x04pickle\n"))
    url = "http://127.0.0.1:9/d.pickle"
    with rules.checkedDatabase(url, "\t", "items", False, "parallelFPGrowth") as checked:
        assert checked == url
    assert not list(tmp_path.iterdir())


def testNoTemporaryFileIsLeft(tmp_path, monkeypatch):
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setattr(rules.tempfile, "tempdir", str(folder))
    name = tmp_path / "d.csv"
    name.write_text("a\n\na\n")
    with pytest.warns(PAMI.EmptyTransactionWarning):
        Apriori(str(name), 1).mine()
    name.write_text("a\ta\n\na\n")
    with pytest.raises(PAMI.RepeatedItemError):
        Apriori(str(name), 1).mine()
    assert not list(folder.iterdir())


def testEveryFamilyHasALayout():
    from PAMI._families import FAMILIES
    without = {name for name, family in FAMILIES.items() if name not in rules._LAYOUTS}
    assert without == {name for name, family in FAMILIES.items() if family[1] in ("graph", "rules")}


def rulesExample(name):
    page = (Path(__file__).parents[1] / "docs/data/rules.md").read_text(encoding="utf-8")
    return page.split(f"<!-- example: {name} -->\n```text\n")[1].split("```")[0]


@pytest.mark.parametrize("name, module, arguments, expected", [
    ("transactional", "frequentPattern.basic.FPGrowth.FPGrowth", (2,), "bread"),
    ("temporal", "periodicFrequentPattern.basic.PFPGrowth.PFPGrowth", (3, 2), "bread"),
    ("utility", "highUtilityPattern.basic.EFIM.EFIM", (55,), "bread,butter"),
    ("fuzzy", "fuzzyFrequentPattern.basic.FFIMiner.FFIMiner", (1,), "bread.High"),
    ("uncertain", "uncertainFrequentPattern.basic.PUFGrowth.PUFGrowth", (0.7,), "bread"),
    ("geo", "georeferencedFrequentPattern.basic.SpatialECLAT.SpatialECLAT", (2,), "Point(0 0),Point(0 1)"),
    ("sequence", "sequentialPattern.basic.PrefixSpan.PrefixSpan", (2,), "bread"),
    ("graph", "subgraphMining.basic.gspan.GSpan", (1.0,), "e 0 1 5")])
def testExamplesOfTheRulesPage(tmp_path, name, module, arguments, expected):
    path, className = module.rsplit(".", 1)
    files = [tmp_path / "d.txt"] + ([tmp_path / "n.txt"] if name == "geo" else [])
    for file, example in zip(files, (name, "neighbours")):
        file.write_text(rulesExample(example), encoding="utf-8")
    miner = getattr(importlib.import_module("PAMI." + path), className)(
        *map(str, files), *arguments, **({} if name == "graph" else {"sep": ","}))
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("error", PAMI.EmptyTransactionWarning)
        miner.mine()
    wanted = set(expected.split(","))
    assert any(wanted <= set(key) or all(item in str(key) for item in wanted) for key in miner.getPatterns())
