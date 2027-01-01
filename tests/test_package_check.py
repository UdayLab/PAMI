"""Faults found by the check of the whole package in January 2027."""
import json
import os
import re
from pathlib import Path

import pytest

from PAMI import _databaseIO, feedback
from PAMI.agent import PAMIAgent, Policy, _advise, _profile, _select, _stability
from PAMI.agent._execute import run
from PAMI.agent._interpret import explanationText, facts
from PAMI.agent._registry import registry
from PAMI.agent.teaching import TeachingError, teach
from PAMI.agent._intent import _count
from PAMI.chat import _terminal
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
from PAMI.highUtilityPattern.basic.EFIM import EFIM

UTILITY = ["efimParallel", "HMiner", "UPGrowth", "EFIM"]


def write(tmp_path, text, name="d.txt"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def agent(tmp_path):
    return PAMIAgent(folder=tmp_path / "experiments", policy=Policy(tuner=False), approve=lambda *_: True)


# ---- files and items

def testAnItemWithSpacesStaysOneItem(tmp_path):
    miner = FPGrowth(write(tmp_path, "red wine\tcheese\nred wine\tcheese\n"), 2)
    miner.mine()
    miner.save(str(tmp_path / "p.json"), fileFormat="json")
    found = json.dumps(json.loads((tmp_path / "p.json").read_text(encoding="utf-8")), ensure_ascii=False)
    assert '"red wine"' in found and '"red"' not in found
    assert _databaseIO.patternItems("red wine\tcheese") == ["red wine", "cheese"]


def testAByteOrderMarkIsNoPartOfAnItem(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfa\tb\na\tb\n")
    miner = FPGrowth(str(path), 2)
    miner.mine()
    assert ("a", "b") in {tuple(sorted(key if isinstance(key, tuple) else key.split("\t"))) for key in miner.getPatterns()}


def testEveryTextFileIsOpenedWithAnEncoding():
    """Windows reads a file without it in the code page of the country, and Japanese names are lost."""
    root = Path(_databaseIO.__file__).parent
    wrong = []
    for path in root.rglob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            call = re.search(r"(?<![\w.])open\((?!\))[^#]*", line)
            if call and "used in place of" not in line and not line.lstrip().startswith(("#", ">>>", "...", '"', "'", "*")) and "def " not in line \
                    and re.search(r"""open\([^"'`]*,\s*["'][rwa]t?\+?["']\s*\)""", call.group()):
                wrong.append(f"{path.relative_to(root)}:{number}")
    assert not wrong


# ---- the agent

@pytest.mark.parametrize("name", UTILITY)
def testAMinUtilAsTextIsANumber(tmp_path, name):
    path = write(tmp_path, "a\tb:30:10\t20\na:10:10\nb:20:20\n")
    algorithm = next(key for key in registry() if key.startswith("PAMI.highUtilityPattern") and key.endswith("." + name))
    result = run(algorithm, path, {"minUtil": "20"}, tmp_path / "o.jsonl", "\t", 60, 4096)
    assert (result["status"], result["patterns"]) == ("ok", 3)


def testAUtilityIsNotCalledASupport(tmp_path):
    path = write(tmp_path, "bread\tmilk:30:10\t20\n" * 50 + "bread:10:10\n" * 50 + "milk:20:20\n" * 50)
    result = agent(tmp_path).run(database=path, spec={"family": "highUtilityPattern", "parameters": {"minUtil": 100}})
    found, _ = facts(result, [(("bread", "milk"), [1500])], None)
    assert list(found[0]["measures"]) == ["Utility"] and "timesMoreThanIndependent" not in found[0]
    large = explanationText([dict(found[0], measures={"Utility": 8641969}, explanation="", basis="none", citations=[])])
    assert "Utility 8641969" in large


def testNegativePricesHideNoPattern(tmp_path):
    rows = "".join(f"r{number},bread,10\nr{number},coupon,-9\n" for number in range(5))
    path = write(tmp_path, "receipt,product,price\n" + rows, "sales.csv")
    result = agent(tmp_path).run(
        database=path, spec={"family": "highUtilityPattern", "parameters": {"minUtil": 20}},
        preparation={"transaction": "receipt", "item": "product", "price": "price"})
    assert result.state == "COMPLETED" and result.getPatterns() == {("bread",): [50]}


def testWhereKeepsAColumnThatIsStillNeeded(tmp_path):
    rows = "".join(f"r{number},2026-01-0{day},{item}\n" for number in range(4) for day in (1, 2) for item in "ab")
    result = agent(tmp_path).run(
        database=write(tmp_path, "receipt,date,item\n" + rows, "t.csv"), spec={"family": "frequentPattern", "parameters": {"minSup": 2}},
        preparation={"transaction": "receipt+date", "item": "item", "where": "date=2026-01-01"})
    assert result.state == "COMPLETED" and result.getPatterns()[("a", "b")] == [4]


def testCountsAreScaledToASample(tmp_path):
    lines = "".join("a\tb\tc\n" if number % 2 else "a\tb\n" if number % 3 else "d\n" for number in range(6000))
    path = write(tmp_path, lines)
    profile = _profile.profile(path)
    seen = []
    original = _select.run

    def spy(algorithm, database, parameters, *rest):
        seen.append(parameters)
        return original(algorithm, database, parameters, *rest)

    _select.run = spy
    try:
        _select.adviseMinSup("PAMI.highUtilityFrequentPattern.basic.HUFIM.HUFIM", path, profile, tmp_path, (1, 5), extra={"minUtil": 600})
    finally:
        _select.run = original
    assert seen[0]["minUtil"] == 200
    assert "inSample" in _advise.advise.__code__.co_names or any(
        "inSample" in getattr(part, "co_names", ()) for part in _advise.advise.__code__.co_consts)


def testAMatrixOfZerosAndOnesHasNoStabilityTest():
    entry = registry()["PAMI.frequentPattern.binary.BinaryECLAT.BinaryECLAT"]
    assert "matrix" in _stability.applicable(entry)


def testANameWithAColonIsAnItem(tmp_path):
    found = _profile.profile(write(tmp_path, "DVD: Alien\tbread\nDVD: Alien\tbread\n"), kind="transactional")
    assert (found["kind"], found["items"], found["transactions"]) == ("transactional", 2, 2)


def testTimestampsAreNoItems(tmp_path):
    path = write(tmp_path, "1\ta\tb:3:1\t2\n2\ta\tb:3:1\t2\n3\ta:5:5\n")
    found = _profile.profile(path)
    assert found["kind"] == "temporalUtility"
    result = agent(tmp_path).run(database=path, spec={"family": "highUtilityPattern", "parameters": {"minUtil": 4}})
    assert result.state == "COMPLETED"
    assert result.getPatterns() == {("a",): [7], ("b",): [4], ("a", "b"): [6]}


# ---- lessons, requests and feedback

def testALessonCountsTransactions(tmp_path):
    lesson = teach("periodic", database=write(tmp_path, "1\ta\tb\n1\ta\tc\n2\ta\n5\ta\tb\n"), minSup=2, maxPer=3)
    assert lesson["agrees"]
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbfa\tb\na\tb\n")
    assert teach("frequent", database=str(path), minSup=2)["agrees"]
    with pytest.raises(TeachingError, match="whole number"):
        teach("periodic", maxPer=0.5)


def testALargeNumberIsWrittenInFull():
    assert _count(1234567) == "1234567 lines"


def testAnAddressOfFeedbackHasALimit():
    assert len(feedback.address("good", "\u3042" * 2000)) < 8000


@pytest.mark.parametrize("text, words", [
    (r"/add C:\data\shop.txt", ["/add", r"C:\data\shop.txt"]),
    ("minSup=2 name=\"a b\"", ["minSup=2", "name=a b"]),
    ("it's here", ["it's", "here"])])
def testACommandKeepsPathsAndApostrophes(text, words):
    assert _terminal.splitWords(text) == words


def testTheSearchOfACommandKeepsItsQuotationMarks():
    assert _terminal.splitWords('R1 csv "a, b" => c', 2) == ["R1", "csv", '"a, b" => c']


def testUtilitiesOfEFIMAreUnchanged(tmp_path):
    miner = EFIM(write(tmp_path, "a\tb:30:10\t20\na:10:10\n"), 20)
    miner.mine()
    assert sorted(miner.getPatterns().values()) == [20, 20, 30]


def testASequenceWithAnotherSeparatorIsSavedItemByItem():
    assert _databaseIO.patternItems("a b,-1,c,-2", True, ",") == ["a b", "-1", "c", "-2"]


@pytest.mark.parametrize("size", ["windowSize", "paneSize"])
def testAWindowWithoutPanesIsRefused(tmp_path, size):
    from PAMI.highUtilityPatternsInStreams.SHUGrowth import SHUGrowth

    sizes = dict({"windowSize": 2, "paneSize": 2}, **{size: 0})
    with pytest.raises(ValueError, match=f"{size} must be greater than 0"):
        SHUGrowth(write(tmp_path, "a:1:1\n"), str(tmp_path / "o.txt"), 1, sep="\t", **sizes)


# ---- after the review of the corrections

def testATextThatIsNoNumberIsAskedFor(tmp_path):
    path = write(tmp_path, "a\tb:30:10\t20\n" * 3)
    result = agent(tmp_path).run(database=path, spec={"family": "highUtilityPattern", "parameters": {"minUtil": "abc"}})
    assert result.state == "REQUIRES_USER_INPUT"


@pytest.mark.parametrize("expression, value", [("1234567890123/1", 1234567890123.0), ("33333333333333/2", 16666666666666.5), ("0.1+0.2", 0.3)])
def testACalculationKeepsItsDigits(expression, value):
    from PAMI.chat._intent import calculate

    assert calculate(expression) == value


@pytest.mark.skipif(os.name == "nt", reason="a backslash separates the folders of a path")
def testAnEscapedPathOfAShell():
    assert _terminal.splitWords(r"/add /tmp/x/my\ file\'s.txt dataset") == ["/add", "/tmp/x/my file's.txt", "dataset"]


def testATableForExcelKeepsTextsWithAnEqualsSign(tmp_path):
    pytest.importorskip("openpyxl")
    import pandas

    _databaseIO.saveTable(pandas.DataFrame({"A": ["=1+1", "x"]}), str(tmp_path / "t.xlsx"), "xlsx")
    assert list(pandas.read_excel(tmp_path / "t.xlsx")["A"]) == ["=1+1", "x"]


def testItemsThatAreNumbersGetTheirMinimumSupport():
    import pandas
    from PAMI.extras.calculateMISValues.usingBeta import usingBeta

    from PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth import CFPGrowth

    frame = pandas.DataFrame({"Transactions": [[1.0, 2.0], [1.0], [2.0, 1.0]]})
    found = usingBeta(frame, 0.5, 1, "\t")
    found.calculateMIS()
    miner = CFPGrowth(frame, found.getMISDataFrame())
    miner.mine()
    assert len(miner.getPatterns()) == 3


def testAQuotationMarkInANameIsFound():
    from PAMI.agent import _search

    assert _search.parse('"5"" pipe", bread').all == ['"5" pipe', "bread"]


def testColonsInNamesOfATemporalDatabase(tmp_path):
    path = write(tmp_path, "1\tbread\tDVD: Alien\n2\tbread\tmilk\n3\tDVD: Alien\tDVD: Brazil\n5\tmilk\n6\tbread\n")
    assert _profile.profile(path)["items"] == 4
    assert len(_advise.periods(path, "\t", True)) == 4


def testTheReportNamesTheFileOfTheUser(tmp_path):
    path = write(tmp_path, "1\ta\tb:3:1\t2\n2\ta\tb:3:1\t2\n", "mine.txt")
    result = agent(tmp_path).run(database=path, spec={"family": "highUtilityPattern", "parameters": {"minUtil": 4}})
    assert "mine.txt" in (result.experiment.folder / "report.md").read_text(encoding="utf-8")


def testTheChatTakesATableInAnotherEncoding(tmp_path, monkeypatch):
    import io

    from PAMI.chat import _mining, _tools
    from PAMI.chat._store import Store

    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    chat = Store().create(_tools.SYSTEM_PROMPT, _tools.TOOLS)
    data = ("\u4f1d\u7968,\u5546\u54c1\n" + "".join(f"{number},\u9905\n{number},\u725b\u4e73\n" for number in range(5))).encode("cp932")
    assert _mining.addDataset(chat, "sales.csv", io.BytesIO(data), len(data), 10 ** 6)["profile"]["kind"] == "table"
    plain = "caf\u00e9\tbread\n".encode("latin-1") * 5
    with pytest.raises(_mining.MiningError, match="UTF-8"):
        _mining.addDataset(chat, "plain.txt", io.BytesIO(plain), len(plain), 10 ** 6)


def testValuesOfMinUtilThatAreNoOrdinaryNumbers(tmp_path):
    from PAMI.highUtilityPattern.basic.HMiner import HMiner

    path = write(tmp_path, "a\tb:30:10\t20\na:10:10\n")

    class Mine(HMiner):
        def __init__(self, file, least):
            super().__init__(file, minUtil=least, sep="\t")

    for miner, count in ((Mine(path, "20"), 3), (HMiner(path, "inf"), 0), (EFIM(path, "inf"), 0)):
        miner.mine()
        assert len(miner.getPatterns()) == count
    with pytest.raises(ValueError, match="percentage"):
        EFIM(path, "40%")


@pytest.mark.parametrize("value", ["nan", "inf", None, True])
def testAScaledTableAsksForAMinUtil(tmp_path, value):
    path = write(tmp_path, "receipt,product,price\n" + "".join(f"r{n},bread,1.5\nr{n},milk,2\n" for n in range(5)), "sales.csv")
    result = agent(tmp_path).run(database=path, spec={"family": "highUtilityPattern", "parameters": {"minUtil": value}},
                                 preparation={"transaction": "receipt", "item": "product", "price": "price"})
    assert "unexpected" not in str(result.summary())


def testANameThatBeginsWithAQuotationMark():
    assert _terminal.itemsIn('"""hi"" there", bread') == ['"hi" there', "bread"]


def testTablesInAnotherEncodingAreNeverMinedDirectly(tmp_path, monkeypatch):
    import io

    from PAMI.chat import _mining, _tools
    from PAMI.chat._store import Store

    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    chat = Store().create(_tools.SYSTEM_PROMPT, _tools.TOOLS)
    plain = ("\u4f1d\u7968,\u5546\u54c1\n" + "".join(f"r{n},\u30d1\u30f3\n" for n in range(6))).encode("cp932")
    found = _mining.addDataset(chat, "two.csv", io.BytesIO(plain), len(plain), 10 ** 6)
    assert found["profile"]["kind"] == "table" and "\u5546\u54c1" in _mining.preview(chat, found)[0]
    matrix = ("\u30d1\u30f3,\u725b\u4e73,x\n" + "1,0,1\n1,1,0\n" * 5).encode("cp932")
    found = _mining.addDataset(chat, "matrix.csv", io.BytesIO(matrix), len(matrix), 10 ** 6)
    with pytest.raises(_mining.MiningError, match="UTF-8"):
        _mining.propose(chat, found["id"], "PAMI.frequentPattern.binary.BinaryFPGrowth.BinaryFPGrowth", {"minSup": "5"})
