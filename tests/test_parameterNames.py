"""The names of the parameters: one canonical, camel-case name per concept, and the deprecated names still accepted.

Every algorithm names the input database ``iFile``, the minimum support ``minSup``, the maximum periodicity
``maxPer``, the minimum periodic support ``minPS``, the output file of ``save()`` ``outFile``, and so on
(``PAMI._parameterNames.CONCEPTS``). The names that some algorithms used before (``inputFile``, ``minsup``,
``period``, ``periodicSupport``, ``k`` for the number of fuzzy regions, ...) are deprecated aliases: a call that uses
one gives the same patterns as a call that uses the canonical name, with exactly one DeprecationWarning that names
both, a call that gives both raises TypeError, and the signature shows only the canonical names.
"""
import ast
import contextlib
import importlib
import inspect
import io
import re
import warnings
from pathlib import Path

import pandas as pd
import pytest

import PAMI
from PAMI import _parameterNames as names
from PAMI._parameterNames import ALIASES, CLASS_SPECIFIC_ALIASES, classAliases
from PAMI.agent._registry import registry
from PAMI.extras.inputOutputExamples import databases as exampleDatabases
from PAMI.extras.inputOutputExamples import registry as examples
from test_oop import _ancestorsStatically

ROOT = Path(PAMI.__file__).resolve().parent
CAMEL = re.compile(r"^[a-z][a-zA-Z0-9]*$")
# names that are not camel case but are the established symbols of their papers: the file of the minimum item
# supports (MIS) of the multiple minimum support miners and the scaling factor X of MMSBprefixSpan
NOT_CAMEL = {"MIS", "X"}
# PositionMining takes the minimum support before the database; the positions of parameters are not changed
DATABASE_NOT_FIRST = {"PositionMining"}
FUZZY = {"FFIMiner", "FCPGrowth", "FPFPMiner", "F3PMiner", "FFSPMiner", "FGPFPMiner", "cuFGPFPMiner"}

ENTRIES = registry()
AVAILABLE = {key: entry for key, entry in ENTRIES.items() if entry["available"]}
WITH_ALIASES = sorted(key for key, entry in ENTRIES.items() if entry.get("aliases"))


def _class(key):
    module, name = key.rsplit(".", 1)
    with contextlib.redirect_stdout(io.StringIO()):
        return getattr(importlib.import_module(module), name)


def _deprecations(caught):
    return [warning for warning in caught if issubclass(warning.category, DeprecationWarning)]


# ------------------------------------------------------------------------------------------------ the mechanism


class _Miner:
    @names.renamedParameters("period", "inputFile")
    def __init__(self, iFile, minPS, maxPer, sep="\t"):
        self.values = (iFile, minPS, maxPer, sep)


def test_an_old_keyword_is_passed_by_its_canonical_name_with_one_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        miner = _Miner("db.txt", 2, period=3)
    assert miner.values == ("db.txt", 2, 3, "\t")
    (warning,) = _deprecations(caught)
    assert str(warning.message) == ("_Miner: the parameter 'period' is deprecated and will be removed in a future "
                                    "version; use 'maxPer' instead.")
    assert warning.filename == __file__              # the warning points at the line of the caller


def test_old_and_new_keyword_together_raise_TypeError():
    with pytest.raises(TypeError, match="got the parameter 'maxPer' and its deprecated name 'period'"):
        _Miner("db.txt", 2, period=3, maxPer=3)
    with pytest.raises(TypeError, match="multiple values"):
        _Miner("db.txt", 2, 3, period=3)             # given by position and by the old keyword


def test_the_signature_shows_only_the_canonical_names_and_records_the_aliases():
    assert list(inspect.signature(_Miner).parameters) == ["iFile", "minPS", "maxPer", "sep"]
    assert names.parameterAliases(_Miner.__init__) == {"period": "maxPer", "inputFile": "iFile"}
    assert names.classAliases(_Miner) == {"__init__": {"period": "maxPer", "inputFile": "iFile"}}


def test_the_decorator_refuses_a_name_that_the_function_lacks():
    with pytest.raises(ValueError, match="has no parameter 'maxPer'"):
        names.renamedParameters("period")(lambda self, minPS: None)
    with pytest.raises(ValueError, match="still has the deprecated parameter 'period'"):
        names.withAliases(lambda self, period, maxPer: None, {"period": "maxPer"})
    with pytest.raises(KeyError):
        names.renamedParameters("k")                  # k has two meanings: it must be mapped explicitly


def test_canonicalName():
    from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner
    from PAMI.frequentPattern.topk.FAE import FAE
    assert names.canonicalName("period") == "maxPer" and names.canonicalName("maxPer") == "maxPer"
    assert names.canonicalName("k") == "k" and names.canonicalName("k", FAE) == "k"
    assert names.canonicalName("k", FFIMiner) == "numRegions"
    assert set(names.DATABASE_PARAMETERS) == {"iFile", "inputFile", "filePath", "iFile1", "datapath", "file_path"}
    assert "k" not in ALIASES and CLASS_SPECIFIC_ALIASES == {"k": "numRegions"}


def test_the_concepts_table_agrees_with_the_aliases():
    listed = {old: new for _, new, olds, _ in names.CONCEPTS for old in olds}
    assert {old: new for old, new in listed.items() if old != "k"} == ALIASES
    assert listed["k"] == "numRegions"
    assert all(CAMEL.match(new) for _, new, _, _ in names.CONCEPTS)


def test_an_old_keyword_is_validated_like_the_new_one():
    """The constructor checks a threshold given by its deprecated name: the aliases are applied before the check."""
    from PAMI import InvalidThresholdError
    from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    for value in (0, -1, "x"):
        with pytest.raises(InvalidThresholdError, match="maxPer"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                PPPGrowth("db.txt", 2, period=value)
        with pytest.raises(InvalidThresholdError, match="maxPer"):
            PPPGrowth("db.txt", 2, value)


@pytest.mark.parametrize("module, name, old, new", [
    ("PAMI.partialPeriodicPattern.closed.PPPClose", "PPPClose", "periodicSupport", "minPS"),
    ("PAMI.weightedFrequentRegularPattern.basic.WFRIMiner", "WFRIMiner", "WS", "minWS"),
    ("PAMI.weightedFrequentRegularPattern.basic.WFRIMiner", "WFRIMiner", "regularity", "maxPer"),
    ("PAMI.georeferencedPartialPeriodicPattern.basic.STEclat", "STEclat", "maxIAT", "maxPer")])
def test_the_renamed_thresholds_are_checked(module, name, old, new):
    """period, periodicSupport, regularity, WS and maxIAT were not checked by the constructor; as maxPer, minPS and
    minWS they are, so that 0, a negative value or a non-number is rejected (CHANGELOG, changes in behaviour)."""
    from PAMI import InvalidThresholdError
    cls = getattr(importlib.import_module(module), name)
    bound = {p: 1 for p in inspect.signature(cls).parameters if p not in ("timeout", "memoryLimitMB",
                                                                         "keepCandidates", "sep")}
    bound.update({name: "file.txt" for name in ("iFile", "nFile", "wFile") if name in bound})
    for value in (0, -2, "abc"):
        with pytest.raises(InvalidThresholdError, match=new):
            cls(**{**bound, new: value})
        with pytest.raises(InvalidThresholdError, match=new):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                cls(**{**{k: v for k, v in bound.items() if k != new}, old: value})


def test_deprecated_method_names_call_the_camel_case_methods():
    from PAMI._parameterNames import deprecatedMethod

    class Miner:
        def getNumberOfPatterns(self):
            return 3
        get_numberOfPatterns = deprecatedMethod("getNumberOfPatterns", "get_numberOfPatterns")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert Miner().get_numberOfPatterns() == 3
    (warning,) = _deprecations(caught)
    assert "get_numberOfPatterns() is deprecated" in str(warning.message) and "getNumberOfPatterns()" in str(
        warning.message)
    assert warning.filename == __file__


@pytest.mark.parametrize("module, name, old, new", [
    ("PAMI.highUtilityPattern.basic.EFIM", "EFIM", "sort_transaction", "_sortTransaction"),
    ("PAMI.highUtilityPattern.basic.UPGrowth", "UPGrowth", "PrintStats", "printStats"),
    ("PAMI.relativeHighUtilityPattern.basic.RHUIM", "RHUIM", "sort_transaction", "_sortTransaction"),
    ("PAMI.highUtilitySpatialPattern.topk.TKSHUIM", "TKSHUIM", "is_equal", "_isEqual"),
    ("PAMI.periodicFrequentPattern.topk.kPFPMiner.kPFPMiner", "kPFPMiner", "getPer_Sup", "_getPerSup"),
    ("PAMI.sequentialPattern.basic.GSP", "GSP", "list_split", "_listSplit"),
    ("PAMI.sequentialPattern.basic.SPAM", "SPAM", "DfsPruning", "_dfsPruning"),
    ("PAMI.sequentialPattern.basic.bitSPADE", "bitSPADE", "transform_binary", "_transformBinary"),
    ("PAMI.subgraphMining.basic.gspan", "GSpan", "get_label", "_getLabel"),
    ("PAMI.subgraphMining.topK.tkg", "TKG", "get_label", "_getLabel"),
    ("PAMI.contiguousFrequentPattern.basic.PositionMining", "PositionMining", "getPattern_positions",
     "getPatternPositions")])
def test_the_old_method_names_are_deprecated_aliases(module, name, old, new):
    cls = getattr(importlib.import_module(module), name)
    assert callable(getattr(cls, new))
    assert getattr(cls, old)._deprecatedAliasOf == new


def test_GSpan_get_label_still_works():
    from PAMI.subgraphMining.basic.gspan import GSpan
    miner = GSpan("graphs.txt", 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert miner.get_label("a") == miner._getLabel("a")
    assert len(_deprecations(caught)) == 1


# ----------------------------------------------------------------- every algorithm: the names of its parameters


def _saveParameters(key):
    """The parameters of the save() that the class defines itself or inherits from a PAMI class, from the source,
    so that the algorithms whose optional packages are missing are examined as well."""
    entry = ENTRIES[key]
    if entry["available"]:
        method = getattr(_class(key), "save", None)
        return [] if method is None else [p for p in inspect.signature(method).parameters if p != "self"]
    for _, cls in _ancestorsStatically(*key.rsplit(".", 1)):
        for method in cls.body:
            if isinstance(method, ast.FunctionDef) and method.name == "save":
                return [a.arg for a in method.args.args + method.args.kwonlyargs if a.arg != "self"]
    return []


@pytest.mark.parametrize("key", sorted(ENTRIES))
def test_every_parameter_has_its_canonical_camel_case_name(key):
    entry = ENTRIES[key]
    constructor = [p["name"] for p in entry["parameters"]]
    ofMine = [p["name"] for p in entry.get("mineParameters", [])]
    ofSave = _saveParameters(key)
    for method, parameters in (("__init__", constructor), ("mine", ofMine), ("save", ofSave)):
        for parameter in parameters:
            assert CAMEL.match(parameter) or parameter in NOT_CAMEL, f"{entry['name']}.{method}: {parameter}"
            assert parameter not in ALIASES, f"{entry['name']}.{method}: {parameter} -> {ALIASES[parameter]}"
    # k is the number of patterns of a top-k miner; the fuzzy miners call the number of fuzzy regions numRegions
    if "k" in constructor:
        assert entry["output"] == "topk", entry["name"]
    if "numRegions" in constructor:
        assert entry["name"] in FUZZY
    if "iFile" in constructor and entry["name"] not in DATABASE_NOT_FIRST:
        assert constructor[0] == "iFile", entry["name"]
    if ofSave:
        assert ofSave[0] == "outFile", entry["name"]
    # the aliases that the registry records map deprecated names to parameters that exist
    for method, aliases in entry.get("aliases", {}).items():
        existing = {"__init__": constructor, "mine": ofMine, "save": ofSave}[method]
        for old, new in aliases.items():
            assert old not in existing and new in existing, (entry["name"], method, old, new)
            special = "minSup" if (entry["name"], old) == ("TUFP", "k") else CLASS_SPECIFIC_ALIASES.get(old)
            assert ALIASES.get(old, special) == new


def test_the_aliases_of_the_registry():
    """The renames of round 8: every algorithm that had one of these names accepts it as a deprecated alias."""
    found = {(ENTRIES[key]["name"], method, old, new) for key in WITH_ALIASES
             for method, aliases in ENTRIES[key]["aliases"].items() for old, new in aliases.items()}
    expected = {
        ("PPPGrowth", "__init__", "period", "maxPer"), ("GThreePGrowth", "__init__", "period", "maxPer"),
        ("PPP_ECLAT", "__init__", "period", "maxPer"), ("k3PMiner", "__init__", "period", "maxPer"),
        ("parallel3PGrowth", "__init__", "period", "maxPer"), ("PPPClose", "__init__", "periodicSupport", "minPS"),
        ("Max3PGrowth", "__init__", "periodicSupport", "minPS"), ("PPGrowth", "__init__", "period", "maxPer"),
        ("cuGPPMiner", "__init__", "periodicSupport", "minPS"), ("gPPMiner", "__init__", "maxPeriod", "maxPer"),
        ("gPPMiner", "__init__", "filePath", "iFile"), ("gPFMinerBit", "__init__", "maxPeriod", "maxPer"),
        ("WFRIMiner", "__init__", "regularity", "maxPer"), ("WFRIMiner", "__init__", "WS", "minWS"),
        ("WFRIMiner", "__init__", "_wFile", "wFile"), ("STEclat", "__init__", "maxIAT", "maxPer"),
        ("FPPFPMiner", "__init__", "maxIAT", "maxPer"), ("FPPFPTwoPhase", "__init__", "maxIAT", "maxPer"),
        ("FPFPMiner", "__init__", "period", "maxPer"), ("SPPEclat", "__init__", "maxLA", "maxLa"),
        ("SPPGrowth", "__init__", "inputFile", "iFile"), ("GPUEFIM", "__init__", "inputFile", "iFile"),
        ("HMiner", "__init__", "iFile1", "iFile"), ("PositionMining", "__init__", "datapath", "iFile"),
        ("PositionMining", "__init__", "minsup", "minSup"), ("PositionMining", "__init__", "maxlength", "maxLength"),
        ("GTCP", "__init__", "minsup", "minSup"), ("GSpan", "__init__", "minSupport", "minSup"),
        ("Muse", "__init__", "file_path", "iFile"), ("Muse", "mine", "minsup", "minSup"),
        ("PrefixSpanPlus", "__init__", "maxlen", "maxLength"), ("SPADEPlus", "__init__", "maxlen", "maxLength"),
        ("spatialPrefixSpan", "__init__", "maxlen", "maxLength"), ("MMSBprefixSpan", "__init__", "maxlen", "maxLength"),
        ("cudaAprioriGCT", "__init__", "filePath", "iFile"), ("cudaEclatGCT", "__init__", "filePath", "iFile"),
        ("PGeoBitGrowth", "__init__", "fastio", "fastIO"), ("HUPMS", "__init__", "oFile", "outFile"),
        ("SHUGrowth", "__init__", "oFile", "outFile"), ("Apriori", "save", "seperator", "sep"),
        ("Apriori", "save", "oFile", "outFile"), ("GSpan", "save", "oFile", "outFile")}
    expected |= {(name, "__init__", "k", "numRegions") for name in FUZZY}
    if "PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth.parallelPFPGrowth" in ENTRIES:
        expected.add(("parallelPFPGrowth", "__init__", "numWorker", "numWorkers"))
    assert expected <= found, sorted(expected - found)


# ----------------------------------------------- every algorithm with aliases: the old keyword finds the same patterns


def _example(entry):
    for algorithm in examples.ALGORITHMS:
        if f"{algorithm.module}.{algorithm.className}" == entry["id"]:
            return algorithm
    return None


def _patterns(miner):
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    patterns = miner.getPatterns()
    return repr(sorted(patterns.items(), key=repr) if isinstance(patterns, dict) else patterns)


def _positional(entry, algorithm, folder):
    """The positional arguments and keywords with which PAMI.extras.inputOutputExamples constructs the algorithm."""
    database = folder / f"{algorithm.kind}.txt"
    exampleDatabases.writeDatabase(algorithm.kind, str(database))
    if algorithm.name == "PositionMining":
        return [4, str(database)], {}
    arguments = [str(database)]
    for argument in algorithm.arguments:
        if argument == "@output":
            arguments.append(str(folder / "stream.txt"))
        elif argument == "@sep":
            arguments.append(exampleDatabases.SEP)
        elif isinstance(argument, str) and argument.startswith("@"):
            companion = folder / f"{argument[1:]}.txt"
            exampleDatabases.writeDatabase(argument[1:], str(companion))
            arguments.append(str(companion))
        else:
            arguments.append(argument)
    keywords = dict(algorithm.keywords)
    if "sep" in inspect.signature(examples.load(algorithm)).parameters and "@sep" not in algorithm.arguments:
        keywords["sep"] = exampleDatabases.SEP
    return arguments, keywords


CONSTRUCTED = [key for key in WITH_ALIASES if key in AVAILABLE and "__init__" in ENTRIES[key]["aliases"]
               and _example(ENTRIES[key]) is not None]


@pytest.mark.parametrize("key", CONSTRUCTED)
def test_an_old_constructor_keyword_gives_the_same_patterns(key, tmp_path):
    entry = ENTRIES[key]
    cls = _class(key)
    arguments, keywords = _positional(entry, _example(entry), tmp_path)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        expected = _patterns(cls(*arguments, **keywords))
    assert not _deprecations(caught), "a positional call must not warn"
    bound = inspect.signature(cls).bind_partial(*arguments, **keywords).arguments
    for old, new in entry["aliases"]["__init__"].items():
        if new not in bound:
            continue                                  # a parameter with a default that the example leaves out
        given = {(old if name == new else name): value for name, value in bound.items()}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            miner = cls(**given)
        found = _deprecations(caught)
        assert len(found) == 1 and old in str(found[0].message) and new in str(found[0].message), (old, found)
        assert _patterns(miner) == expected, (entry["name"], old)
        with pytest.raises(TypeError, match=f"'{new}' and its deprecated name '{old}'"):
            cls(**given, **{new: bound[new]})


def test_the_fuzzy_number_of_regions(tmp_path):
    """numRegions (formerly k) of the fuzzy miners: the old keyword gives the same patterns as the new one, and k of
    a top-k miner keeps its name."""
    from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner
    from PAMI.frequentPattern.topk.FAE import FAE
    path = tmp_path / "fuzzy.txt"
    exampleDatabases.writeDatabase("fuzzy", str(path))
    expected = _patterns(FFIMiner(str(path), 4, numRegions=1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _patterns(FFIMiner(str(path), 4, k=1)) == expected
    assert len(_deprecations(caught)) == 1
    assert "k" in inspect.signature(FAE).parameters and "numRegions" not in inspect.signature(FAE).parameters


def test_save_with_the_old_keywords(tmp_path):
    from PAMI.frequentPattern.basic.Apriori import Apriori
    from PAMI.georeferencedFrequentPattern.basic.FSPGrowth import FSPGrowth
    database = tmp_path / "transactional.txt"
    exampleDatabases.writeDatabase("transactional", str(database))
    miner = Apriori(str(database), 8)
    _patterns(miner)
    miner.save(str(tmp_path / "new.csv"), sep=",")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        miner.save(oFile=str(tmp_path / "old.csv"), seperator=",")
    assert len(_deprecations(caught)) == 2           # one for each old name
    assert (tmp_path / "old.csv").read_bytes() == (tmp_path / "new.csv").read_bytes()
    with pytest.raises(TypeError, match="'outFile' and its deprecated name 'oFile'"):
        miner.save(oFile="a.csv", outFile="b.csv")
    # a save() inherited from an abstract base class of a family
    spatial = tmp_path / "spatial.txt"
    neighbours = tmp_path / "neighbours.txt"
    exampleDatabases.writeDatabase("transactional", str(spatial))
    exampleDatabases.writeDatabase("neighbours", str(neighbours))
    miner = FSPGrowth(str(spatial), str(neighbours), 6)
    _patterns(miner)
    miner.save(str(tmp_path / "a.csv"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        miner.save(oFile=str(tmp_path / "b.csv"))
    assert len(_deprecations(caught)) == 1
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


_GRAPHS = ("t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
           "t # 1\nv 0 1\nv 1 2\nv 2 2\ne 0 1 0 0.8\ne 0 2 0 0.6\n")


def test_muse_old_names_of_the_constructor_mine_and_save(tmp_path):
    from PAMI.uncertainGraphMining.muse.muse import Muse
    path = tmp_path / "graphs.txt"
    path.write_text(_GRAPHS)
    miner = Muse(str(path))
    expected = repr(sorted(miner.mine(minSup=0.25, seed=0, mode="exact"), key=repr))
    miner.save(str(tmp_path / "new.txt"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old = Muse(file_path=str(path))
        assert repr(sorted(old.mine(minsup=0.25, seed=0, mode="exact"), key=repr)) == expected
        old.save(oFile=str(tmp_path / "old.txt"))
    assert len(_deprecations(caught)) == 3
    assert (tmp_path / "old.txt").read_bytes() == (tmp_path / "new.txt").read_bytes()
    assert list(inspect.signature(Muse.mine).parameters)[1] == "minSup"


def test_gspan_and_positionmining_old_names(tmp_path):
    from PAMI.contiguousFrequentPattern.basic.PositionMining import PositionMining
    from PAMI.subgraphMining.basic.gspan import GSpan
    graphs = tmp_path / "graph.txt"
    exampleDatabases.writeDatabase("graph", str(graphs))
    expected = repr(_patterns(GSpan(str(graphs), 3)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert repr(_patterns(GSpan(str(graphs), minSupport=3))) == expected
    assert len(_deprecations(caught)) == 1
    dna = tmp_path / "dna.csv"
    exampleDatabases.writeDatabase("dnaSequences", str(dna))
    expected = _patterns(PositionMining(4, str(dna), 5))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _patterns(PositionMining(minsup=4, datapath=str(dna), maxlength=5)) == expected
    assert len(_deprecations(caught)) == 3


# --------------------------------------------------------------------- constraints, agent and assistant


def test_constraints_accept_an_old_name_and_say_so():
    from PAMI import constraints
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert constraints.check("PPPGrowth", minPS=2, period=3) == {"minPS": 2, "maxPer": 3}
        assert constraints.rule("PPPGrowth", "period") == constraints.rule("PPPGrowth", "maxPer")
        assert constraints.durationBase("WFRIMiner", "regularity") == "transactions"
        assert constraints.describe("PPPGrowth", parameters=["period"]).startswith("- ``maxPer``:")
        assert constraints.check("Muse", mine={"minsup": 0.5}) == {}
        assert constraints.rule("FFIMiner", "k") == constraints.rule("FFIMiner", "numRegions")
    messages = [str(w.message) for w in _deprecations(caught)]
    assert len(messages) == 6 and all("deprecated" in m for m in messages)
    assert "'period' is deprecated; the constraints of its new name 'maxPer' are used" in messages[0]
    with pytest.raises(constraints.InvalidParameterError, match="deprecated name of 'maxPer'"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            constraints.check("PPPGrowth", minPS=2, period=3, maxPer=3)
    # an algorithm that never had the old name does not accept it
    with pytest.raises(constraints.InvalidParameterError, match="no parameter 'period'"):
        constraints.check("PFPGrowth", minSup=2, period=3)
    # k of a top-k miner keeps its own rule
    assert constraints.rule("FAE", "k").kind == "positiveInt"


def test_the_docstring_lists_the_deprecated_names():
    from PAMI import constraints
    from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    sentence = "Deprecated parameter names: ``period`` (use ``maxPer``) and ``oFile`` of save() (use ``outFile``)."
    assert sentence in " ".join(PPPGrowth.__doc__.split())
    assert constraints.deprecatedNames("CoMine").startswith("Deprecated parameter names: ``oFile`` of save()")
    assert constraints.deprecatedNames("GenMax") == ""


def test_agent_and_assistant_translate_old_names():
    from PAMI.agent import _execute
    entry = next(e for e in ENTRIES.values() if e["name"] == "PPPGrowth")
    assert _execute.canonicalParameters(entry, {"minPS": 2, "period": 3}) == {"minPS": 2, "maxPer": 3}
    muse = ENTRIES["PAMI.uncertainGraphMining.muse.muse.Muse"]
    assert _execute.canonicalParameters(muse, {"minsup": 0.3}) == {"minSup": 0.3}
    fae = next(e for e in ENTRIES.values() if e["name"] == "FAE")
    assert _execute.canonicalParameters(fae, {"k": 3}) == {"k": 3}
    pfp = next(e for e in ENTRIES.values() if e["name"] == "PFPGrowth" and e["variant"] == "basic")
    assert _execute.canonicalParameters(pfp, {"period": 3}) == {"maxPer": 3}
    # a deprecated name of the database is kept, so that arguments() rejects it as a name of the database
    assert _execute.canonicalParameters(entry, {"inputFile": "x"}) == {"inputFile": "x"}


def test_the_schema_of_the_agent_names_only_canonical_parameters():
    from PAMI.agent._agent import thresholdNames
    offered = set(thresholdNames())
    assert not offered & set(ALIASES), offered & set(ALIASES)
    assert {"minSup", "maxPer", "minPS", "numRegions", "k"} <= offered


def test_the_agent_cli_accepts_an_old_threshold_name(capsys):
    from PAMI.agent import __main__ as cli
    assert cli.main(["--constraints", "PPPGrowth", "--period", "3"]) == 0
    captured = capsys.readouterr()
    assert "note: --period is deprecated; use --maxPer" in captured.err
    assert "- ``maxPer``:" in captured.out
    with pytest.raises(SystemExit):
        cli.main(["--constraints", "PPPGrowth", "--period", "3", "--maxPer", "3"])
