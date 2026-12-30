"""Tests of PAMI.constraints: the validity constraints of the parameters, their check, and their documentation."""

import signal
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from PAMI import constraints

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PAMI" / "benchmark"))
import _common as benchmark  # noqa: E402


def _benchmarkCases():
    registry = benchmark.load_registry()
    for algorithm, typeName in sorted(benchmark.registered_algorithms(registry).items()):
        spec = registry["types"][typeName]
        for case in spec["cases"]:
            parameters = dict(case["params"])
            for name, source in spec.get("aliases", {}).items():
                if source in parameters:
                    parameters.setdefault(name, parameters[source])
            yield algorithm, case["name"], parameters


def test_valid_parameters_of_the_correctness_benchmark_are_accepted():
    """No rule may reject the parameters with which the benchmark checks an algorithm's correct results."""
    rejected = []
    for algorithm, case, parameters in _benchmarkCases():
        names = {item["parameter"] for item in constraints.constraints(algorithm)}
        try:
            constraints.check(algorithm, **{k: v for k, v in parameters.items() if k in names})
        except constraints.InvalidParameterError as error:
            rejected.append(f"{case}: {error}")
    assert not rejected


@pytest.mark.parametrize("algorithm, arguments, message", [
    ("FPGrowth", {"minSup": -1}, "minSup=-1 is invalid"),
    ("FPGrowth", {"minSup": 0}, "minSup=0 is invalid"),
    ("FPGrowth", {"minSup": 1.5}, "a float in (0, 1]"),
    ("FPGrowth", {"minSup": "abc"}, "it must be an int or a number with a decimal point"),
    ("FPGrowth", {"minSup": "1e-1"}, "it must be an int or a number with a decimal point"),
    ("FPGrowth", {"minSup": None}, "it is not a number"),
    # FPGrowth never had a parameter minsup, so that the name is not an alias of minSup there
    ("FPGrowth", {"minsup": 3}, "no parameter 'minsup'"),
    ("FPGrowth", {"iFile": "no_such_file.txt"}, "does not exist"),
    ("FPGrowth", {"sep": ""}, "non-empty"),
    ("PFPGrowth", {"maxPer": 0}, "a duration in the unit of the timestamps"),
    ("PFPGrowth", {"maxPer": 1.5}, "maxPer=1.5 is invalid"),
    ("CoMine", {"minAllConf": 1.2}, "(0, 1]"),
    ("RHUIM", {"minUR": 150}, "(0, 100]"),
    ("TSPIN", {"k": 2.5}, "an int of at least 1"),
    ("FTApriori", {"faultTolerance": -1}, "an int of at least 0"),
    ("cuGPPMiner", {"period": 3}, "ambiguous"),
    ("NoSuchMiner", {}, "no algorithm"),
])
def test_invalid_values_are_rejected_with_the_rule(algorithm, arguments, message):
    with pytest.raises(constraints.InvalidParameterError) as raised:
        constraints.check(algorithm, **arguments)
    assert message in str(raised.value)


@pytest.mark.parametrize("algorithm, arguments", [
    ("FPGrowth", {"minSup": 3}), ("FPGrowth", {"minSup": 0.2}), ("FPGrowth", {"minSup": "0.2"}),
    ("FPGrowth", {"minSup": 1.0}), ("PFPGrowth", {"minSup": 2, "maxPer": 5}), ("lift", {"minLift": 1.5}),
    ("leverage", {"minLev": -0.1}), ("FTApriori", {"faultTolerance": 0}), ("FPGrowth", {"timeout": None}),
    ("EFIM", {"minUtil": 100000}),
])
def test_valid_values_are_accepted(algorithm, arguments):
    assert constraints.check(algorithm, **arguments) == arguments


def test_check_accepts_the_class_itself_and_lists_every_problem():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    assert constraints.check(FPGrowth, minSup=3) == {"minSup": 3}
    with pytest.raises(constraints.InvalidParameterError) as raised:
        constraints.check("PFPGrowth", minSup=0, maxPer="x")
    assert len(raised.value.problems) == 2 and raised.value.algorithm == "PFPGrowth"


def test_input_invariants_follow_the_algorithms_own_description():
    def iFile(name):
        return next(item["constraint"] for item in constraints.constraints(name) if item["parameter"] == "iFile")

    assert "membership in [0, 1]" in iFile("FuzzyCMine")          # a fuzzy miner of a transactional family
    assert "int timestamp" in iFile("PFPGrowth")
    assert "transactionUtility" in iFile("EFIM")
    assert "probability in [0, 1], and an item of probability 0 does not occur" in iFile("PUFGrowth")


def test_every_docstring_section_is_current():
    process = subprocess.run([sys.executable, str(ROOT / "tools" / "docs" / "constraints.py"), "--check"],
                             capture_output=True, text=True, env=dict(__import__("os").environ, PYTHONPATH=str(ROOT)))
    assert process.returncode == 0, process.stdout + process.stderr


def test_the_section_is_in_the_class_docstring():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    doc = inspect.cleandoc(FPGrowth.__doc__)        # Python 3.13 and later strip the indentation themselves
    assert "Validity constraints\n--------------------\n.. important::" in doc
    assert constraints.describe("FPGrowth", ["minSup"]).splitlines()[0][2:] in " ".join(doc.split())


def test_rules_are_at_least_as_strict_as_the_constructor():
    """A value that passes check() is never rejected by the constructor's threshold check (PAMI._thresholds):
    every catalogued rule of a min.../max... parameter rejects 0 and a negative value."""
    from PAMI._thresholds import isThreshold
    from PAMI.agent._registry import registry

    lax = []
    for entry in registry().values():
        for parameter in entry["parameters"]:
            name = parameter["name"]
            current = constraints.rule(entry["id"], name)
            if not isThreshold(name) or current.kind == "free":
                continue
            if current.problem(0) is None or current.problem(-1) is None:
                lax.append(f"{entry['name']}.{name}")
    assert lax == []


def test_constructor_error_is_an_invalid_parameter_error():
    from PAMI import InvalidThresholdError
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    assert issubclass(InvalidThresholdError, constraints.InvalidParameterError)
    with pytest.raises(constraints.InvalidParameterError) as caught:
        FPGrowth("missing.txt", 0)
    assert caught.value.algorithm == "FPGrowth" and "minSup" in caught.value.problems[0]


def test_numpy_thresholds_are_read_as_python_numbers():
    import numpy

    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    miner = FPGrowth("missing.txt", numpy.float32(0.4))
    assert type(miner._minSupInput) is float and miner._minSupInput == 0.4
    assert type(FPGrowth("missing.txt", numpy.int64(3))._minSupInput) is int


def test_strings_are_read_as_the_algorithms_read_them():
    with pytest.raises(constraints.InvalidParameterError):
        constraints.check("FPGrowth", minSup="1e-1")
    assert constraints.check("FPGrowth", minSup="0.1") == {"minSup": "0.1"}


def test_constructor_rejects_what_mine_cannot_read(tmp_path):
    from PAMI import InvalidThresholdError
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth

    with pytest.raises(InvalidThresholdError, match="must be an int or a number with a decimal point, but '1e-1'"):
        FPGrowth("missing.txt", "1e-1")
    with pytest.raises(InvalidThresholdError, match="minSup is required"):
        FPGrowth("missing.txt", None)
    with pytest.raises(FileNotFoundError, match="missing.txt"):
        PFPGrowth(str(tmp_path / "missing.txt"), 2, 3).mine()


def test_a_whole_float_is_not_an_int():
    # FAE reads k=3.0 as 3.0 times the number of transactions
    with pytest.raises(constraints.InvalidParameterError, match="k=3.0"):
        constraints.check("FAE", k=3.0)
    assert constraints.check("FAE", k=3) == {"k": 3}


def test_errors_survive_pickling():
    import pickle

    from PAMI import InvalidThresholdError

    for error in (constraints.InvalidParameterError("FPGrowth", ["x", "y"]), InvalidThresholdError("m", "FPGrowth")):
        copy = pickle.loads(pickle.dumps(error))
        assert type(copy) is type(error) and copy.algorithm == "FPGrowth" and copy.problems == error.problems
        assert str(copy) == str(error)


def test_duration_base_is_stated_and_returned():
    assert constraints.durationBase("PFPGrowth", "maxPer") == "timestamp"
    assert constraints.durationBase("PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth.GPFgrowth",
                                    "maxPer") == "timestamp"
    assert constraints.durationBase("FPGrowth", "minSup") is None
    assert "a proportion of the largest timestamp" in constraints.describe("PFPGrowth", ["maxPer"])
    assert "a proportion of the largest timestamp" in constraints.describe("GPFgrowth", ["maxPer"])
    with pytest.raises(constraints.InvalidParameterError, match="a proportion of the largest timestamp"):
        constraints.check("GPFgrowth", maxPer=1.5)


def test_rule_resolves_the_algorithm_as_check_does():
    """rule() finds the override of an algorithm given by its class, its name or its class path alike, since
    OVERRIDES is keyed by the class name; an unknown or ambiguous name raises as in check()."""
    from PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth import GPFgrowth

    path = "PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth.GPFgrowth"
    for algorithm in (GPFgrowth, "GPFgrowth", path):
        assert constraints.rule(algorithm, "maxPer").kind == "duration"
    from PAMI.uncertainFrequentPattern.basic.TUFP import TUFP
    for algorithm in (TUFP, "TUFP", "PAMI.uncertainFrequentPattern.basic.TUFP.TUFP"):
        assert constraints.rule(algorithm, "minSup") == constraints.OVERRIDES[("TUFP", "minSup")]
    assert constraints.rule(GPFgrowth, "noSuchParameter").kind == "free"
    with pytest.raises(constraints.InvalidParameterError, match="no algorithm of that name"):
        constraints.rule("NoSuchMiner", "minSup")
    with pytest.raises(constraints.InvalidParameterError, match="ambiguous"):
        constraints.rule("cuGPPMiner", "maxPer")


@pytest.mark.parametrize("name", ["FFIMiner", "FCPGrowth", "FPFPMiner", "F3PMiner", "FFSPMiner", "FGPFPMiner"])
def test_numRegions_of_the_fuzzy_miners_is_a_number_of_regions(name):
    # numRegions (formerly k) is the number of fuzzy regions kept per item, and a value below 1 keeps every region
    assert constraints.check(name, numRegions=0) == {"numRegions": 0}
    assert constraints.check(name, numRegions=2) == {"numRegions": 2}
    assert "fuzzy regions kept per item" in constraints.describe(name, ["numRegions"])
    with pytest.raises(constraints.InvalidParameterError):
        constraints.check(name, numRegions=1.5)


def test_numRegions_of_cuFGPFPMiner_accepts_its_default():
    assert constraints.check("cuFGPFPMiner", numRegions=None) == {"numRegions": None}
    assert constraints.check("cuFGPFPMiner", numRegions=0) == {"numRegions": 0}


@pytest.mark.parametrize("name", ["GSpan", "TKG"])
def test_maxNumberOfEdges_accepts_its_default(name):
    assert constraints.check(name, maxNumberOfEdges=float("inf")) == {"maxNumberOfEdges": float("inf")}
    assert constraints.check(name, maxNumberOfEdges=1) == {"maxNumberOfEdges": 1}
    with pytest.raises(constraints.InvalidParameterError):
        constraints.check(name, maxNumberOfEdges=0)


def test_count_of_graphs_is_worded_as_a_count():
    assert "an int of at least 1 (a count of graphs)" in constraints.describe("GTCP", ["minSup"])


def test_every_default_value_satisfies_its_rule():
    # a default that check() rejects (keepCandidates=None, maxlen=inf) would make PAMI.agent refuse a valid call
    import importlib

    from PAMI.agent import registry

    wrong = []
    for path, entry in registry().items():
        if not entry["available"]:
            continue
        module, name = path.rsplit(".", 1)
        try:
            cls = getattr(importlib.import_module(module), name)
        except Exception:                               # an optional package that is missing
            continue
        for parameter in list(inspect.signature(cls.__init__).parameters.values())[1:]:
            if parameter.default is inspect.Parameter.empty or parameter.kind in (parameter.VAR_POSITIONAL,
                                                                                  parameter.VAR_KEYWORD):
                continue
            if constraints.rule(path, parameter.name).kind in ("file", "fileOrUrl", "localFile"):
                continue                                # a default output file need not exist
            if repr(parameter.default) == "instance_setting":
                continue                                # the limits of the Spark miners: a marker, not a value
            try:
                constraints.check(path, **{parameter.name: parameter.default})
            except constraints.InvalidParameterError as error:
                wrong.append(f"{path}: {error}")
    assert not wrong, "\n".join(wrong)


def _mineArgumentsOfTheRegistry():
    """{class name: [names of the arguments of mine() other than timeout and memoryLimitMB]} of every algorithm of
    the registry that can be imported."""
    import importlib

    from PAMI.agent._registry import registry

    found = {}
    for path, entry in registry().items():
        module, name = path.rsplit(".", 1)
        try:
            cls = getattr(importlib.import_module(module), name)
        except Exception:                               # an optional package that is missing
            continue
        method = next((getattr(cls, m) for m in ("mine", "startMine") if hasattr(cls, m)), None)
        if method is None:
            continue
        names = [p.name for p in list(inspect.signature(method).parameters.values())[1:]
                 if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and p.name not in ("timeout", "memoryLimitMB")]
        if names:
            found[entry["name"]] = names
    return found


def test_every_argument_of_mine_is_catalogued():
    """MINE_ARGUMENTS lists exactly the arguments of mine() that are not the limits shared by every mine()."""
    found = _mineArgumentsOfTheRegistry()
    assert found == {name: list(rules) for name, rules in constraints.MINE_ARGUMENTS.items()}


def test_arguments_of_mine_are_checked_when_passed_as_mine():
    assert constraints.check("Muse", mine={"minSup": 0.5, "epsilon": 0.1, "delta": 0.1, "mode": "exact",
                                           "seed": 3}) == {}
    assert constraints.check("ECLAT", minSup=2, mine={"memorySaver": False}) == {"minSup": 2}
    with pytest.raises(constraints.InvalidParameterError) as raised:
        constraints.check("Muse", mine={"minSup": 1.5, "mode": "fast", "seed": -1, "noSuch": 1})
    assert raised.value.problems == [
        "mine(minSup=1.5) is invalid: it must be in [0, 1]",
        "mine(mode='fast') is invalid: it must be one of 'auto', 'exact' or 'approximate'",
        "mine(seed=-1) is invalid: it must be an int of at least 0",
        "mine() has no catalogued argument 'noSuch' (its catalogued arguments are minSup, epsilon, delta, mode, seed)"]
    with pytest.raises(constraints.InvalidParameterError, match=r"minSup is an argument of mine\(\)"):
        constraints.check("Muse", minSup=0.5)
    with pytest.raises(constraints.InvalidParameterError, match="no catalogued argument 'memorySaver'"):
        constraints.check("FPGrowth", mine={"memorySaver": True})


def test_the_rules_of_mine_are_those_that_mine_enforces(tmp_path):
    """A value outside the catalogued range is also rejected by Muse.mine() itself, and a value inside it is not."""
    from PAMI.uncertainGraphMining.muse.muse import Muse

    graph = tmp_path / "graph.txt"
    graph.write_text("t # 0\nv 0 1\nv 1 2\ne 0 1 3 0.9\n")
    miner = Muse(str(graph))
    for name, bad in (("minSup", 1.5), ("epsilon", -0.1), ("delta", 1.1), ("mode", "fast")):
        arguments = {"minSup": 0.5, name: bad}
        with pytest.raises(constraints.InvalidParameterError):
            constraints.check("Muse", mine=arguments)
        with pytest.raises(ValueError):
            miner.mine(**arguments)
    arguments = {"minSup": 0.0, "epsilon": 1.0, "delta": 0.5, "mode": "exact", "seed": 0}
    constraints.check("Muse", mine=arguments)
    miner.mine(**arguments)


def test_the_section_of_muse_states_the_arguments_of_mine():
    section = constraints.docstringSection("Muse")
    assert ".. rubric:: Arguments of mine()" in section
    for name, state in (("minSup", "required"), ("epsilon", "default 0.1"), ("delta", "default 0.1"),
                        ("mode", "default 'auto'"), ("seed", "default None")):
        assert f"- ``{name}`` ({state}):" in section
    assert "not of the constructor, which therefore does not examine them;" in " ".join(section.split())
    assert ".. rubric::" not in constraints.docstringSection("FPGrowth")


def test_describe_lists_the_arguments_of_mine():
    """describe(), and so python -m PAMI.agent --constraints, listed only the constructor parameters, so that the
    thresholds of Muse, which are arguments of mine(), were invisible."""
    import subprocess
    import sys
    text = constraints.describe("Muse")
    assert "- ``minSup`` (argument of mine(), required): a number in [0, 1]" in text
    assert "- ``epsilon`` (argument of mine(), default 0.1)" in text
    assert "argument of mine()" not in constraints.describe("Muse", mine=False)
    assert constraints.describe("Muse", parameters=["seed"]).startswith("- ``seed`` (argument of mine(), default None)")
    assert "argument of mine()" not in constraints.describe("FPGrowth")
    printed = subprocess.run([sys.executable, "-m", "PAMI.agent", "--constraints", "Muse"], capture_output=True,
                             text=True, timeout=300).stdout
    assert "- ``minSup`` (argument of mine(), required)" in printed


@pytest.mark.parametrize("algorithm, parameter, accepted", [
    ("Muse", "iFile", "the name of a local file"), ("GSpan", "iFile", "the name of a local file"),
    ("TKG", "iFile", "the name of a local file"), ("PositionMining", "iFile", "a file name or a URL")])
def test_the_graph_miners_and_PositionMining_take_no_DataFrame(tmp_path, algorithm, parameter, accepted):
    """The rule of the input of Muse, GSpan, TKG and PositionMining said that a URL or a pandas DataFrame is accepted,
    although the graph miners open the file by its name (a TypeError for a DataFrame and a FileNotFoundError for a
    URL) and PositionMining reads a table from a file or a URL only."""
    import pandas as pd
    with pytest.raises(constraints.InvalidParameterError, match="a pandas DataFrame is not accepted: it must be "
                                                                + accepted):
        constraints.check(algorithm, **{parameter: pd.DataFrame({"Transactions": [["a"]]})})
    url = "https://example.org/database.txt"
    if algorithm == "PositionMining":
        assert constraints.check(algorithm, **{parameter: url})
        assert "a pandas DataFrame is not accepted" in constraints.rule(algorithm, parameter).text()
    else:
        with pytest.raises(constraints.InvalidParameterError, match="a URL is not accepted"):
            constraints.check(algorithm, **{parameter: url})
        assert "a URL or a pandas DataFrame is not accepted" in constraints.rule(algorithm, parameter).text()
    path = tmp_path / "database.txt"
    path.write_text("t # 0\n")
    assert constraints.check(algorithm, **{parameter: path})


def test_the_input_of_muse_is_a_database_of_uncertain_graphs():
    """The invariant of the input of Muse spoke of items; its probabilities belong to the edges of graphs, and
    muse.py drops an edge of probability 0."""
    text = constraints.constraints("Muse")[0]["constraint"]
    assert text.endswith("every edge carries an existential probability in [0, 1], and an edge of probability 0 is "
                         "dropped")
    assert "item" not in text


def test_check_reports_a_missing_required_argument_of_mine():
    from PAMI import constraints
    with pytest.raises(constraints.InvalidParameterError,
                       match=r"the required argument 'minSup' of mine\(\) is missing"):
        constraints.check("Muse", mine={"mode": "exact"})
    with pytest.raises(constraints.InvalidParameterError, match="'minSup' of mine"):
        constraints.check("Muse", mine={})
    # without mine= the arguments of mine() are not checked, as before mine= was introduced
    assert constraints.check("Muse") == {}
    assert constraints.check("Muse", mine={"minSup": 0.5}) == {}
    # an algorithm whose mine() takes no required argument accepts an empty mine=
    assert constraints.check("FPGrowth", mine={}, minSup=2) == {"minSup": 2}


def test_shown_dataFrame_is_pluralised():
    import pandas as pd
    from PAMI import constraints
    assert constraints._shown(pd.DataFrame({"a": [1]})) == "<DataFrame of 1 row and 1 column>"
    assert constraints._shown(pd.DataFrame({"a": [1, 2], "b": [3, 4]})) == "<DataFrame of 2 rows and 2 columns>"


def test_tkg_negative_k_runs_until_the_timeout(tmp_path):
    """The boilerplate said that a value outside the constraints can make the result empty or wrong, whereas a
    negative k makes TKG.mine() run until its timeout; the section of TKG now says so, and only that of TKG."""
    from PAMI.subgraphMining.topK.tkg import TKG
    path = tmp_path / "g.txt"
    path.write_text("t # 0\nv 0 1\nv 1 2\ne 0 1 1\nt # 1\nv 0 1\nv 1 2\ne 0 1 1\n")
    if hasattr(signal, "SIGALRM"):                 # without it (Windows), the timeout cannot end the wait for a queue
        with pytest.raises(TimeoutError):
            TKG(str(path), k=-1, timeout=1).mine()
    with pytest.raises(constraints.InvalidParameterError, match="k=-1 is invalid: it must be an int of at least 1"):
        constraints.check("TKG", k=-1)
    section = " ".join(constraints.docstringSection("TKG").split())
    assert "empty or wrong without an error, or, as a negative ``k`` does, make ``mine()`` run until its timeout" \
        in section
    assert "run until its timeout" not in constraints.docstringSection("FPGrowth")
