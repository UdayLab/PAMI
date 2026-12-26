"""Tests of PAMI.constraints: the validity constraints of the parameters, their check, and their documentation."""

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
    ("FPGrowth", {"minSup": "abc"}, "it is not a number"),
    ("FPGrowth", {"minSup": None}, "it is not a number"),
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
    assert "probability in (0, 1]" in iFile("PUFGrowth")


def test_every_docstring_section_is_current():
    process = subprocess.run([sys.executable, str(ROOT / "tools" / "docs" / "constraints.py"), "--check"],
                             capture_output=True, text=True, env=dict(__import__("os").environ, PYTHONPATH=str(ROOT)))
    assert process.returncode == 0, process.stdout + process.stderr


def test_the_section_is_in_the_class_docstring():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    doc = FPGrowth.__doc__
    assert "Validity constraints\n    --------------------\n    .. important::" in doc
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
            current = constraints.rule(entry["name"], name)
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

    with pytest.raises(InvalidThresholdError, match="must be a number"):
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
