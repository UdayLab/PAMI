"""InvalidThresholdError: every threshold (minSup, maxPer, minPS, minUtil, ...) must be greater than 0, and a ratio
(minAllConf, minPR, ...) must lie in (0, 1]. The error is raised by the constructor, before any data is read."""
import contextlib
import importlib
import inspect
import io
import math
import os
import warnings

import pytest

import PAMI
from PAMI import InvalidThresholdError
from PAMI._thresholds import _RATIOS, checkThreshold, isThreshold
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
from PAMI.highUtilityPattern.basic.EFIM import EFIM
from PAMI.correlatedPattern.basic.CoMine import CoMine


def test_is_a_value_error():
    assert issubclass(InvalidThresholdError, ValueError)
    with pytest.raises(ValueError):
        FPGrowth("missing.txt", 0)


@pytest.mark.parametrize("value", [0, -1, -0.5, 0.0, "0", "-3", "0.0"])
def test_zero_and_negative_values_are_rejected(value):
    with pytest.raises(InvalidThresholdError, match=r"FPGrowth: minSup must be greater than 0.*at least 1"):
        FPGrowth("missing.txt", value)


@pytest.mark.parametrize("algorithm, name, hint", [
    ("FPGrowth", "minSup", "Use a value of at least 1, or, where FPGrowth reads minSup as a proportion, a decimal "
                           "number between 0 and 1."),
    ("PFPGrowth", "maxPer", "Use a value of at least 1, or, where PFPGrowth reads maxPer as a proportion"),
    ("FuzzyCMine", "minRF", "Use a number in (0, 1]."),           # a proportion only: no count is suggested
    ("FuzzyCMine", "minCS", "Use a number in (0, 1]."),
    ("TKG", "maxNumberOfEdges", "Use an int of at least 1."),
    ("RPGrowth", "minRec", "Use a number in [1, inf)."),
])
def test_the_hint_depends_on_the_rule_of_the_parameter(algorithm, name, hint):
    with pytest.raises(InvalidThresholdError) as error:
        checkThreshold(name, 0, algorithm)
    assert hint in str(error.value)
    if "(0, 1]" in hint:
        assert "at least 1" not in str(error.value)


def test_no_hint_for_an_absolute_measure():
    with pytest.raises(InvalidThresholdError) as error:
        EFIM("missing.txt", minUtil=0)
    assert str(error.value) == "EFIM: minUtil must be greater than 0, but 0 was given."


@pytest.mark.parametrize("value", [True, False, math.nan, [1], {"a": 1}])
def test_values_that_are_not_numbers_are_rejected(value):
    with pytest.raises(InvalidThresholdError, match="minSup must be a number, but"):
        FPGrowth("missing.txt", value)


@pytest.mark.parametrize("value", ["abc", "", "1e-1"])
def test_text_that_the_algorithms_cannot_read_is_rejected(value):
    """A str must hold an int or a number with a decimal point, as the algorithms read it with int() or float()."""
    with pytest.raises(InvalidThresholdError) as error:
        FPGrowth("missing.txt", value)
    assert str(error.value) == ("FPGrowth: minSup must be an int or a number with a decimal point, but "
                                f"{value!r} was given.")


@pytest.mark.parametrize("value", [1, 5, 0.05, 1.0, "3", "0.5", " 2 ", "40%", math.inf])
def test_counts_proportions_and_text_are_accepted(value):
    FPGrowth("missing.txt", value)


def test_every_threshold_is_checked_by_name_and_position():
    with pytest.raises(InvalidThresholdError, match="maxPer"):
        PFPGrowth("missing.txt", 5, 0)
    with pytest.raises(InvalidThresholdError, match="maxPer"):
        PFPGrowth("missing.txt", minSup=5, maxPer=-2)
    with pytest.raises(InvalidThresholdError, match="minUtil"):
        EFIM("missing.txt", minUtil=-1)


@pytest.mark.parametrize("value", [0, 1.5, "2", -0.1, "150%"])
def test_ratios_must_lie_in_zero_one(value):
    with pytest.raises(InvalidThresholdError, match=r"minAllConf is a ratio and must lie in the range \(0, 1\]"):
        CoMine("missing.txt", 2, value)


@pytest.mark.parametrize("value", [1e-9, 0.5, 1, "1.0", "50%"])
def test_ratios_in_range_are_accepted(value):
    CoMine("missing.txt", 2, value)


def test_leverage_is_exempt_and_none_is_accepted():
    # leverage lies in [-0.25, 0.25] and 0 means independence, so minLev is not checked
    assert not isThreshold("minLev")
    checkThreshold("minSup", None)


def test_wrong_arguments_keep_their_type_error():
    with pytest.raises(TypeError):
        FPGrowth()


def _algorithms():
    """Every importable algorithm class with at least one threshold parameter."""
    root = os.path.dirname(PAMI.__file__)
    found = []
    for directory, _, files in os.walk(root):
        relative = os.path.relpath(directory, os.path.dirname(root))
        if "benchmark" in relative or "extras" in relative:
            continue
        for name in files:
            if not name.endswith(".py") or name.startswith("_") or name == "abstract.py":
                continue
            module = (relative + "/" + name[:-3]).replace(os.sep, ".").replace("/", ".")
            try:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore")
                    loaded = importlib.import_module(module)
            except Exception:          # optional dependencies (CUDA, PySpark, ...) are missing
                continue
            for cname, cls in vars(loaded).items():
                if (inspect.isclass(cls) and cls.__module__ == module and not cname.startswith("_")
                        and any(hasattr(cls, m) for m in ("mine", "startMine"))):
                    params = [p for p in list(inspect.signature(cls.__init__).parameters.values())[1:]
                              if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
                    if any(isThreshold(p.name) for p in params):
                        found.append((module + "." + cname, cls, params))
    return found


ALGORITHMS = _algorithms()


def test_many_algorithms_are_found():
    assert len(ALGORITHMS) > 50


@pytest.mark.parametrize("name,cls,params", ALGORITHMS, ids=[a[0] for a in ALGORITHMS])
def test_every_algorithm_rejects_zero_for_every_threshold(name, cls, params):
    if cls.__name__ == "ADFPGrowth":         # only minSup is a threshold; maxRetries etc. are engine settings
        params = [p for p in params if p.name == "minSup" or not isThreshold(p.name)]
    for threshold in (p.name for p in params if isThreshold(p.name)):
        arguments = {}
        for p in params:
            if p.name == threshold:
                arguments[p.name] = 0
            elif isThreshold(p.name):
                arguments[p.name] = 0.5 if p.name in _RATIOS else 1
            elif p.default is inspect.Parameter.empty:
                arguments[p.name] = "missing.txt"
        with pytest.raises(InvalidThresholdError, match=threshold):
            with contextlib.redirect_stdout(io.StringIO()):
                cls(**arguments)
