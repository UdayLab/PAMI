"""The base of a float duration: every CPU algorithm with a duration parameter (maxPer, maxSoPer, maxLa, ...) must
multiply a float by the largest timestamp of the database, and not by its number of transactions.

The database has the timestamps 2, 4, ..., 20, so that its largest timestamp (20) differs from its number of
transactions (10): a float duration of 0.3 must give the same patterns as the int 6, and the database is chosen so that
the int 3, the same proportion of the transactions, gives different patterns.
"""

import contextlib
import importlib
import io
import warnings

import pandas as pd
import pytest

from PAMI import constraints
from PAMI.agent._registry import registry

TIMESTAMPS = list(range(2, 21, 2))
TRANSACTIONS = [["a", "b", "c"], ["a", "b"], ["a", "c", "d"], ["b", "c", "e"], ["a", "b", "c", "e"], ["a", "d"],
                ["b", "c"], ["a", "b", "c", "d"], ["c", "e", "f"], ["a", "b", "e"]]
FRACTION = 0.3
SIZES = {"timestamp": round(FRACTION * max(TIMESTAMPS)), "transactions": round(FRACTION * len(TRANSACTIONS))}


def _database(entry):
    if entry["database"] == "fuzzy":
        terms = TRANSACTIONS
        if "Partial" in entry["family"]:                       # the representative terms item.region
            terms = [[f"{item}.L" for item in row] for row in TRANSACTIONS]
        return pd.DataFrame({"TS": TIMESTAMPS, "Transactions": terms,
                             "fuzzyValues": [[0.7] * len(row) for row in TRANSACTIONS]})
    if entry["database"] == "uncertain":
        return pd.DataFrame({"TS": TIMESTAMPS, "Transactions": TRANSACTIONS,
                             "uncertain": [[0.9] * len(row) for row in TRANSACTIONS]})
    return pd.DataFrame({"TS": TIMESTAMPS, "Transactions": TRANSACTIONS})


def _arguments(entry, durations):
    arguments = {}
    for parameter in entry["parameters"]:
        name = parameter["name"]
        if name in durations:
            arguments[name] = durations[name]
        elif name == "iFile":
            arguments[name] = _database(entry)
        elif name == "nFile":
            arguments[name] = pd.DataFrame({"items": list("abcdef"), "Neighbours": [
                list("bc"), list("ac"), list("abd"), list("ce"), list("df"), list("e")]})
        elif name == "wFile":
            arguments[name] = pd.DataFrame({"items": list("abcdef"), "weight": [0.5] * 6})
        elif name in ("minSup", "minPS", "minWS"):
            arguments[name] = 2
        elif name in ("minAllConf", "minPR", "minRS", "relativePS"):
            arguments[name] = 0.5
        elif name == "k":
            arguments[name] = 3
        elif name == "minRec":
            arguments[name] = 1
        elif name == "maxPerAllConf":
            arguments[name] = 1.5
    return arguments


def _patterns(entry, durations):
    module, name = entry["id"].rsplit(".", 1)
    miner = getattr(importlib.import_module(module), name)(**_arguments(entry, durations))
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        miner.mine()
    return miner.getPatterns()


def _cases():
    cases = []
    for entry in registry().values():
        if entry["backend"] != "cpu":
            continue
        names = [p["name"] for p in entry["parameters"] if constraints.durationBase(entry["id"], p["name"])]
        if names:
            cases.append(pytest.param(entry, names, id=entry["id"]))
    return cases


CASES = _cases()


def test_every_duration_has_a_base():
    assert len(CASES) == 36                                    # the CPU classes with a duration parameter
    bases = {constraints.durationBase(case.values[0]["id"], name) for case in CASES for name in case.values[1]}
    assert bases == {"timestamp"}


@pytest.mark.parametrize("asText", [False, True], ids=["float", "str"])
@pytest.mark.parametrize("entry, names", CASES)
def test_float_duration_is_a_proportion_of_the_largest_timestamp(entry, names, asText):
    found = _patterns(entry, {name: str(FRACTION) if asText else FRACTION for name in names})
    expected = _patterns(entry, {name: SIZES["timestamp"] for name in names})
    other = _patterns(entry, {name: SIZES["transactions"] for name in names})
    assert expected != other, "the database does not distinguish the two sizes for this algorithm"
    assert found == expected, f"{entry['name']}: a float {names} is not a proportion of the largest timestamp"


def test_the_order_of_the_lines_does_not_change_a_proportion():
    for name in ("RPGrowth", "GPFgrowth", "SPPEclat", "STEclat"):
        entry, names = next(case.values for case in CASES if case.values[0]["name"] == name)
        arguments = _arguments(entry, {duration: FRACTION for duration in names})
        module, algorithm = entry["id"].rsplit(".", 1)
        results = []
        for frame in (arguments["iFile"], arguments["iFile"].iloc[::-1].reset_index(drop=True)):
            miner = getattr(importlib.import_module(module), algorithm)(**{**arguments, "iFile": frame})
            with contextlib.redirect_stdout(io.StringIO()):
                miner.mine()
            results.append({frozenset(str(key).split()): value for key, value in miner.getPatterns().items()})
        assert results[0] == results[1], name


def test_durationBase_is_None_for_a_parameter_the_algorithm_does_not_have():
    # the base is looked up for the resolved algorithm, not by the parameter name alone: FPGrowth has no maxPer, and
    # PFPGrowth has a maxPer but no period (a deprecated name only of the algorithms that had it, such as PPPGrowth)
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth

    assert constraints.durationBase("FPGrowth", "maxPer") is None
    assert constraints.durationBase("PFPGrowth", "period") is None
    assert constraints.durationBase("PFPGrowth", "minSup") is None
    assert constraints.durationBase("PFPGrowth", "maxPer") == "timestamp"
    assert constraints.durationBase(PFPGrowth, "maxPer") == "timestamp"
    assert constraints.durationBase("PAMI.periodicFrequentPattern.basic.PFPGrowth.PFPGrowth", "maxPer") == "timestamp"
    assert constraints.durationBase("GPFgrowth", "maxPer") == "timestamp"
    with pytest.raises(constraints.InvalidParameterError):
        constraints.durationBase("NoSuchMiner", "maxPer")
