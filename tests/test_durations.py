"""The base of a float duration: every CPU algorithm with a duration parameter (maxPer, maxSoPer, maxLa, ...) must
multiply a float by the size of the database that PAMI.constraints documents for it, the largest timestamp or the
number of transactions, so that the documentation and the code cannot diverge.

The database has the timestamps 2, 4, ..., 20, so that its largest timestamp (20) differs from its number of
transactions (10): a float duration of 0.3 must give the same patterns as the int 6 if the documented base is the
largest timestamp, and as the int 3 if it is the number of transactions, and the database is chosen so that the two
ints give different patterns.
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
    # the 34 CPU classes with a duration parameter: 16 multiply a float by the largest timestamp, 18 by the number
    # of transactions
    assert len(CASES) == 34
    bases = {constraints.durationBase(case.values[0]["id"], name) for case in CASES for name in case.values[1]}
    assert bases == {"timestamp", "transactions"}


@pytest.mark.parametrize("entry, names", CASES)
def test_float_duration_uses_the_documented_base(entry, names):
    documented = {name: constraints.durationBase(entry["id"], name) for name in names}
    found = _patterns(entry, {name: FRACTION for name in names})
    expected = _patterns(entry, {name: SIZES[documented[name]] for name in names})
    other = _patterns(entry, {name: SIZES["transactions" if documented[name] == "timestamp" else "timestamp"]
                              for name in names})
    assert expected != other, "the database does not distinguish the two bases for this algorithm"
    assert found == expected, f"{entry['name']}: a float {names} is not a proportion of {set(documented.values())}"


def test_absolute_maxPer_of_the_fuzzy_partial_periodic_miners():
    # FPPFPMiner and FPPFPTwoPhase read every maxPer (formerly maxIAT) as a duration in the unit of the timestamps,
    # a float included
    for name in ("FPPFPMiner", "FPPFPTwoPhase"):
        assert constraints.durationBase(name, "maxPer") is None
        assert constraints.check(name, maxPer=0.5) == {"maxPer": 0.5}
        assert constraints.check(name, maxPer=2.5) == {"maxPer": 2.5}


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
    assert constraints.durationBase("GPFgrowth", "maxPer") == "transactions"
    with pytest.raises(constraints.InvalidParameterError):
        constraints.durationBase("NoSuchMiner", "maxPer")
