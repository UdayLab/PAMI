"""The independent definitions of PAMI.agent: every CPU algorithm of PAMI must satisfy the definition of its family,
and a result that lacks a pattern, has one too many or a wrong value must be detected."""

import json
import random

import pytest

from PAMI import constraints
from PAMI.agent import PAMIAgent, Policy, _definitions, _execute, _validate, registry
from PAMI.extras.inputOutputExamples import databases
from PAMI.extras.inputOutputExamples import registry as examples

GEO = ("transactional", ["@neighbours", 6])
#: algorithms without an entry in PAMI.extras.inputOutputExamples: the kind of their database and their arguments
MORE = {
    "SpatialFPGrowth": GEO, "GeoBitGrowth": GEO, "GeoBitGrowthNoMerge": GEO, "GFPBitDFS": GEO, "GFPBitDFSPlus": GEO,
    "GFPCBitDFS": GEO, "GFPCBitDFSPlus": GEO, "GFPGrowthLocal": GEO, "GFPTidDFS": GEO, "GFPTidDFSPlus": GEO,
    "PGeoBitGrowth": GEO, "PGeoBitGrowth1": GEO, "GFSP_Miner": ("sequence", ["@neighbours", 8]),
    "SPPGrowth": ("temporal", [6, 6, 10]), "FPPFPMiner": ("terms", [2, 5, 2]), "FPPFPTwoPhase": ("terms", [2, 5, 2]),
    "confidence": ("patterns", [0.3]), "leverage": ("patterns", [0.01]), "lift": ("patterns", [1.0]),
    "Muse": ("uncertainGraph", [0.4]), "GTCP": ("graph", [2, 0.2, 0.5, 0.6])}
CHANGED = {"GThreePGrowth": [5, 6, 0.3], "PositionMining": [20], "RHUIM": ["@", 40, 20]}
UNCERTAIN_GRAPHS = ("t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
                    "t # 1\nv 0 1\nv 1 2\ne 0 1 0 0.9\nt # 2\nv 0 1\nv 1 1\nv 2 1\ne 0 1 0 0.5\ne 1 2 0 0.5\n")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("definitions")
    for kind in databases.KINDS:
        databases.writeDatabase(kind, str(folder / f"{kind}.txt"))
    (folder / "uncertainGraph.txt").write_text(UNCERTAIN_GRAPHS)
    draw = random.Random(4)
    with open(folder / "terms.txt", "w") as file:
        for stamp in range(1, 60):
            items = [f"{item}.{draw.choice(['low', 'high'])}" for item in "abcde" if draw.random() < 0.6] or ["a.low"]
            degrees = [f"{draw.randint(1, 100) / 100}" for _ in items]
            file.write("\t".join([str(stamp), *items]) + ":" + "\t".join(degrees) + "\n")
    run = _execute.run("PAMI.frequentPattern.basic.FPGrowth.FPGrowth", folder / "transactional.txt", {"minSup": 6},
                       folder / "fp.jsonl")
    with open(run["output"]) as file, open(folder / "patterns.txt", "w") as out:
        for record in map(json.loads, file):
            out.write("\t".join(record["items"]) + f":{record['values'][0] / 40}\n")
    return folder


def _example(entry):
    """(kind, arguments) of an example run of an algorithm, or None."""
    if entry["name"] in MORE and (entry["name"] != "SPPGrowth" or "Dump" in entry["id"]):
        return MORE[entry["name"]]
    known = next((a for a in examples.ALGORITHMS if f"{a.module}.{a.className}" == entry["id"]), None)
    if known is None:
        return None
    arguments = CHANGED.get(entry["name"], [a for a in known.arguments if a != "@sep"])
    return known.kind, [a for a in arguments if a != "@"]


def _run(folder, work, entry, proportions=False):
    kind, arguments = _example(entry)
    options = ("iFile", "timeout", "memoryLimitMB", "verbose", "keepCandidates")
    names = [p["name"] for p in entry["parameters"] + entry.get("mineParameters", []) if p["name"] not in options]
    values = [str(work / "stream.txt") if a == "@output" else str(folder / f"{a[1:]}.txt")
              if isinstance(a, str) else a for a in arguments]
    sep = "," if kind == "dnaSequences" else "\t"
    database, parameters = folder / f"{kind}.txt", dict(zip(names, values))
    if proportions:
        size = len(_definitions.read(entry, database, sep)[1])
        parameters = {name: value / size if type(value) is int and value < size and
                      constraints.rule(entry["id"], name).kind == "countOrFraction" else value
                      for name, value in parameters.items()}
    result = _execute.run(entry["id"], database, parameters, work / "patterns.jsonl", sep, 120, 4096)
    assert result["status"] == "ok", result
    return result, database, parameters, sep


def _noRun(*arguments):
    raise AssertionError("a small database is compared with the result itself")


AVAILABLE = sorted(i for i, entry in registry().items() if entry["backend"] == "cpu" and entry["available"])


def test_every_family_has_a_definition():
    from PAMI._families import FAMILIES

    assert all(_definitions.defined(entry) for entry in registry().values())
    assert {entry["family"] for entry in registry().values()} == set(FAMILIES)
    without = {registry()[i]["name"] for i in AVAILABLE if _example(registry()[i]) is None}
    assert without <= {"efimParallel", "parallelPFPGrowth"}, without           # they need joblib and Spark


@pytest.mark.parametrize("algorithm", [i for i in AVAILABLE if _example(registry()[i])])
def test_algorithm_satisfies_its_definition(folder, tmp_path, algorithm):
    entry = registry()[algorithm]
    result, database, parameters, sep = _run(folder, tmp_path, entry)

    def status(records):
        with open(result["output"], "w") as file:
            file.writelines(json.dumps(record) + "\n" for record in records)
        checked = dict(result, patterns=len(records))
        return _validate.validate(entry, checked, database, parameters, tmp_path, _noRun, sep=sep)

    with open(result["output"]) as file:
        records = [json.loads(line) for line in file]
    assert len(records) >= 2
    right = status(records)
    assert right["status"] == "validated", right
    # the last of the k patterns may be tied with others, so that the best one is left out
    left = max(records, key=lambda r: r["values"][0]) if entry["name"] != "kPFPMiner" else \
        min(records, key=lambda r: r["values"][0])
    assert status([record for record in records if record != left])["status"] == "failed"
    changed = [dict(records[0], values=[records[0]["values"][0] + 1, *records[0]["values"][1:]]), *records[1:]]
    assert status(changed)["status"] == "failed"
    assert status([*records, dict(records[0], items=["no such item"])])["status"] == "failed"
    assert status([*records, records[0]])["status"] == "failed"


def _acceptsProportion(entry):
    """True if a threshold of the example may be a proportion, so that the test below applies to the algorithm."""
    return any(constraints.rule(entry["id"], p["name"]).kind == "countOrFraction" for p in entry["parameters"])


@pytest.mark.parametrize("algorithm", [i for i in AVAILABLE if _example(registry()[i]) and
                                       _acceptsProportion(registry()[i])])
def test_proportional_thresholds_mean_the_same(folder, tmp_path, algorithm):
    entry = registry()[algorithm]
    result, database, parameters, sep = _run(folder, tmp_path, entry, proportions=True)
    if not any(isinstance(value, float) for value in parameters.values()):
        pytest.skip("no threshold of this algorithm can be a proportion")
    checked = _validate.validate(entry, result, database, parameters, tmp_path, _noRun, sep=sep)
    assert checked["status"] == "validated" and result["patterns"] >= 2, checked


def test_a_border_case_does_not_excuse_a_violation():
    """A pattern at one threshold up to rounding, but below another, was accepted."""
    verdict = _definitions.Verdict()
    verdict.atLeast(0.1 + 0.2, 0.3)
    verdict.atLeast(1, 3)
    model = type("Model", (), {"tolerance": 0, "evaluate": lambda self, items: verdict,
                               "canonical": lambda self, items: items,
                               "enumerate": lambda self, *limits: ({}, set())})()
    verdict.values.append(1)
    assert not _validate.measures({("a",): [1]}, model)[0]["passed"]
    assert _validate._compare({("a",): [1]}, model, 1, 1)[2] == [("a",)]


BIG = {
    "PAMI.frequentPattern.basic.FPGrowth.FPGrowth": ("crisp", {"minSup": 60}),
    "PAMI.frequentPattern.closed.CHARM.CHARM": ("crisp", {"minSup": 0.05}),
    "PAMI.frequentPattern.maximal.MaxFPGrowth.MaxFPGrowth": ("crisp", {"minSup": 60}),
    "PAMI.frequentPattern.topk.FAE.FAE": ("crisp", {"k": 30}),
    "PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth.CFPGrowth": ("crisp", {"MIS": "@"}),
    "PAMI.faultTolerantFrequentPattern.basic.FTECLAT.FTECLAT":
        ("crisp", {"minSup": 300, "itemSup": 100, "minLength": 2, "faultTolerance": 1}),
    "PAMI.coveragePattern.basic.CMine.CMine": ("crisp", {"minRF": 0.2, "minCS": 0.5, "maxOR": 0.4}),
    "PAMI.periodicFrequentPattern.basic.PFPGrowth.PFPGrowth": ("temporal", {"minSup": 100, "maxPer": 60}),
    "PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth.GPFgrowth":
        ("temporal", {"minSup": 0.1, "maxPer": 0.01, "minPR": 0.6}),
    "PAMI.recurringPattern.basic.RPGrowth.RPGrowth": ("temporal", {"maxPer": 8, "minPS": 10, "minRec": 3}),
    "PAMI.highUtilityPattern.basic.EFIM.EFIM": ("utility", {"minUtil": 3000}),
    "PAMI.fuzzyFrequentPattern.basic.FFIMiner.FFIMiner": ("fuzzy", {"minSup": 40}),
    "PAMI.uncertainFrequentPattern.basic.PUFGrowth.PUFGrowth": ("fuzzy", {"minSup": 0.03}),
    "PAMI.sequentialPattern.basic.PrefixSpan.PrefixSpan": ("sequence", {"minSup": 300})}


@pytest.mark.parametrize("algorithm", BIG)
def test_large_database_is_checked_on_a_part(tmp_path, algorithm):
    form, parameters = BIG[algorithm]
    draw, lines = random.Random(9), []
    for number in range(1200):
        items = [item for rank, item in enumerate("abcdefghij") if draw.random() < 0.7 / (1 + rank / 3)] or ["a"]
        if form == "sequence":
            lines.append(" -1 ".join(draw.choice(["a", "b", "c d", "e"]) for _ in range(5)) + " -1 -2")
            continue
        line = "\t".join(items)
        if form == "temporal":
            line = f"{2 * number + 1}\t{line}"
        elif form == "utility":
            values = [draw.randint(1, 9) for _ in items]
            line += f":{sum(values)}:" + "\t".join(map(str, values))
        elif form == "fuzzy":
            line += ":" + "\t".join(f"{draw.randint(1, 100) / 100}" for _ in items)
        lines.append(line)
    database = tmp_path / "database.txt"
    database.write_text("\n".join(lines) + "\n")
    if "MIS" in parameters:
        parameters = {"MIS": str(tmp_path / "mis.txt")}
        (tmp_path / "mis.txt").write_text("".join(f"{item}\t{100 - 5 * k}\n" for k, item in enumerate("abcdefghij")))
    runs = []

    def execute(name, path, given, output):
        runs.append(given)
        return _execute.run(name, path, given, output)

    result = _execute.run(algorithm, database, parameters, tmp_path / "patterns.jsonl")
    assert result["status"] == "ok" and result["patterns"] >= 2, result
    entry = registry()[algorithm]
    checked = _validate.validate(entry, result, database, parameters, tmp_path, execute, certifySeconds=0)
    assert checked["status"] == "validated" and runs and checked["certificate"] == "none", checked
    # with the checker, a covered family needs no run on a part of the database
    proof = _validate.validate(entry, result, database, parameters, tmp_path, execute)
    covered = entry["family"] not in ("faultTolerantFrequentPattern", "coveragePattern", "sequentialPattern")
    assert proof["status"] == "validated" and proof["certificate"] == ("certified" if covered else "none"), proof
    assert next(c for c in checked["checks"] if c["check"] == "completeness")["details"].startswith("a sub-database")


def test_uncovered_parameters_give_partial(folder, tmp_path):
    entry = next(e for e in registry().values() if e["name"] == "MMSBprefixSpan")
    parameters, database = {"minSup": 8, "X": 0.5, "maxGap": 2}, folder / "sequence.txt"
    result = _execute.run(entry["id"], database, parameters, tmp_path / "p.jsonl")
    checked = _validate.validate(entry, result, database, parameters, tmp_path, _noRun)
    assert checked["status"] == "partial" and "maxGap" in checked["note"]


def test_definitions_by_hand():
    assert _definitions.periods([2, 3, 6], 6) == [2, 1, 3, 0]
    assert _definitions.periodicSupport([1, 2, 5, 5], 2) == 2
    assert _definitions.largestLability([2, 3, 6], 6, 2) == 1
    assert _definitions.periodicIntervals([1, 2, 3, 5, 6], 1) == [(1, 3, 3), (5, 6, 2)]
    assert _definitions.localIntervals([1, 2, 3, 5, 6], 6, 2, 1, 3) == [(1, 6)]
    assert _definitions.localIntervals([5], 6, 2, 1, 3) == []


def test_ties_and_rounding_are_not_judged():
    verdict = _definitions.Verdict()
    verdict.atLeast(0.1 + 0.2, 0.3)
    assert verdict.ok and verdict.border
    verdict = _definitions.Verdict()
    verdict.atLeast(3, 3)
    assert verdict.ok and not verdict.border
    verdict.atLeast(2, 3, prune=False)
    assert not verdict.ok and verdict.grow


@pytest.mark.parametrize("parameters", [{"k": 5}, {"minSup": 5}])
def test_top_k_patterns_of_an_uncertain_database(folder, tmp_path, parameters):
    """TUFP was listed as a miner of all patterns, rejected the usual format and had no parameter named k."""
    agent = PAMIAgent(policy=Policy(autonomy="full"), folder=tmp_path)
    result = agent.run(database=str(folder / "uncertain.txt"),
                       spec={"family": "uncertainFrequentPattern", "output": "topk", "parameters": parameters})
    assert result.state == "COMPLETED" and result.run["patterns"] == 5, result.reason
    assert result.validation["status"] == "validated"


def test_both_formats_of_uncertain_databases_give_the_same_patterns(folder, tmp_path):
    from PAMI.uncertainFrequentPattern.basic import CUFPTree

    lines = [line.split(":") for line in (folder / "uncertain.txt").read_text().splitlines()]
    pairs = [zip(items.split("\t"), numbers.split("\t")) for items, numbers in lines]
    (tmp_path / "bracketed.txt").write_text("".join("\t".join(f"{i}({p})" for i, p in row) + "\n" for row in pairs))
    found = []
    for path in (folder / "uncertain.txt", tmp_path / "bracketed.txt"):
        miner = CUFPTree.CUFPTree(str(path), 4)
        miner.mine()
        found.append(miner.getPatterns())
    assert found[0] and found[0] == found[1]
