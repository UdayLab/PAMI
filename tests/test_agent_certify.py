"""The certificates of PAMI.agent: the checker must agree with plain enumeration, accept the result of every algorithm
that it covers, and name exactly the patterns that are wrong or missing."""

import itertools
import random

import numpy as np
import pytest

from PAMI.agent import _certify, _definitions, _execute, registry
from tests.test_agent_definitions import AVAILABLE, _example, _run, folder  # noqa: F401  (a fixture)

ITEMSETS = [i for i in AVAILABLE if _example(registry()[i]) and registry()[i]["family"] not in _definitions._OTHERS
            and "union" not in _definitions.ITEMSETS[_definitions._key(registry()[i])][2]]


def _load(entry, result, database, parameters, sep):
    patterns = _execute.readPatterns(result["output"])
    header, records = _definitions.read(entry, database, sep)
    return patterns, _definitions.model(entry, header, records, parameters, sep, patterns)


@pytest.mark.parametrize("algorithm", ITEMSETS)
def test_certificate_of_every_algorithm(folder, tmp_path, algorithm):  # noqa: F811
    entry = registry()[algorithm]
    result, database, parameters, sep = _run(folder, tmp_path, entry)
    patterns, model = _load(entry, result, database, parameters, sep)
    right = _certify.certify(patterns, model)
    assert right["status"] == "certified", {k: right[k] for k in ("missing", "extra", "different")}
    expected, border = model.enumerate(10 ** 7, float("inf"))
    assert set(right["answer"]) - border == set(expected) - border
    # the last of the k patterns may be tied with others
    best = (min if entry["name"] == "kPFPMiner" else max)(patterns, key=lambda items: patterns[items][0])
    less = {items: values for items, values in patterns.items() if items != best}
    lost = _certify.certify(less, model)
    assert lost["status"] == "refuted" and lost["missing"] == [tuple(sorted(best))] and not lost["extra"]
    other = dict(patterns)
    other[best] = [patterns[best][0] + 1, *patterns[best][1:]]
    assert _certify.certify(other, model)["different"] == [tuple(sorted(best))]
    more = dict(patterns)
    more[("no such item",)] = [1]
    assert _certify.certify(more, model)["extra"] == [("no such item",)]


CONDITIONS = {
    "frequentPattern.basic.FPGrowth.FPGrowth": ("crisp", {"minSup": (1, 6)}),
    "frequentPattern.closed.CHARM.CHARM": ("crisp", {"minSup": (1, 6)}),
    "frequentPattern.maximal.MaxFPGrowth.MaxFPGrowth": ("crisp", {"minSup": (1, 6)}),
    "correlatedPattern.basic.CoMine.CoMine": ("crisp", {"minSup": (1, 5), "minAllConf": (0.1, 0.9)}),
    "relativeFrequentPattern.basic.RSFPGrowth.RSFPGrowth": ("crisp", {"minSup": (1, 5), "minRS": (0.1, 0.9)}),
    "periodicFrequentPattern.basic.PFPGrowth.PFPGrowth": ("temporal", {"minSup": (1, 5), "maxPer": (2, 12)}),
    "partialPeriodicPattern.basic.PPPGrowth.PPPGrowth": ("temporal", {"minPS": (1, 5), "period": (1, 6)}),
    "partialPeriodicFrequentPattern.basic.GPFgrowth.GPFgrowth":
        ("temporal", {"minSup": (1, 5), "maxPer": (2, 6), "minPR": (0.1, 0.9)}),
    "recurringPattern.basic.RPGrowth.RPGrowth": ("temporal", {"maxPer": (1, 5), "minPS": (1, 3), "minRec": (1, 2)}),
    "highUtilityPattern.basic.EFIM.EFIM": ("utility", {"minUtil": (5, 90)}),
    "highUtilityFrequentPattern.basic.HUFIM.HUFIM": ("utility", {"minUtil": (5, 90), "minSup": (1, 5)}),
    "relativeHighUtilityPattern.basic.RHUIM.RHUIM": ("utility", {"minUtil": (5, 60), "minUR": (0.1, 0.9)}),
    "uncertainFrequentPattern.basic.PUFGrowth.PUFGrowth": ("fuzzy", {"minSup": (1, 4)}),
    "fuzzyFrequentPattern.basic.FFIMiner.FFIMiner": ("regions", {"minSup": (1, 4)})}


@pytest.mark.parametrize("algorithm", CONDITIONS)
def test_checker_agrees_with_enumeration(tmp_path, algorithm):
    entry = registry()["PAMI." + algorithm]
    form, ranges = CONDITIONS[algorithm]
    several = 0
    for seed in range(40):
        draw, lines, stamp = random.Random(seed), [], 0
        rate = draw.choice([0.3, 0.5, 0.8])
        for _ in range(draw.randint(1, 18)):
            items = [item for item in "abcdefg" if draw.random() < rate] or [draw.choice("abcdefg")]
            draw.shuffle(items)
            stamp += draw.randint(1, 3)
            if form == "regions":
                items = [f"{item}.{draw.choice(['L', 'H'])}" for item in items]
            line = "\t".join(items)
            if form == "temporal":
                line = f"{stamp}\t{line}"
            elif form == "utility":
                values = [draw.randint(0, 9) for _ in items]
                line += f":{sum(values)}:" + "\t".join(map(str, values))
            elif form in ("fuzzy", "regions"):
                line += ":" + "\t".join(str(draw.randint(1, 100) / 100) for _ in items)
            lines.append(line)
        path = tmp_path / f"{seed}.txt"
        path.write_text("\n".join(lines) + "\n")
        parameters = {name: draw.randint(low, high) if isinstance(low, int) else round(draw.uniform(low, high), 2)
                      for name, (low, high) in ranges.items()}
        model = _definitions.model(entry, *_definitions.read(entry, path), parameters)
        expected, border = model.enumerate(10 ** 7, float("inf"))
        several += len(expected) > 3
        result = _certify.certify(expected, model)
        assert result["status"] == "certified", (seed, parameters, result)
        assert set(result["answer"]) - border == set(expected) - border
        sure = [items for items in expected if items not in border]
        if sure:
            lost = set(draw.sample(sure, draw.randint(1, len(sure))))
            found = _certify.certify({k: v for k, v in expected.items() if k not in lost}, model)
            assert set(found["missing"]) == lost and not found["extra"] and not found["different"]
        # every pattern that occurs but violates a condition is recognized, also if another one holds with equality
        invalid = {}
        for items in (items for size in (1, 2, 3) for items in itertools.combinations(model.items, size)):
            verdict = model.evaluate(items)
            if verdict is not None and items not in expected:
                invalid[items] = verdict.values
        assert set(_certify.certify({**expected, **invalid}, model)["extra"]) == set(invalid)
    assert several > 8                                                   # the test is not empty


def _frequent(tmp_path, minSup=2):
    path = tmp_path / "d.txt"
    path.write_text("a\tb\tc\n" * 3 + "a\tb\n" * 2 + "c\td\n")
    entry = registry()["PAMI.frequentPattern.basic.FPGrowth.FPGrowth"]
    return _definitions.model(entry, *_definitions.read(entry, path), {"minSup": minSup})


def test_patterns_of_the_same_cover_share_a_scan(tmp_path):
    model = _frequent(tmp_path)
    result = _certify.certify(model.enumerate(100, float("inf"))[0], model)
    # a, b, c, ab, ac, bc, abc have the covers {a, b, ab}, {c} and {ac, bc, abc}; the patterns that end with the last
    # item of the order need no scan
    assert result["reached"] == 7 and result["scans"] <= 4


def test_both_forms_of_the_scan_are_equal(tmp_path):
    draw = random.Random(3)
    path = tmp_path / "d.txt"
    path.write_text("".join("\t".join(draw.sample("abcdefghij", draw.randint(1, 10))) + "\n" for _ in range(70)))
    entry = registry()["PAMI.frequentPattern.basic.FPGrowth.FPGrowth"]
    checker = _certify.Checker(_definitions.model(entry, *_definitions.read(entry, path), {"minSup": 9}))
    for _ in range(30):
        rows = np.array(sorted(draw.sample(range(70), draw.randint(1, 70))))
        last = draw.randint(-1, len(checker.items) - 2)
        allowed = None if draw.random() < 0.5 else np.array([draw.random() < 0.6 for _ in checker.items])
        forms = []
        for reads in (True, False):
            # the size of the database decides on the form
            checker.model.size = 10 ** 12 if reads else 70
            forms.append(checker.scan(rows, last, None, allowed) if reads else checker.intersect(rows, last, allowed))
        assert [(code, cover.tolist()) for code, cover, _ in forms[0]] == \
            [(code, cover.tolist()) for code, cover, _ in forms[1]]


def test_partial_certificate_is_limited_to_the_finished_items(tmp_path, monkeypatch):
    model = _frequent(tmp_path)
    answer = model.enumerate(100, float("inf"))[0]
    clock = iter(range(10 ** 6))
    monkeypatch.setattr(_certify.time, "monotonic", lambda: next(clock))
    result = _certify.certify(answer, model, seconds=3)
    assert result["status"] == "partial" and result["answer"] is None and result["finished"]
    first = result["finished"][0]
    lost = {items: values for items, values in answer.items() if items != (first,)}
    assert _certify.certify(lost, model, seconds=3)["missing"] == [(first,)]


def test_negative_utilities_are_refused(tmp_path):
    path = tmp_path / "u.txt"
    path.write_text("a\tb:2:10\t-8\n")
    entry = registry()["PAMI.highUtilityPattern.basic.EFIM.EFIM"]
    with pytest.raises(_definitions.Unsupported):
        _certify.Checker(_definitions.model(entry, *_definitions.read(entry, path), {"minUtil": 5}))


def test_probabilities_above_one_are_refused(tmp_path):
    path = tmp_path / "u.txt"
    path.write_text("a\tb:0.5\t1.5\n")
    entry = registry()["PAMI.uncertainFrequentPattern.basic.PUFGrowth.PUFGrowth"]
    with pytest.raises(_definitions.Unsupported):
        _certify.Checker(_definitions.model(entry, *_definitions.read(entry, path), {"minSup": 0.1}))


def test_any_result_can_be_checked(tmp_path):
    from PAMI.agent import certifyResult

    path = tmp_path / "d.txt"
    path.write_text("a\tb\na\tb\na\n")
    name = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"
    assert _certify.certifyResult({"a": 3, "b": 2, ("b", "a"): 2}, name, path, {"minSup": 2})["status"] == "certified"
    assert _certify.certifyResult({"a": 3, "b": 1}, name, path, {"minSup": 2})["missing"] == [("a", "b")]


def _check(tmp_path, algorithm, text, parameters, patterns):
    from PAMI.agent import certifyResult

    path = tmp_path / "database.txt"
    path.write_text(text)
    return _certify.certifyResult(patterns, "PAMI." + algorithm, path, parameters)


UTILITIES = ("bread\tmilk:5:3\t2\nbread\tbutter\tmilk:13:1\t8\t4\nbread\tbutter:6:2\t4\n"
             "bread\tmilk\tjam:13:1\t2\t10\nbread\tbutter\tmilk:12:2\t4\t6\n")


def test_a_utility_equal_to_the_threshold_is_judged(tmp_path):
    found = {("butter", "milk"): 22, ("bread", "butter", "milk"): 25}
    result = _check(tmp_path, "highUtilityPattern.basic.EFIM.EFIM", UTILITIES, {"minUtil": 21}, found)
    assert sorted(result["missing"]) == [("bread", "butter"), ("bread", "milk")] and not result["undecided"]


def test_equality_in_one_condition_does_not_excuse_another(tmp_path):
    # the transaction-weighted utility of butter and milk is 25, but their utility is 22
    result = _check(tmp_path, "highUtilityPattern.basic.EFIM.EFIM", UTILITIES, {"minUtil": 25},
                    {("bread", "butter", "milk"): 25, ("butter", "milk"): 22})
    assert result["extra"] == [("butter", "milk")]


def test_large_utilities_do_not_hide_small_ones(tmp_path):
    result = _check(tmp_path, "highUtilityPattern.basic.EFIM.EFIM", "c:1e17:1e17\na\tb:10:5\t5\n", {"minUtil": 8},
                    {"c": 1e17})
    assert result["missing"] == [("a", "b")]


@pytest.mark.parametrize("patterns, faults", [
    ({"a": float("nan"), "b": 2, ("a", "b"): 2}, {"different": [("a",)]}),
    ({("b", "a"): 9, "a": 3, "b": 2, ("a", "b"): 2}, {"extra": [("a", "b")]}),
    ({"a": 3, "b": 2, ("a", "b"): 2.0000001}, {"different": [("a", "b")]})])
def test_malformed_results_are_refuted(tmp_path, patterns, faults):
    result = _check(tmp_path, "frequentPattern.basic.FPGrowth.FPGrowth", "a\tb\na\tb\na\n", {"minSup": 2}, patterns)
    assert result["status"] == "refuted" and {k: result[k] for k in faults} == faults


def test_left_out_measures_are_counted_and_must_be_the_same(tmp_path):
    name, text = "periodicFrequentPattern.basic.PFPGrowth.PFPGrowth", "1\ta\tb\n2\ta\n3\ta\tb\n"
    parameters = {"minSup": 2, "maxPer": 2}
    result = _check(tmp_path, name, text, parameters, {"a": 3, "b": 2, ("a", "b"): 2})
    assert result["status"] == "certified" and result["omitted"] == 1
    result = _check(tmp_path, name, text, parameters, {"a": [3, 1], "b": 2, ("a", "b"): [2, 2]})
    assert result["different"] == [("b",)]


def test_a_top_k_result_has_at_most_k_patterns(tmp_path):
    name, text = "frequentPattern.topk.FAE.FAE", "a\tb\na\tb\na\n"
    assert _check(tmp_path, name, text, {"k": 1}, {"a": 3})["status"] == "certified"
    assert _check(tmp_path, name, text, {"k": 1}, {"a": 3, "b": 2})["extra"] == [("b",)]


def test_fault_tolerant_patterns_are_not_covered(folder, tmp_path):  # noqa: F811
    entry = registry()["PAMI.coveragePattern.basic.CMine.CMine"]
    result, database, parameters, sep = _run(folder, tmp_path, entry)
    with pytest.raises(_definitions.Unsupported):
        _certify.certify(*_load(entry, result, database, parameters, sep))


@pytest.mark.parametrize("wrong", [1, 5])
def test_refuted_result_is_repaired(tmp_path, monkeypatch, wrong):
    """The first algorithm loses a pattern: the next one that is certified replaces it; if all do, the run fails."""
    import json

    from PAMI.agent import PAMIAgent, Policy

    database = tmp_path / "database.txt"
    database.write_text("bread\tmilk\tbutter\n" * 6 + "bread\tmilk\n" * 5 + "milk\tjam\n" * 2)
    real, broken = _execute.run, []

    def run(name, path, parameters, output, *limits):
        result = real(name, path, parameters, output, *limits)
        if str(path) == str(database) and result["status"] == "ok":
            if name not in broken and len(broken) < wrong:
                broken.append(name)
            if name in broken:
                records = [json.loads(line) for line in open(output)]
                with open(output, "w") as file:
                    file.writelines(json.dumps(r) + "\n" for r in records if len(r["items"]) != 3)
                result = dict(result, patterns=sum(len(r["items"]) != 3 for r in records))
        return result

    monkeypatch.setattr(_execute, "run", run)
    agent = PAMIAgent(policy=Policy(autonomy="full"), folder=tmp_path / "experiments")
    result = agent.run(database=str(database), spec={"family": "frequentPattern", "parameters": {"minSup": 5}})
    if wrong == 1:
        assert result.state == "COMPLETED" and result.validation["certificate"] == "certified", result.reason
        assert "repaired" in result.reason and result.algorithm not in broken
        assert any(len(items) == 3 for items in result.getPatterns())
    else:
        assert result.state == "VALIDATION_FAILED" and result.validation["certificate"] == "refuted"
        answer = _execute.readPatterns(next((tmp_path / "experiments").glob("*/checker-answer.jsonl")))
        assert "checker-answer.jsonl" in result.reason and answer[("bread", "butter", "milk")] == [6]


def _rows(path, lines):
    path.write_text("".join(line + "\n" for line in lines))
    return str(path)


def test_measures_that_the_definition_lacks_are_refuted(tmp_path):
    database = _rows(tmp_path / "d.txt", ["a\tb", "a\tb", "a"])
    right = {("a",): [3], ("b",): [2], ("a", "b"): [2]}
    algorithm = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"
    assert _certify.certifyResult(right, algorithm, database, {"minSup": 2})["status"] == "certified"
    more = {items: [*values, 999] for items, values in right.items()}
    result = _certify.certifyResult(more, algorithm, database, {"minSup": 2})
    assert result["status"] == "refuted" and len(result["different"]) == 3 and result["omitted"] == 0


def test_negative_timestamps_are_declined(tmp_path):
    # the periodicity of a is 11 and that of {a, b} is 2: the condition is not anti-monotone
    database = _rows(tmp_path / "d.txt", ["-10\ta", "1\ta\tb", "2\ta\tb", "3\ta\tb", "4\tb", "5\tb"])
    with pytest.raises(_definitions.Unsupported, match="timestamps"):
        _certify.certifyResult({("b",): [5, 1]}, "PAMI.periodicFrequentPattern.basic.PFPGrowthPlus.PFPGrowthPlus",
                               database, {"minSup": 3, "maxPer": 5})


def test_a_proportion_is_the_count_it_stands_for(tmp_path):
    database = _rows(tmp_path / "d.txt", ["a\tb"] * 7 + ["a"] * 93)              # 0.07 * 100 > 7 in floating point
    result = _certify.certifyResult({("a",): [100]}, "PAMI.frequentPattern.basic.FPGrowth.FPGrowth", database,
                           {"minSup": 0.07})
    assert result["status"] == "refuted" and len(result["missing"]) == 2 and result["undecided"] == 0


def test_tolerances_are_relative(tmp_path):
    database = _rows(tmp_path / "d.txt", ["a\tb\tc:0.005\t0.005\t0.005"])
    algorithm, parameters = "PAMI.uncertainFrequentPattern.basic.PUFGrowth.PUFGrowth", {"minSup": 1e-8}
    answer = _certify.certifyResult({}, algorithm, database, parameters)["answer"]
    assert _certify.certifyResult(answer, algorithm, database, parameters)["status"] == "certified"
    wrong = {**answer, ("a", "b", "c"): [9e-7]}                                                  # it is 1.25e-7
    assert _certify.certifyResult(wrong, algorithm, database, parameters)["different"] == [("a", "b", "c")]


def test_rounded_values_of_a_topk_result(tmp_path):
    draw, algorithm = random.Random(5), "PAMI.uncertainFrequentPattern.basic.TUFP.TUFP"
    for number in range(20):
        lines = []
        for _ in range(12):
            items = [item for item in "abcdef" if draw.random() < 0.7] or ["a"]
            lines.append("\t".join(items) + ":" + "\t".join(f"{draw.random():.4f}" for _ in items))
        database = _rows(tmp_path / f"{number}.txt", lines)
        answer = _certify.certifyResult({}, algorithm, database, {"minSup": 10000})["answer"]
        best = sorted(answer.items(), key=lambda entry: -entry[1][0])
        top = {items: [round(values[0], 8)] for items, values in best[:15]}
        assert _certify.certifyResult(top, algorithm, database, {"minSup": 15})["status"] == "certified"
        if best[15][1][0] < 0.99 * best[14][1][0]:
            wrong = {items: [round(values[0], 8)] for items, values in [*best[:14], best[15]]}
            assert _certify.certifyResult(wrong, algorithm, database, {"minSup": 15})["missing"] == [best[14][0]]


def testKeysJoinedByTabsAreAccepted(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("a\tb\nb\ta\nc\n")
    name = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"
    check = _certify.certifyResult({"a": 2, "b\t": 2, "b\ta": 2}, name, str(path), {"minSup": 2})
    assert check["status"] == "certified"
    check = _certify.certifyResult({"a": 2, "b": 2, "b\ta": 2, "a\tb": 2}, name, str(path), {"minSup": 2})
    assert check["status"] == "refuted"


SORTED = {
    "relativeFrequentPattern.basic.RSFPGrowth.RSFPGrowth": {"minSup": (1, 3), "minRS": (0.2, 1.0)},
    "multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth.CFPGrowth": {"MIS": None},
    "partialPeriodicPattern.basic.GThreePGrowth.GThreePGrowth":
        {"minPS": (1, 3), "maxPer": (1, 6), "relativePS": (0.2, 1.0)}}


def _sortedModel(tmp_path, algorithm, seed):
    """A random database with items of very different supports, and the thresholds of a family."""
    entry, draw, lines, stamp = registry()["PAMI." + algorithm], random.Random(seed), [], 0
    rates = {item: draw.choice([0.1, 0.3, 0.6, 0.9]) for item in "abcdefg"}
    for _ in range(draw.randint(1, 24)):
        items = [item for item in "abcdefg" if draw.random() < rates[item]] or [draw.choice("abcdefg")]
        stamp += draw.randint(1, 3)
        line = "\t".join(items)
        if "periodic" in algorithm.lower():
            line = f"{stamp}\t{line}"
        lines.append(line)
    path, parameters = tmp_path / f"{seed}.txt", {}
    path.write_text("\n".join(lines) + "\n")
    for name, limits in SORTED[algorithm].items():
        if limits is None:
            second = tmp_path / f"{seed}.{name}"
            second.write_text("".join(f"{item}\t{draw.randint(1, 9)}\n"
                                      for item in "abcdefg"))
            parameters[name] = str(second)
        else:
            parameters[name] = draw.randint(*limits) if isinstance(limits[0], int) else round(draw.uniform(*limits), 1)
    return _definitions.model(entry, *_definitions.read(entry, path), parameters)


@pytest.mark.parametrize("algorithm", SORTED)
def testConditionalAntiMonotoneCutsLoseNoPattern(tmp_path, algorithm, monkeypatch):
    saved = several = 0
    for seed in range(150):
        model = _sortedModel(tmp_path, algorithm, seed)
        expected, border = model.enumerate(10 ** 7, float("inf"))            # does not use the order
        result = _certify.certify(expected, model)
        assert result["status"] == "certified", (seed, model.t, result)
        assert set(result["answer"]) - border == set(expected) - border
        several += len(expected) > 3
        with monkeypatch.context() as patch:                                 # the same walk without the new cuts
            patch.setattr(_definitions.Verdict, "follow", property(lambda v: v.grow, lambda v, value: None))
            plain = _certify.certify(expected, model)
        assert plain["answer"] == result["answer"] and plain["reached"] >= result["reached"]
        saved += plain["reached"] - result["reached"]
    assert saved > 100 and several > 20


def testTheOrderOfTheItemsIsNecessary(tmp_path, monkeypatch):
    # sup(a) = 10, sup(b) = 8, sup(c) = 2, sup(ab) = 4, sup(abc) = 2: the relative support is 4 / 8 for ab, but 2 / 2
    # for abc. It is not anti-monotone, and a walk by descending support would lose abc.
    path = tmp_path / "d.txt"
    path.write_text("a\tb\tc\n" * 2 + "a\tb\n" * 2 + "a\n" * 6 + "b\n" * 4)
    entry = registry()["PAMI.relativeFrequentPattern.basic.RSFPGrowth.RSFPGrowth"]
    model = _definitions.model(entry, *_definitions.read(entry, path), {"minSup": 2, "minRS": 0.6})
    expected, _ = model.enumerate(1000, float("inf"))
    assert ("a", "b") not in expected and expected["a", "b", "c"] == [2, 1.0]
    result = _certify.certify(expected, model)
    assert result["status"] == "certified" and result["order"] == ["c", "b", "a"]
    monkeypatch.setattr(_certify, "ordered", lambda model, columns: ["a", "b", "c"])
    assert ("a", "b", "c") in _certify.certify(expected, model)["extra"]
