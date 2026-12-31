"""How a request becomes a specification: what the model is told, and which answers are returned to it."""
import json

import pytest

from PAMI.agent import PAMIAgent, Policy, _understand
from PAMI.agent._providers import ModelProvider

pytestmark = pytest.mark.pami_group("general")


def spec(family, output="all", missing=(), **parameters):
    return {"family": family, "output": output, "parameters": parameters, "missing": list(missing), "goal": None}


class Script(ModelProvider):
    """Gives the answers one after another and keeps what it was asked."""
    name = "script"

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def structured(self, messages, schema, system=None, maxTokens=4096):
        self.asked.append(messages)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return dict(answer, primary="runtime",
                    parameters=[{"name": name, "value": value} for name, value in answer["parameters"].items()])


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PAMI_ACCEPT_TERMS", "yes")
    path = tmp_path / "sales.txt"
    path.write_text("bread\tmilk\nbread\tbutter\tmilk\nbread\tbutter\nbread\tmilk\tjam\nbread\tbutter\tmilk\n")
    return path


def mined(tmp_path, database, request, *answers, explore=False, **options):
    script = Script(*answers)
    agent = PAMIAgent(provider=script, policy=Policy(autonomy="full", explore=explore), folder=tmp_path / "experiments")
    result = agent.run(request, database=str(database), **options)
    return result, script, result.experiment.path("ledger.jsonl").read_text()


def test_the_menu_has_the_thresholds_of_every_family():
    from PAMI.agent._registry import compatible
    menu = _understand.menu()
    assert menu["partialPeriodicFrequentPattern"]["thresholds"]["all"] == ["maxPer", "minPR", "minSup"]
    for family, item in menu.items():
        for output, names in item["thresholds"].items():
            assert set(names) == {name for entry in compatible(family, output) for name in entry["thresholds"]}


@pytest.mark.parametrize("wrong, words", [
    (spec("partialPeriodicPattern", minPS=20, maxPer=4, minPR=0.8), "has no threshold minPR"),
    (spec("highUtilityPattern", minUtil=10, minSup=90), "has no threshold minSup"),
    (spec("partialPeriodicFrequentPattern", minSup=12, maxPer=200), "needs minPR"),
    (spec("highUtilityPattern", "maximal", minUtil=10), "has no output maximal")])
def test_what_no_algorithm_can_run_is_named(wrong, words):
    assert words in "; ".join(_understand.problems(wrong))


@pytest.mark.parametrize("right", [
    spec("partialPeriodicFrequentPattern", minSup=12, maxPer=200, minPR=0.5),
    spec("partialPeriodicFrequentPattern", missing=["minPR"], minSup=12, maxPer=200),
    dict(spec("frequentPattern"), goal={"minPatterns": 10, "maxPatterns": 20}),
    spec("frequentPattern", "topk", k=5)])
def test_a_specification_that_fits_or_says_what_is_missing_has_no_problem(right):
    assert _understand.problems(right) == []


def test_a_threshold_that_the_request_does_not_state_is_questioned():
    asked = spec("correlatedPattern", minSup=1200, minAllConf=0.9)
    assert len(_understand.unstated(asked, "Groups in at least 1,200 rows")) == 1
    assert not _understand.unstated(asked, "Groups in at least 1,200 rows, 90% of them")
    assert not _understand.unstated(asked, "Groups in at least 1200 rows and nine tenths of them")


def test_a_wrong_threshold_is_corrected_by_the_model(tmp_path, database):
    result, script, ledger = mined(tmp_path, database, "What is bought together in at least 3 receipts?",
                                   spec("frequentPattern", minSup=3, minPR=0.5), *[spec("frequentPattern", minSup=3)] * 2)
    assert result.state == "COMPLETED" and result.spec["parameters"] == {"minSup": 3}
    assert len(script.asked) == 3 and "has no threshold minPR" in script.asked[1][-1]["content"]
    assert '"correction"' in ledger


def test_a_right_answer_is_only_compared_with_its_definition(tmp_path, database):
    result, script, ledger = mined(tmp_path, database, "What is bought together in at least 3 receipts?",
                                   *[spec("frequentPattern", minSup=3)] * 2)
    assert result.state == "COMPLETED" and len(script.asked) == 2 and '"correction"' not in ledger
    assert "minPR" in json.dumps(script.asked[0]) and "bread" not in json.dumps(script.asked[0])


def test_the_corrections_end_and_nothing_wrong_is_run(tmp_path, database):
    wrong = spec("frequentPattern", minSup=3, minPR=0.5)
    result, script, _ = mined(tmp_path, database, "Bought together in at least 3 receipts?", *[wrong] * 9)
    assert result.state == "REQUIRES_USER_INPUT" and "minPR" in result.reason
    assert len(script.asked) == 1 + _understand.CORRECTIONS


def test_a_failed_correction_keeps_the_first_answer(tmp_path, database):
    result, _, _ = mined(tmp_path, database, "What is bought together often?", spec("frequentPattern", minSup=3),
                         RuntimeError("no answer"))
    assert result.state == "COMPLETED" and result.spec["parameters"] == {"minSup": 3}


def test_thresholds_of_the_user_are_not_questioned(tmp_path, database):
    result, script, _ = mined(tmp_path, database, "What is bought together?", *[spec("frequentPattern")] * 2,
                              parameters={"minSup": 3})
    assert result.state == "COMPLETED" and len(script.asked) == 2


ALL, CLOSED, MAXIMAL = (spec("frequentPattern", output, minSup=3) for output in ("all", "closed", "maximal"))


@pytest.mark.parametrize("answers, output", [
    ((MAXIMAL, CLOSED, CLOSED), "closed"),              # the third reading confirms the second
    ((CLOSED, ALL, CLOSED), "closed"),                  # or the first
    ((CLOSED, CLOSED), "closed"),
    ((CLOSED, spec("frequentPattern", minPR=1)), "closed")])          # a second reading that cannot be run is no doubt
def test_two_equal_readings_decide(tmp_path, database, answers, output):
    result, script, ledger = mined(tmp_path, database, "In 3 receipts, without a group that tells nothing new", *answers)
    assert result.state == "COMPLETED" and result.spec["output"] == output and len(script.asked) == len(answers)
    assert ('"readings"' in ledger) == (len(answers) == 3)
    if len(answers) == 3:                               # the third question names both readings and not who gave them
        assert len(script.asked[2]) == 1 and "Two readings" in script.asked[2][0]["content"]


@pytest.mark.parametrize("third", [ALL, RuntimeError("no answer")])
def test_the_user_decides_if_no_two_readings_agree(tmp_path, database, third):
    result, _, _ = mined(tmp_path, database, "In 3 receipts, without a group that tells nothing new", CLOSED, MAXIMAL,
                         third)
    assert result.state == "REQUIRES_USER_INPUT" and "more than one way" in result.reason
    assert "output closed" in result.reason and "output maximal" in result.reason


def test_the_comparison_names_what_is_easily_confused():
    names = " ".join(_understand.alternatives(spec("partialPeriodicPattern")))
    assert "partialPeriodicFrequentPattern" in names and "periodicFrequentPattern" in names and "minPR" in names
    assert "maximal" in " ".join(_understand.alternatives(spec("frequentPattern", "closed")))


# ---- what a model says beside the thresholds

def test_a_remark_that_limits_nothing_is_questioned_once(tmp_path, database):
    remark = dict(spec("frequentPattern", minSup=3), unsupported="counted from the first line to the last one")
    result, script, _ = mined(tmp_path, database, "Bought together in 3 receipts or more, counted from the first line to the "
                              "last one?", remark, *[spec("frequentPattern", minSup=3)] * 2)
    assert result.state == "COMPLETED" and "leave out some of the transactions" in script.asked[1][-1]["content"]


def test_a_limit_to_some_rows_is_still_refused(tmp_path, database):
    limited = dict(spec("frequentPattern", minSup=3), unsupported="only the receipts of May")
    result, script, _ = mined(tmp_path, database, "Bought together in 3 receipts of May?", *[limited] * 4)
    assert result.state == "REQUIRES_USER_INPUT" and "receipts of May" in result.reason
    assert sum("leave out some" in json.dumps(asked) for asked in script.asked) <= 2


def test_numbers_and_nulls_as_texts_are_read(tmp_path, database):
    answer = dict(spec("frequentPattern", minSup="3", k="null"), conditions={"items": "null", "minLength": "2"},
                  goal={"minPatterns": None, "maxPatterns": None, "minLength": 2})
    result, _, _ = mined(tmp_path, database, "Groups of 2 or more in 3 receipts or more?", *[answer] * 2)
    assert result.state == "COMPLETED" and result.spec["parameters"] == {"minSup": 3}
    assert result.spec["conditions"] == {"minLength": 2} and result.spec["goal"] is None
    assert _understand.number("5%") == 0.05 and _understand.number("0.5") == 0.5 and _understand.number("bread") == "bread"


def test_a_family_for_another_kind_of_database_is_returned_to_the_model(tmp_path, database):
    wrong = spec("highUtilityPattern", minUtil=3)
    result, script, _ = mined(tmp_path, database, "Bought together in 3 receipts or more?", wrong,
                              *[spec("frequentPattern", minSup=3)] * 2)
    assert result.state == "COMPLETED" and "reads utility databases" in script.asked[1][-1]["content"]


def test_a_word_that_is_no_item_does_not_empty_the_answer(tmp_path, database):
    wrong, right = (dict(spec("frequentPattern", minSup=3), conditions=conditions) for conditions in (
        {"items": "products"}, {"minLength": 2}))
    result, script, _ = mined(tmp_path, database, "In 3 receipts or more, with at least 2 products?", wrong, right, right)
    assert result.state == "COMPLETED" and result.extra["conditions"]["kept"]
    assert "no item of the database is called 'products'" in script.asked[1][-1]["content"]
    result, _, _ = mined(tmp_path, database, "In 3 receipts or more, with cheese?", *[
        dict(wrong, conditions={"items": "cheese"})] * 9)
    assert result.state == "REQUIRES_USER_INPUT" and "no item" in result.reason


def test_the_strongest_above_a_threshold_are_no_topk():
    assert '"top" of "conditions"' in _understand.problems(spec("frequentPattern", "topk", k=5, minSup=3))[0]


def test_a_threshold_that_the_family_does_not_need_is_not_missing(tmp_path, database):
    result, _, _ = mined(tmp_path, database, "Bought together in 3 receipts or more?", *[
        spec("frequentPattern", missing=["minUtil", "minSup"], minSup=3)] * 2)
    assert result.state == "COMPLETED" and result.spec["missing"] == []


def test_an_optional_threshold_is_not_missing():
    answer = {"family": "partialPeriodicPattern", "output": "all", "missing": ["relativePS"]}
    assert _understand.reallyMissing(answer, {"minPS": 24, "maxPer": 60}) == []
    assert _understand.reallyMissing(dict(answer, missing=["minPS", "k"]), {"maxPer": 60}) == ["minPS"]


def test_the_family_with_exactly_these_thresholds_is_named():
    wrong = dict(family="highUtilityPattern", output="all", parameters={"minSup": 40, "minUtil": 700})
    assert "there is highUtilityFrequentPattern" in _understand.problems(wrong)[0]
    assert '"top" of "conditions"' in _understand.problems(dict(wrong, output="topk"))[0]


@pytest.mark.parametrize("count,request_,size,expected", [
    (30, "in at least 15 percent of the transactions", 200, 0.15), (30, "in 15% of the receipts", 201, 0.15),
    (31, "in 15 % of the receipts", 201, 0.15), (25, "in 12.5 per cent of them", 200, 0.125),
    (30, "in 30 receipts, 15 percent of all", 200, 30),                 # the user has stated the count as well
    (40, "in at least 15 percent of the transactions", 200, 40), (2, "in 2% of the rows", 100, 2),
    (0.15, "in 15 percent", 200, 0.15), (30, "in 15 percent", None, 30), (3, "in 10% and 11% of the rows", 28, 3)])
def test_a_percentage_that_the_model_has_multiplied_is_kept_as_stated(count, request_, size, expected):
    kept = _understand.asStated({"minSup": count, "maxPer": 4}, request_, size)
    assert kept == {"minSup": expected, "maxPer": 4} and type(kept["minSup"]) is type(expected)
    assert _understand.unused(spec("frequentPattern", **kept), request_) == [] or count in (40, 30, 3)
