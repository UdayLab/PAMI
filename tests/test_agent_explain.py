"""The check of the numbers in an explanation: right numbers pass in the ways in which people write them, and wrong
ones are found although they occur elsewhere in the output."""

import pytest

from PAMI.agent import PAMIAgent, Policy, _explain, checkExplanation

# 60 receipts; the supports are consistent with each other
PATTERNS = {("bread",): [25], ("butter",): [20], ("whole milk",): [30], ("eggs",): [14], ("bread", "butter"): [17],
            ("bread", "whole milk"): [13], ("butter", "whole milk"): [12], ("bread", "butter", "whole milk"): [12]}
FACTS = _explain.Facts(PATTERNS.items(), 60, {"the number of distinct items": 9, "the runtime": 0.0213},
                       {"significant patterns": 1}, {"minSup": 12})

RIGHT = [
    "There are 8 patterns.",
    "The run found eight patterns in 60 receipts.",
    "Bread and butter were bought together 17 times.",
    "Bread and butter are together in 28% of the receipts.",
    "{bread, butter} occurs in 17 of the 60 receipts (28.3%).",
    "Of the 25 receipts with bread, 17 also contain butter, which is 68%.",
    "85% of the customers who buy butter also buy bread.",
    "Bread and butter occur together about 2 times as often as expected.",
    "Together, bread and butter have a lift of 2.04.",
    "Whole milk is the most frequent item. It occurs in 30 receipts, i.e., in half of them or 50%.",
    "Bread, butter and whole milk occur 25, 20 and 30 times, respectively.",
    "The most frequent items are whole milk (30), bread (25) and butter (20).",
    "- **whole milk**: 30\n- **bread**: 25\n- **eggs**: 14",
    "| No. | Pattern | Support |\n|---|---|---|\n| 1 | bread, butter | 17 |\n| 2 | eggs | 14 |",
    "1. Bread and butter: support 17\n2. Eggs: support 14",
    "With minSup = 12, every pattern occurs in at least 12 receipts.",
    "The supports range from 12 to 30, with a mean of 17.9.",
    "Only 1 pattern has 3 items, and 4 patterns have 2 or more items.",
    "4 patterns contain bread.",
    "Bread and butter are bought together in more than 25% of the receipts.",
    "Nearly 30% of the receipts contain bread and butter.",
    "About 3 in 10 receipts contain bread and butter.",
    "The run R1 took 0.02 s, and pattern No. 7 is about eggs, with 14 receipts.",
    "The database has 9 distinct items.",
    "Breads and butter appear together 17 times.",
    "Only 1 of the patterns is significant.",
]

WRONG = [
    ("The run found 11 patterns.", ["11"]),
    ("The run found nine patterns.", ["nine"]),
    ("Bread and butter were bought together 14 times.", ["14"]),                 # 14 is the support of eggs
    ("Bread and butter were bought together 25 times.", ["25"]),                 # 25 is the support of bread
    ("Bread and butter are together in 97% of the receipts.", ["97"]),
    ("Bread and butter are together in 29% of the receipts.", ["29"]),
    ("Of the 25 receipts with bread, 18 also contain butter.", ["18"]),
    ("Whole milk is popular. It occurs in 25 receipts.", ["25"]),                # the sentence continues with milk
    ("Eggs occur in 41 receipts, and bread in 25.", ["41"]),
    ("- bread: 25\n- eggs: 17", ["17"]),
    ("| bread, butter | 17 |\n| eggs | 15 |", ["15"]),
    ("Bread and butter occur together 3.4 times as often as expected.", ["3.4"]),
    ("5 patterns contain bread.", ["5"]),
    ("The supports range from 10 to 30.", ["10"]),
    ("The minSup of 15 was used.", ["15"]),
    ("Try a minSup of 15.", []),                                                 # a proposal, not a claim
    ("Bread and eggs occur together 13 times.", ["13"]),                         # the run did not report this pattern
    ("Bread and butter are bought together in more than 40% of the receipts.", ["40"]),
]


@pytest.mark.parametrize("text", RIGHT)
def test_right_numbers_are_supported(text):
    outcome = _explain.check(text, [FACTS])
    assert outcome["status"] == "supported", [item for item in outcome["numbers"] if item["status"] == "unsupported"]


@pytest.mark.parametrize("text, numbers", WRONG)
def test_wrong_numbers_are_found(text, numbers):
    outcome = _explain.check(text, [FACTS])
    assert [item["number"] for item in outcome["numbers"] if item["status"] == "unsupported"] == numbers
    assert all(item.get("source") or item.get("reason") for item in outcome["numbers"])


def test_what_is_not_a_claim():
    text = "On 2026-12-27 I would try minSup=5 next.\n\n## 2. Next steps\n1. Look at D1, R2 and the top 3 patterns."
    outcome = _explain.check(text, [FACTS])
    assert outcome["status"] == "noNumbers" and outcome["checked"] == 0 and _explain.describe(outcome) == ""


def test_numbers_stated_earlier():
    text = "The advice came from a sample of 37%."
    assert _explain.check(text, [FACTS])["status"] == "unsupported"
    assert _explain.check(text, [FACTS], _explain.numbersIn({"sample": "37"}))["status"] == "supported"
    # but not for a pattern
    assert _explain.check("Bread and butter: 37.", [FACTS], [37.0])["status"] == "unsupported"


def test_items_with_numbers_and_punctuation():
    facts = _explain.Facts({("i3.low",): [4.52], ("i12",): [7], ("i12", "i3.low"): [3.25]}.items(), 20)
    assert _explain.check("i3.low has 4.5, and i12 with i3.low 3.25.", [facts])["status"] == "supported"
    assert _explain.check("i12 has the support 12.", [facts])["status"] == "unsupported"
    numeric = _explain.Facts({("3",): [9], ("5",): [8], ("3", "5"): [6]}.items(), 20)
    assert _explain.check("{3, 5} occurs 6 times.", [numeric])["status"] == "supported"
    assert _explain.check("{3, 5} occurs 7 times.", [numeric])["status"] == "unsupported"


def test_sequences_and_rules():
    facts = _explain.Facts({("a", "b c"): [6], ("a",): [9]}.items(), 12, sequences=True)
    assert _explain.check("a, followed by b and c, occurs in 6 sequences, i.e., 50%.", [facts])["status"] == "supported"
    rules = _explain.Facts({("tea", "=>", "sugar"): [0.4, 0.8]}.items(), 50)
    assert _explain.check("tea => sugar has the confidence 80% and the support 0.4.", [rules])["status"] == "supported"
    assert _explain.check("tea => sugar has the confidence 85%.", [rules])["status"] == "unsupported"


def test_several_runs():
    other = _explain.Facts({("bread", "butter"): [5]}.items(), 60)
    assert _explain.check("Bread and butter: 5 times.", [FACTS])["status"] == "unsupported"
    assert _explain.check("Bread and butter: 5 times.", [FACTS, other])["status"] == "supported"


def test_result_of_the_agent(tmp_path):
    path = tmp_path / "shop.txt"
    path.write_text("bread\tbutter\n" * 6 + "bread\n" * 2 + "tea\n" * 4)
    agent = PAMIAgent(policy=Policy(autonomy="full"), folder=tmp_path / "e")
    result = agent.run(database=str(path), spec={"family": "frequentPattern", "parameters": {"minSup": 3}})
    good = "The 4 patterns come from 12 transactions. Bread and butter occur 6 times, i.e., in 50%."
    assert checkExplanation(good, result)["checked"] == 4 and checkExplanation(good, result)["status"] == "supported"
    outcome = checkExplanation("Bread and butter occur together 8 times.", result)
    assert outcome["status"] == "unsupported" and "1 of 1 numbers do not come" in _explain.describe(outcome)
    stopped = agent.run(database=str(path), spec={"family": "frequentPattern", "parameters": {"minSup": 3},
                                              "significant": True, "alpha": 5})
    with pytest.raises(ValueError, match="no patterns"):
        checkExplanation(good, stopped)


# ---- defects that an independent review has found: bread 24, butter 20, both 16, milk 10 of 40 transactions

SHOP = _explain.Facts([(["bread"], [24]), (["butter"], [20]), (["bread", "butter"], [16]), (["milk"], [10]),
                       (["bread", "milk"], [4])], 40, {}, {}, {"minSup": 2})
NUMBERED = _explain.Facts([(["1"], [15]), (["2"], [9]), (["1", "2"], [6])], 21)


@pytest.mark.parametrize("text", [
    "16 transactions do not contain bread.", "Bread or butter appears in 28 transactions.",
    "The support of milk is 10, which is 14 fewer than bread.", "Bread is 2.4 times as frequent as milk.",
    "Bread is bought in 24 of the 40 transactions.", "Bread and butter occur in 16 of 40 baskets.",
    "In 40 transactions, bread appears 24 times.", "Milk is bought in 1 in 4 baskets.", "Bread is in 3 in 5 baskets.",
    "Butter is bought in half of the transactions.", "The database has 40 transactions."])
def test_correct_sentences_raise_no_alarm(text):
    assert _explain.check(text, [SHOP])["status"] == "supported"


@pytest.mark.parametrize("text", [
    "Bread and butter occur together 40 times.", "Bread and butter occur together 2 times.",
    "Bread and butter are bought together fifteen times.", "Bread and butter are bought together twenty times.",
    "Bread and butter occur in a quarter of the transactions.", "The run used minSup = 7.",
    "Those 90 transactions contain bread.", "Bread occurs 3x as often as butter.", "Bread sells 1.5k units.",
    "Milk is bought in 1 in 3 baskets."])
def test_likely_errors_are_found(text):
    assert _explain.check(text, [SHOP])["status"] == "unsupported"


@pytest.mark.parametrize("text, status", [
    ("Items 1 and 2 occur together 6 times.", "supported"), ("Items 1 and 2 occur together 5 times.", "unsupported"),
    ("The database has 2 transactions.", "unsupported"), ("Item 1 occurs 2 times.", "unsupported")])
def test_items_that_are_numbers(text, status):
    assert _explain.check(text, [NUMBERED])["status"] == status
