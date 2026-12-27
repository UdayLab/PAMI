"""The preparation of raw tables: every layout gives the right database, every step is approved before it changes
anything, and a database in PAMI's own formats is never taken for a table."""

import random

import pytest

from PAMI.agent import PAMIAgent, Policy, _prepare
from PAMI.extras.inputOutputExamples import databases

LONG = """invoice,date,article,qty,unit price
A1,2024-03-01,Tea,2,3.5
A1,2024-03-01,Milk,1,1
A2,2024-03-02,tea,1,3.5
A2,2024-03-02,Sugar,4,0.5
A3,2024-03-05,Tea,1,3.5
A3,2024-03-05,Milk,2,1
A3,2024-03-05,Milk,1,1
"""


def _prepared(tmp_path, text, target="transactional", refuse=(), name="table.csv", **options):
    """(lines of the database, names of the steps)."""
    path = tmp_path / name
    path.write_text(text)
    table = _prepare.readTable(path)
    assert table is not None, "not recognised as a table"
    steps, _ = _prepare.prepare(table, target, tmp_path / "database.txt", lambda step: step.name not in refuse, options)
    assert path.read_text() == text                                    # the original file is never changed
    return (tmp_path / "database.txt").read_text().splitlines(), [step["step"] for step in steps]


def _sets(lines):
    return [set(line.split("\t")) - {""} for line in lines]


def test_long_table(tmp_path):
    lines, steps = _prepared(tmp_path, LONG)
    assert _sets(lines) == [{"Tea", "Milk"}, {"Tea", "Sugar"}, {"Tea", "Milk"}]     # tea is written as Tea
    assert steps == ["spelling", "repeated items", "transactions"]


def test_long_table_with_time(tmp_path):
    lines, steps = _prepared(tmp_path, LONG, "temporal")
    assert [line.split("\t")[0] for line in lines] == ["1", "2", "5"] and "timestamps" in steps


def test_long_table_with_utilities(tmp_path):
    lines, steps = _prepared(tmp_path, LONG, "utility")
    # 2 * 3.5 + 1 * 1 = 8, in tenths, since the miners read integers
    assert lines == ["Tea\tMilk:80:70\t10", "Tea\tSugar:55:35\t20", "Tea\tMilk:65:35\t30"]
    assert "utility" in steps


def test_sequences_of_customers(tmp_path):
    text = ("customer,date,product\nc1,2024-01-05,b\nc1,2024-01-01,a\nc1,2024-01-05,c\nc2,2024-01-02,a\n"
            "c2,2024-01-03,b\nc3,2024-01-03,a x\n")
    lines, steps = _prepared(tmp_path, text, "sequence")
    assert [line.split("\t") for line in lines] == [
        ["a", "-1", "b", "c", "-1", "-2"], ["a", "-1", "b", "-1", "-2"], ["a_x", "-1", "-2"]]
    assert "names of items" in steps


def test_binary_table(tmp_path):
    text = "id,bread,milk,eggs\n1,1,0,1\n2,1,1,0\n3,0,0,0\n4,0,1,1\n"
    lines, steps = _prepared(tmp_path, text)
    assert _sets(lines) == [{"bread", "eggs"}, {"bread", "milk"}, {"milk", "eggs"}]
    assert steps == ["transactions", "unused columns", "empty transactions"]
    lines, _ = _prepared(tmp_path, text, refuse=["empty transactions"])
    assert len(lines) == 4 and lines[2] == ""                          # a customer who has bought nothing
    lines, _ = _prepared(tmp_path, "bread;milk\nyes;no\nno;yes\nYes;YES\n")
    assert _sets(lines) == [{"bread"}, {"milk"}, {"bread", "milk"}]


def test_list_table(tmp_path):
    lines, _ = _prepared(tmp_path, 'order_id,items\n1,"milk, bread"\n2,"milk, eggs ,"\n3,bread\n')
    assert _sets(lines) == [{"milk", "bread"}, {"milk", "eggs"}, {"bread"}]


def _patients():
    draw = random.Random(3)
    return "patient_id,age,smoker,ward\n" + "".join(
        f"{100 + k},{20 + k},{draw.choice(['yes', 'no'])},{draw.choice(['north', 'south', ''])}\n" for k in range(30))


def test_attribute_table(tmp_path):
    lines, steps = _prepared(tmp_path, _patients())
    items = {item for line in _sets(lines) for item in line}
    assert items == {"age<30", "30<=age<40", "age>=40", "smoker=yes", "smoker=no", "ward=north", "ward=south"}
    assert steps == ["missing values", "transactions", "ranges of age", "unused columns"]
    lines, _ = _prepared(tmp_path, _patients(), bins=2)
    assert {"age<35", "age>=35"} <= {item for line in _sets(lines) for item in line}


def test_a_refused_step_is_left_out_or_ends_the_preparation(tmp_path):
    lines, _ = _prepared(tmp_path, _patients(), refuse=["ranges of age"])
    assert "age=20" in lines[0].split("\t")
    lines, _ = _prepared(tmp_path, _patients(), refuse=["unused columns"])
    assert "patient_id=100" in lines[0].split("\t")
    with pytest.raises(_prepare.Refused, match="transactions"):
        _prepared(tmp_path, LONG, refuse=["transactions"])


def test_a_step_is_approved_before_it_changes_anything(tmp_path):
    (tmp_path / "table.csv").write_text(LONG)
    seen = []

    def approve(step):
        assert not (tmp_path / "database.txt").exists()
        seen.append(step)
        return True

    _prepare.prepare(_prepare.readTable(tmp_path / "table.csv"), "transactional", tmp_path / "database.txt", approve)
    assert "1 rows repeat an item of the same invoice" in seen[1].summary and seen[1].required
    assert "The 7 rows are grouped by invoice into 3 transactions" in seen[-1].summary
    assert "Not used: date, qty, unit price" in seen[-1].summary


def test_returned_goods_and_missing_values(tmp_path):
    text = LONG + "A4,2024-03-06,Milk,-1,1\nA4,2024-03-06,n/a,1,1\nA4,2024-03-06,Salt,1,1\n"
    lines, steps = _prepared(tmp_path, text)
    assert _sets(lines)[-1] == {"Salt"} and steps[:3] == ["missing values", "incomplete rows", "returned items"]
    lines, _ = _prepared(tmp_path, text, refuse=["returned items"])
    assert _sets(lines)[-1] == {"Salt", "Milk"}
    with pytest.raises(_prepare.Refused):                              # a utility must not be negative
        _prepared(tmp_path, text, "utility", refuse=["returned items"])


@pytest.mark.parametrize("stamps, expected", [
    (["01/02/2024", "02/02/2024", "03/02/2024"], ["1", "2", "3"]),                       # day/month/year
    (["01/20/2024", "01/21/2024", "02/01/2024"], ["1", "2", "13"]),                      # month/day/year
    (["2024-01-01 10:00", "2024-01-01 10:05", "2024-01-01 11:00"], ["1", "6", "61"]),    # minutes
    (["0", "4", "9"], ["1", "5", "10"])])
def test_times(tmp_path, stamps, expected):
    text = "time,order,item\n" + "".join(f"{stamp},{k + 7},x\n{stamp},{k + 7},y\n" for k, stamp in enumerate(stamps))
    lines, _ = _prepared(tmp_path, text, "temporal")
    assert [line.split("\t") for line in lines] == [[stamp, "x", "y"] for stamp in expected]


def test_options_replace_the_recognition(tmp_path):
    text = "a,b,c\nx1,p,1\nx1,q,2\nx2,p,3\nx2,r,3\n"
    lines, _ = _prepared(tmp_path, text, transaction="a", item="b")
    assert _sets(lines) == [{"p", "q"}, {"p", "r"}]
    lines, _ = _prepared(tmp_path, text, layout="attributes")
    assert _sets(lines)[0] == {"a=x1", "b=p", "c=1"}
    for options, message in (({"item": "z"}, "no column 'z'"), ({"layout": "round"}, "layout"), ({"bins": 1}, "bins"),
                             ({"color": "a"}, "unknown options")):
        with pytest.raises(_prepare.PreparationError, match=message):
            _prepared(tmp_path, text, **options)


@pytest.mark.parametrize("target, message", [("temporal", "needs a column with the time"),
                                             ("utility", "one row per item"), ("graph", "but not as graph")])
def test_what_a_table_cannot_become(tmp_path, target, message):
    with pytest.raises(_prepare.PreparationError, match=message):
        _prepared(tmp_path, "id,bread,milk\n1,1,0\n2,1,1\n3,0,1\n", target)


def test_uneven_rows_are_reported(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("order,item\n" + "1,a\n2,b\n" * 200 + "3\n")
    with pytest.raises(_prepare.PreparationError, match="row 402 of the table has 1 cells"):
        _prepare.readTable(path)


def test_databases_are_not_tables(tmp_path):
    for kind in databases.KINDS:
        if kind == "binaryMatrix":                                           # a 0/1 matrix is a table with a header
            continue
        databases.writeDatabase(kind, str(tmp_path / "db.txt"))
        if kind != "dnaSequences":                                     # a csv table with the columns Id and Sequence
            assert _prepare.readTable(tmp_path / "db.txt") is None, kind
    for text in ("a,b\nc,d\na,c\n", "a\tb\nc\td\ne\tf\n", "1,a,b\n2,c,d\n3,a,d\n", "1\t5\n2\t6\n3\t7\n", "x,y\n", "",
                 "bread,milk\nmilk,eggs\nbread,eggs\ntea,milk\n"):
        (tmp_path / "db.csv").write_text(text)
        assert _prepare.readTable(tmp_path / "db.csv") is None, text


def _agent(tmp_path, answer=lambda request: True, **policy):
    asked = []
    return PAMIAgent(policy=Policy(**policy), folder=tmp_path / "e",
                     approve=lambda request: asked.append(request) or answer(request)), asked


def test_agent_asks_for_every_step_in_every_mode(tmp_path):
    (tmp_path / "shop.csv").write_text(LONG)
    agent, asked = _agent(tmp_path, autonomy="full")
    result = agent.run(database=str(tmp_path / "shop.csv"), spec={"family": "frequentPattern",
                                                                   "parameters": {"minSup": 2}})
    assert result.state == "COMPLETED", result.reason
    assert result.getPatterns() == {("Tea",): [3], ("Milk",): [2], ("Milk", "Tea"): [2]}
    assert [request["details"]["preparation"]["step"] for request in asked] == [
        "spelling", "repeated items", "transactions"]
    assert [step["step"] for step in result.extra["preparation"]] == ["spelling", "repeated items", "transactions"]
    assert "## Preparation [L" in open(result.report).read() and result.validation["status"] == "validated"


def test_agent_stops_when_a_required_step_is_refused(tmp_path):
    (tmp_path / "shop.csv").write_text(LONG)
    agent, asked = _agent(tmp_path, lambda request: False, autonomy="full")
    result = agent.run(database=str(tmp_path / "shop.csv"), spec={"family": "frequentPattern",
                                                                   "parameters": {"minSup": 2}})
    assert result.state == "CANCELLED" and "repeated items" in result.reason and len(asked) == 2


@pytest.mark.parametrize("family, parameters", [
    ("periodicFrequentPattern", {"minSup": 2, "maxPer": 4}), ("highUtilityPattern", {"minUtil": 7}),
    ("sequentialPattern", {"minSup": 1})])
def test_agent_prepares_what_the_family_needs(tmp_path, family, parameters):
    (tmp_path / "shop.csv").write_text(LONG)
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=str(tmp_path / "shop.csv"), spec={"family": family, "parameters": parameters})
    assert result.state == "COMPLETED" and result.validation["status"] == "validated", result.reason
    assert result.getPatterns()
    if family == "highUtilityPattern":                                 # minUtil 7 means 70 tenths
        assert result.parameters == {"minUtil": 70}
        assert result.getPatterns()[("Milk", "Tea")] == [145] and ("Sugar",) not in result.getPatterns()


def test_dataframes_and_options(tmp_path):
    import pandas

    frame = pandas.DataFrame({"a": ["x1", "x1", "x2", "x2"], "b": ["p", "q", "p", None], "c": [1, 2, 3, 4]})
    agent, _ = _agent(tmp_path, autonomy="full")
    spec = {"family": "frequentPattern", "parameters": {"minSup": 1}}
    result = agent.run(database=frame, spec=spec, preparation={"transaction": "a", "item": "b"})
    assert result.state == "COMPLETED", result.reason
    assert result.getPatterns() == {("p",): [2], ("q",): [1], ("p", "q"): [1]}
    result = agent.run(database=frame, spec=spec, preparation={"item": "zz"})
    assert result.state == "REQUIRES_USER_INPUT" and "no column 'zz'" in result.reason
    (tmp_path / "db.txt").write_text("a\tb\na\tc\n")
    result = agent.run(database=str(tmp_path / "db.txt"), spec=spec, preparation={"item": "a"})
    assert result.state == "REQUIRES_USER_INPUT" and "is not a table" in result.reason


def test_terminal(tmp_path, capsys):
    from PAMI.agent.__main__ import main

    (tmp_path / "t.csv").write_text("a,b,c\nx1,p,1\nx1,q,2\nx2,p,3\nx2,r,3\n")
    code = main(["--database", str(tmp_path / "t.csv"), "--family", "frequentPattern", "--minSup", "2", "--yes",
                 "--folder", str(tmp_path / "e"), "--prepare", "transaction=a", "--prepare", "item=b"])
    output = capsys.readouterr().out
    assert code == 0 and "grouped by a into 2 transactions" in output and "Patterns: 1 in" in output
