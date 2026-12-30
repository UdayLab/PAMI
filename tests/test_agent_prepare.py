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
    """(lines of the database, names of the steps after the one that confirms the header)."""
    path = tmp_path / name
    path.write_text(text)
    table = _prepare.readTable(path)
    assert table is not None, "not recognised as a table"
    steps, _ = _prepare.prepare(table, target, tmp_path / "database.txt", lambda step: step.name not in refuse, options)
    assert path.read_text() == text                                    # the original file is never changed
    assert steps.pop(0)["step"] == "first line"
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
    assert steps == ["unused columns", "transactions", "empty transactions"]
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
    assert steps == ["missing values", "ranges of age", "unused columns", "transactions"]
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
    assert "1 rows repeat an item of the same invoice" in seen[2].summary and seen[2].required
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
        "first line", "spelling", "repeated items", "transactions"]
    assert [step["step"] for step in result.extra["preparation"]] == [
        "first line", "spelling", "repeated items", "transactions"]
    assert "## Preparation [L" in open(result.report).read() and result.validation["status"] == "validated"


def test_agent_stops_when_a_required_step_is_refused(tmp_path):
    (tmp_path / "shop.csv").write_text(LONG)
    agent, asked = _agent(tmp_path, lambda request: request["details"]["preparation"]["step"] == "first line",
                          autonomy="full")
    result = agent.run(database=str(tmp_path / "shop.csv"), spec={"family": "frequentPattern",
                                                                   "parameters": {"minSup": 2}})
    assert result.state == "CANCELLED" and "repeated items" in result.reason and len(asked) == 3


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


# ---- defects that an independent review has found

BASKETS = [["milk", "bread"], ["milk", "eggs"], ["bread", "eggs", "milk"], ["tea"], ["bread", "tea"], ["milk"]] * 3


def _long(header, row, sep=","):
    lines = [sep.join(row(number, item)) for number, basket in enumerate(BASKETS) for item in basket]
    return "\n".join([header, *lines]) + "\n"


def _expected(lines):
    assert _sets(lines) == [set(basket) for basket in BASKETS]


@pytest.mark.parametrize("header, row, sep", [
    (",receipt,product", lambda k, item: [str(7 * k), f"R{k}", item], ","),                # the index of pandas
    ("receipt,product,discount,quantity", lambda k, item: [f"R{k}", item, "0", "1"], ","),   # a discount is no count
    ("customer_id,order_id,product", lambda k, item: [f"C{k % 4}", f"R{k}", item], ","),
    ("product_id,order_id,qty", lambda k, item: [item, f"R{k}", "1"], ","),
    ("Order;Article;Preis", lambda k, item: [f"R{k}", item, f"{k % 3},50"], ";"),          # a decimal comma
    ("OrderID,ProductName,UnitPrice", lambda k, item: [f"R{k}", item, "1.5"], ",")])
def test_the_right_columns_are_taken(tmp_path, header, row, sep):
    text = _long(header, row, sep)
    if header.startswith(","):                                         # pandas counts the rows
        first, *rest = text.splitlines()
        text = "\n".join([first, *(f"{k},{line.split(',', 1)[1]}" for k, line in enumerate(rest))]) + "\n"
    _expected(_prepared(tmp_path, text)[0])


def test_names_with_commas_are_items(tmp_path):
    text = _long("receipt,product", lambda k, item: [f"R{k}", f'"{item}, fresh"'])
    lines, _ = _prepared(tmp_path, text)
    assert _sets(lines) == [{f"{item}, fresh" for item in basket} for basket in BASKETS]


def test_another_grouping_is_mentioned(tmp_path):
    (tmp_path / "t.csv").write_text(_long("customer_id,order_id,date,product", lambda k, item: [
        f"C{k % 3}", str(k % 6), f"2026-01-{1 + k // 6:02}", item]))
    seen = []
    _prepare.prepare(_prepare.readTable(tmp_path / "t.csv"), "transactional", tmp_path / "db.txt",
                     lambda step: seen.append(step) or True)
    assert "with the option transaction=customer_id" in seen[-1].summary
    assert "use the option transaction=order_id+date" in seen[-1].summary      # the numbers start again every day
    lines, _ = _prepared(tmp_path, (tmp_path / "t.csv").read_text(), transaction="order_id+date")
    _expected(lines)
    # a sequence is what a customer does over time
    lines, _ = _prepared(tmp_path, (tmp_path / "t.csv").read_text(), "sequence")
    assert len(lines) == 3 and all(line.count("-1") == 3 for line in lines)


def test_sequences_without_a_time(tmp_path):
    lines, steps = _prepared(tmp_path, "customer,product\nc1,b\nc2,x\nc1,a\nc1,b\nc2,a\n", "sequence")
    assert [line.split() for line in lines] == [["b", "-1", "a", "-1", "b", "-1", "-2"], ["x", "-1", "a", "-1", "-2"]]
    assert steps[0] == "order of the rows"


@pytest.mark.parametrize("dates, message", [
    (["2026-02-03", "04/02/2026", "2026-02-05"], None), (["20260203", "20260204", "20260205"], None),
    (["20/01/2026", "01/25/2026", "02/03/2026"], "mix day/month and month/day"),
    (["2026-02-03", "soon", "2026-02-05"], "needs a column with the time")])
def test_dates_are_never_guessed_cell_by_cell(tmp_path, dates, message):
    text = "order,date,item\n" + "".join(f"{k},{date},x\n{k},{date},y\n" for k, date in enumerate(dates, 7))
    if message:
        with pytest.raises(_prepare.PreparationError, match=message) as error:
            _prepared(tmp_path, text, "temporal")
        assert not any(date in error.value.public for date in dates)
    else:
        assert [line.split("\t")[0] for line in _prepared(tmp_path, text, "temporal")[0]] == ["1", "2", "3"]


def test_a_table_without_a_header(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("".join(f"{k},item{k % 3},2026-01-0{1 + k % 5}\n" for k in range(20)))
    assert _prepare.readTable(path) is None                            # the first line holds a number and a date
    for first in ("yes,no,birthday", "a,2026-01-01,b"):
        path.write_text(first + "\n" + "x,y,z\nu,v,w\n" * 9)
        assert _prepare.readTable(path) is None
    path.write_text(_long("R99,tea", lambda k, item: [f"R{k}", item]))
    table = _prepare.openTable(path, None, {"header": "no"})
    assert table.columns == ["column 1", "column 2"] and table.rows[0] == ["R99", "tea"]
    _prepare.prepare(table, "transactional", tmp_path / "db.txt", lambda step: True,
                     {"header": "no", "transaction": "column 1", "item": "column 2"})
    assert _sets((tmp_path / "db.txt").read_text().splitlines()) == [{"tea"}, *map(set, BASKETS)]


@pytest.mark.parametrize("change, message", [
    (lambda lines: ["Sales of 2026", *lines], "title above a table"),
    (lambda lines: [*lines[:9], lines[9] + ",late", *lines[10:]], "row 10 of the table has 3 cells")])
def test_nearly_a_table_is_not_mined_as_a_database(tmp_path, change, message):
    lines = _long("receipt,product", lambda k, item: [f"R{k}", item]).splitlines()
    (tmp_path / "t.csv").write_text("\n".join(change(lines)) + "\n")
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=str(tmp_path / "t.csv"), spec={"family": "frequentPattern", "parameters": {"minSup": 2}})
    assert result.state == "REQUIRES_USER_INPUT" and message in result.reason


def test_a_possible_header_is_mentioned_in_the_plan(tmp_path):
    (tmp_path / "t.txt").write_text("city\tshop\n" + "Aizu\tA\nKoriyama\tB\nAizu\tB\n" * 2)
    agent, asked = _agent(tmp_path)
    agent.run(database=str(tmp_path / "t.txt"), spec={"family": "frequentPattern", "parameters": {"minSup": 1}})
    assert "The first line (city, shop) may be a header" in asked[-1]["summary"]


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "cp1252", "cp932"])
def test_encodings(tmp_path, encoding):
    items = ["\u725b\u4e73", "\u30d1\u30f3"] if encoding != "cp1252" else ["caf\u00e9", "caf\u00e8"]
    text = "receipt,product\n" + "".join(f"R{k},{items[k % 2]}\nR{k},x\n" for k in range(12))
    (tmp_path / "t.csv").write_bytes(text.encode(encoding))
    table, seen = _prepare.readTable(tmp_path / "t.csv"), []
    _prepare.prepare(table, "transactional", tmp_path / "db.txt", lambda step: seen.append(step.name) or True)
    lines = (tmp_path / "db.txt").read_text(encoding="utf-8").splitlines()
    assert _sets(lines)[:2] == [{items[0], "x"}, {items[1], "x"}]
    assert ("encoding" in seen) == (encoding != "utf-8-sig")            # a guess is confirmed


def test_line_breaks_in_a_cell(tmp_path):
    lines, steps = _prepared(tmp_path, _long("receipt,product", lambda k, item: [f"R{k}", f'"{item}\n(1 pc)"']))
    assert len(lines) == len(BASKETS) and "names of items" in steps


@pytest.mark.parametrize("line, sep", [("item901 item902 item903", "\t"), ("course91,course92,course93", ",")])
def test_numbered_items_are_no_header(tmp_path, line, sep):
    names = line.replace(" ", sep)
    draw = random.Random(1)
    stem = "item" if "item" in line else "course"
    (tmp_path / "t.csv").write_text("\n".join([names] + [sep.join(
        f"{stem}{n}" for n in draw.sample(range(30), 3)) for _ in range(50)]) + "\n")
    assert _prepare.readTable(tmp_path / "t.csv") is None


def test_utilities_of_totals_and_missing_prices(tmp_path):
    lines, _ = _prepared(tmp_path, "receipt,product,quantity,total\nr1,a,2,10\nr1,b,1,3\nr2,a,1,5\nr2,b,2,6\n",
                         "utility")
    assert lines == ["a\tb:13:10\t3", "a\tb:11:5\t6"]                  # the total holds the quantity already
    lines, steps = _prepared(tmp_path, "receipt,product,price\nr1,a,2\nr1,b,\nr2,a,1\nr2,b,4\n", "utility")
    assert lines == ["a:2:2", "a\tb:5:1\t4"] and "rows without a utility" in steps


def test_flags_with_names(tmp_path):
    text = "name,bread,milk,tea\n" + "".join(f"person {k},{k % 2},{(k + 1) % 2},1\n" for k in range(12))
    lines, _ = _prepared(tmp_path, text)
    assert _sets(lines)[:2] == [{"milk", "tea"}, {"bread", "tea"}]


def test_nullable_dataframe():
    pandas = pytest.importorskip("pandas")
    table = _prepare.fromDataFrame(pandas.DataFrame({"a": pandas.array([1, None], dtype="Int64"), "b": ["x", pandas.NA]}))
    assert table.rows == [["1", "x"], ["", ""]]


def test_items_with_spaces_stay_whole(tmp_path):
    rows = [["whole milk", "rye bread"], ["whole milk", "eggs"], ["whole milk", "rye bread", "eggs"], ["eggs"]] * 3
    (tmp_path / "db.txt").write_text("".join("\t".join(row) + "\n" for row in rows))
    agent, _ = _agent(tmp_path, autonomy="full")
    for output, parameters in (("closed", {"minSup": 6}), ("maximal", {"minSup": 6}), ("topk", {"k": 3})):
        result = agent.run(database=str(tmp_path / "db.txt"), spec={"family": "frequentPattern", "output": output,
                                                                     "parameters": parameters})
        assert result.state == "COMPLETED", result.reason
        assert {item for items in result.getPatterns() for item in items} <= {"whole milk", "rye bread", "eggs"}


def test_repeating_a_prepared_dataframe_keeps_the_unit(tmp_path):
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame({"receipt": ["r1", "r1", "r2", "r2", "r3"], "product": ["a", "b", "a", "b", "a"],
                              "price": [1.5, 2.0, 1.5, 0.5, 4.5]})
    agent, _ = _agent(tmp_path, autonomy="full")
    first = agent.run(database=frame, spec={"family": "highUtilityPattern", "parameters": {"minUtil": 5}})
    assert first.getPatterns() == {("a",): [75], ("a", "b"): [55]}
    again = agent.run(spec={"previous": True, "parameters": {"minUtil": 7}})
    assert again.state == "COMPLETED" and again.getPatterns() == {("a",): [75]}


def test_the_options_apply_to_the_next_file(tmp_path):
    for month in ("jan", "feb"):
        (tmp_path / f"{month}.csv").write_text(_long("kunde,ware,wert", lambda k, item: [f"K{k}", item, "3"]))
    agent, _ = _agent(tmp_path, autonomy="full")
    options = {"transaction": "kunde", "item": "ware"}
    spec = {"family": "frequentPattern", "parameters": {"minSup": 3}}
    first = agent.run(database=str(tmp_path / "jan.csv"), spec=spec, preparation=options)
    again = agent.run(database=str(tmp_path / "feb.csv"), spec={"previous": True})
    assert again.state == "COMPLETED" and again.getPatterns() == first.getPatterns()


# ---- tables that were taken for databases

ROWS = ["tomato; onion; basil", "onion; garlic", "tomato; basil", "garlic; tomato; onion"]


@pytest.mark.parametrize("header", ["recipe,ingredients", "dish,contents", "number,what is in it"])
def test_a_column_of_lists_is_a_table(tmp_path, header):
    path = tmp_path / "t.csv"
    path.write_text(header + "\n" + "".join(f"R{number},{ROWS[number % 4]}\n" for number in range(40)))
    table = _prepare.openTable(path)
    assert table is not None and table.columns == header.split(",")


def attributes(path, header, first="A{}"):
    weather, road = ("dry", "rain", "fog"), ("dry", "wet", "icy")
    path.write_text((header + "\n" if header else "") + "".join(
        f"{first.format(number)},{weather[number % 3]},{road[number * 7 % 5 % 3]}\n" for number in range(60)))
    return _prepare.openTable(path)


def test_columns_that_share_values_are_a_table(tmp_path):
    assert attributes(tmp_path / "a.csv", "case_id,weather,road").columns == ["case_id", "weather", "road"]
    assert attributes(tmp_path / "b.csv", None) is None


def test_a_database_with_lines_of_one_length_is_no_table(tmp_path):
    import random
    draw = random.Random(1)
    path = tmp_path / "database.txt"
    items = [f"product{letter}" for letter in "abcdefghijklmnopqrstuvwxyz"]
    path.write_text("".join(",".join(draw.sample(items, 4)) + "\n" for _ in range(80)))
    assert _prepare.openTable(path, ",") is None


@pytest.mark.parametrize("hours, found", [(range(0, 120, 3), "hour"), ([8, 17, 9, 12] * 10, None)])
def test_an_hour_is_the_time_only_in_the_order_of_the_rows(tmp_path, hours, found):
    path = tmp_path / "t.csv"
    path.write_text("order_id,hour,product\n" + "".join(
        f"O{number // 2},{hour},{'bread milk jam'.split()[number % 3]}\n" for number, hour in enumerate(hours)))
    table = _prepare.openTable(path)
    assert _prepare._Columns(table, {}, "temporal").time() == found


# ---- tables whose layout was not recognised before

def _made(tmp_path, text, target="transactional", **options):
    path, seen = tmp_path / "raw.csv", []
    path.write_text(text, encoding="utf-8")
    log, scale = _prepare.prepare(_prepare.openTable(path, None, options), target, tmp_path / "made.txt",
                                  lambda step: seen.append(step) or True, options)
    return (tmp_path / "made.txt").read_text(encoding="utf-8").splitlines(), seen, scale


FARMS = "farm,hectares,wheat,maize,oats,rye,barley\nF1,30,yes,no,no,yes,no\nF2,75,no,yes,no,no,no\n" \
        "F3,30,yes,yes,no,no,yes\nF4,12,no,no,yes,no,no\n"


def test_a_column_that_describes_the_rows_does_not_hide_a_binary_table(tmp_path):
    lines, seen, _ = _made(tmp_path, FARMS)
    assert lines == ["wheat\trye", "maize", "wheat\tmaize\tbarley", "oats"]
    assert any(step.name == "unused columns" and "farm, hectares" in step.summary and not step.required for step in seen)


def test_numbered_columns_hold_items(tmp_path):
    lines, _, _ = _made(tmp_path, "student,course_1,course_2,course_3\nT1,algebra,physics,\nT2,physics,algebra,art\n"
                                  "T3,art,,\nT4,algebra,art,\n")
    assert lines == ["algebra\tphysics", "physics\talgebra\tart", "art", "algebra\tart"]


def test_numbered_columns_with_different_meanings_are_attributes(tmp_path):
    lines, _, _ = _made(tmp_path, "id,answer 1,answer 2\na,red,car\nb,red,bus\nc,blue,car\nd,red,car\n")
    assert "answer 1=red" in lines[0]


METER = "hour,kettle,oven,iron,lamp,fan\n2,60,0,0,0,0\n3,0,0,0,40,5.5\n5,30,0,200,0,0\n9,0,900,0,0,0\n"


@pytest.mark.parametrize("target, expected", [
    ("transactional", ["kettle", "lamp\tfan", "kettle\tiron", "oven"]),
    ("temporal", ["2\tkettle", "3\tlamp\tfan", "5\tkettle\tiron", "9\toven"]),
    ("utility", ["kettle:600:600", "lamp\tfan:455:400\t55", "kettle\tiron:2300:300\t2000", "oven:9000:9000"])])
def test_amounts_of_zero_are_absent_items(tmp_path, target, expected):
    lines, _, scale = _made(tmp_path, METER, target)
    assert lines == expected and scale == (10 if target == "utility" else 1)


def test_numbers_without_zeros_stay_attributes(tmp_path):
    lines, _, _ = _made(tmp_path, "age,height,weight,pulse\n1,2,3,4\n2,2,3,4\n1,2,4,4\n1,3,3,5\n")
    assert "age=1" in lines[0]


def test_a_rate_is_multiplied_by_its_quantity(tmp_path):
    lines, _, _ = _made(tmp_path, "session,exercise,sets,minutes_per_set\nS1,squat,3,5\nS1,press,2,4\nS2,squat,1,6\n"
                                  "S2,squat,2,5\n", "utility")
    assert lines == ["squat\tpress:23:15\t8", "squat:16:16"]


def test_where_keeps_the_rows_of_the_request(tmp_path):
    text = "session,site,exercise\nS1,park,squat\nS1,park,press\nS2,station,squat\nS2,station,row\nS3,Station,row\n" \
           "S3,Station,squat\n"
    lines, seen, _ = _made(tmp_path, text, where="site=station")
    assert lines == ["squat\trow", "row\tsquat"]
    assert "Only the 4 of the 6 rows with site = station are used" in seen[1].summary
    assert len(_made(tmp_path, text, where="site=park|station")[0]) == 3


@pytest.mark.parametrize("where, message", [("site", "column=value"), ("place=park", "no column 'place'"),
                                            ("site=beach", "no row has site=beach")])
def test_a_wrong_where_is_refused(tmp_path, where, message):
    with pytest.raises(_prepare.PreparationError, match=message):
        _made(tmp_path, "session,site,exercise\nS1,park,squat\nS1,park,press\n", where=where)
