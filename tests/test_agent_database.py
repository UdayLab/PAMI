"""PAMI.agent.DatabaseSource: the rows that are read give exactly the transactions of the shop, the database is not changed,
and no password is written.

SQLite is always tested. The other databases are tested if PAMI_TEST_POSTGRESQL, PAMI_TEST_MYSQL or PAMI_TEST_MONGODB holds
the address, with the password, of an empty database that the tests may fill.
"""

import datetime
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

sa = pytest.importorskip("sqlalchemy")

from PAMI.agent import DatabaseSource, ModelProvider, PAMIAgent, Policy, _database  # noqa: E402
from PAMI.agent._prepare import PreparationError  # noqa: E402

ADDRESSES = {name: os.environ.get(f"PAMI_TEST_{name.upper()}") for name in ("postgresql", "mysql", "mongodb")}
KINDS = ["sqlite", *(name for name, address in ADDRESSES.items() if address)]
DAY = datetime.datetime(2026, 1, 1, 9, 30)


def _shop():
    """The rows of a shop, as Python data: the truth of the tests. Two products have the same name, one order has no
    lines, one line refers to a product that does not exist (only where the database allows it), and an item occurs twice."""
    draw = random.Random(5)
    names = ["bread", "milk", "butter", "jam", "tea", "sugar", "it's 100% \"raw\"", "café", "tea"]
    products = [(number, name, float(number) + 0.5, DAY) for number, name in enumerate(names, 1)]
    customers = [(number, f"person {number}", "Aizu" if number % 2 else "Tokyo") for number in range(1, 8)]
    orders, lines = [], []
    for number in range(1, 61):
        orders.append((number, draw.randint(1, 7), DAY + datetime.timedelta(days=number // 2, minutes=number),
                       "cancelled" if number % 10 == 0 else "completed"))
        for product in draw.sample(range(1, 10), draw.randint(1, 5)) if number != 7 else []:
            lines.append((len(lines) + 1, number, product, draw.randint(1, 4)))
    return products, customers, orders, lines


PRODUCTS, CUSTOMERS, ORDERS, LINES = _shop()


def _truth(condition=lambda order: True):
    """{order: {item: sum of quantity * price}} of the shop, computed without the database."""
    name = {number: (label, price) for number, label, price, _ in PRODUCTS}
    kept, found = {order[0] for order in ORDERS if condition(order)}, defaultdict(lambda: defaultdict(float))
    for _, order, product, quantity in LINES:
        if order in kept:
            found[order][name[product][0]] += quantity * name[product][1]
    return found


def _fillSql(address):
    made = sa.create_engine(address)
    data, text = sa.MetaData(), sa.String(80)
    tables = [
        sa.Table("products", data, sa.Column("id", sa.Integer, primary_key=True), sa.Column("name", text),
                 sa.Column("price", sa.Numeric(8, 2)), sa.Column("created_at", sa.DateTime)),
        sa.Table("customers", data, sa.Column("id", sa.Integer, primary_key=True), sa.Column("name", text),
                 sa.Column("city", text)),
        sa.Table("orders", data, sa.Column("id", sa.Integer, primary_key=True),
                 sa.Column("customer_id", sa.ForeignKey("customers.id")), sa.Column("ordered_at", sa.DateTime),
                 sa.Column("status", text)),
        sa.Table("order_items", data, sa.Column("id", sa.Integer, primary_key=True),
                 sa.Column("order_id", sa.ForeignKey("orders.id")), sa.Column("product_id", sa.ForeignKey("products.id")),
                 sa.Column("quantity", sa.Integer)),
        sa.Table("Readings 2026", data, sa.Column("tea", sa.Integer), sa.Column("milk", sa.Integer), sa.Column("jam", sa.Integer)),
        sa.Table("audit_log", data, sa.Column("id", sa.Integer, primary_key=True), sa.Column("message", sa.Text)),
    ]
    old = sa.MetaData()
    old.reflect(made)
    old.drop_all(made)
    data.create_all(made)
    rows = [PRODUCTS, CUSTOMERS, ORDERS, LINES, [(n % 2, n % 3 == 0, 1) for n in range(12)], [(1, "secret row")]]
    with made.begin() as connection:
        for table, values in zip(tables, rows):
            connection.execute(table.insert(), [dict(zip(table.c.keys(), map(_bare, value))) for value in values])
    made.dispose()


def _bare(value):
    return int(value) if isinstance(value, bool) else value


def _fillMongo(address):
    import pymongo

    with pymongo.MongoClient(address) as client:
        database = client.get_default_database()
        for name in database.list_collection_names():
            database.drop_collection(name)
        database.products.insert_many({"_id": n, "name": name, "price": price, "createdAt": at} for n, name, price, at in PRODUCTS)
        database.customers.insert_many({"_id": n, "name": name, "address": {"city": city}} for n, name, city in CUSTOMERS)
        held = defaultdict(list)
        for _, order, product, quantity in LINES:
            held[order].append({"productId": product, "quantity": quantity})
        database.orders.insert_many({"_id": n, "customerId": customer, "orderedAt": at, "status": status, "items": held[n],
                                     "tags": ["web", "new"]} for n, customer, at, status in ORDERS)


@pytest.fixture(scope="module", params=KINDS)
def address(request, tmp_path_factory):
    """The address of a filled database."""
    if request.param == "sqlite":
        found = f"sqlite:///{tmp_path_factory.mktemp('shop')}/shop.db"
        _fillSql(found)
        return found
    found = ADDRESSES[request.param]
    if request.param == "mongodb":
        _fillMongo(found)
    else:
        _fillSql(found.replace("postgresql://", "postgresql+psycopg://").replace("mysql://", "mysql+pymysql://"))
    return found


def _run(source, tmp_path, family="frequentPattern", refuse=(), **parameters):
    asked = []

    def approve(request):
        asked.append(request)
        return not any(name in request["details"] for name in refuse)

    result = PAMIAgent(policy=Policy(maxSeconds=100), approve=approve, folder=tmp_path).run(
        spec={"family": family, "parameters": parameters}, database=source)
    return result, asked


def _lines(result):
    return (result.folder / "database.txt").read_text(encoding="utf-8").splitlines()


def test_transactions(address, tmp_path):
    source = DatabaseSource(address)
    result, asked = _run(source, tmp_path, minSup=8)
    assert result.state == "COMPLETED", result.reason
    truth = sorted(sorted(items) for items in _truth().values())
    assert sorted(sorted(line.split("\t")) for line in _lines(result)) == truth
    read = next(request for request in asked if "extraction" in request["details"])
    assert "without changing it" in read["summary"] and "belong to more than one" in read["summary"]        # tea, twice
    assert result.validation["status"] == "validated"
    counted = sum({"bread", "milk"} <= set(items) for items in truth)
    assert {frozenset(items): int(values[0]) for items, values in result.getPatterns().items()}.get(
        frozenset({"bread", "milk"}), counted) == counted


def test_no_password_is_written(address, tmp_path):
    source = DatabaseSource(address)
    result, asked = _run(source, tmp_path, minSup=8)
    if source.password is None:
        assert result.state == "COMPLETED"                     # SQLite and the MongoDB of the CI have no password to leak
        return
    texts = [path.read_text(encoding="utf-8", errors="replace") for path in result.folder.rglob("*") if path.is_file()]
    assert source.password not in repr(source) + str(source) + json.dumps(asked, default=str) + "".join(texts)
    wrong = DatabaseSource(address, password="wrong-secret")
    with pytest.raises(PreparationError) as error:
        wrong.tables()
    assert "wrong-secret" not in str(error.value)


def test_utilities(address, tmp_path):
    result, _ = _run(DatabaseSource(address), tmp_path, "highUtilityPattern", minUtil=60)
    assert result.state == "COMPLETED", result.reason
    found = []
    for line in _lines(result):
        items, _, values = line.split(":")
        found.append({item: float(value) for item, value in zip(items.split("\t"), values.split("\t"))})
    scale = sum(sum(row.values()) for row in found) / sum(sum(items.values()) for items in _truth().values())
    assert scale in (1, 10, 100)
    order = lambda rows: sorted(sorted(row.items()) for row in rows)
    assert order(found) == order({item: round(value * scale, 6) for item, value in items.items()} for items in _truth().values())


def test_times_and_conditions(address, tmp_path):
    source = DatabaseSource(address)
    given = source.written(source.plan("temporal")[0])
    status, time = ("orders.status", "orders.orderedAt" if source.kind == "mongodb" else "orders.ordered_at")
    assert given["columns"]["time"] == time
    if not any(join["table"] == "orders" for join in given["joins"]) and given["table"] != "orders":
        given["joins"].append({"table": "orders", "from": "order_items.order_id", "to": "orders.id"})
    given["where"] = [{"column": status, "op": "!=", "value": "cancelled"}, {"column": time, "op": ">=", "value": "2026-01-10"}]
    result, _ = _run(DatabaseSource(address, plan=given), tmp_path, "periodicFrequentPattern", minSup=5, maxPer=20)
    assert result.state == "COMPLETED", result.reason
    kept = lambda order: order[3] != "cancelled" and order[2] >= datetime.datetime(2026, 1, 10)
    assert sorted(sorted(line.split("\t")[1:]) for line in _lines(result)) == sorted(map(sorted, _truth(kept).values()))
    stamps = [int(line.split("\t")[0]) for line in _lines(result)]
    assert stamps == sorted(stamps) and stamps[0] >= 1


def test_sequences_of_customers(address, tmp_path):
    source = DatabaseSource(address)
    plan, _ = source.plan("sequence")
    frame = source.extract(plan)
    orders = {order[0]: order for order in ORDERS}
    assert len(frame) == len(LINES)
    assert {str(value) for value in frame["transaction"]} == {str(orders[line[1]][1]) for line in LINES}


def test_refusal_reads_nothing(address, tmp_path):
    source = DatabaseSource(address)
    source.extract = lambda plan: pytest.fail("rows were read without an approval")
    result, _ = _run(source, tmp_path, refuse=("extraction",), minSup=8)
    assert result.state == "CANCELLED"


def test_store(address, tmp_path):
    source = DatabaseSource(address)
    result, _ = _run(source, tmp_path, minSup=8)
    before = source.tables()["products"]["rows"]
    asked = []
    assert source.store(result, "found_patterns", lambda request: asked.append(request)) == 0       # refused
    assert "found_patterns" not in source.tables() and "create the table found_patterns" in asked[0]["summary"]
    assert source.store(result, "found_patterns", lambda request: True) == len(result.getPatterns())
    source._tables = None
    held = source.tables()["found_patterns"]
    assert {"pattern", "items", "support"} <= set(held["columns"]) and source.tables()["products"]["rows"] in (before, 9)
    with pytest.raises(ValueError, match="already has"):
        source.store(result, "Found_Patterns", lambda request: True)
    with pytest.raises(ValueError, match="letters"):
        source.store(result, "x; DROP TABLE products", lambda request: True)
    if source.kind != "mongodb":
        frame = source.extract({"table": "found_patterns", "joins": [], "where": [],
                                "columns": {name: ["found_patterns", name] for name in ("pattern", "support")}})
        assert {tuple(sorted(json.loads(row.pattern))): row.support for row in frame.itertuples()} == {
            tuple(sorted(items)): float(values[0]) for items, values in result.getPatterns().items()}
        made = sa.create_engine(sa.engine.make_url(source.url).set(password=source.password))
        with made.begin() as connection:
            connection.execute(sa.text("DROP TABLE found_patterns"))
        made.dispose()


def test_program_gives_the_same_patterns(address, tmp_path):
    source = DatabaseSource(address)
    result, _ = _run(source, tmp_path / "one", minSup=8)
    program = (result.folder / "program.py").read_text(encoding="utf-8")
    code = ("import runpy, PAMI.agent as a, PAMI.agent._agent as b\n"
            "A = b.PAMIAgent.__init__\n"
            "b.PAMIAgent.__init__ = lambda self: A(self, approve=lambda request: True)\n"
            f"runpy.run_path({str(result.folder / 'program.py')!r}, run_name='__main__')\n")
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).parents[1]), *sys.path]))
    if source.password:
        environment[_database.PASSWORD] = source.password
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=110)
    assert done.returncode == 0, done.stderr[-2000:]
    from PAMI.agent._execute import readPatterns
    again = readPatterns(tmp_path / done.stdout.strip().splitlines()[-1].split(" are in ")[1])
    assert again == result.getPatterns() and "PLAN = " in program


def test_reading_cannot_write(address):
    source = DatabaseSource(address)
    if source.kind == "mongodb":
        plan, _ = source.plan("transactional")
        assert not {"$out", "$merge"} & {name for stage in _database._extract.pipeline(plan) for name in stage}
        return
    made = _database._extract.engine(source.url, source.password)
    with pytest.raises(sa.exc.DBAPIError), made.begin() as connection:
        connection.execute(sa.text("DELETE FROM audit_log"))
    made.dispose()


def test_unusable_plans(address):
    source, mongo = DatabaseSource(address), address.startswith("mongodb")
    good = source.written(source.plan("transactional")[0])
    wrong = [(dict(good, columns=dict(good["columns"], item="products.nam")), "no column"),
             (dict(good, table="nothing"), "needs a table"), (dict(good, sql="DROP TABLE products"), "invalid"),
             (dict(good, columns=dict(good["columns"], time="customers.name")), "without a join"),
             (dict(good, where=[{"column": "products.price", "op": "<", "value": "cheap"}]), "is no number"),
             (dict(good, where=[{"column": "products.price", "op": "or 1=1", "value": 1}]), "invalid")]
    if mongo:
        wrong.append((dict(good, columns={"transaction": "orders.tags", "item": "orders.items.productId"}, joins=[]), "independent"))
    else:
        wrong += [({"table": "orders", "joins": [{"table": "order_items", "from": "orders.id", "to": "order_items.order_id"}],
                    "columns": {"transaction": "orders.id", "item": "order_items.product_id"}}, "not unique"),
                  (dict(good, columns=dict(good["columns"], transaction="order_items.id")), "would have one item")]
    for plan, reason in wrong:
        with pytest.raises(PreparationError, match=reason):
            source.checked(plan)


def test_a_day_is_a_whole_day(address):
    source = DatabaseSource(address)
    plan = source.written(source.plan("temporal")[0])
    time, day = plan["columns"]["time"], datetime.date(2026, 1, 14)
    orders = {order[0]: order[2].date() for order in ORDERS}
    for op, wanted in (("<=", lambda d: d <= day), ("<", lambda d: d < day), (">", lambda d: d > day), (">=", lambda d: d >= day),
                       ("=", lambda d: d == day)):
        plan["where"] = [{"column": time, "op": op, "value": "2026-01-14"}]
        rows, _ = source.count(source.checked(plan))
        assert rows == sum(wanted(orders[line[1]]) for line in LINES) > 0, op
    plan["where"][0]["op"] = "!="
    with pytest.raises(PreparationError, match="a day needs"):
        source.checked(plan)


def test_a_hostile_value_is_a_value(address):
    source = DatabaseSource(address)
    plan = source.written(source.plan("transactional")[0])
    plan["where"] = [{"column": "products.name", "op": "=", "value": "it's 100% \"raw\""}]
    assert set(source.extract(source.checked(plan))["item"]) == {"it's 100% \"raw\""}
    plan["where"][0]["value"] = "x' OR '1'='1"
    assert source.count(source.checked(plan))[0] == 0


class _Model(ModelProvider):
    """A model with fixed answers, which keeps what it was sent."""

    remote = False

    def __init__(self, answers):
        self.answers, self.seen = list(answers), []

    def structured(self, messages, schema, system=None, maxTokens=4096):
        self.seen.append(json.dumps(messages))
        return self.answers.pop(0)


def test_plan_of_a_model(address):
    source = DatabaseSource(address)
    good = source.written(source.plan("transactional")[0])
    bad = dict(good, columns=dict(good["columns"], item="products.title"))
    model = _Model([bad, dict(good, where=[{"column": "products.price", "op": ">", "value": 3}])])
    plan, author = source.plan("transactional", "patterns of products above 3 dollars", model)
    assert author == "model" and plan["where"][0]["value"] == 3 and "cannot be used" in model.seen[1]
    assert not any(value in "".join(model.seen) for value in ("bread", "person 1", "Tokyo", "secret row"))       # no rows
    assert source.plan("transactional", "patterns", _Model([bad, bad, bad]))[1] == "rules"


def test_a_request_that_limits_the_rows(tmp_path):
    address = f"sqlite:///{tmp_path}/shop.db"
    _fillSql(address)
    source = DatabaseSource(address)
    spec = {"family": "frequentPattern", "output": "all", "parameters": [{"name": "minSup", "value": 8}], "primary": "runtime",
            "goal": None, "significant": False, "alpha": None, "conditions": None, "missing": [],
            "unsupported": "completed orders only"}
    free = source.written(source.plan()[0])
    join = {"table": "orders", "from": "order_items.order_id", "to": "orders.id"}
    kept = dict(free, joins=[*free["joins"], join], where=[{"column": "orders.status", "op": "=", "value": "completed"}])
    for plan, state in ((kept, "COMPLETED"), (free, "REQUIRES_USER_INPUT")):       # a condition is never dropped silently
        class Reader(_Model):
            def structured(self, messages, schema, system=None, maxTokens=4096):
                self.seen.append(json.dumps(messages))
                return plan if schema is _database.PLAN else spec
        model = Reader([])
        result = PAMIAgent(model, Policy(explore=False), folder=tmp_path / state, approve=lambda request: True).run(
            "frequent products of completed orders only, minSup 8", source)
        assert result.state == state, result.reason
        assert "completed orders only" in model.seen[-1]
    result = PAMIAgent(Reader([]), Policy(explore=False), folder=tmp_path / "file", approve=lambda request: True).run(
        "frequent products of completed orders only, minSup 8", _csv(tmp_path))
    assert result.state == "REQUIRES_USER_INPUT" and "cannot do this part" in result.reason                 # a file, as before


def _csv(tmp_path):
    path = tmp_path / "lines.csv"
    path.write_text("order,product\n1,tea\n1,milk\n2,tea\n2,jam\n3,tea\n")
    return path


def test_a_remote_model_sees_the_columns_only_after_a_yes(tmp_path, monkeypatch):
    from PAMI.agent import _terms

    address = f"sqlite:///{tmp_path}/shop.db"
    _fillSql(address)
    monkeypatch.setattr(_terms, "mayUse", lambda provider: True)
    source = DatabaseSource(address)
    spec = {"family": "frequentPattern", "output": "all", "parameters": [{"name": "minSup", "value": 8}], "primary": "runtime",
            "goal": None, "significant": False, "alpha": None, "conditions": None, "missing": []}
    for allowed in (True, False):
        model = _Model([spec, spec, source.written(source.plan()[0])])       # a request is read twice
        model.remote = True
        asked = []
        PAMIAgent(model, Policy(explore=False), folder=tmp_path / str(allowed), approve=lambda request: asked.append(request)
                  or "schema" in request["details"] and allowed).run("frequent products, minSup 8", source)
        assert "schema" in asked[0]["details"]
        assert "extraction" in asked[1]["details"]
        assert any("order_items" in text for text in model.seen) == allowed
        assert asked[1]["details"]["extraction"]["author"] == ("model" if allowed else "rules")


@pytest.mark.skipif(sys.platform == "win32", reason="the address of a file")
def test_one_table_as_it_is(tmp_path):
    address = f"sqlite:///{tmp_path}/shop.db"
    _fillSql(address)
    result, _ = _run(DatabaseSource(address, plan={"table": "Readings 2026"}), tmp_path, minSup=2)
    assert result.state == "COMPLETED", result.reason
    assert sorted(_lines(result)) == sorted("\t".join(name for name, on in (("tea", n % 2), ("milk", n % 3 == 0), ("jam", 1))
                                                       if on) for n in range(12))


def test_undeclared_keys(tmp_path):
    made = sa.create_engine(f"sqlite:///{tmp_path}/old.db")
    with made.begin() as connection:
        for text in ("CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT)",
                     "CREATE TABLE sales (receipt_no INTEGER, product_id INTEGER)",
                     "INSERT INTO products VALUES (1, 'tea'), (2, 'milk')",
                     "INSERT INTO sales VALUES (1, 1), (1, 2), (2, 1), (2, 9), (3, 2)"):
            connection.execute(sa.text(text))
    made.dispose()
    source = DatabaseSource(f"sqlite:///{tmp_path}/old.db")
    plan, _ = source.plan("transactional")
    rows, notes = source.count(plan)
    assert rows == 5 and "1 row(s) of sales refer to a row of products that does not exist" in notes
    assert "inferred from the name" in source.summary(plan, rows, notes)


def test_addresses(tmp_path):
    source = DatabaseSource("postgres://anna:p%40ss@db.example.com:5432/shop?sslmode=require")
    assert (source.url, source.password) == ("postgresql+psycopg://anna@db.example.com:5432/shop?sslmode=require", "p@ss")
    source = DatabaseSource("mysql://db.example.com/shop?password=top&charset=utf8mb4")
    assert source.password == "top" and "top" not in source.url
    for wrong in ("shop.txt", "oracle://x/y", "http://x/y", f"sqlite:///{tmp_path}/none.db", "mongodb://host"):
        with pytest.raises(ValueError):
            DatabaseSource(wrong)
    assert not (tmp_path / "none.db").exists()
