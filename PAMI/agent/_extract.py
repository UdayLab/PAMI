"""Read rows from a company database into a pandas DataFrame after a fixed plan, without changing the database.

This file is also the body of the programs that :class:`PAMI.agent.DatabaseSource` writes: the program holds the plan as
data and these functions as they are here, so that no part of it was written by a language model, and the agent and the
program read the same rows.

A plan is a dict with

- ``table``: the table (or collection) whose rows are read, each once;
- ``joins``: a list of ``{"table", "from": [table, column], "to": [table, column]}``, each of which looks up at most one row,
  since ``to`` is unique;
- ``columns``: ``{name in the frame: [table, column]}``;
- ``where``: a list of ``{"column": [table, column], "op", "type", "value"}``.
"""

import datetime
import decimal

OPERATORS = ("=", "!=", "<", "<=", ">", ">=", "in")


def typed(kind, value):
    """A value of a condition in the type of its column: text, number, date, time or boolean."""
    if isinstance(value, list):
        return [typed(kind, item) for item in value]
    if kind == "number":
        number = decimal.Decimal(str(value))
        return int(number) if number == number.to_integral_value() else float(number)
    if kind == "date":
        return datetime.date.fromisoformat(str(value)[:10])
    if kind == "time":
        return datetime.datetime.fromisoformat(str(value))
    if kind == "id":
        import bson

        return bson.ObjectId(str(value))
    if kind == "boolean":
        if str(value).lower() not in ("true", "false", "1", "0"):
            raise ValueError(f"{value!r} is neither true nor false")
        return str(value).lower() in ("true", "1")
    return str(value)


# ---- SQL databases, through SQLAlchemy

def statement(plan, schema=None):
    """The SELECT statement of a plan. Every name is quoted and every value is a bound parameter."""
    import sqlalchemy as sa

    names = {}
    for table, column in [*plan["columns"].values(), *(c["column"] for c in plan["where"]),
                          *(end for join in plan["joins"] for end in (join["from"], join["to"]))]:
        names.setdefault(table, {})[column] = None
    names.setdefault(plan["table"], {})
    tables = {table: sa.table(table, *map(sa.column, columns), schema=schema) for table, columns in names.items()}
    source = tables[plan["table"]]
    for join in plan["joins"]:
        (left, key), (right, unique) = join["from"], join["to"]
        source = source.outerjoin(tables[right], tables[left].c[key] == tables[right].c[unique])
    query = sa.select(*(tables[table].c[column].label(name) for name, (table, column) in plan["columns"].items()))
    query = query.select_from(source)
    for condition in plan["where"]:
        column, value = tables[condition["column"][0]].c[condition["column"][1]], typed(condition["type"], condition["value"])
        query = query.where({"=": column.__eq__, "!=": column.__ne__, "<": column.__lt__, "<=": column.__le__,
                             ">": column.__gt__, ">=": column.__ge__, "in": column.in_}[condition["op"]](value))
    return query


def engine(url, password=None):
    """A SQLAlchemy engine whose connections cannot write."""
    import sqlalchemy as sa

    address = sa.engine.make_url(url)
    if password is not None:
        address = address.set(password=password)
    # a PostgreSQL server with the encoding SQL_ASCII would otherwise return bytes
    encoding = {"client_encoding": "utf8"} if address.drivername == "postgresql+psycopg" else {}
    made = sa.create_engine(address, poolclass=sa.pool.NullPool, connect_args=encoding)
    if address.get_backend_name() == "postgresql":
        made = made.execution_options(postgresql_readonly=True)
    else:
        command = {"sqlite": "PRAGMA query_only = ON"}.get(address.get_backend_name(), "SET SESSION TRANSACTION READ ONLY")

        @sa.event.listens_for(made, "connect")
        def readOnly(connection, record):
            cursor = connection.cursor()
            cursor.execute(command)
            cursor.close()
    return made


def _readSql(url, plan, password, schema, maxRows):
    made = engine(url, password)
    try:
        with made.connect() as connection:
            found = connection.execution_options(stream_results=True).execute(statement(plan, schema))
            rows = []
            while part := found.fetchmany(50000):
                rows += map(tuple, part)
                _enough(rows, maxRows)
            return rows
    finally:
        made.dispose()


# ---- MongoDB, through pymongo

def pipeline(plan):
    """The aggregation of a plan. A list on the way to a column is unwound, so that each of its elements is a row."""
    used = [*plan["columns"].values(), *(c["column"] for c in plan["where"]), *(join["from"] for join in plan["joins"])]
    joined = {join["table"]: f"joined{number}" for number, join in enumerate(plan["joins"])}
    path = lambda end: end[1] if end[0] == plan["table"] else f"{joined[end[0]]}.{end[1]}"
    lists = plan.get("lists", [])

    def test(condition):
        value = typed(condition["type"], condition["value"])
        if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
            value = datetime.datetime(value.year, value.month, value.day)
        operator = {"=": "$eq", "!=": "$ne", "<": "$lt", "<=": "$lte", ">": "$gt", ">=": "$gte", "in": "$in"}
        found = {operator[condition["op"]]: value}
        if condition["op"] == "!=":                          # as in SQL, a missing value satisfies no condition
            found["$nin"] = [None]
        return {"$match": {path(condition["column"]): found}}

    early = [c for c in plan["where"] if c["column"][0] == plan["table"]
             and not any(c["column"][1] == name or c["column"][1].startswith(name + ".") for name in lists)]
    stages = [test(condition) for condition in early]
    stages += [{"$unwind": {"path": "$" + name, "preserveNullAndEmptyArrays": False}} for name in lists
               if any(end[0] == plan["table"] and (end[1] == name or end[1].startswith(name + ".")) for end in used)]
    for join in plan["joins"]:
        name = joined[join["table"]]
        stages += [{"$lookup": {"from": join["table"], "localField": path(join["from"]), "foreignField": join["to"][1],
                                "as": name}},
                   {"$unwind": {"path": "$" + name, "preserveNullAndEmptyArrays": True}}]
    stages += [test(condition) for condition in plan["where"] if condition not in early]
    return stages + [{"$project": {"_id": 0, **{name: "$" + path(end) for name, end in plan["columns"].items()}}}]


def client(url, password=None):
    """A pymongo client; only finds, counts and aggregations without an output stage are sent through it."""
    import pymongo

    return pymongo.MongoClient(url, serverSelectionTimeoutMS=10000, **({"password": password} if password else {}))


def _readMongo(url, plan, password, maxRows):
    with client(url, password) as connection:
        rows = []
        for document in connection.get_default_database().get_collection(plan["table"]).aggregate(
                pipeline(plan), allowDiskUse=True, batchSize=10000):
            rows.append(tuple(document.get(name) for name in plan["columns"]))
            _enough(rows, maxRows)
        return rows


def _enough(rows, maxRows):
    if len(rows) > maxRows:
        raise ValueError(f"the plan reads more than {maxRows:,} rows; add a condition, or raise maxRows")


def extract(url, plan, password=None, schema=None, maxRows=10_000_000):
    """The rows of a plan as a pandas DataFrame, whose columns are the names in ``plan["columns"]``.

    Parameters
    ----------
    url : str
        The address of the database, such as ``postgresql+psycopg://anna@db.example.com/shop``, without a password.
    plan : dict
        The plan, as described at the top of this file.
    password : str or None
        The password of the user of the database.
    schema : str or None
        The schema of the tables of a SQL database; None is the default one.
    maxRows : int
        Reading stops with an error if there are more rows.
    """
    import pandas

    rows = _readMongo(url, plan, password, maxRows) if url.startswith("mongodb") else \
        _readSql(url, plan, password, schema, maxRows)
    # dtype=object keeps an identifier such as 7 beside a missing one from becoming 7.0
    return pandas.DataFrame(rows, columns=list(plan["columns"]), dtype=object)
