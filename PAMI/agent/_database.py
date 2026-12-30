"""Mine the tables of a company database: PostgreSQL, MySQL, MariaDB, SQLite and MongoDB.

:class:`DatabaseSource` reads which tables a database has, proposes a *plan* (which rows are transactions, which column
holds the items, and which tables have to be joined), and reads the rows after the user has approved it. From there on they
are a raw table, which :mod:`PAMI.agent._prepare` turns into a database for the miners.

- The database is opened for reading only. Patterns are written back only by :meth:`DatabaseSource.store`, into a new
  table and after a question.
- A plan refers to tables and columns that exist, and joins a table only by a unique column. Therefore a join never
  multiplies rows, which would change the supports and the utilities.
- A language model may propose a plan. It sees the names and types of the columns, the keys and the numbers of rows, but
  no row. Its answer is data that is checked against the schema; no code of the model is run.
- A password is never written to a file, a ledger or a program.
"""

import datetime
import decimal
import json
import os
import re
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

from PAMI.agent import _extract
from PAMI.agent._prepare import _ITEM, _RECEIPT, PreparationError, _role, _words

PASSWORD = "PAMI_DATABASE_PASSWORD"                     # the environment variable with the password
ROLES = ("transaction", "item", "time", "quantity", "price")
NEEDED = {"transactional": (), "temporal": ("time",), "utility": (), "sequence": ("time",)}
_DRIVERS = {"postgresql": "postgresql+psycopg", "postgres": "postgresql+psycopg", "mysql": "mysql+pymysql",
            "mariadb": "mariadb+pymysql", "sqlite": "sqlite"}
_NAMES = {"postgresql": "PostgreSQL", "mysql": "MySQL", "mariadb": "MariaDB", "sqlite": "SQLite", "mongodb": "MongoDB"}
_LABEL = {"name", "title", "label", "description"}
_LATE = {"updated", "modified", "deleted", "birth", "birthday", "shipped", "delivered", "due", "expiry", "paid"}
SHOWN = 60                                              # tables that a language model is shown

PLAN = {"type": "object", "additionalProperties": False, "required": ["table", "joins", "columns", "where"], "properties": {
    "table": {"type": "string"},
    "joins": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["table", "from", "to"],
        "properties": {"table": {"type": "string"}, "from": {"type": "string"}, "to": {"type": "string"}}}},
    "columns": {"type": "object", "additionalProperties": False, "required": ["transaction", "item"],
                "properties": {role: {"type": ["string", "null"]} for role in ROLES}},
    "where": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["column", "op", "value"],
        "properties": {"column": {"type": "string"}, "op": {"type": "string", "enum": list(_extract.OPERATORS)},
                       "value": {"anyOf": [{"type": ["string", "number", "boolean"]},
                                           {"type": "array", "items": {"type": ["string", "number"]}}]}}}}}}

INSTRUCTION = """You plan how to read rows from a database for pattern mining. You see its tables, not their rows.
Every row of the result is one item of one transaction. State
- table: the table with one row per item of a transaction, usually the order lines;
- joins: further tables that hold a needed column. Each join goes from a column of a table that is already used to a
  column of the new table that is marked unique;
- columns, each written as table.column: transaction (what groups the items; for a target sequence the customer or case),
  item (a readable name if there is one), time, quantity and price (of one unit), or null if it is not needed or absent;
- where: only the conditions that the request states, such as a period, a shop or a status; otherwise an empty list.
  Write dates as YYYY-MM-DD.
Use only names of the schema. The draft was made by rules; correct it where the request or the names say otherwise."""


def isAddress(database):
    """Whether ``database`` is the address of a database and not a file: ``postgresql://...``, ``mongodb://...``."""
    return isinstance(database, str) and re.match(
        r"(?:postgres(?:ql)?|mysql|mariadb|sqlite|mongodb)(?:\+\w+)?://", database) is not None


def _without(url):
    """(the address without a password, the password or None)."""
    parts = urlsplit(url)
    user, _, host = parts.netloc.rpartition("@")
    user, colon, password = user.partition(":")
    query = parse_qsl(parts.query, keep_blank_values=True)
    password = password if colon else next((quote(v, "") for k, v in query if k.lower() in ("password", "passwd")), None)
    kept = urlencode([(k, v) for k, v in query if k.lower() not in ("password", "passwd")])
    from urllib.parse import unquote
    address = urlunsplit(parts._replace(netloc=f"{user}@{host}" if user else host, query=kept))
    if parts.scheme == "sqlite":                                          # urlunsplit drops the empty host
        address = url
    return address, unquote(password) if password else None


class DatabaseSource:
    """A database of a company, whose rows :meth:`PAMIAgent.run` can mine in place of a file.

    Parameters
    ----------
    url : str
        The address: ``postgresql://user@host/shop``, ``mysql://user@host/shop``, ``mariadb://...``,
        ``sqlite:///shop.db`` or ``mongodb://user@host/shop``. The packages come with ``pip install pami[database]``.
    password : str or None
        The password. None takes the one in ``url`` or in the environment variable ``PAMI_DATABASE_PASSWORD``. It is
        kept only in the memory of this program.
    schema : str or None
        The schema of the tables, if it is not the default one (SQL only).
    plan : dict or None
        What to read, instead of a proposal: ``table``, ``joins`` (a list of ``{"table", "from", "to"}``), ``columns``
        (``transaction``, ``item`` and optionally ``time``, ``quantity`` and ``price``) and ``where`` (a list of
        ``{"column", "op", "value"}``), in which a column is written as ``"table.column"``. ``{"table": "visits"}`` alone
        reads all columns of one table, whose layout is then recognised as that of a file.
    maxRows : int
        The largest number of rows to read.

    Examples
    --------
    >>> source = DatabaseSource("postgresql://anna@db.example.com/shop")      # doctest: +SKIP
    >>> result = PAMIAgent().run(spec={"family": "frequentPattern", "parameters": {"minSup": 0.01}},
    ...                          database=source)                              # doctest: +SKIP
    >>> source.store(result, "frequent_products")                              # doctest: +SKIP
    """

    def __init__(self, url, password=None, schema=None, plan=None, maxRows=10_000_000):
        if not isAddress(url):
            raise ValueError("the address of a database begins with postgresql://, mysql://, mariadb://, sqlite:/// or "
                             "mongodb://")
        self.url, inside = _without(url)
        scheme, rest = self.url.split("://", 1)
        self.kind = {"postgres": "postgresql"}.get(scheme.split("+")[0], scheme.split("+")[0])
        if self.kind != "mongodb" and "+" not in scheme:
            self.url = f"{_DRIVERS[scheme]}://{rest}"
        self.password = password or inside or os.environ.get(PASSWORD)
        self.schema, self.given, self.maxRows = schema, plan, maxRows
        self.name = (urlsplit(self.url).path.strip("/") or "database").split("/")[-1]
        if self.kind == "sqlite" and not Path(rest.partition("/")[2].partition("?")[0]).is_file():
            raise ValueError(f"the file {rest.partition('/')[2]} does not exist")
        if self.kind == "mongodb" and not urlsplit(self.url).path.strip("/"):
            raise ValueError("the address needs the name of the database, such as mongodb://host/shop")
        self._tables = None

    def __repr__(self):
        return f"DatabaseSource({self.url!r})"

    def __str__(self):
        host = urlsplit(self.url).hostname
        return f"the {_NAMES[self.kind]} database {self.name}" + (f" on {host}" if host else "")

    def _failed(self, doing, error):
        """An error of a driver as a sentence, in which the password does not occur."""
        if isinstance(error, ImportError):
            text = f"{error.name or error} is missing; install the packages with: pip install 'pami[database]'"
        else:
            text = str(getattr(error, "orig", None) or error).strip().splitlines()[0][:300]
        for secret in {self.password, quote(self.password or "", "")} - {None, ""}:
            text = text.replace(secret, "***")
        return PreparationError(f"{doing} {self} failed: {text}", f"{doing} the database failed")

    # ---- the schema

    def tables(self):
        """``{table: {"rows": int or None, "columns": {name: kind}, "unique": [names], "keys": {column: [table, column]}}}``.

        ``kind`` is number, text, date, time, boolean, list or other. The number of rows is the estimate of the database.
        For MongoDB, the fields are those of 200 sampled documents, and ``guessed`` names the keys that were inferred
        from names, since the database does not declare them."""
        if self._tables is None:
            try:
                self._tables = self._mongoTables() if self.kind == "mongodb" else self._sqlTables()
            except Exception as error:              # noqa: BLE001 - every driver has its own errors
                raise self._failed("reading the tables of", error) from None
            if not self._tables:
                raise PreparationError(f"{self} has no tables that this user can read",
                                       "the database has no tables that this user can read")
            for table in self._tables:
                self._guess(table)
        return self._tables

    def _sqlTables(self):
        import sqlalchemy as sa

        made = _extract.engine(self.url, self.password)
        try:
            look = sa.inspect(made)
            found = {}
            views = set(look.get_view_names(self.schema))
            for table in [*look.get_table_names(self.schema), *sorted(views)]:
                columns = {column["name"]: _sqlKind(column["type"], sa.types) for column in look.get_columns(table, self.schema)}
                unique, keys = [], {}
                if table not in views:
                    primary = look.get_pk_constraint(table, self.schema)["constrained_columns"]
                    unique = primary if len(primary) == 1 else []
                    unique = unique + [c["column_names"][0] for c in look.get_unique_constraints(table, self.schema)
                                       if len(c["column_names"]) == 1 and c["column_names"][0] not in unique]
                    for key in look.get_foreign_keys(table, self.schema):
                        if len(key["constrained_columns"]) == 1 and key["referred_schema"] in (None, self.schema):
                            keys[key["constrained_columns"][0]] = [key["referred_table"], key["referred_columns"][0]]
                found[table] = {"rows": None, "columns": columns, "unique": unique, "keys": keys, "guessed": []}
            with made.connect() as connection:
                counts = {}
                if self.kind == "postgresql":
                    counts = dict(map(tuple, connection.execute(sa.text(
                        "SELECT c.relname, c.reltuples::bigint FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = COALESCE(CAST(:s AS text), current_schema()) AND c.reltuples >= 0"),
                        {"s": self.schema})))
                elif self.kind in ("mysql", "mariadb"):
                    counts = dict(map(tuple, connection.execute(sa.text(
                        "SELECT table_name, table_rows FROM information_schema.tables WHERE table_schema = "
                        "COALESCE(:s, DATABASE()) AND table_type = 'BASE TABLE'"), {"s": self.schema})))
                else:
                    for table in found.keys() - views:
                        counts[table] = connection.execute(sa.select(sa.func.count()).select_from(sa.table(table))).scalar()
                for table, number in counts.items():
                    if table in found and number is not None:
                        found[table]["rows"] = int(number)
            return found
        finally:
            made.dispose()

    def _mongoTables(self):
        with _extract.client(self.url, self.password) as connection:
            database, found = connection.get_default_database(), {}
            for name in sorted(database.list_collection_names()):
                if name.startswith("system."):
                    continue
                kinds = {}
                for document in database[name].aggregate([{"$sample": {"size": 200}}]):
                    _fields(document, "", kinds)
                unique = ["_id"] + [index["key"][0][0] for index in database[name].index_information().values()
                                    if index.get("unique") and len(index["key"]) == 1 and index["key"][0][0] != "_id"]
                found[name] = {"rows": database[name].estimated_document_count(), "columns": kinds, "unique": unique,
                               "keys": {}, "guessed": []}
            return found

    def _guess(self, table):
        """Keys that the database does not declare: ``product_id`` or ``productId`` refers to the unique ``id`` of
        ``products``."""
        held = self._tables[table]
        for column, kind in held["columns"].items():
            words = _words(column.split(".")[-1])
            if column in held["keys"] or column in held["unique"] or len(words) < 2 or words[-1] not in (
                    "id", "no", "code", "key", "number", "ref"):
                continue
            for other, target in self._tables.items():
                if other == table or _words(other) != words[:-1]:
                    continue
                unique = [name for name in target["unique"] if target["columns"].get(name) == kind and (
                    name in ("id", "_id") or _words(name) in (words, words[-1:]))]
                if unique:
                    held["keys"][column] = [other, unique[0]]
                    held["guessed"].append(column)

    # ---- the plan

    def _reached(self, table):
        """``{table: joins}``: the tables that can be looked up from the rows of ``table``, with the way of joins."""
        tables, found, waiting = self.tables(), {table: []}, [table]
        while waiting:
            here = waiting.pop(0)
            for column, (other, unique) in tables[here]["keys"].items():
                if other in tables and other not in found and unique in tables[other]["unique"] and len(found[here]) < 3:
                    found[other] = found[here] + [{"table": other, "from": [here, column], "to": [other, unique]}]
                    waiting.append(other)
        return found

    def _lists(self, table, ends):
        """The lists of a collection on the way to the columns ``ends``, the outer ones first."""
        kinds = self.tables()[table]["columns"]
        found = {name for name, kind in kinds.items() if kind == "list" for end in ends
                 if end[0] == table and (end[1] == name or end[1].startswith(name + "."))}
        return sorted(found, key=len)

    def _draft(self, target):
        """The plan that names, types and keys suggest, or None."""
        tables, best = self.tables(), None
        for table in tables:
            choices = {role: [] for role in ROLES}
            ways = self._reached(table)
            for other, way in ways.items():
                here = tables[other]
                about = _words(other)
                isItem, isReceipt = bool(set(about) & _ITEM), bool(set(about) & set(_RECEIPT))
                for column, kind in here["columns"].items():
                    end, last = [other, column], column.split(".")[-1]
                    words, role = set(_words(last)), _role(last)
                    inList = bool(self._lists(other, [end])) if self.kind == "mongodb" else False
                    parent = set(_words(column.split(".")[-2])) & _ITEM if "." in column else set()
                    near = -len(way)
                    if other != table and inList or kind == "other":
                        continue
                    single = other == table and column in here["unique"] and not inList
                    if kind in ("date", "time") and not words & _LATE:
                        choices["time"].append((2 * bool(set(about) & set(_RECEIPT)) + bool(words & {"order", "created", "date"})
                                                + near / 10, end))
                    elif kind == "number" and role in ("quantity", "price") and column not in here["keys"]:
                        choices[role].append((near + (role == "price" and bool(words & {"unit"})), end))
                    elif kind == "list" and words & _ITEM:
                        choices["item"].append((2, end))
                    elif kind == "text" and not single and column not in here["keys"]:
                        if words & _LABEL and (isItem and not inList or parent or inList):
                            choices["item"].append((5 - ("description" in words) + near / 10, end))
                        elif role == "item":
                            choices["item"].append((4 + near / 10, end))
                    elif kind == "number" and role == "item" and not single and column not in here["keys"]:
                        choices["item"].append((2 + near / 10, end))
                    if kind in ("number", "text", "id") and not inList:
                        person = role == "person" or bool({"customer", "client", "user", "patient"} & set(about)) and column in here["unique"]
                        receipt = role == "receipt" or isReceipt and column in here["unique"]
                        listed = any(k == "list" for k in here["columns"].values())
                        if single and not (receipt and listed):
                            continue
                        if target == "sequence" and person or target != "sequence" and receipt:
                            choices["transaction"].append((3 + near / 10, end))
                        elif target != "sequence" and person:
                            choices["transaction"].append((1 + near / 10, end))
                for column, (other2, _) in here["keys"].items():        # an item without a readable name: its key
                    if set(_words(other2)) & _ITEM and other == table:
                        choices["item"].append((1, [other, column]))
            chosen = {role: max(found, key=lambda pair: pair[0]) for role, found in choices.items() if found}
            if "item" not in chosen or "transaction" not in chosen or any(role not in chosen for role in NEEDED.get(target, ())):
                continue
            if chosen["item"][1] == chosen["transaction"][1]:
                continue
            wanted = {role: end for role, (_, end) in chosen.items() if role in ("transaction", "item")
                      or role == "time" and target in ("temporal", "sequence") or role in ("quantity", "price") and target == "utility"}
            score = (sum(chosen[role][0] for role in wanted), tables[table]["rows"] or 0)
            if best is None or score > best[0]:
                best = (score, {"table": table, "joins": self._joins(ways, wanted.values()), "columns": wanted, "where": []})
        return best[1] if best else None

    @staticmethod
    def _joins(ways, ends):
        joins = []
        for other in dict.fromkeys(end[0] for end in ends):
            joins += [join for join in ways[other] if join not in joins]
        return joins

    def _end(self, name):
        """[table, column] of ``"table.column"``."""
        found = [[table, column] for table, held in self.tables().items() for column in held["columns"]
                 if f"{table}.{column}" == name]
        if len(found) != 1:
            table = next((table for table in self.tables() if str(name).startswith(table + ".")), None)
            raise PreparationError(f"the database has no column {name!r}" + (
                f"; the columns of {table} are {', '.join(self.tables()[table]['columns'])}" if table else
                f"; its tables are {', '.join(list(self.tables())[:40])}"), f"the database has no column {name!r}")
        return found[0]

    def checked(self, plan, target="transactional"):
        """A plan of the user or of a language model, whose columns are written as ``"table.column"``, in the form that
        :func:`PAMI.agent._extract.extract` reads; a :class:`PreparationError` says what is wrong with it."""
        from PAMI.agent._providers import validate

        tables = self.tables()
        if not isinstance(plan, dict) or plan.get("table") not in tables:
            raise PreparationError(f"the plan needs a table of the database: {', '.join(list(tables)[:40])}")
        if set(plan) == {"table"}:                                       # one table as it is
            ends = {column: [plan["table"], column] for column, kind in tables[plan["table"]]["columns"].items()
                    if kind not in ("other", "list") and not self._lists(plan["table"], [[plan["table"], column]])}
            return {"table": plan["table"], "joins": [], "columns": ends, "where": [], "whole": True}
        plan = dict({"joins": [], "where": []}, **plan)
        problems = validate(plan, PLAN)
        if problems:
            raise PreparationError("the plan is invalid: " + "; ".join(problems[:5]))
        joins, used = [], {plan["table"]}
        for join in plan["joins"]:
            left, right = self._end(join["from"]), self._end(join["to"])
            if right[0] != join["table"] or join["table"] in used or left[0] not in used:
                raise PreparationError(f"the join of {join['table']} must go from a table that is already used to a table "
                                       "that is not used yet")
            if right[1] not in tables[right[0]]["unique"]:
                raise PreparationError(f"{join['to']} is not unique, so that the join would repeat rows and change the "
                                       "supports; join by a unique column")
            if self.kind != "mongodb" and {tables[left[0]]["columns"][left[1]], tables[right[0]]["columns"][right[1]]} in (
                    {"number", "text"}, {"date", "number"}):
                raise PreparationError(f"{join['from']} and {join['to']} have different types")
            used.add(join["table"])
            joins.append({"table": join["table"], "from": left, "to": right})
        columns = {role: self._end(name) for role, name in plan["columns"].items() if name}
        where = []
        for condition in plan["where"]:
            end = self._end(condition["column"])
            kind = tables[end[0]]["columns"][end[1]]
            if (condition["op"] == "in") != isinstance(condition["value"], list):
                raise PreparationError("the operator in needs a list of values, and the others need one value")
            try:
                _extract.typed(kind, condition["value"])
            except (ValueError, decimal.InvalidOperation):
                raise PreparationError(f"{condition['value']!r} is no {kind}, as {condition['column']} needs") from None
            where += [{"column": end, "op": op, "type": kind, "value": value}
                      for op, value in _wholeDay(kind, condition["op"], condition["value"], condition["column"])]
        ends = [*columns.values(), *(c["column"] for c in where)]
        missing = {end[0] for end in ends} - used
        if missing:
            raise PreparationError(f"the plan uses {', '.join(sorted(missing))} without a join")
        for role in NEEDED.get(target, ()):
            if role not in columns:
                raise PreparationError(f"these patterns need a column of the {role}")
        if "price" in columns and tables[columns["price"][0]]["columns"][columns["price"][1]] != "number":
            raise PreparationError("the price must be a number")
        found = {"table": plan["table"], "joins": joins, "columns": columns, "where": where}
        if self.kind == "mongodb":
            lists = self._lists(plan["table"], [*ends, *(join["from"] for join in joins)])
            if any(not b.startswith(a + ".") for a, b in zip(lists, lists[1:])):
                raise PreparationError(f"the lists {' and '.join(lists)} are independent, so that every element of one would "
                                       "be combined with every element of the other; use one of them")
            for join in joins:
                if self._lists(join["table"], [end for end in ends if end[0] == join["table"]]):
                    raise PreparationError(f"a list inside the joined collection {join['table']} cannot be read")
            found["lists"] = lists
        transaction = columns["transaction"]
        if transaction[0] == plan["table"] and transaction[1] in tables[plan["table"]]["unique"] and not found.get("lists"):
            raise PreparationError(f"every row of {plan['table']} has its own {transaction[1]}, so that every transaction "
                                   "would have one item; group the rows by another column")
        return found

    @staticmethod
    def written(plan):
        """A plan with its columns written as ``"table.column"``, as a user or a language model writes it."""
        if plan.get("whole"):
            return {"table": plan["table"]}
        return {"table": plan["table"],
                "joins": [dict(join, **{end: ".".join(join[end]) for end in ("from", "to")}) for join in plan["joins"]],
                "columns": {role: ".".join(end) for role, end in plan["columns"].items()},
                "where": [{"column": ".".join(c["column"]), "op": c["op"], "value": c["value"]} for c in plan["where"]]}

    def described(self):
        """What a language model sees of the database: names, kinds, keys and numbers of rows, no values."""
        tables = self.tables()
        order = sorted(tables, key=lambda table: -len(self._reached(table)) - len(tables[table]["keys"]))[:SHOWN]
        near = {other for table in order[:10] for other in self._reached(table)}
        shown = [table for table in tables if table in near or table in order][:SHOWN]
        return {"tables": {table: {
            "rows": tables[table]["rows"], "columns": {name: kind + (" unique" if name in tables[table]["unique"] else "")
                                                       for name, kind in tables[table]["columns"].items()},
            "refers": {column: ".".join(end) for column, end in tables[table]["keys"].items()}} for table in shown},
            **({"notShown": len(tables) - len(shown)} if len(shown) < len(tables) else {})}

    def plan(self, target="transactional", request=None, provider=None):
        """What to read: the plan of the user, that of the language model for a ``request``, or that of the rules.

        Returns
        -------
        tuple of (dict, str)
            The plan and who made it: ``user``, ``model`` or ``rules``.
        """
        if self.given is not None:
            return self.checked(self.given, target), "user"
        draft = self._draft(target)
        if draft is not None:
            try:
                draft = self.checked(self.written(draft), target)
            except PreparationError:
                draft = None
        if provider is not None and request:
            found = self._asked(target, request, provider, draft)
            if found is not None:
                return found, "model"
        if draft is None:
            raise PreparationError(
                f"{self} does not show by its names which column holds the {'customers' if target == 'sequence' else 'transactions'}"
                f" and which the items{' and the times' if target in ('temporal', 'sequence') else ''}; give a plan. Its tables: "
                + "; ".join(f"{table} ({', '.join(held['columns'])})" for table, held in list(self.tables().items())[:12]),
                "the names of the tables do not show what the transactions and the items are; give a plan")
        return draft, "rules"

    def _asked(self, target, request, provider, draft):
        from PAMI.agent._providers import ProviderError

        messages = [{"role": "user", "content": json.dumps({
            "request": request, "target": target, "today": datetime.date.today().isoformat(), "schema": self.described(),
            "draft": self.written(draft) if draft else None})}]
        for _ in range(3):
            try:
                answer = provider.structured(messages, PLAN, system=INSTRUCTION)
                needed = {"transaction", "item", *(("time",) if target in ("temporal", "sequence") else ()),
                          *(("quantity", "price") if target == "utility" else ())}
                answer = dict(answer, columns={role: end for role, end in answer["columns"].items() if role in needed})
                return self.checked(answer, target)
            except PreparationError as error:
                messages += [{"role": "assistant", "content": json.dumps(answer)},
                             {"role": "user", "content": f"This plan cannot be used: {error}. Correct it."}]
            except ProviderError:
                break
        return None

    # ---- the rows

    def count(self, plan):
        """``(rows, notes)``: how many rows the plan reads, and what the user should know about the data."""
        try:
            return self._mongoCount(plan) if self.kind == "mongodb" else self._sqlCount(plan)
        except Exception as error:              # noqa: BLE001
            raise self._failed("counting the rows of", error) from None

    def _sqlCount(self, plan):
        import sqlalchemy as sa

        made = _extract.engine(self.url, self.password)
        try:
            with made.connect() as connection:
                number = lambda query: connection.execute(sa.select(sa.func.count()).select_from(query.subquery())).scalar()
                rows, notes = number(_extract.statement(plan, self.schema)), []
                for join in plan["joins"]:
                    (left, key), (right, unique) = join["from"], join["to"]
                    a = sa.table(left, sa.column(key), schema=self.schema)
                    b = sa.table(right, sa.column(unique), schema=self.schema).alias("other")
                    lost = number(sa.select(a.c[key]).select_from(a.outerjoin(b, a.c[key] == b.c[unique]))
                                  .where(a.c[key].is_not(None), b.c[unique].is_(None)))
                    if lost:
                        notes.append(f"{lost:,} row(s) of {left} refer to a row of {right} that does not exist")
                table, column = plan["columns"].get("item", (None, None))
                if table and table != plan["table"]:
                    named = sa.table(table, sa.column(column), schema=self.schema)
                    same = number(sa.select(named.c[column]).where(named.c[column].is_not(None)).group_by(named.c[column])
                                  .having(sa.func.count() > 1))
                    if same:
                        notes.append(f"{same:,} value(s) of {table}.{column} belong to more than one row of {table}; these rows "
                                     "become one item")
                return rows, notes
        finally:
            made.dispose()

    def _mongoCount(self, plan):
        with _extract.client(self.url, self.password) as connection:
            database, notes = connection.get_default_database(), []
            stages = _extract.pipeline(plan)
            number = lambda name, stages: next(iter(database[name].aggregate([*stages, {"$count": "n"}], allowDiskUse=True)),
                                               {"n": 0})["n"]
            table, column = plan["columns"].get("item", (None, None))
            if table and table != plan["table"]:
                same = number(table, [{"$match": {column: {"$ne": None}}}, {"$group": {"_id": "$" + column, "n": {"$sum": 1}}},
                                      {"$match": {"n": {"$gt": 1}}}])
                if same:
                    notes.append(f"{same:,} value(s) of {table}.{column} belong to more than one document; these become one item")
            return number(plan["table"], stages), notes

    def extract(self, plan):
        """The rows of a checked plan as a pandas DataFrame."""
        try:
            return _extract.extract(self.url, plan, self.password, self.schema, self.maxRows)
        except Exception as error:              # noqa: BLE001
            raise self._failed("reading the rows of", error) from None

    def summary(self, plan, rows=None, notes=()):
        """The plan in words, for the approval of the user."""
        names = lambda end: ".".join(end)
        lines = [f"Read from {self}, without changing it: the table {plan['table']}" + "".join(
            f", with {join['table']} by {names(join['from'])} = {names(join['to'])}" for join in plan["joins"])]
        guessed = [names(join["from"]) for join in plan["joins"]
                   if join["from"][1] in self.tables()[join["from"][0]]["guessed"]]
        if plan.get("whole"):
            lines.append(f"  all columns: {', '.join(plan['columns'])}")
        else:
            lines += [f"  {role}: {names(end)}" for role, end in plan["columns"].items()]
        lines += [f"  only rows with {names(c['column'])} {c['op']} {c['value']}" for c in plan["where"]]
        if rows is not None:
            lines.append(f"  rows: {rows:,}")
        if guessed:
            lines.append(f"  note: the database does not declare what {', '.join(guessed)} refers to; it was inferred from the name")
        return "\n".join(lines + [f"  note: {note}" for note in notes])

    def query(self, plan):
        """The SQL statement, or the aggregation of MongoDB, as text."""
        if self.kind == "mongodb":
            return f"{plan['table']}.aggregate({json.dumps(_extract.pipeline(plan), default=str)})"
        import sqlalchemy as sa

        made = sa.create_engine(self.url)
        return str(_extract.statement(plan, self.schema).compile(made, compile_kwargs={"render_postcompile": True}))

    def options(self, plan):
        """The options of the preparation for the rows of a plan: their columns are already known."""
        return None if plan.get("whole") else dict({"layout": "long"}, **{role: role for role in plan["columns"]})

    def program(self, plan, spec):
        """A Python program that reads the rows, mines them and saves the patterns, for repeating it without the agent's
        questions about the database. It holds no password."""
        body = Path(_extract.__file__).read_text(encoding="utf-8").split('"""', 2)[2].lstrip()
        return f'''"""Read rows from {self} and mine them with PAMI.

Written by PAMI.agent from a fixed template; the plan below is data. The database is only read.
Set the environment variable {PASSWORD} if the database needs a password, and run: python program.py
"""

import os

{body}

URL = {self.url!r}
SCHEMA = {self.schema!r}
PLAN = {_literal(plan)}
SPECIFICATION = {_literal(spec)}
PREPARATION = {_literal(self.options(plan))}

if __name__ == "__main__":
    from PAMI.agent import PAMIAgent

    frame = extract(URL, PLAN, os.environ.get("{PASSWORD}"), SCHEMA, {self.maxRows})
    result = PAMIAgent().run(database=frame, spec=SPECIFICATION, preparation=PREPARATION)
    print(result.summary())
    print("The patterns are in", result.patterns)
'''

    # ---- writing the patterns

    def store(self, result, table, approve=None):
        """Write the patterns of a result into a new table (or collection) of the database, after a question.

        Parameters
        ----------
        result : Result
            What :meth:`PAMIAgent.run` has returned.
        table : str
            The name of the new table. An existing one is never changed.
        approve : collections.abc.Callable or None
            ``approve(request) -> bool`` as in :class:`PAMIAgent`; None asks in the terminal.

        Returns
        -------
        int
            The number of patterns written; 0 if the user refused.

        The columns are ``pattern_id``, ``pattern`` (the items as a JSON list), ``items`` (their number) and one column for
        each measure.
        """
        from PAMI.agent._agent import terminalApproval

        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", table):
            raise ValueError("the name of the new table needs letters, digits and _ only, at most 63")
        patterns = result.getPatterns()
        if not patterns:
            raise ValueError("the result has no patterns to store")
        width = max(len(values) for values in patterns.values())
        names = _measures(result, width)
        rows = [dict({"pattern_id": number, "pattern": json.dumps(list(items), ensure_ascii=False, default=str),
                      "items": len(items)}, **{name: _plain(value) for name, value in zip(names, values)})
                for number, (items, values) in enumerate(patterns.items(), 1)]
        self._tables = None
        if table.lower() in {name.lower() for name in self.tables()}:
            raise ValueError(f"{self} already has a table {table}; choose a new name")
        status = (result.validation or {}).get("status", "not validated")
        summary = (f"Write to {self}: create the table {table} with {len(rows):,} patterns and the columns pattern_id, pattern, "
                   f"items, {', '.join(names)}. State of the result: {result.state}, {status}.")
        details = {"store": {"table": table, "patterns": len(rows), "columns": ["pattern_id", "pattern", "items", *names]}}
        approved = bool((approve or terminalApproval)({"summary": summary, "details": details}))
        result.experiment.ledger.record("user", "store", dict(details, database=self.url), {"approved": approved})
        if not approved:
            return 0
        try:
            self._mongoStore(table, rows) if self.kind == "mongodb" else self._sqlStore(table, rows, names)
        except Exception as error:              # noqa: BLE001
            raise self._failed(f"writing the table {table} to", error) from None
        finally:
            self._tables = None
        return len(rows)

    def _sqlStore(self, table, rows, names):
        import sqlalchemy as sa

        address = sa.engine.make_url(self.url)
        made = sa.create_engine(address.set(password=self.password) if self.password else address, poolclass=sa.pool.NullPool,
                                connect_args={"client_encoding": "utf8"} if self.kind == "postgresql" and
                                address.drivername.endswith("+psycopg") else {})
        kind = lambda name: sa.Double() if all(isinstance(row.get(name), (int, float, type(None))) for row in rows) else sa.Text()
        long = sa.Text().with_variant(sa.dialects.mysql.LONGTEXT(), "mysql", "mariadb") if self.kind in ("mysql", "mariadb") \
            else sa.Text()
        new = sa.Table(table, sa.MetaData(schema=self.schema), sa.Column("pattern_id", sa.Integer, primary_key=True,
                       autoincrement=False), sa.Column("pattern", long, nullable=False), sa.Column("items", sa.Integer),
                       *(sa.Column(name, kind(name)) for name in names))
        created = False
        try:
            with made.begin() as connection:
                new.create(connection, checkfirst=False)
                created = True
                for start in range(0, len(rows), 5000):
                    connection.execute(new.insert(), [{**dict.fromkeys(names), **row} for row in rows[start:start + 5000]])
        except Exception:
            if created and self.kind in ("mysql", "mariadb"):      # MySQL commits CREATE TABLE at once: remove our own table
                new.drop(made, checkfirst=True)
            raise
        finally:
            made.dispose()

    def _mongoStore(self, table, rows):
        with _extract.client(self.url, self.password) as connection:
            new = connection.get_default_database().create_collection(table)
            try:
                new.insert_many(dict(row, _id=row["pattern_id"], pattern=json.loads(row["pattern"])) for row in rows)
            except Exception:
                new.drop()                                          # only the collection created just now
                raise


def _wholeDay(kind, op, value, name):
    """The conditions ``(op, value)`` of a column with times, in which a day without a time means the whole day: a
    database takes it for midnight, so that ``<= 2026-01-14`` would lose the orders of 14 January."""
    values = value if isinstance(value, list) else [value]
    if kind != "time" or not any(re.fullmatch(r"\d{4}-\d\d-\d\d", str(one)) for one in values):
        return [(op, value)]
    if op in ("!=", "in"):
        raise PreparationError(f"{name} holds times, so that a day needs the operators =, <, <=, > or >=")
    after = (datetime.date.fromisoformat(str(value)) + datetime.timedelta(days=1)).isoformat()
    return {"<=": [("<", after)], ">": [(">=", after)], "=": [(">=", value), ("<", after)]}.get(op, [(op, value)])


def _literal(value):
    import pprint

    return pprint.pformat(value, width=110, sort_dicts=False)


def _plain(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value
    try:
        number = float(str(value))
    except ValueError:
        return str(value)
    return int(number) if number.is_integer() and abs(number) < 2 ** 53 else number


def _measures(result, width):
    """The names of the ``width`` measures of a result as names of columns."""
    names = [str(name) for name in ((result.run or {}).get("columns") or [])[1:]]
    if len(names) != width:
        names = ["support"] if width == 1 else [f"measure{number}" for number in range(1, width + 1)]
    made = []
    for name in names:
        name = re.sub(r"\W+", "_", re.sub(r"(?<=[a-z\d])(?=[A-Z])", "_", name)).strip("_").lower() or "measure"
        made.append(name if name not in ("pattern_id", "pattern", "items", *made) else f"{name}_{len(made) + 1}")
    return made


def _sqlKind(kind, types):
    """number, text, date, time, boolean or other: the kind of a SQL column."""
    for name, classes in (("boolean", types.Boolean), ("number", types.Numeric), ("number", types.Integer),
                          ("time", types.DateTime), ("date", types.Date), ("text", (types.String, types.Uuid, types.Enum))):
        if isinstance(kind, classes):
            return name
    return "text" if type(kind).__name__ in ("CITEXT",) else "other"


def _fields(document, before, kinds):
    """Add the fields of a document of MongoDB to ``kinds``, with the path of each and what it holds."""
    for name, value in document.items():
        if name.startswith("$") or "." in name:
            continue
        path = before + name
        if isinstance(value, dict):
            _fields(value, path + ".", kinds)
            continue
        if isinstance(value, list):
            kinds[path] = "list"
            for element in value[:50]:
                if isinstance(element, dict):
                    _fields(element, path + ".", kinds)
            continue
        kind = ("boolean" if isinstance(value, bool) else "number" if isinstance(value, (int, float)) or
                type(value).__name__ == "Decimal128" else "time" if isinstance(value, datetime.datetime) else "id"
                if type(value).__name__ == "ObjectId" else "text" if isinstance(value, str) else None)
        if kind is None:
            kinds.setdefault(path, "other")
        elif kinds.get(path, "other") == "other":
            kinds[path] = kind
        elif kinds[path] != kind and kinds[path] != "list":
            kinds[path] = "text"
