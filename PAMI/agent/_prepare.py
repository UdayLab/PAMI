"""Data preparation: turn a raw table into a database that PAMI's miners read, one approved step at a time.

Data often comes as a table with a header, exported from a spreadsheet or a shop system, and not as one transaction per
line. :func:`readTable` recognises such a file, and :func:`prepare` turns it into a database. The table has one of six
layouts:

- *long*: every row holds one item of a transaction, such as ``receipt, product, quantity``;
- *binary*: every row is a transaction and every column an item, with 0/1, yes/no or true/false; a few other columns,
  such as the size of a farm, may describe the rows;
- *amounts*: every row is a transaction and every column an item, with a number that is 0 if the item is absent, such as
  the consumption of an appliance; the numbers can be the utilities;
- *numbered*: the items of a transaction stand in numbered columns, such as ``course_1, course_2``, whose numbers mean
  nothing;
- *list*: one column holds all items of the transaction, such as ``milk; bread; eggs``;
- *attributes*: every row is a transaction described by columns, such as ``weather, road``; its items are
  ``weather=rainy`` and ``road=wet``, and a column of numbers is divided into three ranges.

The preparation consists of steps, each of which states what it changes and how much, *before* it changes it. The user
approves or refuses every step. A refused step is left out if the preparation can do without it (``required`` is
False), and otherwise the preparation ends. The original file is never changed, and no language model takes part.
"""

import csv
import io
import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MISSING = {"", "na", "n/a", "nan", "null", "?", "-"}
TRUE, FALSE = {"1", "1.0", "true", "yes", "y", "t"}, {"0", "0.0", "false", "no", "n", "f"}
TARGETS = {"transactional": "transactions", "temporal": "transactions with timestamps", "utility":
           "transactions with a utility for every item", "sequence": "one sequence of itemsets per customer or case"}
OPTIONS = ("layout", "transaction", "item", "time", "quantity", "price", "bins", "header", "encoding",
           "where")
LAYOUTS = ("long", "binary", "amounts", "numbered", "list", "attributes")

# the words by which the names of columns state their role; a name is compared word by word, so that a discount is no
# count and a birthday no day
_RECEIPT = ("receipt invoice transaction tid order basket cart bill ticket trip session visit bon").split()
_PERSON = "customer client user member household patient case person".split()
_NUMBERED = {"id", "no", "nr", "num", "number", "code", "key", "identifier"}
_ITEM = set("item product article sku good description event symptom diagnosis page course drug activity stockcode "
            "stock commodity".split())
_TIME = set("date datetime time timestamp datum day".split())
_CLOCK = set("hour minute second week month year".split())           # a time only if the rows are in its order
_QUANTITY = set("quantity qty count unit pieces".split())
_PRICE = set("price unitprice profit cost preis".split())
_TOTAL = set("total amount revenue sales value utility turnover".split())
_NOT_AMOUNT = set("discount tax vat balance rate percent".split())
_NUMBER = re.compile(r"^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
_COMMA = re.compile(r"^-?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?$")
_THOUSANDS = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_DATE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|"
                   r"^\d{1,2}[ -][A-Za-z]{3,9}[ ,-]+\d{2,4}|^[A-Za-z]{3,9} \d{1,2},? \d{4}")
_COMPACT = re.compile(r"^(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$")


class PreparationError(ValueError):
    """The table cannot be prepared; the message says why and what the user can state. ``public`` is a form of the
    message without cells and names of columns, which may be given to a language model."""

    def __init__(self, message, public=None):
        super().__init__(message)
        self.public = public or message


class Refused(RuntimeError):
    """The user refused a step without which the table cannot be prepared."""

    def __init__(self, step):
        super().__init__(f"the preparation step {step.name!r} was not approved" + (
            "; if the first line holds data, prepare the table with header=no" if step.name == "first line" else ""))
        self.step = step


@dataclass
class Step:
    """A step of the preparation: its ``name``, a ``summary`` for the user, and whether it is ``required``."""

    name: str
    summary: str
    required: bool = False


@dataclass
class Table:
    """A raw table: the ``columns``, the ``rows`` as lists of str, the ``source``, a file name, ``sep``, the separator
    of the cells in that file, ``firstLine``, whether the names are its first line, and ``encoding``, if it is not
    UTF-8."""

    columns: list
    rows: list
    source: str = "table"
    sep: str = "\t"
    firstLine: bool = False
    encoding: str = None

    def column(self, name):
        index = self.columns.index(name)
        return [row[index] for row in self.rows]


def _isMissing(cell):
    return cell.lower() in MISSING


def _words(name):
    """The words of the name of a column, in lower case and without a plural s: ``unitPrices`` is unit, price."""
    name = re.sub(r"(?<=[a-z\d])(?=[A-Z])", " ", name)
    found = []
    for word in re.findall(r"[^\W\d_]+", name.lower()):
        for ending in ("date", "price", "quantity", *_NUMBERED):       # invoicedate, unitprice, orderid
            stem = word[:-len(ending)]
            if word.endswith(ending) and stem in {*_RECEIPT, *_PERSON, *_ITEM, "unit", "line"} and word not in _ITEM:
                found += [stem, ending]
                break
        else:
            found.append(word[:-1] if word.endswith("s") and len(word) > 3 and word not in _TOTAL else word)
    return found


def _role(name):
    """The role that the name of a column states: receipt, person, id, item, time, quantity, price, total or None."""
    words = _words(name)
    known = set(words)
    if known & _TIME:
        return "time"
    if known & _ITEM:
        return "item"
    if known & _NOT_AMOUNT:
        return None
    if known & _PRICE:
        return "price"
    if known & _TOTAL:
        return "total"
    if known & _QUANTITY:
        return "quantity"
    if known <= {*_RECEIPT, *_NUMBERED} and known & set(_RECEIPT):
        return "receipt"
    if known <= {*_PERSON, *_NUMBERED} and known & set(_PERSON):
        return "person"
    return "id" if words and words[-1] in ("id", "identifier") else None


# ---- reading

def _split(lines, sep):
    return [[cell.strip() for cell in row] for row in csv.reader(lines, delimiter=sep) if row]


def _parse(lines, seps=(",", "\t", ";", "|")):
    """``(separator, rows)`` with the separator that divides every line into the same number of cells, or None."""
    for sep in seps:
        rows = _split(lines, sep)
        if len(rows) >= 3 and len(rows[0]) >= 2 and all(len(row) == len(rows[0]) for row in rows):
            return sep, rows
    return None


def _nearly(lines, seps):
    """``(separator, rows)`` with the separator that divides nine of ten lines into as many cells as the first one."""
    for sep in seps:
        rows = _split(lines, sep)
        if len(rows) >= 10 and len(rows[0]) >= 2 and sum(len(row) == len(rows[0]) for row in rows) >= 0.9 * len(rows):
            return sep, rows
    return None


def _named(header, body):
    """The names of the columns; the unnamed first column that pandas writes is the index."""
    if header and body and not header[0] and "index" not in header and all(
            re.fullmatch(r"\d+", row[0]) for row in body if row):
        return ["index", *header[1:]]
    return header


def _isHeader(header, body):
    """Whether the first line names the columns, rather than being the first transaction of a database."""
    if any(not name or _NUMBER.match(name) or _DATE.match(name) or name.lower() in ("yes", "no", "true", "false")
           or "\n" in name for name in header) or len(set(header)) < len(header):
        return False
    if {cell for row in body for cell in row} & set(header):           # an item of the first line occurs again
        return False
    columns = list(zip(*body))
    numeric = [all(_NUMBER.match(cell) or _isMissing(cell) for cell in column) for column in columns]
    if any(numeric):
        return True                                                    # a name above a column of numbers
    if any(all(cell.lower() in TRUE | FALSE or _isMissing(cell) for cell in column) for column in columns):
        return True                                                    # or above a column of yes and no
    words = [{cell for cell in column if not _isMissing(cell)} for column in columns]
    if len({re.sub(r"\d+", "", name) for name in header}) == 1:        # item901, item902, item903
        return False
    if len(body) >= 10:
        # a cell with separators of its own holds a list, which no item of a database does
        if any(sum(sep in cell for cell in column) * 2 >= len(column) for sep in ";|," for column in columns):
            return True
        # every value comes back in its own column, except for the names of the rows, and only the first line does not:
        # columns such as road and weather may then share values, such as dry
        if all(len(found) == len(column) and _role(name) in ("receipt", "person", "id") or len(found) <= max(
                2, len(body) // 5) for name, found, column in zip(header, words, columns)):
            return True
    # course_1, course_2 beside a column such as student: the numbers count the columns, which share their values
    numbers = {}
    for name in header:
        match = re.match(r"^(.*?[^\W\d])[\s_.-]*(\d+)$", name)
        if match:
            numbers.setdefault(match[1].lower(), []).append(int(match[2]))
    if any(len(found) > 1 and found == list(range(1, len(found) + 1)) for found in numbers.values()) and any(
            _role(name) for name in header):
        return True
    # the columns of a table have different values, whereas the items of a database move between the positions
    if any(a & b for index, a in enumerate(words) for b in words[:index]):
        return False
    return any(_role(name) for name in header)


def _decode(data):
    """``(text, encoding)`` of the bytes of a file; the encoding is None for UTF-8."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16"), "utf-16"
    try:
        return data.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        pass
    try:
        text = data.decode("cp932")
        if re.search(r"[\u3040-\u30ff]|[\u4e00-\u9fff]{2}", text):     # Japanese, as Excel writes it in Japan
            return text, "cp932"
    except UnicodeDecodeError:
        pass
    return data.decode("cp1252", errors="replace"), "cp1252"


def _isTrue(value):
    return str(value).lower() in ("yes", "true", "1")


def readTable(path, sep=None, force=False, header=True, encoding=None):
    """The table in a file.

    Parameters
    ----------
    path : str or pathlib.Path
        A csv, tsv, xlsx, xls, parquet or feather file.
    sep : str or None
        The separator, if it is known.
    force : bool
        The user says that the file is a table; otherwise it is one only if its first line looks like names of columns.
    header : bool
        Whether the first line names the columns; otherwise they are named ``column 1``, ``column 2``, ...
    encoding : str or None
        The encoding of a text file; by default UTF-8, UTF-16, or a guess that the preparation states.

    Returns
    -------
    Table or None
        None if the file is not a table (but, for example, a database in a format of PAMI).

    Raises
    ------
    PreparationError
        If the file is nearly a table, or, with ``force``, if it is none.
    """
    path = Path(path)
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".feather"):
        import pandas

        read = {".parquet": pandas.read_parquet, ".feather": pandas.read_feather}[suffix]
        return fromDataFrame(read(path), path.name)
    if suffix in (".xlsx", ".xls"):
        import pandas

        frame = pandas.read_excel(path, header=None, dtype=object)
        rows = [row for row in ([_text(cell) for cell in line] for line in frame.itertuples(index=False, name=None))
                if any(row)]
        return _table(rows, rows[:300], path.name, "\t", None, force, header)
    with open(path, "rb") as file:
        start = file.read(1 << 20)
        cut = len(start) == 1 << 20
        if cut and start[:2] not in (b"\xff\xfe", b"\xfe\xff"):
            start = start[:start.rfind(b"\n") + 1] or start
        try:
            text, found = (start.decode(encoding), encoding) if encoding else _decode(start)
        except (UnicodeDecodeError, LookupError):
            raise PreparationError(f"the file cannot be read in the encoding {encoding}") from None
    lines = list(itertools.islice(io.StringIO(text, newline=""), 400 if cut else None))
    seps = (sep,) if sep is not None else (",", "\t", ";", "|")
    if any(len(one) != 1 for one in seps):
        return None
    head = lines[:300]
    try:
        parsed = _parse(head, seps)
        if parsed is None:
            nearly = _nearly(head, seps)
            if nearly and (force or header and _isHeader(_named(nearly[1][0], nearly[1][1:]), [
                    row for row in nearly[1][1:] if len(row) == len(nearly[1][0])])):
                _uneven(nearly[1])
            titled = _parse(head[1:], seps)
            if titled and _isHeader(_named(titled[1][0], titled[1][1:]), titled[1][1:]):
                raise PreparationError("the first line of the file looks like a title above a table; delete it, so "
                                       "that the names of the columns are the first line")
            if force:
                raise PreparationError(f"the file {path.name} is not a table: every line needs the same number of "
                                       "cells", "the file is not a table: every line needs the same number of cells")
            return None
        if not force and not (header and _isHeader(_named(parsed[1][0], parsed[1][1:]), parsed[1][1:])):
            return None
        if cut:
            whole = path.read_bytes()
            text, found = (whole.decode(encoding), encoding) if encoding else _decode(whole)
        rows = _split(io.StringIO(text, newline=""), parsed[0])
    except csv.Error:
        if force:
            raise PreparationError("the file cannot be read as a table") from None
        return None
    rows = [row for row in rows if any(row)] if any(any(row) for row in rows) else rows
    return _table(rows, parsed[1], path.name, parsed[0], found, True, header)


def openTable(path, sep=None, options=None, force=False):
    """:func:`readTable` with the options ``header`` and ``encoding`` of the user."""
    options = options or {}
    return readTable(path, sep, force or any(value not in (None, "") for value in options.values()),
                     _isTrue(options.get("header") or "yes"), options.get("encoding") or None)


def _uneven(rows):
    """Raise an error that names the first row with another number of cells than the header, if there is one."""
    wrong = [number for number, row in enumerate(rows, 1) if len(row) != len(rows[0])]
    if wrong:
        raise PreparationError(f"row {wrong[0]} of the table has {len(rows[wrong[0] - 1])} cells, but the header has "
                               f"{len(rows[0])}; correct the file ({len(wrong)} such rows)")


def _table(rows, head, source, sep, encoding, force, header):
    if len(rows) < 2 or len(rows[0]) < 2:
        if force:
            raise PreparationError(f"the file {source} is not a table: it needs at least two rows and two columns",
                                   "the file is not a table with at least two rows and two columns")
        return None
    names = _named(rows[0], head[1:]) if header else [f"column {number}" for number in range(1, len(rows[0]) + 1)]
    if not force and not _isHeader(names, head[1:]):
        return None
    if not all(names) or len(set(names)) < len(names):
        raise PreparationError(f"the first line of {source} does not name every column differently; correct it, or "
                               "prepare the table with header=no if it holds data",
                               "the first line does not name every column differently")
    _uneven(rows)
    return Table(names, rows[1:] if header else rows, source, sep, header, encoding)


def seemsHeader(path, sep=None):
    """The first line of a file that is mined as a database, if it may be a header: every line has the same number of
    cells, and no item of the first line occurs again in the first lines. Otherwise None."""
    try:
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as file:
            found = _parse(list(itertools.islice(file, 300)), (sep,) if sep else (",", "\t", ";", "|"))
    except (OSError, csv.Error, TypeError):
        return None
    if not found or any(_NUMBER.match(cell) or ":" in cell or not cell for cell in found[1][0]):
        return None
    again = {cell for row in found[1][1:] for cell in row}
    return None if again & set(found[1][0]) else ", ".join(found[1][0])[:100]


def _text(value):
    """A cell of a data frame as text; a missing value is empty."""
    import pandas

    if value is None or pandas.api.types.is_scalar(value) and pandas.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def fromDataFrame(frame, source="DataFrame"):
    """The :class:`Table` of a pandas DataFrame, or None if it has fewer than two columns or no rows."""
    if len(frame.columns) < 2 or not len(frame):
        return None
    names = [str(name).strip() for name in frame.columns]
    if len(set(names)) < len(names):
        raise PreparationError("two columns of the table have the same name")
    return Table(names, [[_text(value) for value in row] for row in frame.itertuples(index=False, name=None)], source)


# ---- what a column holds

class _Columns:
    """The kinds of the columns of a table, and the roles that the names and the values suggest."""

    def __init__(self, table, options, target):
        self.table, self.options, self.target = table, options, target
        self.cells = {name: [cell for cell in table.column(name) if not _isMissing(cell)] for name in table.columns}
        self.distinct = {name: set(cells) for name, cells in self.cells.items()}
        self.names = [name for name in table.columns if self.cells[name]]
        self.numeric = {name for name in self.names if all(_NUMBER.match(cell) for cell in self.distinct[name])}
        self.flags = {name for name in self.names if {c.lower() for c in self.distinct[name]} <= TRUE | FALSE}
        self.dates = {name for name in self.names if all(_DATE.match(cell) for cell in self.distinct[name])
                      or all(_COMPACT.match(cell) for cell in self.distinct[name])}
        self.roles = {name: _role(name) for name in self.names}

    def unique(self, name):
        return len(self.distinct[name]) == len(self.cells[name]) == len(self.table.rows)

    def first(self, role, among=None):
        """The column that the user names for a role, or the first one whose name states it."""
        if self.options.get(role):
            return self.options[role]
        return next((name for name in (self.names if among is None else among) if self.roles[name] == role), None)

    def time(self):
        """The column with the time: named by the user, holding dates, or numbers with a name such as ``timestamp``."""
        dates = [name for name in self.names if name in self.dates]
        return self.first("time", dates) or next(iter(dates), None) or self.first(
            "time", [name for name in self.names if name in self.numeric]) or next(
            (name for name in self.names if name in self.numeric and set(_words(name)) & _CLOCK and self._rising(name)), None)

    def _rising(self, name):
        """Whether the numbers of a column never fall and do not stay the same, as the time of a record does."""
        values = [float(cell) for cell in self.cells[name]]
        return len(set(values)) > 1 and all(a <= b for a, b in zip(values, values[1:]))

    def identifiers(self):
        """Columns that only number or name the rows: their name says so, or the first column counts them."""
        counted = self.cells.get(self.table.columns[0], [])
        counting = counted in [[str(number + start) for number in range(len(self.table.rows))] for start in (0, 1)]
        return [name for name in self.names if self.unique(name) and name not in self.flags and (
            self.roles[name] in ("receipt", "person", "id") or name == "index"
            or name == self.table.columns[0] and counting)]

    def separator(self, name):
        """The separator of the items in the cells of a column, or None if they hold one item each."""
        cells, best = self.cells[name], None
        for sep in (";", "|", ","):
            if sum(sep in cell for cell in cells) * 2 >= len(cells):
                best = best or sep
        return best

    def listColumn(self):
        """``(name, separator)`` of a column whose cells list items: most of them occur in several different cells."""
        for name in self.names:
            sep = self.separator(name) if name not in self.dates and name not in self.numeric else None
            if sep:
                parts = Counter(part.strip() for cell in self.distinct[name] for part in set(cell.split(sep)))
                if sum(count > 1 for count in parts.values()) * 2 >= len(parts) or self.roles[name] == "item":
                    return name, sep
        return None

    def transactions(self):
        """The columns that may group the rows, the best one first. The receipt comes before the customer, except in
        sequences, which describe what a customer does over time."""
        order = ["person", "receipt", "id"] if self.target == "sequence" else ["receipt", "person", "id"]
        found = [name for name in self.names if self.roles[name] in order and not self.unique(name)
                 and name not in self.flags and name != self.options.get("item")]
        return sorted(found, key=lambda name: order.index(self.roles[name]))

    def longColumns(self):
        """``(transaction, item)`` of a long table, or None."""
        time, candidates = self.time(), self.transactions()
        transaction = self.options.get("transaction") or next(iter(candidates), None)
        taken = {*(transaction or "").split("+"), transaction, time, *candidates}
        words = [name for name in self.names if name not in taken and not self.unique(name) and name not in self.flags]
        items = [name for name in words if self.roles[name] == "item"]
        item = self.options.get("item") or next((name for name in items if name not in self.numeric), None) or \
            next(iter(items), None)
        if transaction and item:
            return transaction, item
        rest = [name for name in words if name not in self.numeric and name not in self.dates]
        if transaction and rest:
            return transaction, max(rest, key=lambda name: len(self.distinct[name]))
        if item and time and not self.unique(time):                    # what happened on a day
            return time, item
        return None

    def numbered(self):
        """The numbered columns that hold one item each, such as ``course_1`` and ``course_2``, or []: at least a third of
        their values stand in several of them, so that the number of the column means nothing."""
        stems = {}
        for name in self.names:
            match = re.match(r"^(.*?)[\s_.-]*(\d+)$", name)
            if match and match[1] and name not in self.numeric and name not in self.dates and name not in self.flags:
                stems.setdefault(match[1].lower(), []).append(name)
        for names in stems.values():
            counts = Counter(cell for name in names for cell in self.distinct[name])
            if len(names) > 1 and sum(count > 1 for count in counts.values()) * 3 >= len(counts):
                return names
        return []

    def amounts(self, anyway=False):
        """The columns with the amount of an item in every row, 0 if it is absent, or []. Without ``anyway``, there must be
        at least four of them, twice as many as other columns, and half of their cells must be 0."""
        def zeros(name):
            return sum(float(cell) == 0 for cell in self.cells[name])

        names = [name for name in self.names if name in self.numeric and name != self.options.get("time")
                 and zeros(name) and all(float(cell) >= 0 for cell in self.distinct[name])]
        if anyway:
            return names
        cells = sum(len(self.cells[name]) for name in names)
        return names if len(names) >= 4 and len(names) >= 2 * (len(self.names) - len(names)) and \
            2 * sum(map(zeros, names)) >= cells else []

    def rate(self):
        """``(quantity, rate)`` of two columns such as ``sets`` and ``minutes_per_set``, or None."""
        numeric = [name for name in self.names if name in self.numeric]
        for name in numeric:
            words = _words(name)
            if "per" in words[1:-1]:
                unit = words[words.index("per") + 1:]
                of = [other for other in numeric if other != name and _words(other) == unit]
                if len(of) == 1:
                    return of[0], name
        return None

    def layout(self):
        chosen = self.options.get("layout")
        if chosen:
            return chosen
        if self.options.get("transaction") and self.options.get("item"):
            return "long"
        others = [name for name in self.names if name not in self.flags and name != self.time()
                  and name not in self.identifiers() and not self.unique(name)]
        if len(self.flags) >= 2 and not others:
            return "binary"
        if self.numbered():
            return "numbered"
        long, listed = self.longColumns(), self.listColumn()
        if not long and not listed and len(self.flags) >= 5 and len(self.flags) >= 2 * len(others):
            return "binary"                                            # the others describe the rows
        if not long and not listed and self.amounts():
            return "amounts"
        if listed and (not long or long[1] == listed[0] and listed[1] != ","):
            return "list"
        return "long" if long else "attributes"


# ---- the steps

_DESCRIBE = "describe the rows and are no items of this kind"


def _conditionsOf(where):
    """``[(column, values)]`` of the option where, such as ``site=station`` or ``site=station|park & year=2026``."""
    found = []
    for part in str(where).split("&"):
        name, equals, values = part.partition("=")
        values = [value.strip() for value in values.split("|") if value.strip()]
        if not equals or not name.strip() or not values:
            raise PreparationError("where has the form column=value, column=value|value, or several of them joined by &")
        found.append((name.strip(), values))
    return found


class _Preparation:
    def __init__(self, table, target, options, approve):
        self.columns = _Columns(table, options, target)
        self.table, self.target, self.options, self.approve = table, target, options, approve
        self.log, self.scale = [], 1

    def step(self, name, summary, required=False):
        """Ask for the approval of a step; returns whether it is to be applied."""
        step = Step(name, summary, required)
        approved = bool(self.approve(step))
        self.log.append({"step": name, "summary": summary, "approved": approved})
        if required and not approved:
            raise Refused(step)
        return approved

    def run(self):
        """``[(timestamp or None, group, {item: utility})]`` of the transactions."""
        self._firstLine()
        self._missing()
        self._where()
        self._decimalCommas()
        layout = self.columns.layout()
        entries = {"long": self._long, "binary": self._binary, "list": self._list,
                   "amounts": self._amounts, "numbered": self._numbered, "attributes": self._attributes}[layout]()
        empty = sum(not entry[2] for entry in entries)
        if empty and (self.target != "transactional" or self.step(
                "empty transactions", f"{empty} of the {len(entries)} transactions have no item and are left out. A "
                "proportional threshold such as minSup=0.1 then refers to the others; refuse to keep them.")):
            entries = [entry for entry in entries if entry[2]]
        if not any(entry[2] for entry in entries):
            raise PreparationError("no transaction is left after the preparation")
        return self._names(entries)

    def _change(self, rows):
        self.table = Table(self.table.columns, rows, self.table.source, self.table.sep)
        self.columns = _Columns(self.table, self.options, self.target)

    def _firstLine(self):
        """Confirm what was guessed about the file itself: its encoding and its header."""
        if self.table.encoding:
            example = next((cell for row in [self.table.columns, *self.table.rows] for cell in row
                            if not cell.isascii()), "")
            self.step("encoding", f"The file is not in UTF-8 and is read as {self.table.encoding}, in which one of its "
                      f"texts is {example[:40]!r}. If that is wrong, name the encoding, as in encoding=cp932.", True)
        if self.table.firstLine:
            names = self.table.columns
            self.step("first line", f"The first line names the {len(names)} columns {', '.join(names[:12])}"
                      f"{', ...' if len(names) > 12 else ''}, and is not a row of the data.", required=True)

    def _missing(self):
        words = [cell for row in self.table.rows for cell in row if _isMissing(cell)]
        if not words:
            return
        empty = sum(all(_isMissing(cell) for cell in row) for row in self.table.rows)
        named = sorted({word for word in words if word})
        text = f"{len(words)} cells hold no value" + (f" (written as {', '.join(named)}, or empty)" if named else "")
        approved = self.step("missing values", f"{text}. They become no items, and {empty} rows without any value are "
                                               "left out.")
        # if it is refused, a word such as "na" is an item, but it is still no number, no time and no yes or no
        columns = self.columns
        blank = [approved or name in columns.numeric | columns.dates | columns.flags for name in self.table.columns]
        rows = [["" if blank[index] and _isMissing(cell) else cell for index, cell in enumerate(row)]
                for row in self.table.rows]
        self._change([row for row in rows if any(row)])

    def _where(self):
        """Keep only the rows that the user names with the option ``where``."""
        if not self.options.get("where"):
            return
        for name, values in _conditionsOf(self.options["where"]):
            wanted = {value.lower() for value in values}
            index, before = self.table.columns.index(name), len(self.table.rows)
            rows = [row for row in self.table.rows if row[index].strip().lower() in wanted]
            if not rows:
                raise PreparationError(f"no row has {name}={'|'.join(values)}", "no row fulfils the condition of where")
            self.step("rows", f"Only the {len(rows)} of the {before} rows with {name} = {' or '.join(values)} are used.",
                      required=True)
            needed = {part for option in ("transaction", "item", "time", "quantity", "price")
                      for part in [self.options.get(option), *str(self.options.get(option) or "").split("+")]}
            if len(wanted) == 1 and name not in needed:                # it now says the same of every row
                self.table = Table(self.table.columns[:index] + self.table.columns[index + 1:],
                                   [row[:index] + row[index + 1:] for row in rows], self.table.source, self.table.sep)
                rows = self.table.rows
            self._change(rows)

    def _decimalCommas(self):
        """Numbers such as 3,50 or 1,234.5 become 3.50 and 1234.5."""
        found = {}
        for name in self.columns.names:
            cells = self.columns.distinct[name]
            if name in self.columns.numeric or not any("," in cell for cell in cells):
                continue
            if all(_THOUSANDS.match(cell) or _NUMBER.match(cell) for cell in cells):
                found[name] = lambda cell: cell.replace(",", "")
            elif all(_COMMA.match(cell) for cell in cells):
                found[name] = lambda cell: cell.replace(".", "").replace(",", ".")
        if not found:
            return
        examples = [min(cell for cell in self.columns.distinct[name] if "," in cell) for name in found]
        if self.step("numbers with commas", "The columns " + ", ".join(found) + " hold numbers: " + ", ".join(
                f"{cell} is read as {change(cell)}" for cell, change in zip(examples, found.values())) + "."):
            change = [found.get(name) for name in self.table.columns]
            self._change([[change[index](cell) if change[index] else cell for index, cell in enumerate(row)]
                          for row in self.table.rows])

    def _time(self, required):
        """``(name, function from a cell to a timestamp)`` of the time column, or None if none is needed."""
        if self.target not in ("temporal", "sequence"):
            return None
        name = self.columns.time()
        if name is None:
            if required:
                raise PreparationError("a temporal database needs a column with the time, but none was recognised; "
                                       "name it with the option time=<column>")
            return None
        cells = self.columns.distinct.get(name, set())
        if not cells:
            raise PreparationError(f"the column {name} holds no time", "the column of the time is empty")
        if name in self.columns.numeric and name not in self.columns.dates:
            values = {cell: float(cell) for cell in cells}
            if any(not value.is_integer() for value in values.values()):
                raise PreparationError(f"the column {name} holds timestamps that are no integers",
                                       "the timestamps are no integers")
            shift = max(0, 1 - int(min(values.values())))
            summary = f"The integers of the column {name} become the timestamps" + (f", increased by {shift}, since "
                                                                                    "the first is 1" if shift else "")
            stamps = {cell: int(value) + shift for cell, value in values.items()}
        else:
            order = sorted(cells)
            parsed, note = _dates(name, order)
            start = min(parsed)
            seconds = [int((value - start).total_seconds()) for value in parsed]
            unit, size = next((unit, size) for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60),
                                                              ("second", 1)) if all(s % size == 0 for s in seconds)
                              or unit == "second")
            stamps = {cell: 1 + s // size for cell, s in zip(order, seconds)}
            form = "%Y-%m-%d" if unit == "day" else "%Y-%m-%d %H:%M:%S"
            summary = (f"The column {name} becomes the timestamps, in units of one {unit}; timestamp 1 is "
                       f"{start.strftime(form)} and the last one is {max(parsed).strftime(form)}{note}")
        self.step("timestamps", summary + f" (1 to {max(stamps.values())}).", required=True)
        return name, stamps.get

    def _long(self):
        found = self.columns.longColumns()
        if found is None:
            raise PreparationError("the columns with the transaction and the item were not recognised; name them with "
                                   "the options transaction=<column> and item=<column>")
        transaction, item = found
        keys = transaction.split("+") if transaction not in self.table.columns else [transaction]
        rows = [dict(zip(self.table.columns, row)) for row in self.table.rows]
        time = self._time(required=self.target == "temporal")
        needed = list(dict.fromkeys([*keys, item, *([time[0]] if time else [])]))
        incomplete = sum(not all(row[name] for name in needed) for row in rows)
        if incomplete:
            self.step("incomplete rows", f"{incomplete} rows have no {' or no '.join(needed)} and are left out.",
                      required=True)
            rows = [row for row in rows if all(row[name] for name in needed)]
        if self.target == "sequence" and not time:
            self.step("order of the rows", "No column holds the time. The rows of a "
                      f"{transaction} are taken in the order of the file, and each of them is a step of its own.", True)
        for number, row in enumerate(rows, 1):
            row[None] = time[1](row[time[0]]) if time else number if self.target == "sequence" else None
        numeric = [name for name in self.columns.names if name in self.columns.numeric
                   and name not in (*keys, item, self.columns.time())]
        quantity = self.columns.first("quantity", numeric)
        price = self.columns.first("price", [name for name in numeric if name != quantity])
        if self.target == "utility" and not self.options.get("price") and price is None:
            total = self.columns.first("total", numeric)
            quantity, price = (quantity, None) if total is None else (None, total)          # a total has the quantity
        if quantity:
            returned = sum(bool(row[quantity]) and _number(row[quantity], quantity) <= 0 for row in rows)
            if returned and self.step("returned items", f"{returned} rows have a {quantity} of 0 or less, such as "
                                      "returned goods, and are left out.", required=self.target == "utility"):
                rows = [row for row in rows if not row[quantity] or _number(row[quantity], quantity) > 0]
        if self.target == "utility" and not self.options.get("quantity") and not self.options.get("price") \
                and self.columns.rate():
            quantity, price = self.columns.rate()                      # sets, and minutes per set
        utility, rows = self._utility(quantity, price, rows)
        if utility:
            negative = sum(utility(row) < 0 for row in rows)
            if negative:
                self.step("negative utilities", f"{negative} rows have a utility below 0, such as discounts, and are left out. The miners "
                          "need utilities of 0 or more: a negative one would hide patterns.", required=True)
                rows = [row for row in rows if utility(row) >= 0]
        spelling = self._spelling([row[item] for row in rows])
        key = lambda row: tuple(row[name] for name in keys)
        repeated = len(rows) - len({(key(row), spelling.get(row[item], row[item]),
                                     row[None] if self.target == "sequence" else None) for row in rows})
        if repeated:
            self.step("repeated items", f"{repeated} rows repeat an item of the same {transaction}. The item is kept "
                      "once" + (", with the sum of its utilities." if utility else "."), required=True)
        groups = {}
        for row in rows:
            stamp, group = row[None], groups.setdefault(key(row), {})
            if self.target != "sequence":                              # a receipt has one time, the first of its rows
                stamp = min(stamp, next(iter(group))) if group and time else stamp
                group = groups[key(row)] = {stamp: next(iter(group.values()), {})}
            items, name = group.setdefault(stamp, {}), spelling.get(row[item], row[item])
            items[name] = items.get(name, 0) + (utility(row) if utility else 1)
        entries = [(stamp, name, items) for name, group in groups.items() for stamp, items in sorted(
            group.items(), key=lambda pair: (pair[0] is not None, pair[0]))]
        self._grouping(transaction, keys, item, rows, groups, entries, {
            quantity if utility else None, price if utility else None, time[0] if time else None})
        return entries

    def _grouping(self, transaction, keys, item, rows, groups, entries, used):
        """The step that shows how the rows become transactions, with what could be wrong about it."""
        kind = "sequence" if self.target == "sequence" else "transaction"
        text = (f"The {len(rows)} rows are grouped by {transaction} into {len(groups)} {kind}s of the items in the "
                f"column {item}. {self._preview(entries)}")
        others = [name for name in self.columns.transactions() if name not in keys]
        if others and not self.options.get("transaction"):
            text += f" They could also be grouped by {others[0]}, with the option transaction={others[0]}."
        date = next((name for name in self.columns.names if name in self.columns.dates and name not in keys), None)
        if date and self.target != "sequence":
            days = {}
            for row in rows:
                days.setdefault(tuple(row[name] for name in keys), set()).add(row[date][:10])
            several = sum(len(found) > 1 for found in days.values())
            if several:
                text += (f" {several} of them have rows with several values of {date}: if the numbers start again, for "
                         f"example every day, use the option transaction={transaction}+{date}.")
        unused = [name for name in self.columns.names if name not in {*keys, item, *used}]
        self.step("transactions", text + (f" Not used: {', '.join(unused)}." if unused else ""), required=True)

    @staticmethod
    def _preview(entries):
        """The first transactions, by which the user sees whether the table was understood."""
        shown = []
        for _, _, items in entries[:3]:
            names = [name if len(name) <= 30 else name[:27] + "..." for name in list(items)[:6]]
            shown.append("{" + ", ".join(names) + (", ..." if len(items) > 6 else "") + "}")
        return f"The first ones are {'; '.join(shown)}." if shown else ""

    def _utility(self, quantity, price, rows):
        """The function that gives the utility of a row, or None if none is needed, and the rows that have one."""
        if self.target != "utility":
            return None, rows
        named = [name for name in (quantity, price) if name]
        if not named:
            raise PreparationError("a utility database needs a column with the quantity, the price or the profit; name "
                                   "it with the options quantity=<column> and price=<column>")
        without = sum(not all(row[name] for name in named) for row in rows)
        if without:
            self.step("rows without a utility", f"{without} rows have no {' or no '.join(named)} and are left out.",
                      required=True)
            rows = [row for row in rows if all(row[name] for name in named)]
        # the miners read integers: 3.5 becomes 35 with the scale 10
        digits = [max((len(cell.partition(".")[2].rstrip("0")) for cell in self.columns.distinct[name]), default=0)
                  for name in named]
        if sum(digits) > 6 or any("e" in cell.lower() for name in named for cell in self.columns.distinct[name]):
            raise PreparationError(f"the numbers of {' and '.join(named)} have too many decimal places; round them",
                                   "the quantities or prices have too many decimal places; they must be rounded")
        self.scale = 10 ** sum(digits)
        self.step("utility", f"The utility of an item is its {' times its '.join(named)}." + (
            f" The miners read integers, so that all utilities and minUtil are multiplied by {self.scale}: "
            f"{self.scale} stands for a utility of 1." if self.scale > 1 else ""), required=True)
        return lambda row: round(self.scale * math.prod(_number(row[name], name) for name in named)), rows

    def _spelling(self, items):
        """{spelling: most frequent spelling} of the items that differ only in case and spaces."""
        variants = {}
        for item in items:
            counts = variants.setdefault(" ".join(item.lower().split()), {})
            counts[item] = counts.get(item, 0) + 1
        several = {key: counts for key, counts in variants.items() if len(counts) > 1}
        if not several:
            return {}
        example = " and ".join(sorted(next(iter(several.values())))[:3])
        if not self.step("spelling", f"{len(several)} items are written in several ways that differ only in capital "
                                     f"letters or spaces, such as {example}. Each is written in its most frequent "
                                     "way."):
            return {}
        return {item: max(sorted(counts), key=counts.get) for counts in several.values() for item in counts}

    def _byRow(self, items, unused, summary, reason="number the rows, state the time or differ in nearly every row"):
        """The transactions of a table in which every row is one; ``items(row)`` gives the items, or {item: utility}."""
        time = self._time(required=self.target == "temporal")
        rows = [dict(zip(self.table.columns, row)) for row in self.table.rows]
        if time:
            without = sum(not row[time[0]] for row in rows)
            if without:
                self.step("rows without a time", f"{without} rows have no {time[0]} and are left out.", required=True)
                rows = [row for row in rows if row[time[0]]]
            unused = [name for name in unused if name != time[0]]
        if unused and not self.step("unused columns", f"The columns {', '.join(unused)} are left out, since they "
                                    f"{reason}."):
            names = list(unused)
            found, items = items, lambda row: [*found(row), *(f"{name}={row[name]}" for name in names if row[name])]
        entries = [(time[1](row[time[0]]) if time else None, str(number), chosen if isinstance(
            chosen := items(row), dict) else dict.fromkeys(chosen, 1)) for number, row in enumerate(rows, 1)]
        self.step("transactions", f"{summary} {self._preview(entries)}", required=True)
        return entries

    def _only(self, *targets):
        if self.target not in targets:
            raise PreparationError(f"a table with one row per transaction cannot become {TARGETS[self.target]}; that "
                                   "needs a table with one row per item, named with the options transaction=<column> "
                                   "and item=<column>")

    def _binary(self):
        self._only("transactional", "temporal")
        flags = [name for name in self.table.columns if name in self.columns.flags]
        if not flags:
            raise PreparationError("no column holds only 0/1, yes/no or true/false")
        return self._byRow(lambda row: [name for name in flags if row[name].lower() in TRUE],
                           [name for name in self.columns.names if name not in flags],
                           f"Every one of the {len(self.table.rows)} rows becomes a transaction of those of the "
                           f"{len(flags)} columns {', '.join(flags[:5])}{', ...' if len(flags) > 5 else ''} that hold "
                           "1, yes or true.", _DESCRIBE)

    def _amounts(self):
        """Every column is an item, and its number is 0 where the item is absent."""
        self._only("transactional", "temporal", "utility")
        names = self.columns.amounts() or self.columns.amounts(anyway=True)
        if not names:
            raise PreparationError("no column holds amounts of 0 or more, with 0 for an absent item")
        utility = self.target == "utility"
        if utility:
            digits = max((len(cell.partition(".")[2].rstrip("0")) for name in names for cell in self.columns.distinct[name]))
            if digits > 6 or any("e" in cell.lower() for name in names for cell in self.columns.distinct[name]):
                raise PreparationError("the amounts have too many decimal places; round them")
            self.scale = 10 ** digits
            self.step("utility", "The utility of an item in a transaction is the number in its column." + (
                f" The miners read integers, so that all utilities and minUtil are multiplied by {self.scale}: "
                f"{self.scale} stands for a utility of 1." if self.scale > 1 else ""), required=True)

        def items(row):
            held = {name: float(row[name]) for name in names if row[name] and float(row[name]) > 0}
            return {name: round(self.scale * value) for name, value in held.items()} if utility else list(held)

        others = [name for name in self.columns.names if name not in names]
        if utility and others:                                         # they have no utility
            self.step("unused columns", f"The columns {', '.join(others)} are left out, since they {_DESCRIBE}.", True)
            others = []
        return self._byRow(items, others, f"Every one of the {len(self.table.rows)} rows becomes a transaction of those of "
                           f"the {len(names)} columns {', '.join(names[:5])}{', ...' if len(names) > 5 else ''} whose "
                           "number is above 0.", _DESCRIBE)

    def _numbered(self):
        """The items stand in numbered columns, whose numbers mean nothing."""
        self._only("transactional", "temporal")
        names = self.columns.numbered()
        if not names:
            raise PreparationError("no numbered columns, such as course_1 and course_2, share their values")
        spelling = self._spelling([row[index] for index in map(self.table.columns.index, names) for row in self.table.rows
                                   if row[index]])
        return self._byRow(lambda row: [spelling.get(row[name], row[name]) for name in names if row[name]],
                           [name for name in self.columns.names if name not in names],
                           f"Every one of the {len(self.table.rows)} rows becomes a transaction of the values in the "
                           f"{len(names)} numbered columns {names[0]} to {names[-1]}. In which of them a value stands does "
                           "not matter.", _DESCRIBE)

    def _list(self):
        self._only("transactional", "temporal")
        name = self.options.get("item")
        name, sep = (name, self.columns.separator(name) or ",") if name else self.columns.listColumn() or (None, None)
        if not name:
            raise PreparationError("no column holds a list of items; name it with the option item=<column>")
        split = {cell: [item.strip() for item in cell.split(sep) if item.strip()]
                 for cell in self.columns.distinct[name]}
        spelling = self._spelling([item for cell in self.table.column(name) for item in split.get(cell, ())])
        return self._byRow(lambda row: [spelling.get(item, item) for item in split.get(row[name], ())],
                           [other for other in self.columns.names if other != name],
                           f"The column {name} holds the items of a transaction, separated by {sep!r}. Every one of "
                           f"the {len(self.table.rows)} rows becomes a transaction.")

    def _attributes(self):
        self._only("transactional", "temporal")
        columns, size = self.columns, len(self.table.rows)
        unused = [name for name in columns.names if name in columns.identifiers() or name in columns.dates
                  or name == columns.time() and self.target == "temporal"
                  or name not in columns.numeric and len(columns.distinct[name]) > max(20, size // 2)
                  or name not in columns.numeric and size > 4 and columns.unique(name)]
        used = [name for name in columns.names if name not in unused]
        if not used:
            raise PreparationError("no column describes the rows by values that repeat. If the file is no table but a "
                                   "database of PAMI, state its kind, such as kind=transactional")
        ranges = {}
        for name in used:
            if name in columns.numeric and len(columns.distinct[name]) > 6:
                cuts = self._cuts([_number(cell, name) for cell in columns.cells[name]])
                named = [f"{name}<{cuts[0]:.12g}", *(f"{a:.12g}<={name}<{b:.12g}" for a, b in zip(cuts, cuts[1:])),
                         f"{name}>={cuts[-1]:.12g}"] if cuts else []
                if cuts and self.step(f"ranges of {name}", f"The {len(columns.distinct[name])} numbers of the column "
                                      f"{name} are divided into the {len(named)} ranges {', '.join(named)}, which hold "
                                      "about the same number of rows."):
                    ranges[name] = (cuts, named)

        def item(name, cell):
            if name in ranges and _NUMBER.match(cell):
                cuts, named = ranges[name]
                return named[sum(float(cell) >= cut for cut in cuts)]
            return f"{name}={cell}"

        return self._byRow(lambda row: [item(name, row[name]) for name in used if row[name]], unused,
                           f"Every one of the {size} rows becomes a transaction whose items are the values of the "
                           f"columns {', '.join(used)}.")

    def _cuts(self, values):
        """The bounds between ranges of about the same number of values."""
        bins, values = self.options.get("bins", 3), sorted(values)
        cuts = {values[len(values) * part // bins] for part in range(1, bins)}
        return sorted(cut for cut in cuts if cut > values[0])

    def _names(self, entries):
        """Replace the characters that separate items in the format of the target."""
        pattern = re.compile({"utility": r"[\t\r\n:]", "sequence": r"[\s:]"}.get(self.target, r"[\t\r\n]"))
        items = {item for _, _, found in entries for item in found}
        # -1 and -2 end an itemset and a sequence
        wrong = sorted(item for item in items if pattern.search(item) or self.target == "sequence" and
                       item in ("-1", "-2"))
        if not wrong:
            return entries
        new = {item: "item" + item if item in ("-1", "-2") else pattern.sub("_", item) for item in wrong}
        if len({*new.values()} | (items - set(wrong))) < len(items):
            raise PreparationError("two items would have the same name after the replacement of characters that the "
                                   f"format does not allow, such as {wrong[0]!r}",
                                   "two items would have the same name after the replacement of characters that the "
                                   "format does not allow")
        self.step("names of items", f"{len(wrong)} names, such as {wrong[0]!r}, contain a character that the format "
                  f"does not allow; it is replaced, as in {new[wrong[0]]!r}.", required=True)
        return [(stamp, group, {new.get(item, item): value for item, value in found.items()})
                for stamp, group, found in entries]


def _number(cell, name):
    if not _NUMBER.match(cell):                                        # float() would accept nan and 1_000
        raise PreparationError(f"the column {name} holds {cell!r}, which is not a number",
                               "a column of quantities or prices holds a text that is not a number")
    return float(cell)


def _dates(name, cells):
    """``(timestamps, note)`` of the dates of a column. The order of day and month is that of the whole column: a cell
    that contradicts it is an error and is not read in another way than the others."""
    import pandas

    slashed = [cell for cell in cells if re.match(r"\d{1,2}[-/.]\d{1,2}[-/.]", cell)]
    parts = [[int(part) for part in re.split(r"[-/.]", cell)[:2]] for cell in slashed]
    first, second = (max((part[index] for part in parts), default=0) for index in (0, 1))
    if first > 12 and second > 12:
        raise PreparationError(f"the dates of the column {name} mix day/month and month/day, such as "
                               f"{next(c for c, p in zip(slashed, parts) if p[0] > 12)} and "
                               f"{next(c for c, p in zip(slashed, parts) if p[1] > 12)}; write them in one form",
                               "the dates mix day/month and month/day; they must be written in one form")
    dayFirst = second <= 12
    note = ". The dates are read as day/month/year" if slashed and first <= 12 and dayFirst else ""
    form = set(slashed)
    result = []
    try:
        for cell in cells:
            compact = _COMPACT.match(cell) is not None
            result.append(pandas.to_datetime(cell, format="%Y%m%d" if compact else None,
                                             dayfirst=cell in form and dayFirst, utc=True))
    except (ValueError, TypeError, OverflowError) as error:
        raise PreparationError(f"the column {name} cannot be read as dates: {error}",
                               "the column of the time holds a text that cannot be read as a date") from None
    if any(value is pandas.NaT for value in result):
        raise PreparationError(f"the column {name} holds an empty date", "the column of the time holds an empty date")
    return result, note


def checkOptions(table, options):
    """The options of the user, checked against the table."""
    options = {name: value for name, value in (options or {}).items() if value not in (None, "")}
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        raise PreparationError(f"unknown options of the preparation: {', '.join(unknown)}; they are "
                               f"{', '.join(OPTIONS)}")
    for name, value in options.items():
        if name == "header" and str(value).lower() not in ("yes", "no", "true", "false"):
            raise PreparationError("header must be yes or no")
        if name == "layout" and value not in LAYOUTS:
            raise PreparationError(f"the layout must be one of {', '.join(LAYOUTS)}")
        if name == "bins":
            if not str(value).isdigit() or not 2 <= int(value) <= 20:
                raise PreparationError("bins must be an integer from 2 to 20")
            options[name] = int(value)
        elif name == "where":
            missing = [column for column, _ in _conditionsOf(value) if column not in table.columns]
            if missing:
                raise PreparationError(f"the table has no column {missing[0]!r}; its columns are "
                                       f"{', '.join(table.columns)}", f"the table has no column {missing[0]!r}")
        elif name in ("transaction", "item", "time", "quantity", "price"):
            parts = value.split("+") if name == "transaction" and value not in table.columns else [value]
            missing = [part for part in parts if part not in table.columns]
            if missing:
                raise PreparationError(f"the table has no column {missing[0]!r}; its columns are "
                                       f"{', '.join(table.columns)}", f"the table has no column {missing[0]!r}")
    return options


def prepare(table, target, path, approve, options=None):
    """Turn a table into a database file.

    Parameters
    ----------
    table : Table
        The raw table.
    target : str
        The kind of database: transactional, temporal, utility or sequence.
    path : str or pathlib.Path
        The file to write; the separator of the items is a tab.
    approve : collections.abc.Callable
        ``approve(step) -> bool`` for every :class:`Step`, called before the step changes anything.
    options : dict or None
        What the user states instead of leaving it to the recognition: ``layout`` (long, binary, amounts, numbered,
        list, attributes), ``where`` (``site=station``, the rows to use), the columns ``transaction`` (``receipt+date`` for two columns together), ``item``, ``time``, ``quantity`` and
        ``price``, and ``bins``, the number of ranges of a column of numbers. ``header`` and ``encoding`` are used by
        :func:`readTable`.

    Returns
    -------
    tuple of (list of dict, int)
        The steps, with their ``summary`` and whether they were ``approved``, and the number by which the utilities
        were multiplied.

    Raises
    ------
    PreparationError
        If the table cannot become such a database.
    Refused
        If a required step is refused.
    """
    if target not in TARGETS:
        raise PreparationError(f"a raw table can be prepared as {', '.join(TARGETS)} database, but not as {target}; "
                               "convert it with PAMI.extras")
    preparation = _Preparation(table, target, checkOptions(table, options), approve)
    entries = preparation.run()
    if target == "temporal":
        entries.sort(key=lambda entry: entry[0])
    with open(path, "w", encoding="utf-8") as file:
        if target == "sequence":
            groups = {}
            for _, group, items in entries:
                groups.setdefault(group, []).append("\t".join(sorted(items)) + "\t-1\t")
            file.writelines("".join(parts) + "-2\n" for parts in groups.values())
        for stamp, _, items in entries if target != "sequence" else ():
            line = "\t".join([*([str(stamp)] if target == "temporal" else []), *items])
            if target == "utility":
                line += f":{sum(items.values())}:" + "\t".join(map(str, items.values()))
            file.write(line + "\n")
    return preparation.log, preparation.scale
