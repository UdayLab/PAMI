"""Data preparation: turn a raw table into a database that PAMI's miners read, one approved step at a time.

Data often comes as a table with a header, exported from a spreadsheet or a shop system, and not as one transaction per
line. :func:`readTable` recognises such a file, and :func:`prepare` turns it into a database. The table has one of four
layouts:

- *long*: every row holds one item of a transaction, such as ``receipt, product, quantity``;
- *binary*: every row is a transaction and every column an item, with 0/1, yes/no or true/false;
- *list*: one column holds all items of the transaction, such as ``milk; bread; eggs``;
- *attributes*: every row is a transaction described by columns, such as ``weather, road``; its items are
  ``weather=rainy`` and ``road=wet``, and a column of numbers is divided into three ranges.

The preparation consists of steps, each of which states what it changes and how much, *before* it changes it. The user
approves or refuses every step. A refused step is left out if the preparation can do without it (``required`` is
False), and otherwise the preparation ends. The original file is never changed, and no language model takes part.
"""

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

MISSING = {"", "na", "n/a", "nan", "null", "?", "-"}
TRUE, FALSE = {"1", "1.0", "true", "yes", "y", "t"}, {"0", "0.0", "false", "no", "n", "f"}
TARGETS = {"transactional": "transactions", "temporal": "transactions with timestamps", "utility":
           "transactions with a utility for every item", "sequence": "one sequence of itemsets per customer or case"}
OPTIONS = ("layout", "transaction", "item", "time", "quantity", "price", "bins")
LAYOUTS = ("long", "binary", "list", "attributes")

_HINTS = {
    "transaction": r"(?:receipt|invoice|transaction|order|basket|cart|session|ticket|bill|visit|case|patient|customer|"
                   r"client|user|member|trip|tid)(?:.?(?:id|no|nr|num|number|code|key))?$|.*[ _-]id$|^id$",
    "item": r".*(?:item|product|article|sku|goods|description|event|symptom|diagnosis|page|course|drug|activity|"
            r"stock.?code)",
    "time": r".*(?:date|time|timestamp|datum|day)",
    "quantity": r".*(?:quantity|qty|count|amount.?sold|units?$|number.?of)",
    "price": r".*(?:price|profit|cost|value|amount|revenue|total|utility)",
}
_NUMBER = re.compile(r"^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$")
_DATE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}")


class PreparationError(ValueError):
    """The table cannot be prepared; the message says why and what the user can state."""


class Refused(RuntimeError):
    """The user refused a step without which the table cannot be prepared."""

    def __init__(self, step):
        super().__init__(f"the preparation step {step.name!r} was not approved")
        self.step = step


@dataclass
class Step:
    """A step of the preparation: its ``name``, a ``summary`` for the user, and whether it is ``required``."""

    name: str
    summary: str
    required: bool = False


@dataclass
class Table:
    """A raw table: the ``columns``, the ``rows`` as lists of str, the ``source``, a file name, and
    ``sep``, the separator of the cells in that file."""

    columns: list
    rows: list
    source: str = "table"
    sep: str = "\t"

    def column(self, name):
        index = self.columns.index(name)
        return [row[index] for row in self.rows]


def _isMissing(cell):
    return cell.lower() in MISSING


def _parse(lines):
    """``(separator, rows)`` with the separator that divides every line into the same number of cells, or None."""
    for sep in (",", "\t", ";", "|"):
        rows = [[cell.strip() for cell in row] for row in csv.reader(lines, delimiter=sep) if row]
        if len(rows) >= 3 and len(rows[0]) >= 2 and all(len(row) == len(rows[0]) for row in rows):
            return sep, rows
    return None


def _isHeader(header, body):
    """Whether the first line names the columns, rather than being the first transaction of a database."""
    if any(not name or _NUMBER.match(name) for name in header) or len(set(header)) < len(header):
        return False
    cells = {cell for row in body for cell in row}
    if cells & set(header):                                            # an item of the first line occurs again
        return False
    columns = list(zip(*body))
    if any(all(_NUMBER.match(cell) or _isMissing(cell) for cell in column) for column in columns):
        return True                                                    # a name above a column of numbers
    if any(all(cell.lower() in TRUE | FALSE or _isMissing(cell) for cell in column) for column in columns):
        return True                                                    # or above a column of yes and no
    if any(re.match(hint, name.lower()) for name in header for hint in _HINTS.values()):
        return True
    # every column has a small vocabulary of its own, whereas the items of a database move between the positions
    vocabularies = [{cell for cell in column if not _isMissing(cell)} for column in columns]
    return len(body) >= 10 and all(len(words) <= max(2, len(body) // 5) for words in vocabularies) and not any(
        a & b for index, a in enumerate(vocabularies) for b in vocabularies[:index])


def readTable(path, sep=None, force=False):
    """The :class:`Table` in a file, or None if the file is not a table with a header (but, for example, a database in
    a format of PAMI). With ``force``, a file with cells of the same number in every line is a table, whatever its first
    line says, and any other file raises :class:`PreparationError`."""
    path = Path(path)
    if not path.is_file():
        return None
    if path.suffix.lower() in (".xlsx", ".xls", ".parquet", ".feather"):
        import pandas

        reader = {".parquet": pandas.read_parquet, ".feather": pandas.read_feather}.get(path.suffix.lower(),
                                                                                         pandas.read_excel)
        return fromDataFrame(reader(path), path.name)
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as file:
        head = [line for _, line in zip(range(300), file)]
        if len(head) == 300 and not head[-1].endswith("\n"):
            head.pop()
        try:
            found = _parse(head) if sep is None else (sep, [[c.strip() for c in r] for r in csv.reader(
                head, delimiter=sep) if r]) if len(sep) == 1 else None
        except csv.Error:
            return None
        fits = found is not None and len(found[1]) >= 3 and len({len(row) for row in found[1]}) == 1
        if force and not (fits and all(found[1][0]) and len(set(found[1][0])) == len(found[1][0])):
            raise PreparationError(f"the file {path.name} is not a table: it needs a first line with different names "
                                   "of the columns, and the same number of cells in every line")
        if not fits or not (force or _isHeader(found[1][0], found[1][1:])):
            return None
        file.seek(0)
        rows = [[cell.strip() for cell in row] for row in csv.reader(file, delimiter=found[0]) if row]
    width = len(rows[0])
    uneven = [number for number, row in enumerate(rows, 1) if len(row) != width]
    if uneven:
        raise PreparationError(f"row {uneven[0]} of the table has {len(rows[uneven[0] - 1])} cells, but the header has "
                               f"{width}; correct the file ({len(uneven)} such rows)")
    return Table(rows[0], rows[1:], path.name, found[0])


def fromDataFrame(frame, source="DataFrame"):
    """The :class:`Table` of a pandas DataFrame, or None if it has fewer than two columns or no rows."""
    if len(frame.columns) < 2 or not len(frame):
        return None
    names = [str(name).strip() for name in frame.columns]
    if len(set(names)) < len(names):
        raise PreparationError("two columns of the table have the same name")

    def text(value):
        if value is None or value != value:                            # NaN and NaT differ from themselves
            return ""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()

    return Table(names, [[text(value) for value in row] for row in frame.itertuples(index=False, name=None)], source)


# ---- what a column holds

class _Columns:
    """The kinds of the columns of a table, and the roles that the names and the values suggest."""

    def __init__(self, table, options):
        self.table, self.options = table, options
        self.cells = {name: [cell for cell in table.column(name) if not _isMissing(cell)] for name in table.columns}
        self.distinct = {name: set(cells) for name, cells in self.cells.items()}
        self.names = [name for name in table.columns if self.cells[name]]
        self.numeric = {name for name in self.names if all(_NUMBER.match(cell) for cell in self.distinct[name])}
        self.flags = {name for name in self.names if {c.lower() for c in self.distinct[name]} <= TRUE | FALSE}
        self.dates = {name for name in self.names if all(_DATE.match(cell) for cell in self.distinct[name])}

    def hinted(self, role, name):
        return re.match(_HINTS[role], name.lower()) is not None

    def unique(self, name):
        return len(self.distinct[name]) == len(self.cells[name]) == len(self.table.rows)

    def role(self, role, candidates):
        """The column that the user names for a role, or the first candidate whose name suggests it."""
        if self.options.get(role):
            return self.options[role]
        return next((name for name in candidates if self.hinted(role, name)), None)

    def time(self):
        found = self.role("time", [name for name in self.names if name in self.dates])
        return found or next(iter(sorted(self.dates, key=self.names.index)), None) or \
            self.role("time", [name for name in self.names if name in self.numeric])

    def identifiers(self):
        """Columns that only number the rows: their name says so, or the first column counts them."""
        counted = self.cells.get(self.table.columns[0], [])
        counting = counted in [[str(number + start) for number in range(len(self.table.rows))] for start in (0, 1)]
        return [name for name in self.names if self.unique(name) and name not in self.flags and (
            self.hinted("transaction", name) or name == self.table.columns[0] and counting)]

    def listColumn(self):
        for name in self.names:
            if name not in self.dates and name not in self.numeric:
                for sep in (";", "|", ","):
                    if sum(sep in cell for cell in self.cells[name]) * 2 >= len(self.cells[name]):
                        return name, sep
        return None

    def longColumns(self):
        """``(transaction, item)`` of a long table, or None."""
        time = self.time()
        repeated = [name for name in self.names if not self.unique(name) and name not in self.flags]
        transaction = self.role("transaction", [name for name in repeated if name != time])
        words = [name for name in repeated if name not in (transaction, time)]
        item = self.role("item", words)
        if transaction and item:
            return transaction, item
        rest = [name for name in words if name not in self.numeric]
        if transaction and rest and not item:
            return transaction, max(rest, key=lambda name: len(self.distinct[name]))
        if item and time and time in repeated:                         # what happened on a day
            return time, item
        return None

    def layout(self):
        chosen = self.options.get("layout")
        if chosen:
            return chosen
        if self.options.get("transaction") and self.options.get("item"):
            return "long"
        others = [name for name in self.names if name not in self.flags and name != self.time()
                  and name not in self.identifiers()]
        if len(self.flags) >= 2 and not others:
            return "binary"
        if self.listColumn():
            return "list"
        return "long" if self.longColumns() else "attributes"


# ---- the steps

class _Preparation:
    def __init__(self, table, target, options, approve):
        self.columns = _Columns(table, options)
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
        self._missing()
        layout = self.columns.layout()
        entries = {"long": self._long, "binary": self._binary, "list": self._list,
                   "attributes": self._attributes}[layout]()
        empty = sum(not entry[2] for entry in entries)
        if empty and (self.target != "transactional" or self.step(
                "empty transactions", f"{empty} of the {len(entries)} transactions have no item and are left out. A "
                "proportional threshold such as minSup=0.1 then refers to the others; refuse to keep them.")):
            entries = [entry for entry in entries if entry[2]]
        if not any(entry[2] for entry in entries):
            raise PreparationError("no transaction is left after the preparation")
        return self._names(entries)

    def _missing(self):
        words = [cell for row in self.table.rows for cell in row if _isMissing(cell)]
        if not words:
            return
        empty = sum(all(_isMissing(cell) for cell in row) for row in self.table.rows)
        named = sorted({word for word in words if word})
        text = f"{len(words)} cells hold no value" + (f" (written as {', '.join(named)}, or empty)" if named else "")
        if self.step("missing values", f"{text}. They become no items, and {empty} rows without any value are left "
                                       "out."):
            rows = [["" if _isMissing(cell) else cell for cell in row] for row in self.table.rows]
            self.table = Table(self.table.columns, [row for row in rows if any(row)], self.table.source)
            self.columns = _Columns(self.table, self.options)

    def _time(self, required):
        """``(name, function from a cell to a timestamp)`` of the time column, or None if none is needed."""
        if self.target not in ("temporal", "sequence"):
            return None
        name = self.columns.time()
        if name is None:
            if required:
                raise PreparationError("a temporal database needs a column with the time, but none was recognised; "
                                       "name it with preparation={'time': '<column>'}")
            return None
        cells = self.columns.distinct[name]
        if name in self.columns.numeric:
            values = {cell: float(cell) for cell in cells}
            if any(not value.is_integer() for value in values.values()):
                raise PreparationError(f"the column {name} holds timestamps that are no integers")
            shift = max(0, 1 - int(min(values.values())))
            summary = f"The integers of the column {name} become the timestamps" + (f", increased by {shift}, since "
                                                                                    "the first is 1" if shift else "")
            stamps = {cell: int(value) + shift for cell, value in values.items()}
        else:
            import pandas

            # 03/04/2026 is the 3rd of April in most countries and the 4th of March in the United States
            first = [int(re.split(r"[-/.]", cell)[0]) for cell in cells if re.match(r"\d{1,2}[-/.]", cell)]
            second = [int(re.split(r"[-/.]", cell)[1]) for cell in cells if re.match(r"\d{1,2}[-/.]", cell)]
            dayFirst = bool(first) and max(second) <= 12
            order = sorted(cells)
            try:
                parsed = [pandas.Timestamp(value) for value in pandas.to_datetime(
                    pandas.Series(order), dayfirst=dayFirst, format="mixed", utc=True)]
            except (ValueError, TypeError, OverflowError) as error:
                raise PreparationError(f"the column {name} cannot be read as dates: {error}") from None
            start = min(parsed)
            seconds = [int((value - start).total_seconds()) for value in parsed]
            unit, size = next((unit, size) for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60),
                                                              ("second", 1)) if all(s % size == 0 for s in seconds))
            stamps = {cell: 1 + s // size for cell, s in zip(order, seconds)}
            summary = (f"The column {name} becomes the timestamps, in units of one {unit}; timestamp 1 is "
                       f"{start.strftime('%Y-%m-%d' if unit == 'day' else '%Y-%m-%d %H:%M:%S')}")
            if first and max(first) <= 12 and max(second) <= 12:
                summary += ". The dates are read as day/month/year"
        self.step("timestamps", summary + f" (1 to {max(stamps.values())}).", required=True)
        return name, stamps.get

    def _long(self):
        found = self.columns.longColumns() if not (self.options.get("transaction") and self.options.get("item")) else \
            (self.options["transaction"], self.options["item"])
        if found is None:
            raise PreparationError("the columns with the transaction and the item were not recognised; name them with "
                                   "preparation={'transaction': '<column>', 'item': '<column>'}")
        transaction, item = found
        rows = [dict(zip(self.table.columns, row)) for row in self.table.rows]
        time = self._time(required=self.target == "temporal")
        needed = list(dict.fromkeys([transaction, item, *([time[0]] if time else [])]))
        incomplete = sum(not all(row[name] for name in needed) for row in rows)
        if incomplete:
            self.step("incomplete rows", f"{incomplete} rows have no {' or no '.join(needed)} and are left out.",
                      required=True)
            rows = [row for row in rows if all(row[name] for name in needed)]
        numeric = [name for name in self.columns.names if name in self.columns.numeric
                   and name not in (transaction, item, self.columns.time())]
        quantity = self.columns.role("quantity", numeric)
        price = self.columns.role("price", [name for name in numeric if name != quantity])
        if quantity:
            returned = [row for row in rows if row[quantity] and _number(row[quantity], quantity) <= 0]
            if returned and self.step("returned items", f"{len(returned)} rows have a {quantity} of 0 or less, such as "
                                      "returned goods, and are left out.", required=self.target == "utility"):
                rows = [row for row in rows if not row[quantity] or _number(row[quantity], quantity) > 0]
        utility = self._utility(quantity, price)
        spelling = self._spelling([row[item] for row in rows])
        repeated = len(rows) - len({(row[transaction], spelling.get(row[item], row[item]),
                                     row[time[0]] if time and self.target == "sequence" else None) for row in rows})
        if repeated:
            self.step("repeated items", f"{repeated} rows repeat an item of the same {transaction}. The item is kept "
                      "once" + (", with the sum of its utilities." if utility else "."), required=True)
        groups = {}
        for row in rows:
            stamp = time[1](row[time[0]]) if time else None
            group = groups.setdefault(row[transaction], {})
            if self.target != "sequence":
                stamp = min(stamp, next(iter(group))) if group and time else stamp
                group = {stamp: next(iter(group.values()), {})}
                groups[row[transaction]] = group
            items, name = group.setdefault(stamp, {}), spelling.get(row[item], row[item])
            items[name] = items.get(name, 0) + (utility(row) if utility else 1)
        unused = [name for name in self.columns.names if name not in (transaction, item, quantity if utility else None,
                  price if utility else None, time[0] if time else None)]
        kind = "sequence" if self.target == "sequence" else "transaction"
        self.step("transactions", f"The {len(rows)} rows are grouped by {transaction} into {len(groups)} {kind}s of "
                  f"the items in the column {item}" + (f". Not used: {', '.join(unused)}" if unused else "") + ".",
                  required=True)
        return [(stamp, name, items) for name, group in groups.items() for stamp, items in sorted(
            group.items(), key=lambda pair: (pair[0] is not None, pair[0]))]

    def _utility(self, quantity, price):
        """The function that gives the utility of a row, or None if none is needed."""
        if self.target != "utility":
            return None
        if quantity is None and price is None:
            raise PreparationError("a utility database needs a column with the quantity, the price or the profit; name "
                                   "them with preparation={'quantity': '<column>', 'price': '<column>'}")
        named = [name for name in (quantity, price) if name]
        # the miners read integers: 3.5 becomes 35 with the scale 10
        digits = [max((len(cell.partition(".")[2].rstrip("0")) for cell in self.columns.distinct[name]), default=0)
                  for name in named]
        if sum(digits) > 6 or any("e" in cell.lower() for name in named for cell in self.columns.distinct[name]):
            raise PreparationError(f"the numbers of {' and '.join(named)} have too many decimal places; round them")
        self.scale = 10 ** sum(digits)
        self.step("utility", f"The utility of an item is its {' times its '.join(named)}." + (
            f" The miners read integers, so that all utilities and minUtil are multiplied by {self.scale}: "
            f"{self.scale} stands for a utility of 1." if self.scale > 1 else ""), required=True)
        return lambda row: round(self.scale * math.prod(_number(row[name] or "0", name) for name in named))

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

    def _byRow(self, items, unused):
        """The transactions of a table in which every row is one; ``items(row)`` gives the items."""
        time = self._time(required=self.target == "temporal")
        rows = [dict(zip(self.table.columns, row)) for row in self.table.rows]
        if time:
            without = sum(not row[time[0]] for row in rows)
            if without:
                self.step("rows without a time", f"{without} rows have no {time[0]} and are left out.", required=True)
                rows = [row for row in rows if row[time[0]]]
            unused = [name for name in unused if name != time[0]]
        if unused and not self.step("unused columns", f"The columns {', '.join(unused)} are left out, since they "
                                    "number the rows, state the time or differ in nearly every row."):
            names = list(unused)
            found, items = items, lambda row: found(row) + [f"{name}={row[name]}" for name in names if row[name]]
        return [(time[1](row[time[0]]) if time else None, str(number), dict.fromkeys(items(row), 1))
                for number, row in enumerate(rows, 1)]

    def _only(self, *targets):
        if self.target not in targets:
            raise PreparationError(f"a table with one row per transaction cannot become {TARGETS[self.target]}; that "
                                   "needs a table with one row per item")

    def _binary(self):
        self._only("transactional", "temporal")
        flags = [name for name in self.table.columns if name in self.columns.flags]
        if not flags:
            raise PreparationError("no column holds only 0/1, yes/no or true/false")
        self.step("transactions", f"Every one of the {len(self.table.rows)} rows becomes a transaction of those of "
                  f"the {len(flags)} columns {', '.join(flags[:5])}{', ...' if len(flags) > 5 else ''} that hold 1, "
                  "yes or true.", required=True)
        return self._byRow(lambda row: [name for name in flags if row[name].lower() in TRUE],
                           [name for name in self.columns.names if name not in flags])

    def _list(self):
        self._only("transactional", "temporal")
        found = self.columns.listColumn()
        name, sep = (self.options.get("item") or found and found[0]), found[1] if found else ","
        if not name:
            raise PreparationError("no column holds a list of items; name it with preparation={'item': '<column>'}")
        self.step("transactions", f"The column {name} holds the items of a transaction, separated by {sep!r}. Every "
                  f"one of the {len(self.table.rows)} rows becomes a transaction.", required=True)
        split = {cell: [item.strip() for item in cell.split(sep) if item.strip()]
                 for cell in self.columns.distinct[name]}
        spelling = self._spelling([item for cell in self.table.column(name) for item in split.get(cell, ())])
        return self._byRow(lambda row: [spelling.get(item, item) for item in split.get(row[name], ())],
                           [other for other in self.columns.names if other != name])

    def _attributes(self):
        self._only("transactional", "temporal")
        columns, size = self.columns, len(self.table.rows)
        unused = [name for name in columns.names if name in columns.identifiers() or name == columns.time()
                  or name in columns.dates or name not in columns.numeric and len(columns.distinct[name]) > max(
                      20, size // 2)]
        used = [name for name in columns.names if name not in unused]
        if not used:
            raise PreparationError("no column describes the rows by values that repeat")
        self.step("transactions", f"Every one of the {size} rows becomes a transaction whose items are the values of "
                  f"the columns {', '.join(used)}, written as {used[0]}={sorted(columns.distinct[used[0]])[0]}.",
                  required=True)
        ranges = {}
        for name in used:
            if name in columns.numeric and len(columns.distinct[name]) > 6:
                cuts = self._cuts([_number(cell, name) for cell in columns.cells[name]])
                named = [f"{name}<{cuts[0]:g}", *(f"{a:g}<={name}<{b:g}" for a, b in zip(cuts, cuts[1:])),
                         f"{name}>={cuts[-1]:g}"] if cuts else []
                if cuts and self.step(f"ranges of {name}", f"The {len(columns.distinct[name])} numbers of the column "
                                      f"{name} are divided into the {len(named)} ranges {', '.join(named)}, which hold "
                                      "about the same number of rows."):
                    ranges[name] = (cuts, named)

        def item(name, cell):
            if name in ranges and _NUMBER.match(cell):
                cuts, named = ranges[name]
                return named[sum(float(cell) >= cut for cut in cuts)]
            return f"{name}={cell}"

        return self._byRow(lambda row: [item(name, row[name]) for name in used if row[name]], unused)

    def _cuts(self, values):
        """The bounds between ranges of about the same number of values."""
        bins, values = self.options.get("bins", 3), sorted(values)
        cuts = {values[len(values) * part // bins] for part in range(1, bins)}
        return sorted(cut for cut in cuts if cut > values[0])

    def _names(self, entries):
        """Replace the characters that separate items in the format of the target."""
        pattern = re.compile({"utility": r"[\t:]", "sequence": r"[\s:]"}.get(self.target, r"\t"))
        items = {item for _, _, found in entries for item in found}
        # -1 and -2 end an itemset and a sequence
        wrong = sorted(item for item in items if pattern.search(item) or self.target == "sequence" and
                       item in ("-1", "-2"))
        if not wrong:
            return entries
        new = {item: "item" + item if item in ("-1", "-2") else pattern.sub("_", item) for item in wrong}
        if len({*new.values()} | (items - set(wrong))) < len(items):
            raise PreparationError("two items would have the same name after the replacement of characters that the "
                                   f"format does not allow, such as {wrong[0]!r}")
        self.step("names of items", f"{len(wrong)} names, such as {wrong[0]!r}, contain a character that the format "
                  f"does not allow; it is replaced, as in {new[wrong[0]]!r}.", required=True)
        return [(stamp, group, {new.get(item, item): value for item, value in found.items()})
                for stamp, group, found in entries]


def _number(cell, name):
    try:
        return float(cell)
    except ValueError:
        raise PreparationError(f"the column {name} holds {cell!r}, which is not a number") from None


def checkOptions(table, options):
    """The options of the user, checked against the table."""
    options = {name: value for name, value in (options or {}).items() if value not in (None, "")}
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        raise PreparationError(f"unknown options of the preparation: {', '.join(unknown)}; they are "
                               f"{', '.join(OPTIONS)}")
    for name, value in options.items():
        if name == "layout" and value not in LAYOUTS:
            raise PreparationError(f"the layout must be one of {', '.join(LAYOUTS)}")
        if name == "bins":
            if not str(value).isdigit() or not 2 <= int(value) <= 20:
                raise PreparationError("bins must be an integer from 2 to 20")
            options[name] = int(value)
        elif name != "layout" and value not in table.columns:
            raise PreparationError(f"the table has no column {value!r}; its columns are {', '.join(table.columns)}")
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
        What the user states instead of leaving it to the recognition: ``layout`` (long, binary, list, attributes), the
        columns ``transaction``, ``item``, ``time``, ``quantity`` and ``price``, and ``bins``, the number of ranges of a
        column of numbers.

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
