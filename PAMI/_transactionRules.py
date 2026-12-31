"""The two rules that every miner applies to its database before it mines.

1. A transaction without items is not a transaction. Such lines are allowed, since they keep the lines of a file in step
   with time stamps and other data about the transactions, but they are skipped, they do not count in the size of the
   database, and an :class:`EmptyTransactionWarning` says so. A line that holds only a time stamp is one of them.
2. An item occurs at most once in a transaction; otherwise a :class:`RepeatedItemError` shows the lines. Sequences,
   in which an item may occur again, and graphs are exempt.

The check runs at the start of ``mine()`` (:mod:`PAMI._miningTimeout`). A database without empty transactions is mined as
it is. From any other, the miner is given a temporary copy without them.
"""

import contextlib
import os
import sys
import tempfile
import warnings

import pandas as pd

from PAMI import _databaseIO as _dbIO

_SHOWN_LINES = 5
_SHOWN_CHARACTERS = 500

# How the items of a line are found: 'items' (the whole line), 'sections' (items:values, or item(value)), 'timed'
# (times:items:values, with one time for the line or one for every item), 'binary' (a 0/1 matrix below a line of names),
# 'sequence' (only rule 1), 'strings' (a table with a header, only rule 1). In a family of TEMPORAL, the first field of the items is the time stamp.
_LAYOUTS = {
    "frequentPattern": "items", "correlatedPattern": "items", "relativeFrequentPattern": "items",
    "multipleMinimumSupportBasedFrequentPattern": "items", "faultTolerantFrequentPattern": "items",
    "uncertainFaultTolerantFrequentPattern": "items", "coveragePattern": "items", "weightedFrequentPattern": "items",
    "periodicFrequentPattern": "items", "partialPeriodicPattern": "items",
    "partialPeriodicPatternInMultipleTimeSeries": "items", "partialPeriodicFrequentPattern": "items",
    "localPeriodicPattern": "items", "recurringPattern": "items", "stablePeriodicFrequentPattern": "items",
    "periodicCorrelatedPattern": "items", "weightedFrequentRegularPattern": "items",
    "georeferencedFrequentPattern": "items", "geoReferencedPeriodicFrequentPattern": "items",
    "georeferencedPartialPeriodicPattern": "items", "weightedFrequentNeighbourhoodPattern": "sections",
    "highUtilityPattern": "sections", "highUtilityFrequentPattern": "sections", "highUtilitySpatialPattern": "sections",
    "highUtilityGeoreferencedFrequentPattern": "sections", "relativeHighUtilityPattern": "sections",
    "highUtilityPatternsInStreams": "sections", "fuzzyFrequentPattern": "sections", "fuzzyCorrelatedPattern": "sections",
    "fuzzyPeriodicFrequentPattern": "sections", "fuzzyPartialPeriodicPatterns": "timed",
    "fuzzyPartialPeriodicFrequentPattern": "sections", "fuzzyGeoreferencedFrequentPattern": "sections",
    "fuzzyGeoreferencedPeriodicFrequentPattern": "sections", "uncertainFrequentPattern": "sections",
    "uncertainPeriodicFrequentPattern": "sections", "uncertainGeoreferencedFrequentPattern": "sections",
    "weightedUncertainFrequentPattern": "sections", "sequentialPattern": "sequence",
    "multipleMinimumSupportBasedSequentialPattern": "sequence", "georeferencedFrequentSequencePattern": "sequence",
    "sequentialSpatialPattern": "sequence", "contiguousFrequentPattern": "strings",
}
TEMPORAL = frozenset({
    "periodicFrequentPattern", "partialPeriodicPattern", "partialPeriodicPatternInMultipleTimeSeries",
    "partialPeriodicFrequentPattern", "localPeriodicPattern", "recurringPattern", "stablePeriodicFrequentPattern",
    "periodicCorrelatedPattern", "weightedFrequentRegularPattern", "geoReferencedPeriodicFrequentPattern",
    "georeferencedPartialPeriodicPattern", "fuzzyPeriodicFrequentPattern", "fuzzyPartialPeriodicFrequentPattern",
    "fuzzyGeoreferencedPeriodicFrequentPattern", "uncertainPeriodicFrequentPattern",
})


# they also read a parquet file of bit vectors that PAMI has written from a database; the rules do not apply to it
_BIT_VECTOR_MINERS = frozenset({"gdscuGPPMiner", "cpucuGPPMiner"})


# a miner on Spark outside the packages pyspark, and the extensions of the text files that Spark reads
_SPARK_MINERS = frozenset({"parallelPFPGrowth"})
_TEXT_EXTENSIONS = frozenset({"", ".csv", ".tsv", ".txt", ".dat", ".tab"})


class EmptyTransactionWarning(UserWarning):
    """The database has transactions without items, which are not part of it."""


class RepeatedItemError(ValueError):
    """A transaction lists an item more than once.

    Attributes
    ----------
    lines : list of tuple
        ``(number, line)`` of the first such lines; in a data frame, the number of the row, starting at 1.
    """

    def __init__(self, message, lines=()):
        super().__init__(message)
        self.lines = list(lines)


def _moduleOf(cls):
    """The module of a class; in ``python -m PAMI...`` the module of the miner is called ``__main__``."""
    spec = getattr(sys.modules.get("__main__"), "__spec__", None) if cls.__module__ == "__main__" else None
    return spec.name if spec is not None else cls.__module__


def layoutOf(miner):
    """``(layout, temporal)`` of the database of a miner; the layout is None if the rules do not apply to it."""
    if type(miner).__name__ in _BIT_VECTOR_MINERS and "_iFile" in miner.__dict__ and miner._isBitVectorFile():
        return None, False
    for cls in type(miner).__mro__:
        parts = _moduleOf(cls).split(".")
        if parts[0] == "PAMI" and len(parts) > 2 and parts[1] in _LAYOUTS:
            layout = _LAYOUTS[parts[1]]
            if parts[1:3] == ["frequentPattern", "binary"]:
                layout = "binary"
            elif cls.__name__ == "FuzzyCMine":
                layout = "sections"
            return layout, parts[1] in TEMPORAL
    return None, False


def _usesSpark(miner):
    return any(".pyspark." in _moduleOf(cls) or cls.__name__ in _SPARK_MINERS for cls in type(miner).__mro__)


def _fields(text, sep):
    return [field for field in map(str.strip, text.split(sep)) if field]


def _itemsOfLine(line, sep, layout, temporal):
    """The items of a line as the miners read them."""
    if layout == "items":
        items = _fields(line, sep)
    elif layout == "sections":
        head, colon, _ = line.partition(":")
        items = _fields(head, sep)
        if not colon:
            items = [item.rpartition("(")[0] or item if item.endswith(")") else item for item in items]
    elif layout == "timed":
        sections = line.split(":")
        items = _fields(sections[0], sep)
        if len(sections) > 1:
            labels = _fields(sections[1], sep)
            return list(zip(items * len(labels) if len(items) == 1 else items, labels))
        if len(items) == 1:                                      # only a time stamp
            return []
    elif layout == "binary":
        return [k for k, value in enumerate(_fields(line, sep)) if value not in ("0", "0.0", "False")]
    else:
        return _fields(line, sep)
    return items[1:] if temporal else items


def checkRepeated(path, sep, family, binary=False, fuzzy=False):
    """Raise the :class:`RepeatedItemError` that a miner of the family would raise for a file, before a run.

    ``fuzzy`` says that the lines hold membership values, although the other miners of the family read plain items."""
    layout = "binary" if binary else _LAYOUTS["fuzzyFrequentPattern"] if fuzzy else _LAYOUTS.get(family)
    if layout is not None:
        findings = _Findings(family, f"the file {str(path)!r}", "line")
        with _dbIO.openDatabase(str(path), sep) as lines:
            _checkLines(lines, sep, layout, family in TEMPORAL, findings)
        findings.empty = 0
        findings.report()


class _Findings:
    """What the check has found in a database."""

    def __init__(self, algorithm, source, unit):
        self.algorithm, self.source, self.unit = algorithm, source, unit
        self.empty, self.firstEmpty, self.repeated, self.lines = 0, None, 0, []
        self.read = False                                        # whether the whole file could be read

    def isEmpty(self, number):
        self.empty += 1
        self.firstEmpty = self.firstEmpty or number

    def repeats(self, number, line, items):
        self.repeated += 1
        if len(self.lines) < _SHOWN_LINES:
            twice = [item for item in dict.fromkeys(items) if items.count(item) > 1]
            self.lines.append((number, line, twice))

    def report(self):
        """Raise the error of rule 2, or give the warning of rule 1."""
        if self.repeated:
            shown = []
            for number, line, items in self.lines:
                names = ", ".join("(%s)" % ", ".join(item) if isinstance(item, tuple) else repr(item) for item in items[:5])
                text = line if len(line) <= _SHOWN_CHARACTERS else line[:_SHOWN_CHARACTERS] + "..."
                shown.append(f"  {self.unit} {number}, item {names}: {text}")
            more = f"\n  and {self.repeated - len(shown)} more {self.unit}s" if self.repeated > len(shown) else ""
            raise RepeatedItemError(
                f"{self.algorithm}: an item must not occur more than once in a transaction, but {self.source} has "
                f"{self.repeated} {self.unit}{'s' * (self.repeated > 1)} with a repeated item:\n" + "\n".join(shown) + more,
                [(number, line) for number, line, _ in self.lines])
        if self.empty:
            plural = "s" * (self.empty > 1)
            warnings.warn(
                f"{self.algorithm}: {self.source} contains {self.empty} empty transaction{plural}, the first in "
                f"{self.unit} {self.firstEmpty}. A transaction without items is not part of the database and does not "
                "count in its size. To count it, fill it with an imaginary item that does not occur in the database, "
                "and remove the patterns with this item from the result.", EmptyTransactionWarning, stacklevel=2)


def _checkLines(lines, sep, layout, temporal, findings, keep=None):
    """Check the lines of a database; ``keep`` is called with every line that is not empty."""
    header = layout in ("binary", "strings")
    rule2 = layout not in ("sequence", "strings", "binary")
    for number, line in enumerate(lines, start=1):
        if header and line.strip():
            header = False
            if keep:
                keep(line)
            continue
        items = _itemsOfLine(line, sep, layout, temporal)
        if not items:
            findings.isEmpty(number)
            continue
        if rule2 and len(set(items)) < len(items):
            findings.repeats(number, line.rstrip("\r\n"), items)
        if keep:
            keep(line)


def _lines(path, sep):
    """The lines of a file on this computer, whatever its format."""
    return _dbIO.openDatabase(path, sep)


def _temporaryFile():
    handle, name = tempfile.mkstemp(prefix="pami-", suffix=".csv")
    os.close(handle)
    return name


def _checkedFrame(frame, sep, layout, temporal, findings):
    """The frame without the rows that hold no item, or the frame itself if there is none."""
    if frame.empty or layout == "strings":
        return frame
    names = {str(name).lower(): name for name in reversed(frame.columns)}
    column = names.get("transactions", names.get("patterns"))
    if layout == "binary" and column is None:
        rows = [[k for k, value in enumerate(row) if value not in (0, "0", "0.0") and value == value and value is not None]
                for row in frame.itertuples(index=False, name=None)]
    elif column is None and len(frame.columns) > 1:              # one item in every cell
        rows = [[str(value).strip() for value in row if value is not None and value == value and str(value).strip()]
                for row in frame.itertuples(index=False, name=None)]
        rows = [row[1:] for row in rows] if temporal else rows
    else:
        whole = len(frame.columns) == 1                          # the only column holds whole lines
        cells = frame[frame.columns[0] if whole else column].tolist()
        rows = []
        for cell in cells:
            if isinstance(cell, str):
                rows.append(_itemsOfLine(cell, sep, layout if whole else "items", temporal and whole))
            elif _dbIO._isListLike(cell):
                items = [str(item).strip() for item in cell if item is not None and str(item).strip()]
                rows.append(items[1:] if temporal and whole else items)
            else:
                rows.append([] if cell is None or cell != cell else [str(cell)])
    for number, row in enumerate(rows, start=1):
        if not row:
            findings.isEmpty(number)
        elif layout not in ("sequence", "binary") and len(set(row)) < len(row):
            findings.repeats(number, sep.join(":".join(i) if isinstance(i, tuple) else i for i in row), row)
    if findings.empty:
        return frame[[bool(row) for row in rows]].reset_index(drop=True)
    return frame


@contextlib.contextmanager
def checkedDatabase(source, sep, layout, temporal, algorithm):
    """Apply the two rules to a database and yield the one to mine: ``source`` itself, or a copy without the empty
    transactions, which is deleted at the end.

    A source that cannot be read here, such as a file that does not exist or that lies in the file system of a Spark
    cluster, is yielded as it is, and the miner reports the problem.
    """
    if isinstance(source, pd.DataFrame):
        findings = _Findings(algorithm, "the data frame", "row")
        checked = _checkedFrame(source, sep, layout, temporal, findings)
        findings.report()
        yield checked
        return
    if not isinstance(source, str) or not sep:
        yield source
        return
    remote = not os.path.isfile(source) and _dbIO._validators.url(source) is True
    if not remote and not os.path.isfile(source):
        yield source
        return
    findings = _Findings(algorithm, f"the file {source!r}", "line")
    copy = None
    try:
        if remote:                                               # one download serves the check and the miner
            copy = _temporaryFile()
            try:
                with open(copy, "w", encoding="utf-8", newline="") as file:
                    for line in _dbIO.openUrl(source, sep):
                        file.write(line.decode("utf-8") if isinstance(line, bytes) else line)
            except Exception:                                    # such as a pickle file, which only Spark miners read
                os.unlink(copy)
                copy = None
        path = copy or source
        with contextlib.suppress(Exception):                     # also a URL without a copy; the miner reads it again and explains the problem
            with _lines(path, sep) as lines:
                _checkLines(lines, sep, layout, temporal, findings)
            findings.read = True
        if findings.read and findings.empty and not findings.repeated:
            clean = _temporaryFile()
            try:
                with _lines(path, sep) as lines, open(clean, "w", encoding="utf-8") as file:
                    _checkLines(lines, sep, layout, temporal, _Findings(algorithm, "", "line"), file.write)
            except BaseException:
                os.unlink(clean)
                raise
            if copy:
                os.unlink(copy)
            path = copy = clean
        if findings.read:
            findings.report()
        yield path
    finally:
        if copy and os.path.exists(copy):
            os.unlink(copy)


def checkOnly(source, sep, layout, temporal, algorithm):
    """Apply the rules for a miner that runs on Spark. It skips the empty transactions itself, since the computers of a
    cluster cannot read a temporary copy. The check covers text files and tables with a column ``Transactions``; the other
    inputs, such as a table with one row per item, hold an item of a transaction once or are read as sets."""
    if isinstance(source, str):
        extension = os.path.splitext(source.split("?")[0])[1].lower()
        reader = {".parquet": pd.read_parquet, ".feather": pd.read_feather}.get(extension)
        if reader and os.path.isfile(source):
            with contextlib.suppress(Exception):                 # another layout; the miner reads it
                source = reader(source, columns=["Transactions"])
        elif extension in _TEXT_EXTENSIONS:
            with checkedDatabase(source, sep, layout, temporal, algorithm):
                return
    if isinstance(source, pd.DataFrame) and "Transactions" in source.columns:
        findings = _Findings(algorithm, "the table", "row")
        _checkedFrame(source[["Transactions"]].rename(columns=str), sep, "items", False, findings)
        findings.report()


@contextlib.contextmanager
def applied(miner):
    """Give a miner the checked database for one run of ``mine()``."""
    source = miner.__dict__.get("_databaseInput")
    layout, temporal = layoutOf(miner)
    if source is None or layout is None:
        yield
        return
    sep = miner.__dict__.get("_databaseSep", "\t")
    if _usesSpark(miner):
        checkOnly(source, sep, layout, temporal, type(miner).__name__)
        yield
        return
    with checkedDatabase(source, sep, layout, temporal, type(miner).__name__) as checked:
        names = []
        if checked is not source:
            names = [name for name, value in miner.__dict__.items() if name != "_databaseInput" and
                     (value is source or (isinstance(source, str) and isinstance(value, str) and value == source))]
        for name in names:
            object.__setattr__(miner, name, checked)
        try:
            yield
        finally:
            for name in names:
                if miner.__dict__.get(name) is checked:
                    object.__setattr__(miner, name, source)
