"""Shared reader and period measures of the statistics classes of temporal databases."""

from urllib.request import urlopen

import pandas as pd
import validators

from PAMI._databaseIO import cellItems as _cellItems


def _splitLine(line: str, sep: str, uncertain: bool) -> list:
    if uncertain:
        line = line.split(':')[0]
    return [x for x in (i.strip() for i in line.split(sep)) if x]


def readTemporalDatabase(inputFile, sep: str = '\t', uncertain: bool = False):
    """Read a temporal database.

    Parameters
    ----------
    inputFile : str or pandas.DataFrame
        Name or URL of a text file whose lines are ``ts<sep>item1<sep>...`` (followed by ``:p1<sep>p2...`` if
        ``uncertain``), or a data frame with a time-stamp column ``ts`` (or ``TS``) and a column ``Transactions`` (or
        ``Patterns``) of item lists.
    sep : str, default='\\t'
        Separator of the fields of a line.
    uncertain : bool, default=False
        If True, the part of a line after ``:`` (the probabilities) is ignored.

    Returns
    -------
    tuple of (dict of int to list of str, dict of int to int)
        The items and the time stamp of every transaction, both keyed by its line number (row number of a data
        frame), starting at 1. Transactions without items are skipped.

    Raises
    ------
    ValueError
        If a data frame lacks the time-stamp column or the item column.
    """
    database, timeStamps = {}, {}
    if isinstance(inputFile, pd.DataFrame):
        columns = inputFile.columns.values.tolist()
        tsColumn = next((c for c in ('ts', 'TS') if c in columns), None)
        itemColumn = next((c for c in ('Transactions', 'Patterns') if c in columns), None)
        if tsColumn is None or itemColumn is None:
            raise ValueError("a temporal data frame needs a time-stamp column 'ts' (or 'TS') and a column "
                             "'Transactions' (or 'Patterns'); found " + str(columns))
        for k, (ts, items) in enumerate(zip(inputFile[tsColumn], inputFile[itemColumn]), start=1):
            items = _cellItems(items, sep)
            if items:
                database[k] = items
                timeStamps[k] = int(ts)
        return database, timeStamps
    if validators.url(inputFile):
        lines = (line.decode('utf-8-sig') for line in urlopen(inputFile))
        for k, line in enumerate(lines, start=1):
            temp = _splitLine(line, sep, uncertain)
            if len(temp) > 1:
                database[k] = temp[1:]
                timeStamps[k] = int(temp[0])
        return database, timeStamps
    try:
        with open(inputFile, 'r', encoding='utf-8-sig') as f:
            for k, line in enumerate(f, start=1):
                temp = _splitLine(line, sep, uncertain)
                if len(temp) > 1:
                    database[k] = temp[1:]
                    timeStamps[k] = int(temp[0])
    except FileNotFoundError as error:
        raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
    return database, timeStamps


def interArrivalPeriods(timeStamps: dict) -> list:
    """Return the differences of consecutive time stamps in increasing order, the first measured from 0."""
    periods, previous = [], 0
    for ts in sorted(timeStamps.values()):
        periods.append(ts - previous)
        previous = ts
    return periods


def itemPeriodicities(database: dict, timeStamps: dict) -> dict:
    """Return the periodicity of every item.

    The periodicity of an item that occurs at the time stamps :math:`ts_1 < \\cdots < ts_m` of a database whose last
    time stamp is :math:`ts_{max}` is :math:`\\max(ts_1, ts_2 - ts_1, \\ldots, ts_m - ts_{m-1}, ts_{max} - ts_m)`.
    """
    if not timeStamps:
        return {}
    last = max(timeStamps.values())
    occurrences = {}
    for k in sorted(database, key=lambda k: timeStamps[k]):
        for item in database[k]:
            occurrences.setdefault(item, []).append(timeStamps[k])
    periods = {}
    for item, stamps in occurrences.items():
        period, previous = 0, 0
        for ts in stamps:
            period = max(period, ts - previous)
            previous = ts
        periods[item] = max(period, last - previous)
    return periods


def timeStampCounts(timeStamps: dict) -> dict:
    """Return the number of transactions of every time stamp."""
    counts = {}
    for ts in timeStamps.values():
        counts[ts] = counts.get(ts, 0) + 1
    return counts
