"""Shared reader of the points of a spatio-temporal (or geo-referenced) database."""

import re

_NUMBER = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def parsePoint(text: str):
    """Return the coordinates ``(x, y)`` of a point such as ``Point(-1.5 2)``, or None if it has fewer than two
    numbers."""
    numbers = _NUMBER.findall(text)
    if len(numbers) < 2:
        return None
    return float(numbers[0]), float(numbers[1])


def _isNumber(field):
    try:
        float(field)
    except ValueError:
        return False
    return True


def readPoints(iFile: str, sep: str, skipFirst: bool) -> dict:
    """Return the distinct points of a database, in the order of their first occurrence.

    Parameters
    ----------
    iFile : str
        Name of the input file; every field of a line is a point such as ``Point(x y)``.
    sep : str
        Separator of the fields of a line.
    skipFirst : bool
        If True, the first field of a line is skipped if it is a time stamp, i.e., a plain number. A geo-referenced
        transactional database has none, and its first field is a point as well.

    Returns
    -------
    dict of str to tuple of (float, float)
        Maps the text of every point, as written in the database, to its coordinates.
    """
    points = {}
    with open(iFile, "r", encoding='utf-8-sig') as f:
        for line in f:
            fields = [field.strip() for field in line.rstrip().split(sep)]
            for field in fields[1:] if skipFirst and _isNumber(fields[0]) else fields:
                if field and field not in points:
                    xy = parsePoint(field)
                    if xy is not None:
                        points[field] = xy
    return points
