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


def readPoints(iFile: str, sep: str, skipFirst: bool) -> dict:
    """Return the distinct points of a database, in the order of their first occurrence.

    Parameters
    ----------
    iFile : str
        Name of the input file; every field of a line is a point such as ``Point(x y)``.
    sep : str
        Separator of the fields of a line.
    skipFirst : bool
        If True, the first field of every line (the time stamp) is skipped.

    Returns
    -------
    dict of str to tuple of (float, float)
        Maps the text of every point, as written in the database, to its coordinates.
    """
    points = {}
    with open(iFile, "r") as f:
        for line in f:
            fields = [field.strip() for field in line.rstrip().split(sep)]
            for field in fields[1:] if skipFirst else fields:
                if field and field not in points:
                    xy = parsePoint(field)
                    if xy is not None:
                        points[field] = xy
    return points
