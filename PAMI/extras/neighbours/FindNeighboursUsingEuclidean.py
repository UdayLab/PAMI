"""FindNeighboursUsingEuclidean: neighbourhood file of points within a Euclidean distance.

The neighbourhoods are computed by the class :class:`FindNeighboursUsingEuclidean`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import re
from math import sqrt
from tqdm import tqdm
import time
import sys, psutil, os
import pandas as pd
import numpy as np
from PAMI.extras.neighbours._points import readPoints as _readPoints


class FindNeighboursUsingEuclidean:
    r"""Neighbourhood file of a set of points, computed with the Euclidean distance.

    Spatial (geo-referenced) pattern miners, such as the geo-referenced frequent pattern miners, need to know which items
    (points) are neighbours. The class collects the distinct points of a spatio-temporal database or of a CSV file,
    computes the Euclidean distance of every pair, and keeps, for every point, the other points that lie within a
    user-specified maximum distance (maxDist). The result is written as a neighbourhood file.

    Parameters
    ----------
    iFile : str
        Name of the input file. With ``DBtype='temp'`` (default), every line is a spatio-temporal (or geo-referenced
        transactional) transaction ``ts<sep>Point(x y)<sep>Point(x y)...``. A first field that is a plain number is the
        time stamp and is skipped, and every other field is a point whose first two numbers, signs included, are its x and y coordinates. With ``DBtype='csv'``, the
        file is read by :func:`pandas.read_csv` with ``sep``, the first two columns are the x and y coordinates and a
        point is named ``Point(x y)``.
    maxDist : int or float
        Maximum distance (maxDist): two distinct points are neighbours if their Euclidean distance is at most maxDist,
        in the unit of the coordinates.
    sep : str, default='\t'
        Separator of the fields of the input file, and of the points in
        :meth:`getNeighboringInformationAsDataFrame`.
    DBtype : str, default='temp'
        ``'csv'`` for a CSV file of coordinates; any other value reads a spatio-temporal database.

    See Also
    --------
    PAMI.extras.neighbours.FindNeighboursUsingGeodesic.FindNeighboursUsingGeodesic : Geodesic distance in kilometres.

    Notes
    -----
    For two points :math:`p = (x_1, y_1)` and :math:`q = (x_2, y_2)`, the Euclidean distance is

    .. math:: d(p, q) = \sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2},

    and the neighbourhood of :math:`p` is :math:`N(p) = \{ q \mid 0 < d(p, q) \leq maxDist \}`. All pairwise distances
    are computed at once as an :math:`n \times n` array, so the memory grows with the square of the number of points.

    In the output file every line is the point followed by its neighbours, separated by ``sep``; every point is written
    as in the input database (e.g. ``Point(1.5 2)``), so that the geo-referenced miners can match the neighbourhood
    file with the database, and points without neighbours are not written.

    Examples
    --------
    >>> from PAMI.extras.neighbours.FindNeighboursUsingEuclidean import FindNeighboursUsingEuclidean
    >>> _ = open("points.txt", "w").write(
    ...     "1\tPoint(0 0)\tPoint(3 4)\n2\tPoint(0 0)\tPoint(10 10)\tPoint(1.5 2)\n")
    >>> neighbours = FindNeighboursUsingEuclidean("points.txt", maxDist=5)
    >>> neighbours.create()
    Number of points: 4
    Number of neighbors: 6
    >>> neighbours.save("neighbourhood.txt")
    >>> print(open("neighbourhood.txt").read(), end="")
    Point(0 0)	Point(3 4)	Point(1.5 2)
    Point(3 4)	Point(0 0)	Point(1.5 2)
    Point(1.5 2)	Point(0 0)	Point(3 4)

    Negative coordinates keep their sign:

    >>> _ = open("negative.txt", "w").write("1\tPoint(-1.5 2)\tPoint(1.5 2)\n")
    >>> neighbours = FindNeighboursUsingEuclidean("negative.txt", maxDist=2)
    >>> neighbours.create()
    Number of points: 2
    Number of neighbors: 0

    From a terminal, the program writes the neighbourhood file ``oFile`` of ``iFile``:

    .. code-block:: console

       $ python -m PAMI.extras.neighbours.FindNeighboursUsingEuclidean iFile oFile maxDist [sep] [DBtype]
    """

    def __init__(self, iFile: str, maxDist: int, sep='\t', DBtype="temp") -> None:
        self.iFile = iFile
        self.maxEucledianDistance = maxDist
        self.seperator = sep
        self.result = []
        self.DBtype = DBtype
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self.coords = None
        self.within_dist = None
        self.names = []

    def create(self):
        """Read the points, compute their neighbourhoods and print the numbers of points and of neighbour pairs.

        The number of neighbours printed counts every ordered pair, i.e. twice the number of neighbouring pairs. If no point is found, ``No coordinates found.`` is printed and nothing else is computed.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        # Load coordinates
        if self.DBtype == "csv":
            df = pd.read_csv(self.iFile, sep=self.seperator, dtype=str)
            points = {}
            for x, y in zip(df.iloc[:, 0].str.strip(), df.iloc[:, 1].str.strip()):
                points.setdefault(f"Point({x} {y})", (float(x), float(y)))
        else:
            points = _readPoints(self.iFile, self.seperator, skipFirst=True)
        self.names = list(points)
        self.coords = np.array(list(points.values()), dtype=float).reshape(-1, 2)

        if self.coords.shape[0] == 0:
            print("No coordinates found.")
            self.within_dist = np.zeros((0, 0), dtype=bool)                # save() then writes an empty file
            self.result = []
            self._endTime = time.time()
            return

        # Compute Euclidean distances
        self.within_dist = np.zeros((len(self.coords),) * 2, dtype=bool)
        for start in range(0, len(self.coords), 256):                      # in blocks: the distances need 24 bytes a pair
            dists = np.linalg.norm(self.coords[start:start + 256, None, :] - self.coords[None, :, :], axis=2)
            self.within_dist[start:start + 256] = (dists <= float(self.maxEucledianDistance)) & (dists > 0)

        print(f"Number of points: {self.coords.shape[0]}")
        print(f"Number of neighbors: {self.within_dist.sum()}")

        self.result = []
        for i in range(self.coords.shape[0]):
            neighbors = self.coords[self.within_dist[i]]
            self.result.append([(self.coords[i][0], self.coords[i][1])] + [(n[0], n[1]) for n in neighbors])

        self._endTime = time.time()

    def save(self, oFile: str) -> None:
        """Write the neighbourhood file.

        Call :meth:`create` first.

        Parameters
        ----------
        oFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        if self.coords is None or self.within_dist is None:
            raise ValueError("Run create() before calling save().")

        with open(oFile, "w", encoding='utf-8') as f:
            for i in tqdm(range(self.coords.shape[0]), desc="Saving"):
                neighbor_mask = self.within_dist[i]
                if neighbor_mask.any():
                    neighbors = [self.names[j] for j in np.flatnonzero(neighbor_mask)]
                    f.write(self.seperator.join([self.names[i]] + neighbors) + "\n")

    def getNeighboringInformationAsDataFrame(self):
        """Return the neighbourhoods as a data frame.

        Returns
        -------
        pandas.DataFrame
            One row per point, including points without neighbours, and the column ``Neighbors``: the point and its
            neighbours, written as in the input, joined by ``sep``.
        """
        data = []
        for i in range(len(self.names)):
            neighbors = [self.names[j] for j in np.flatnonzero(self.within_dist[i])]
            data.append([self.seperator.join([self.names[i]] + neighbors)])

        return pd.DataFrame(data, columns=['Neighbors'])

    def getRuntime(self) -> float:
        """Return the runtime of :meth:`create`.

        Returns
        -------
        float
            Wall-clock time in seconds.
        """
        return self._endTime - self._startTime

    def getMemoryUSS(self) -> float:

        """Return the current unique set size (USS) of the process.

        Returns
        -------
        float
            Memory in bytes used only by the process.
        """
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        return self._memoryUSS

    def getMemoryRSS(self) -> float:

        """Return the current resident set size (RSS) of the process.

        Returns
        -------
        float
            Memory in bytes of the process that is held in RAM.
        """
        process = psutil.Process(os.getpid())
        self._memoryRSS = process.memory_info().rss
        return self._memoryRSS


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5, 6):
        print("Usage: python -m PAMI.extras.neighbours.FindNeighboursUsingEuclidean iFile oFile maxDist [sep] [DBtype]")
        sys.exit(1)
    obj = FindNeighboursUsingEuclidean(sys.argv[1], float(sys.argv[3]), *sys.argv[4:])
    obj.create()
    obj.save(sys.argv[2])
    print("Total ExecutionTime in seconds:", obj.getRuntime())
