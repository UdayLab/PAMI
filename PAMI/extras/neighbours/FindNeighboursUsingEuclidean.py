"""FindNeighboursUsingEuclidean: neighbourhood file of points within a Euclidean distance.

The neighbourhoods are computed by the class :class:`FindNeighboursUsingEuclidean`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU General Public License for more details.

     You should have received a copy of the GNU General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import re
from math import sqrt
from tqdm import tqdm
import time
import sys, psutil, os
import pandas as pd
import numpy as np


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
        transactional) transaction ``ts<sep>Point(x y)<sep>Point(x y)...``: the first field is skipped and every other
        field is a point, whose characters other than digits, dots and spaces are removed (so a minus sign is lost). With ``DBtype='csv'``, the file is read by :func:`pandas.read_csv` with
        ``sep`` and the first two columns are the x and y coordinates.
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

    In the output file every line is ``Point(x, y)<TAB>Point(x, y)...``, the point followed by its neighbours, and
    points without neighbours are not written. The first point keeps its float coordinates, whereas the neighbours
    (and all points in :meth:`getNeighboringInformationAsDataFrame`) are truncated to int.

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
    Point(0.0, 0.0)	Point(3, 4)	Point(1, 2)
    Point(3.0, 4.0)	Point(0, 0)	Point(1, 2)
    Point(1.5, 2.0)	Point(0, 0)	Point(3, 4)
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
            df = pd.read_csv(self.iFile, sep=self.seperator)
            self.coords = df.iloc[:, [0, 1]].astype(float).values
        else:
            coords = []
            seen = set()
            with open(self.iFile, "r") as f:
                for line in f:
                    parts = line.rstrip().split(self.seperator)
                    for part in parts[1:]:
                        cleaned = re.sub(r'[^0-9. ]', '', part).strip()
                        if cleaned and cleaned not in seen:
                            seen.add(cleaned)
                            try:
                                x, y = map(float, cleaned.split())
                                coords.append([x, y])
                            except ValueError:
                                continue
            self.coords = np.array(coords)

        if self.coords.shape[0] == 0:
            print("No coordinates found.")
            return

        # Compute Euclidean distances
        dists = np.linalg.norm(self.coords[:, None, :] - self.coords[None, :, :], axis=2)
        self.within_dist = (dists <= self.maxEucledianDistance) & (dists > 0)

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

        with open(oFile, "w") as f:
            for i in tqdm(range(self.coords.shape[0]), desc="Saving"):
                point = self.coords[i]
                neighbor_mask = self.within_dist[i]
                if neighbor_mask.any():
                    line = f"Point({point[0]}, {point[1]})"
                    neighbors = self.coords[neighbor_mask]
                    for neighbor in neighbors:
                        line += f"\tPoint({int(neighbor[0])}, {int(neighbor[1])})"
                    f.write(line + "\n")

    def getNeighboringInformationAsDataFrame(self):
        """Return the neighbourhoods as a data frame.

        Returns
        -------
        pandas.DataFrame
            One row per point, including points without neighbours, and the column ``Neighbors``: the point and its neighbours as ``Point(x, y)`` strings with int coordinates, joined by ``sep``.
        """
        data = []
        for line in self.result:
            formatted = self.seperator.join([f"Point({int(x)}, {int(y)})" for x, y in line])
            data.append([formatted])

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
    obj = FindNeighboursUsingEuclidean(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
