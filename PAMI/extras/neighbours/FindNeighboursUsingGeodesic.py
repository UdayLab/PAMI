"""FindNeighboursUsingGeodesic: neighbourhood file of geographic points within a geodesic distance.

The neighbourhoods are computed by the class :class:`FindNeighboursUsingGeodesic`.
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
from geopy.distance import geodesic
import time
import sys
import psutil,os,tqdm
import numpy as np
import pandas as pd
from PAMI.extras.neighbours._points import readPoints as _readPoints


class FindNeighboursUsingGeodesic:
    r"""Neighbourhood file of a set of geographic points, computed with the geodesic distance.

    For points given by longitude and latitude, the Euclidean distance of the coordinates is not a distance on the Earth.
    The class collects the points of a spatio-temporal database and keeps, for every point, the other points whose
    geodesic distance on the WGS-84 ellipsoid is at most a user-specified maximum distance (maxDist) in kilometres.

    Parameters
    ----------
    iFile : str
        Name of the input file. With ``DBtype='temp'`` (default), every line is a spatio-temporal (or geo-referenced
        transactional) transaction ``ts<sep>Point(x y)<sep>Point(x y)...``: the first field is skipped and every other
        field is a point whose first two numbers, signs included, are its coordinates. With any other ``DBtype``,
        every field of a line, including the first, is a point. A point ``Point(x y)`` is read as longitude ``x`` and
        latitude ``y``; duplicate points are read once.
    maxDist : float
        Maximum distance (maxDist) in kilometres.
    sep : str, default='\t'
        Separator of the fields of the input file and of the points of the output file.
    DBtype : str, default='temp'
        ``'temp'`` skips the first field (timestamp) of every line.

    See Also
    --------
    PAMI.extras.neighbours.FindNeighboursUsingEuclidean.FindNeighboursUsingEuclidean : Euclidean distance.

    Notes
    -----
    The distance is :func:`geopy.distance.geodesic` between (latitude, longitude) pairs, i.e. the shortest path on the
    WGS-84 ellipsoid (Karney's algorithm), and the neighbourhood of :math:`p` is
    :math:`N(p) = \{ q \neq p \mid d_{geo}(p, q) \leq maxDist \}`. In the output file every line is
    ``Point(x y)<sep>Point(x y)<sep>...``, the point followed by its neighbours, every point written as in the input
    database. The class requires the package ``geopy``.

    Examples
    --------
    >>> from PAMI.extras.neighbours.FindNeighboursUsingGeodesic import FindNeighboursUsingGeodesic
    >>> _ = open("geoPoints.txt", "w").write(
    ...     "1\tPoint(139.70 35.60)\tPoint(139.75 35.62)\n2\tPoint(-0.12 51.50)\tPoint(139.70 35.60)\n")
    >>> neighbours = FindNeighboursUsingGeodesic("geoPoints.txt", maxDist=10.0)
    >>> neighbours.create()
    >>> neighbours.save("geoNeighbourhood.txt")
    >>> print(open("geoNeighbourhood.txt").read(), end="")
    Point(139.70 35.60)	Point(139.75 35.62)
    Point(139.75 35.62)	Point(139.70 35.60)

    From a terminal, the program writes the neighbourhood file ``oFile`` of ``iFile``:

    .. code-block:: console

       $ python -m PAMI.extras.neighbours.FindNeighboursUsingGeodesic iFile oFile maxDist [sep] [DBtype]
    """

    def __init__(self, iFile: str, maxDist: float, sep='\t',DBtype="temp"):
        self.iFile = iFile
        self.maxGeodesicDistance = maxDist
        self.seperator = sep
        self.result = {}
        self.DBtype = DBtype
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()



    def create(self) -> None:
        """Read the points and compute their neighbourhoods.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        self.result = {}
        points = _readPoints(self.iFile, self.seperator, skipFirst=self.DBtype == "temp")
        names = list(points)
        maxDist = float(self.maxGeodesicDistance)
        lon, lat = np.radians(np.array(list(points.values()), dtype=float).reshape(-1, 2)).T
        for i in tqdm.tqdm(range(len(names))):
            long1, lat1 = points[names[i]]
            # The great-circle distance differs from the geodesic by less than 0.6 %, so farther points need no geodesic.
            h = (np.sin((lat[i + 1:] - lat[i]) / 2) ** 2
                 + np.cos(lat[i]) * np.cos(lat[i + 1:]) * np.sin((lon[i + 1:] - lon[i]) / 2) ** 2)
            sphere = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
            for j in (i + 1 + np.flatnonzero(sphere * 0.99 <= maxDist)).tolist():
                long2, lat2 = points[names[j]]
                dist = geodesic((lat1, long1), (lat2, long2)).kilometers
                if dist <= maxDist:
                    self.result.setdefault(names[i], []).append(names[j])
                    self.result.setdefault(names[j], []).append(names[i])
        self._endTime = time.time()

    def save(self, oFile: str) -> None:
        """Write the neighbourhood file.

        Parameters
        ----------
        oFile : str
            Name of the output file.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If :meth:`create` has not been called.
        """
        if not self._endTime:
            raise ValueError("Run create() before calling save().")

        with open(oFile, "w", encoding='utf-8') as f:
            for point, neighbours in self.result.items():
                f.write(self.seperator.join([point] + neighbours) + "\n")

    def getNeighboringInformation(self):
        """Return the neighbourhoods of the points that have neighbours as a data frame.

        Returns
        -------
        pandas.DataFrame
            Column ``Neighbors``; one row per point with neighbours, holding the point and its neighbours, written as in
            the input, joined by ``sep``.
        """
        df = pd.DataFrame([self.seperator.join([point] + neighbours) for point, neighbours in self.result.items()],
                          columns=['Neighbors'])
        return df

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
        print("Usage: python -m PAMI.extras.neighbours.FindNeighboursUsingGeodesic iFile oFile maxDist [sep] [DBtype]")
        sys.exit(1)
    obj = FindNeighboursUsingGeodesic(sys.argv[1], float(sys.argv[3]), *sys.argv[4:])
    obj.create()
    obj.save(sys.argv[2])
    print("Total ExecutionTime in seconds:", obj.getRuntime())
