"""FindNeighboursUsingGeodesic: neighbourhood file of geographic points within a geodesic distance.

The neighbourhoods are computed by the class :class:`FindNeighboursUsingGeodesic`.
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
from geopy.distance import geodesic
import time
import sys
import psutil,os,tqdm
import pandas as pd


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
        field is a point, whose characters other than digits, dots and spaces are removed (so a minus sign is lost). With any other ``DBtype``, every field of a line, including the first, is a
        point. A point ``Point(x y)`` is read as longitude ``x`` and latitude ``y``.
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
    ``Point(x y)<sep>Point(x y)<sep>...``, the point followed by its neighbours. The class requires the optional packages
    ``geopy`` and ``tqdm``. In the current version :meth:`create` raises TypeError for any non-empty input (see the bug
    list).

    Examples
    --------
    .. code-block:: python

       from PAMI.extras.neighbours.FindNeighboursUsingGeodesic import FindNeighboursUsingGeodesic

       neighbours = FindNeighboursUsingGeodesic("spatioTemporal.txt", maxDist=10.0)
       neighbours.create()
       neighbours.save("neighbourhood.txt")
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
        coordinates = []
        with open(self.iFile, "r") as f:
            if self.DBtype == "temp":
                for line in f:
                    l = line.rstrip().split(self.seperator)
                    for i in l[1:]:
                        i = re.sub(r'[^0-9. ]', '', i)
                        if i not in coordinates:
                            coordinates.append(i.rstrip().split(' '))
            else:
                for line in f:
                    l = line.rstrip().split(self.seperator)
                    for i in l:
                        i = re.sub(r'[^0-9. ]', '', i)
                        if i not in coordinates:
                            coordinates.append(i.rstrip().split(' '))
        for i in tqdm.tqdm(range(len(coordinates))):
            for j in range(len(coordinates - i - 1)):
                    j = j + i + 1
                    firstCoordinate = coordinates[i]
                    secondCoordinate = coordinates[j]
                    long1 = float(firstCoordinate[0])
                    lat1 = float(firstCoordinate[1])
                    long2 = float(secondCoordinate[0])
                    lat2 = float(secondCoordinate[1])

                    dist = geodesic((lat1, long1), (lat2, long2)).kilometers

                    if dist <= float(self.maxGeodesicDistance):
                        self.result[tuple(firstCoordinate)] = self.result.get(tuple(firstCoordinate), [])
                        self.result[tuple(firstCoordinate)].append(secondCoordinate)
                        self.result[tuple(secondCoordinate)] = self.result.get(tuple(secondCoordinate), [])
                        self.result[tuple(secondCoordinate)].append(firstCoordinate)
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
        """
        with open(oFile, "w+") as f:
            for i in self.result:
                string = "Point(" + i[0] + " " + i[1] + ")" + self.seperator
                f.write(string)
                for j in self.result[i]:
                    string = "Point(" + j[0] + " " + j[1] + ")" + self.seperator
                    f.write(string)
                f.write("\n")

    def getNeighboringInformation(self):
        """Return the points that have neighbours as a data frame.

        Returns
        -------
        pandas.DataFrame
            Column ``Neighbors``; one row per point with neighbours, holding the coordinates of the point joined by tabs.
        """
        df = pd.DataFrame(['\t'.join(map(str, line)) for line in self.result], columns=['Neighbors'])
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
    obj = FindNeighboursUsingGeodesic(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
