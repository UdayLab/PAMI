"""plotPointOnMap_dump: earlier version of :mod:`PAMI.extras.plotPointOnMap`, whose points are longitude first.

The map is drawn by the class :class:`plotPointOnMap`.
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

import sys
import folium
import pandas as pd
from typing import Dict, List
from PAMI.extras.plotPointOnMap import _drawPoints
from PAMI.extras.neighbours._points import parsePoint as _parsePoint

class plotPointOnMap:
    r"""Map of the spatial points of the longest patterns, drawn with folium.

    The class works as :class:`PAMI.extras.plotPointOnMap.plotPointOnMap`, but every item is read as
    ``Point(<longitude> <latitude>)``.

    Parameters
    ----------
    inputPatterns : str, dict or pandas.DataFrame
        Patterns: the name of a pattern file in which every line is ``<items>:<support>``; a dictionary whose keys are
        the patterns; or a data frame with a ``Patterns`` column.
    k : int, default=10
        Number of patterns shown; the colours are reused when there are more patterns than colours.
    sep : str, default='\t'
        Separator of the items of a pattern.

    Examples
    --------
    >>> from PAMI.extras.plotPointOnMap_dump import plotPointOnMap
    >>> mapper = plotPointOnMap({"Point(139.7 35.6)\tPoint(-0.1 51.5)": 3}, k=5)
    >>> mapper.convertPOINT(mapper.findTopKPatterns())
       patternId  latitude  longitude
    0          1      35.6      139.7
    1          1      51.5       -0.1
    >>> mapper.plotPointInMap().save("map.html")  # doctest: +SKIP
    """
    def __init__(self, inputPatterns: str, k: int=10, sep: str='\t'):
        self.inputPatterns = inputPatterns
        self.k = k
        self.sep = sep

    def findTopKPatterns(self) -> List[List[str]]: 
        Database = []
        if isinstance(self.inputPatterns, pd.DataFrame):
            patterns = []
            i = self.inputPatterns.columns.values.tolist()
            if 'Patterns' in i:
                patterns = self.inputPatterns['Patterns'].tolist()
            for pattern in patterns:
                if isinstance(pattern, str):
                    pattern = [item for item in pattern.strip().split(self.sep)]
                Database.append(pattern)
        elif isinstance(self.inputPatterns, dict):
            for pattern in self.inputPatterns:
                if isinstance(pattern, str):
                    pattern = [item for item in pattern.strip().split(self.sep)]
                Database.append(pattern)

        elif isinstance(self.inputPatterns, str):
            with open(self.inputPatterns, 'r', encoding='utf-8-sig') as f:
                for line in f:
                    pattern = [s for s in line.strip().split(':')][0]
                    pattern = [item for item in pattern.strip().split(self.sep) if item.strip()]
                    if pattern:
                        Database.append(pattern)

        patterns = sorted(Database, key=lambda x: len(x), reverse=True)
        # return {patternId: patterns[patternId - 1] for patternId in range(1, int(self.k) + 1)}
        return patterns[:self.k]

    def convertPOINT(self, patterns: List[List[str]]) -> pd.DataFrame:
        """Return one row per point with the columns ``patternId``, ``latitude`` and ``longitude`` (floats).

        In contrast to :class:`PAMI.extras.plotPointOnMap.plotPointOnMap`, an item is read as
        ``Point(<longitude> <latitude>)``.
        """
        rows = []
        for patternId, pattern in enumerate(patterns, start=1):
            for item in pattern:
                point = _parsePoint(item)
                if point is not None:
                    rows.append([patternId, point[1], point[0]])
        return pd.DataFrame(rows, columns=['patternId', 'latitude', 'longitude'])



    def plotPointInMap(self) -> folium.Map:
        """Draw the points of the ``k`` longest patterns on a folium map.

        The map opens at the area of the points; without points it shows Japan. A click on a point shows its pattern
        and coordinates.

        Returns
        -------
        folium.Map
            The map, which a notebook displays and ``folium.Map.save`` writes to HTML.
        """
        return _drawPoints(self.convertPOINT(self.findTopKPatterns()))


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4, 5):
        print("Usage: python -m PAMI.extras.plotPointOnMap_dump patternFile outputHTML [k] [sep]")
        sys.exit(1)
    obj = plotPointOnMap(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 10,
                         sys.argv[4] if len(sys.argv) > 4 else '\t')
    obj.plotPointInMap().save(sys.argv[2])
