"""plotPointOnMap: map of the spatial points of the longest patterns, drawn with folium.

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

import folium
import pandas as pd
import re
import sys
from typing import List, Tuple
from PAMI.extras.graph._style import PALETTE
from PAMI.extras.neighbours._points import parsePoint as _parsePoint


def _drawPoints(points: pd.DataFrame) -> folium.Map:
    """Return a map with a circle for every row (patternId, latitude, longitude); a pattern has one colour."""
    mmap = folium.Map(location=[35.39, 139.44], zoom_start=4)
    for patternId, latitude, longitude in zip(points['patternId'], points['latitude'], points['longitude']):
        folium.CircleMarker(
            location=[latitude, longitude], radius=6, weight=1.5, color='white', fill=True, fill_opacity=0.9,
            fill_color=PALETTE[(int(patternId) - 1) % len(PALETTE)], tooltip=f'Pattern {int(patternId)}',
            popup=folium.Popup(f'Pattern {int(patternId)}<br>latitude {latitude}<br>longitude {longitude}', max_width=250),
        ).add_to(mmap)
    if len(points):
        mmap.fit_bounds([[float(points['latitude'].min()), float(points['longitude'].min())],
                         [float(points['latitude'].max()), float(points['longitude'].max())]], max_zoom=10)
    return mmap


class plotPointOnMap:
    r"""Map of the spatial points of the longest patterns, drawn with folium.

    The class selects the ``k`` patterns with the most items from the output of a miner of geo-referenced (spatial)
    patterns, whose items are points, and draws every point as a circle on a folium map; the points of one
    pattern have one colour.

    Parameters
    ----------
    inputPatterns : str, dict or pandas.DataFrame
        Patterns: the name of a pattern file in which every line is ``<items>:<support>`` with the items separated by
        ``sep``; a dictionary whose keys are the patterns (strings of items separated by ``sep``, or lists of items);
        or a data frame with a ``Patterns`` column (see Notes). Every item is a point ``Point(<latitude> <longitude>)``.
    k : int, default=10
        Number of patterns shown; the seven colours are reused from the eighth pattern on.
    sep : str, default='\t'
        Separator of the items of a pattern.

    See Also
    --------
    PAMI.extras.graph.visualizePatterns.visualizePatterns : The same map with plotly.
    PAMI.extras.scatterPlotSpatialPoints.scatterPlotSpatialPoints : Scatter plot of points.

    Notes
    -----
    The program requires the package folium. The coordinates of a point are its first two numbers, signs included.

    Examples
    --------
    >>> from PAMI.extras.plotPointOnMap import plotPointOnMap
    >>> _ = open("spatialPatterns.txt", "w").write("Point(35.6 139.7)\tPoint(-33.9 151.2):3\nPoint(51.5 -0.1):5\n")
    >>> mapper = plotPointOnMap("spatialPatterns.txt", k=5)
    >>> mapper.findTopKPatterns()
    [['Point(35.6 139.7)', 'Point(-33.9 151.2)'], ['Point(51.5 -0.1)']]
    >>> mapper.convertPOINT(mapper.findTopKPatterns())
       patternId  latitude  longitude
    0          1      35.6      139.7
    1          1     -33.9      151.2
    2          2      51.5       -0.1
    >>> mapper.plotPointInMap()  # doctest: +SKIP

    From a terminal, the program writes the map as an HTML file:

    .. code-block:: console

       $ python -m PAMI.extras.plotPointOnMap patternFile outputHTML [k] [sep]
    """

    def __init__(self, inputPatterns: str, k: int=10, sep: str='\t') ->None:
        self.inputPatterns = inputPatterns
        self.k = k
        self.sep = sep

    def findTopKPatterns(self) -> List[List[str]]:
        """Return the ``k`` patterns with the most items.

        Returns
        -------
        list of list of str
            The patterns, each a list of items, in decreasing order of length.
        """
        Database = []
        if isinstance(self.inputPatterns, pd.DataFrame):
            patterns = []
            i = self.inputPatterns.columns.values.tolist()
            if 'Patterns' in i:
                patterns = self.inputPatterns['Patterns'].tolist()
            for pattern in patterns:
                if isinstance(pattern, str):
                    pattern = [item for item in pattern.strip().split(self.sep) if item.strip()]
                Database.append(pattern)
        elif isinstance(self.inputPatterns, dict):
            for pattern in self.inputPatterns:
                if isinstance(pattern, str):
                    pattern = [item for item in pattern.strip().split(self.sep) if item.strip()]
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
        """Convert the points of patterns into a table of coordinates.

        Parameters
        ----------
        patterns : list of list of str
            Patterns whose items are points ``Point(<latitude> <longitude>)``.

        Returns
        -------
        pandas.DataFrame
            One row per point with the columns ``patternId`` (1 for the first pattern), ``latitude`` and ``longitude``;
            the coordinates are floats and keep their signs.
        """
        rows = []
        for patternId, pattern in enumerate(patterns, start=1):
            for item in pattern:
                point = _parsePoint(item)
                if point is not None:
                    rows.append([patternId, point[0], point[1]])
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
        print("Usage: python -m PAMI.extras.plotPointOnMap patternFile outputHTML [k] [sep]")
        sys.exit(1)
    obj = plotPointOnMap(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 10,
                         sys.argv[4] if len(sys.argv) > 4 else '\t')
    obj.plotPointInMap().save(sys.argv[2])
