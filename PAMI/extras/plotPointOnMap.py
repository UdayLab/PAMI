"""plotPointOnMap: map of the spatial points of the longest patterns, drawn with folium.

The map is drawn by the class :class:`plotPointOnMap`.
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

import folium
import pandas as pd
import re
from typing import List, Tuple

class plotPointOnMap:
    r"""Map of the spatial points of the longest patterns, drawn with folium.

    The class selects the ``k`` patterns with the most items from the output of a miner of geo-referenced (spatial)
    patterns, whose items are points, and draws every point as a circle on a folium map centred on Japan; the points
    of one pattern have one colour.

    Parameters
    ----------
    inputPatterns : str, dict or pandas.DataFrame
        Patterns: the name of a pattern file in which every line is ``<items>:<support>`` with the items separated by
        ``sep``; a dictionary whose keys are the patterns (strings of items separated by ``sep``, or lists of items);
        or a data frame with a ``Patterns`` column (see Notes). Every item is a point ``Point(<latitude> <longitude>)``.
    k : int, default=10
        Number of patterns shown; at most 15, the number of colours.
    sep : str, default='\t'
        Separator of the items of a pattern.

    See Also
    --------
    PAMI.extras.graph.visualizePatterns.visualizePatterns : The same map with plotly.
    PAMI.extras.scatterPlotSpatialPoints.scatterPlotSpatialPoints : Scatter plot of points.

    Notes
    -----
    The program requires the package folium. The coordinates are read by removing every character other than digits,
    dots and spaces, so negative coordinates lose their sign. A data frame is read only if it also has a
    ``Transactions`` column, and :meth:`convertPOINT` uses ``pandas.DataFrame.append``, which pandas 2 no longer has.

    Examples
    --------
    >>> from PAMI.extras.plotPointOnMap import plotPointOnMap  # doctest: +SKIP
    >>> plotPointOnMap("spatialPatterns.txt", k=5).plotPointInMap()  # doctest: +SKIP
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
            if 'Transactions' in i:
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
            with open(self.inputPatterns, 'r') as f:
                for line in f:
                    pattern = [s for s in line.strip().split(':')][0]
                    pattern = [item for item in pattern.strip().split(self.sep)]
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
            One row per point with the columns ``patternId`` (1 for the first pattern), ``latitude`` and ``longitude``; the coordinates are strings.
        """
        locations = pd.DataFrame(columns=['patternId', 'latitude', 'longitude'])
        patternId = 1
        for pattern in patterns:
            for item in pattern:
                location = item.split(' ')
                latitude = re.sub('[^0-9. ]', '', location[0])
                longitude = re.sub('[^0-9. ]', '', location[1])
                df = pd.DataFrame([patternId, latitude, longitude], index=locations.columns).T
                locations = locations.append(df, ignore_index=True)
            patternId += 1
        return locations



    def plotPointInMap(self) -> folium.Map:
        """Draw the points of the ``k`` longest patterns on a folium map.

        Returns
        -------
        folium.Map
            The map, which a notebook displays and ``folium.Map.save`` writes to HTML.
        """
        topKPatterns = self.findTopKPatterns()
        df = self.convertPOINT(topKPatterns)
        mmap = folium.Map(location=[35.39, 139.44], zoom_start=4)
        # df = pd.read_csv(inputFile)
        colors = ['red', 'blue', 'green', 'purple', 'orange', 'darkred', 'beige', 'darkblue', 'darkgreen',
                  'cadetblue', 'darkpurple', 'white', 'pink','gray', 'black']
        for i, row in df.iterrows():
            mmap.add_child(folium.CircleMarker(
                location=[row['latitude'], row['longitude']],
                popup=row['patternId'],
                radius=3,
                color=colors[int(row['patternId']) - 1],
                fill=True,
                fill_color=colors[int(row['patternId']) - 1],
            ))
        return mmap

if __name__ == '__main__':
    obj = plotPointOnMap('visualizePatterns.csv')
    mmap_ = obj.plotPointInMap()
