"""visualizeFuzzyPatterns: map of the spatial points of the fuzzy patterns in a pattern file.

The map is drawn by the class :class:`visualizeFuzzyPatterns`.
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
# from PAMI.extras.graph import visualizePatterns as fig

# obj = fig.visualizePatterns('soramame_frequentPatterns.txt',50)
# obj.visualize(width=1000,height=900)

import plotly.express as px
import pandas as pd
import sys


class visualizeFuzzyPatterns:
    """Map of the spatial points of the fuzzy patterns in a pattern file.

    The class reads the output file of a miner of geo-referenced (spatial) fuzzy patterns, whose items are points,
    and shows the points of the selected patterns on an OpenStreetMap map with plotly; the points of one pattern have
    one colour and the hover text gives the support of the pattern.

    Parameters
    ----------
    file : str
        Name of a pattern file: every line is ``<items>:<support>``, where the items are separated by tabs and every
        item is a point that contains a point ``Point(<longitude> <latitude>)`` (see Notes).
    topk : int
        Number of patterns shown: the ``topk`` lines of the file with the most characters (not the highest supports).

    See Also
    --------
    PAMI.extras.graph.visualizePatterns.visualizePatterns : The same map for spatial patterns.

    Notes
    -----
    The coordinates are taken from the fixed character positions 8 to 28 of every item, after the characters ``P``, ``o``, ``i``, ``n``, ``t``, ``(`` and ``)`` have been stripped from both ends of the item, so the items must have the fixed layout of the fuzzy spatial miners' output. The figure is shown with ``plotly.graph_objects.Figure.show``, i.e. in a notebook or a browser, and the
    numbers and items of the shown patterns are printed.

    Examples
    --------
    >>> from PAMI.extras.graph.visualizeFuzzyPatterns import visualizeFuzzyPatterns
    >>> visualizeFuzzyPatterns("spatialPatterns.txt", 10).visualize(width=1000, height=900)  # doctest: +SKIP
    """

    def __init__(self, file: str, topk: int) -> None:
        self.file = file
        self.topk = topk

    def visualize(self, markerSize: int = 20, zoom: int = 3, width: int = 1500, height: int = 1000) -> None:
        """Show the points of the selected patterns on a map.

        Parameters
        ----------
        markerSize : int, default=20
            Size of the markers.
        zoom : int, default=3
            Initial zoom level of the map.
        width : int, default=1500
            Width of the figure, in pixels.
        height : int, default=1000
            Height of the figure, in pixels.

        Returns
        -------
        None
        """

        long = []
        lat = []
        name = []
        color = []
        R = G = B = 0

        lines = {}
        with open(self.file, "r") as f:
            for line in f:
                lines[line] = len(line)

        lines = list(dict(sorted(lines.items(), key=lambda x: x[1])[-self.topk:]).keys())

        start = 0

        print("Number \t Pattern")
        for line in lines:

            start += 1
            if start % 3 == 0:
                R += 20
            if start % 3 == 1:
                G += 20
            if start % 3 == 2:
                B += 20
            if R > 255:
                R = 0
            if G > 255:
                G = 0
            if B > 255:
                B = 0
            RHex = hex(R)[2:]
            GHex = hex(G)[2:]
            BHex = hex(B)[2:]
            line = line.split(":")
            freq = line[-1]
            freq = "Frequency: " + freq.strip()
            line = line[:-1]
            print(str(start) + "\t" + line[0])
            points = line[0].split("\t")
            points = [x for x in points if x != ""]
            points = [x.strip("Point())") for x in points]
            for i in range(len(points)):
                rrr = points[i][8:29]
                temp = rrr.split()
                temp = [i.strip("()") for i in temp]
                lat.append(float(temp[0]))
                long.append(float(temp[1]))
                name.append(freq)
                color.append("#" + RHex + GHex + BHex)
        df = pd.DataFrame({"lon": long, "lat": lat, "freq": name, "col": color})

        fig = px.scatter_mapbox(df, lat="lon", lon="lat", hover_name="freq", color="col", zoom=zoom, width=width,
                                height=height)
        fig.update_layout(mapbox_style="open-street-map")
        fig.update_traces({'marker': {'size': markerSize}})
        fig.show()


if __name__ == "__main__":
    #_ap = str()
    _ap = visualizeFuzzyPatterns('soramame_frequentPatterns.txt', 10)
    _ap.visualize()