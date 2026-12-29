"""visualizePatterns: map of the spatial points of the patterns in a pattern file.

The map is drawn by the class :class:`visualizePatterns`.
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

import plotly.express as px
from PAMI.extras.neighbours._points import parsePoint as _parsePoint
import pandas as pd
import sys


def _topLinesBySupport(lines: list, k: int) -> list:
    """Return the ``k`` lines ``<items>:<support>`` with the highest supports, highest first; lines of equal support
    keep their order."""
    return sorted(lines, key=lambda line: float(line.rsplit(":", 1)[-1]), reverse=True)[:k]


class visualizePatterns:
    """Map of the spatial points of the frequent patterns in a pattern file.

    The class reads the output file of a miner of geo-referenced (spatial) frequent patterns, whose items are points,
    and shows the points of the selected patterns on an OpenStreetMap map with plotly; the points of one pattern have
    one colour and the hover text gives the support of the pattern.

    Parameters
    ----------
    file : str
        Name of a pattern file: every line is ``<items>:<support>``, where the items are separated by tabs and every
        item is a point in the well-known-text form ``Point(<longitude> <latitude>)``.
    topk : int
        Number of patterns shown: the ``topk`` patterns of the file with the highest supports.

    See Also
    --------
    PAMI.extras.graph.visualizeFuzzyPatterns.visualizeFuzzyPatterns : The same map for fuzzy spatial patterns.
    PAMI.extras.plotPointOnMap.plotPointOnMap : Map of the points with folium.

    Notes
    -----
    The figure is shown with ``plotly.graph_objects.Figure.show``, i.e. in a notebook or a browser, and the
    numbers and items of the shown patterns are printed.

    Examples
    --------
    >>> _ = open("spatialPatterns.txt", "w").write(
    ...     "Point(139.93 37.49)\\tPoint(140.47 37.76):12\\nPoint(140.10 36.08):9\\n")
    >>> from PAMI.extras.graph.visualizePatterns import visualizePatterns
    >>> visualizePatterns("spatialPatterns.txt", 10).visualize(width=1000, height=900)  # doctest: +SKIP

    From a terminal:

    .. code-block:: console

       $ python -m PAMI.extras.graph.visualizePatterns patternFile topk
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

        with open(self.file, "r") as f:
            lines = [line for line in f if line.strip()]
        lines = _topLinesBySupport(lines, int(self.topk))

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
            for i in range(len(points)):
                xy = _parsePoint(points[i])
                if xy is None:
                    continue
                long.append(xy[0])
                lat.append(xy[1])
                name.append(freq)
                color.append("#" + RHex + GHex + BHex)
        df = pd.DataFrame({"lon": long, "lat": lat, "freq": name, "col": color})

        if hasattr(px, "scatter_map"):  # plotly >= 5.24; scatter_mapbox was removed in plotly 6
            fig = px.scatter_map(df, lat="lat", lon="lon", hover_name="freq", color="col", zoom=zoom, width=width,
                                 height=height, map_style="open-street-map")
        else:
            fig = px.scatter_mapbox(df, lat="lat", lon="lon", hover_name="freq", color="col", zoom=zoom, width=width,
                                    height=height)
            fig.update_layout(mapbox_style="open-street-map")
        fig.update_traces({'marker': {'size': markerSize}})
        fig.show()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python -m PAMI.extras.graph.visualizePatterns patternFile topk")
        sys.exit(1)
    _ap = visualizePatterns(sys.argv[1], int(sys.argv[2]))
    _ap.visualize()
