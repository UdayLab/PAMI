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
from PAMI.extras.graph._style import PALETTE, finishInteractive, plotlyTemplate
from PAMI.extras.neighbours._points import parsePoint as _parsePoint
import pandas as pd
import sys


def _topLinesBySupport(lines: list, k: int) -> list:
    """Return the ``k`` lines ``<items>:<support>`` with the highest supports, highest first; lines of equal support
    keep their order."""
    return sorted(lines, key=lambda line: float(line.rsplit(":", 1)[-1]), reverse=True)[:k]


def _drawPatterns(file, topk, markerSize, zoom, width, height, title, oFile, show):
    """Draw the points of the ``topk`` patterns of a pattern file; the points of one pattern are one trace."""
    with open(file, "r", encoding='utf-8-sig') as f:
        lines = _topLinesBySupport([line for line in f if line.strip()], int(topk))

    longitude, latitude, frequency, item, pattern = [], [], [], [], []
    print("Number \t Pattern")
    for number, line in enumerate(lines, start=1):
        items, _, support = line.rpartition(":")
        support = support.strip()
        print(str(number) + "\t" + items)
        for point in items.split("\t"):
            xy = _parsePoint(point)
            if xy is None:
                continue
            longitude.append(xy[0])
            latitude.append(xy[1])
            frequency.append("Frequency: " + support)
            item.append(point.strip())
            pattern.append(f"{number} (support {support})")
    df = pd.DataFrame({"lon": longitude, "lat": latitude, "freq": frequency, "Item": item, "Pattern": pattern})

    options = dict(lat="lat", lon="lon", hover_name="freq", hover_data={"Item": True, "Pattern": True}, color="Pattern",
                   color_discrete_sequence=PALETTE, opacity=0.8, zoom=zoom, width=width, height=height, title=title,
                   template=plotlyTemplate())
    if longitude:       # without a center, some versions of plotly open the map at latitude and longitude 0
        options["center"] = dict(lat=(min(latitude) + max(latitude)) / 2, lon=(min(longitude) + max(longitude)) / 2)
    if hasattr(px, "scatter_map"):  # plotly >= 5.24; scatter_mapbox was removed in plotly 6
        figure = px.scatter_map(df, map_style="open-street-map", **options)
    else:
        figure = px.scatter_mapbox(df, **options)
        figure.update_layout(mapbox_style="open-street-map")
    figure.update_traces(marker_size=markerSize)
    figure.update_layout(margin=dict(l=10, r=10, t=60 if title else 10, b=10))
    return finishInteractive(figure, oFile, show)


class visualizePatterns:
    """Map of the spatial points of the frequent patterns in a pattern file.

    The class reads the output file of a miner of geo-referenced (spatial) frequent patterns, whose items are points,
    and shows the points of the selected patterns on an OpenStreetMap map with plotly; the points of one pattern have
    one colour, the legend gives the number and the support of the pattern, and the hover text the item. The seven
    colours are reused from the eighth pattern on.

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

    def visualize(self, markerSize: int = 20, zoom: int = 3, width: int = 1500, height: int = 1000, *,
                  title: str = None, oFile: str = None, show: bool = True):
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
        title : str or None, default=None
            Title of the map.
        oFile : str or None, default=None
            If given, the graph is also saved to this file: ``.html``, or png, svg or pdf, for which plotly needs the
            package kaleido.
        show : bool, default=True
            If False, the graph is not shown but returned.

        Returns
        -------
        None, or plotly.graph_objects.Figure if ``show`` is False
        """
        return _drawPatterns(self.file, self.topk, markerSize, zoom, width, height, title, oFile, show)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python -m PAMI.extras.graph.visualizePatterns patternFile topk")
        sys.exit(1)
    _ap = visualizePatterns(sys.argv[1], int(sys.argv[2]))
    _ap.visualize()
