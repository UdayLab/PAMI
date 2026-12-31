"""visualizeFuzzyPatterns: map of the spatial points of the fuzzy patterns in a pattern file.

The map is drawn by the class :class:`visualizeFuzzyPatterns`.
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
# from PAMI.extras.graph import visualizePatterns as fig

# obj = fig.visualizePatterns('soramame_frequentPatterns.txt',50)
# obj.visualize(width=1000,height=900)

import sys
from PAMI.extras.graph.visualizePatterns import _drawPatterns


class visualizeFuzzyPatterns:
    """Map of the spatial points of the fuzzy patterns in a pattern file.

    The class reads the output file of a miner of geo-referenced (spatial) fuzzy patterns, whose items are points,
    and shows the points of the selected patterns on an OpenStreetMap map with plotly; the points of one pattern have
    one colour, the legend gives the number and the support of the pattern, and the hover text the item. The seven
    colours are reused from the eighth pattern on.

    Parameters
    ----------
    file : str
        Name of a pattern file: every line is ``<items>:<support>``, where the items are separated by tabs and every
        item is a point that contains a point ``Point(<longitude> <latitude>)`` (see Notes).
    topk : int
        Number of patterns shown: the ``topk`` patterns of the file with the highest supports.

    See Also
    --------
    PAMI.extras.graph.visualizePatterns.visualizePatterns : The same map for spatial patterns.

    Notes
    -----
    The coordinates of an item are its first two numbers, e.g. ``139.7`` and ``35.6`` of the fuzzy item
    ``Point(139.7 35.6).L``; an item without two numbers is not drawn. The figure is shown with
    ``plotly.graph_objects.Figure.show``, i.e. in a notebook or a browser, and the numbers and items of the shown patterns are printed.

    Examples
    --------
    >>> _ = open("spatialPatterns.txt", "w").write(
    ...     "Point(139.93 37.49)\\tPoint(140.47 37.76):12\\nPoint(140.10 36.08):9\\n")
    >>> from PAMI.extras.graph.visualizeFuzzyPatterns import visualizeFuzzyPatterns
    >>> visualizeFuzzyPatterns("spatialPatterns.txt", 10).visualize(width=1000, height=900)  # doctest: +SKIP

    From a terminal:

    .. code-block:: console

       $ python -m PAMI.extras.graph.visualizeFuzzyPatterns patternFile topk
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
        print("Usage: python -m PAMI.extras.graph.visualizeFuzzyPatterns patternFile topk")
        sys.exit(1)
    _ap = visualizeFuzzyPatterns(sys.argv[1], int(sys.argv[2]))
    _ap.visualize()
