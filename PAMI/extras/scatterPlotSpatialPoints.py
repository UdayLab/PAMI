"""scatterPlotSpatialPoints: scatter plot of two-dimensional points.

The plot is drawn by the class :class:`scatterPlotSpatialPoints`.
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

import pandas as _pd
from urllib.request import urlopen as _urlopen
from typing import Dict, List
from PAMI.extras.graph._style import PALETTE, figureStyle, finishFigure, styleAxes


class scatterPlotSpatialPoints:
    r"""Scatter plot of two-dimensional points read from a file or a data frame.

    The class reads points, e.g. the locations of the items of a spatial database, and shows them as a scatter plot
    with matplotlib.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Points: the name or URL of a text file in which every line is ``<x><sep><y>``, or a data frame with the
        columns ``x`` and ``y``.
    sep : str, default='\t'
        Separator of the coordinates in a line of a text file.

    See Also
    --------
    PAMI.extras.plotPointOnMap.plotPointOnMap : Points of spatial patterns on a map.

    Notes
    -----
    Every point is plotted, also points with the same x, and the coordinates are read as numbers (float). A file that
    does not exist raises ``FileNotFoundError``.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.scatterPlotSpatialPoints import scatterPlotSpatialPoints
    >>> points = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.5, 1.5, 3.0]})
    >>> scatterPlotSpatialPoints(points).scatterPlotSpatialPoints()  # doctest: +SKIP
    Scatter Plot is generated
    >>> _ = open("points.txt", "w").write("1\t2\n1\t4\n-3\t0.5\n")
    >>> scatterPlotSpatialPoints("points.txt")._scanningPoints()
    [(1.0, 2.0), (1.0, 4.0), (-3.0, 0.5)]

    From a terminal:

    .. code-block:: console

       $ python -m PAMI.extras.scatterPlotSpatialPoints iFile [sep]
    """

    def __init__(self, iFile: str, sep: str = '\t') ->None:

        self._iFile = iFile
        self._sep = sep

    def _scanningPoints(self) -> List[tuple]:

        points = []
        if isinstance(self._iFile, _pd.DataFrame):
            i = self._iFile.columns.values.tolist()
            if 'x' not in i or 'y' not in i:
                raise ValueError("the data frame needs the columns 'x' and 'y'; found " + str(i))
            points = [(float(x), float(y)) for x, y in zip(self._iFile['x'], self._iFile['y'])]

        if isinstance(self._iFile, str):
            if self._iFile.startswith(('http:', 'https:')):
                lines = [line.decode('utf-8-sig') for line in _urlopen(self._iFile)]
            else:
                try:
                    with open(self._iFile, 'r', encoding='utf-8-sig') as f:
                        lines = f.readlines()
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
            for line in lines:
                temp = [i.strip() for i in line.strip().split(self._sep)]
                temp = [x for x in temp if x]
                if len(temp) >= 2:
                    points.append((float(temp[0]), float(temp[1])))
        return points

    def scatterPlotSpatialPoints(self, *, title: str = "Spatial points", xlabel: str = "x", ylabel: str = "y",
                                 oFile: str = None, show: bool = True):
        """Read the points and show their scatter plot with matplotlib, in a figure of its own.

        Parameters
        ----------
        title : str, default='Spatial points'
            Title of the plot.
        xlabel : str, default='x'
            Label of the x axis, e.g. ``'Longitude (degrees)'``.
        ylabel : str, default='y'
            Label of the y axis.
        oFile : str or None, default=None
            If given, the graph is also saved to this file; the extension selects the format, e.g. png, svg or pdf.
        show : bool, default=True
            If False, the graph is not shown but returned.

        Returns
        -------
        None, or matplotlib.figure.Figure if ``show`` is False
        """
        points = self._scanningPoints()
        with figureStyle() as plt:
            figure, axes = plt.subplots(figsize=(6.5, 5), layout="constrained")
            axes.scatter([x for x, _ in points], [y for _, y in points], s=36, color=PALETTE[0], alpha=0.75,
                         edgecolors="white", linewidths=0.6)
            axes.set_title(title)
            axes.set_xlabel(xlabel)
            axes.set_ylabel(ylabel)
            styleAxes(axes, "both")
            result = finishFigure(figure, oFile, show)
        print("Scatter Plot is generated")
        return result


if __name__ == '__main__':
    import sys

    if len(sys.argv) not in (2, 3):
        print("Usage: python -m PAMI.extras.scatterPlotSpatialPoints iFile [sep]")
        sys.exit(1)
    ab = scatterPlotSpatialPoints(iFile=sys.argv[1], sep=sys.argv[2] if len(sys.argv) == 3 else '\t')
    ab.scatterPlotSpatialPoints()
