"""DF2Fig: interactive line graphs of the results of experiments stored in a data frame.

The graphs are drawn by the class :class:`DF2Fig`.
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
import plotly.graph_objects as go
from PAMI.extras.graph._style import (PALETTE, PLOTLY_DASHES, PLOTLY_SYMBOLS, columnLabel, finishInteractive,
                                      plotlyTemplate)


class DF2Fig:
    """Interactive line graphs of the results of experiments stored in a data frame.

    The class draws, with plotly, one line per algorithm of a measure (number of patterns, runtime or memory) against a
    parameter such as the minimum support (minSup), which is the usual way to compare pattern-mining algorithms.

    Parameters
    ----------
    dataFrame : pandas.DataFrame
        Results of experiments, one row per run, e.g. with the columns ``algorithm``, ``minSup``, ``patterns``,
        ``runtime``, ``memoryRSS`` and ``memoryUSS``.

    See Also
    --------
    PAMI.extras.graph.PlotLineGraphs4DataFrame.PlotLineGraphs4DataFrame : The same graphs with matplotlib.
    PAMI.extras.graph.DF2Tex.DF2Tex : The same graphs as pgfplots LaTeX code.

    Examples
    --------
    >>> import pandas as pd
    >>> results = pd.DataFrame({
    ...     "algorithm": ["FPGrowth", "FPGrowth", "ECLAT", "ECLAT"],
    ...     "minSup": [2, 3, 2, 3],
    ...     "patterns": [9, 5, 9, 5],
    ...     "runtime": [0.5, 0.25, 0.75, 0.5]})
    >>> from PAMI.extras.graph.DF2Fig import DF2Fig
    >>> figures = DF2Fig(results)
    >>> figures.plot("minSup", "runtime", algorithm="algorithm")  # doctest: +SKIP
    """

    def __init__(self, dataFrame: _pd.DataFrame) -> None:
        self._dataFrame = dataFrame

    def plot(self, xColumn, yColumn, algorithm=None, *, title: str = None, width: int = None, height: int = None,
             oFile: str = None, show: bool = True):
        """Show an interactive line graph of one column against another, one line per algorithm.

        The points of a line are sorted by the x column. The unit in which PAMI reports a column is added to the label
        of the axis: seconds for ``runtime``, bytes for ``memoryRSS`` and ``memoryUSS``. The figure is shown with
        ``plotly.graph_objects.Figure.show``, i.e. in a notebook or a browser.

        Parameters
        ----------
        xColumn : str
            Name of the column on the x axis.
        yColumn : str
            Name of the column on the y axis.
        algorithm : str or None, default=None
            Name of the column whose values distinguish the lines; None uses the first column of the data frame.
        title : str or None, default=None
            Title of the graph; by default ``<yColumn> vs <xColumn>``.
        width, height : int or None, default=None
            Size of the figure, in pixels; None adapts it to the page.
        oFile : str or None, default=None
            If given, the graph is also saved to this file: ``.html``, or png, svg or pdf, for which plotly needs the
            package kaleido.
        show : bool, default=True
            If False, the graph is not shown but returned.

        Returns
        -------
        None, or plotly.graph_objects.Figure if ``show`` is False
        """
        if algorithm is None:
            algorithm = self._dataFrame.columns[0]
        figure = go.Figure()
        for number, (name, group) in enumerate(self._dataFrame.groupby(algorithm, sort=False)):
            group = group.sort_values(xColumn, kind="stable")
            color = PALETTE[number % len(PALETTE)]
            figure.add_scatter(
                x=group[xColumn], y=group[yColumn], name=str(name), mode="lines+markers",
                line=dict(color=color, width=2, dash=PLOTLY_DASHES[number // len(PALETTE) % len(PLOTLY_DASHES)]),
                marker=dict(symbol=PLOTLY_SYMBOLS[number % len(PLOTLY_SYMBOLS)], size=8))
        figure.update_layout(
            title=f"{yColumn} vs {xColumn}" if title is None else title, template=plotlyTemplate(),
            xaxis_title=columnLabel(xColumn, self._dataFrame[xColumn]),
            yaxis_title=columnLabel(yColumn, self._dataFrame[yColumn]),
            legend_title=str(algorithm), showlegend=True, width=width, height=height, hovermode="x unified")
        return finishInteractive(figure, oFile, show)
