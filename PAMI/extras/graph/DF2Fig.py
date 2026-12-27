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

import sys

import plotly.express as _px
import pandas as _pd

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

    def plot(self, xColumn, yColumn, algorithm=None) -> None:
        """Show an interactive line graph of one column against another, one line per algorithm.

        The figure is shown with ``plotly.graph_objects.Figure.show``, i.e. in a notebook or a browser.

        Parameters
        ----------
        xColumn : str
            Name of the column on the x axis.
        yColumn : str
            Name of the column on the y axis.
        algorithm : str or None, default=None
            Name of the column whose values distinguish the lines; None uses the first column of the data frame.

        Returns
        -------
        None
        """
        if algorithm is None:
            fig = _px.line(self._dataFrame, x=self._dataFrame[xColumn] , y=self._dataFrame[yColumn], color=self._dataFrame.iloc[:, 0], labels={'x': xColumn, 'y': yColumn})
        else:
            fig = _px.line(self._dataFrame, x=self._dataFrame[xColumn], y=self._dataFrame[yColumn],
                           color=self._dataFrame[algorithm], labels={'x': xColumn, 'y': yColumn})

        fig.show()


# if __name__ == '__main__':
#     ab = DF2Fig(result)
#     # user can change x and y columns
#     ab.plot("minSup", "patterns")


