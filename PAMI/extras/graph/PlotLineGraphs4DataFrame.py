"""PlotLineGraphs4DataFrame: line graphs of the results of experiments stored in a data frame.

The graphs are drawn by the class :class:`PlotLineGraphs4DataFrame`.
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

import pandas as pd
from matplotlib.ticker import EngFormatter
from PAMI.extras.graph._style import (columnLabel, figureStyle, finishFigure, integerTicks, isIntegral, plainText,
                                      seriesStyle, styleAxes)


class PlotLineGraphs4DataFrame:
    """Line graphs, drawn with matplotlib, of the results of experiments stored in a data frame.

    The class draws one line per algorithm of a measure (number of patterns, runtime or memory) against a parameter
    such as the minimum support (minSup), and shows the graph or saves it to an image file.

    Parameters
    ----------
    dataFrame : pandas.DataFrame
        Results of experiments, stored as :attr:`dataFrame`; :meth:`plot` and :meth:`save` draw it unless another
        data frame is passed to them as ``result``.

    See Also
    --------
    PAMI.extras.graph.DF2Fig.DF2Fig : The same graphs, interactive, with plotly.
    PAMI.extras.graph.Results2Latex.Results2Latex : The same graphs as pgfplots LaTeX code.

    Examples
    --------
    >>> import pandas as pd
    >>> results = pd.DataFrame({
    ...     "algorithm": ["FPGrowth", "FPGrowth", "ECLAT", "ECLAT"],
    ...     "minSup": [2, 3, 2, 3],
    ...     "patterns": [9, 5, 9, 5],
    ...     "runtime": [0.5, 0.25, 0.75, 0.5]})
    >>> from PAMI.extras.graph.PlotLineGraphs4DataFrame import PlotLineGraphs4DataFrame
    >>> graphs = PlotLineGraphs4DataFrame(results)
    >>> graphs.save(result=results, xaxis="minSup", yaxis="runtime", label="algorithm", oFile="runtime.png")
    Graph saved as runtime.png!
    >>> graphs.save(yaxis="patterns", oFile="patterns.png")
    Graph saved as patterns.png!
    >>> graphs.plot(result=results, xaxis="minSup", yaxis="patterns", label="algorithm")  # doctest: +SKIP
    Graph for patterns vs minSup is successfully generated!
    """

    def __init__(self, dataFrame: pd.DataFrame) -> None:
        self.dataFrame = dataFrame

    def _draw(self, result, xaxis, yaxis, label, title, xlabel, ylabel, width, height):
        """Return the figure with one line per value of ``label``; the points of a line are sorted by ``xaxis``."""
        if result is None:
            result = self.dataFrame
        with figureStyle() as plt:
            figure, axes = plt.subplots(figsize=(width, height), layout="constrained")
            for number, (key, group) in enumerate(result.groupby(label, sort=False)):
                group = group.sort_values(xaxis, kind="stable")
                axes.plot(group[xaxis], group[yaxis], label=plainText(key), **seriesStyle(number))
            axes.set_xlabel(columnLabel(xaxis, result[xaxis]) if xlabel is None else xlabel)
            axes.set_ylabel(columnLabel(yaxis, result[yaxis]) if ylabel is None else ylabel)
            axes.set_title(f"{yaxis} vs {xaxis}" if title is None else title)
            if isIntegral(result[yaxis]):
                integerTicks(axes.yaxis)
            if ylabel is None and axes.get_ylabel().endswith("(bytes)"):
                axes.yaxis.set_major_formatter(EngFormatter(sep=""))                 # 400M instead of 4.0 and 1e8
            if axes.lines:
                axes.legend(title=label)
            styleAxes(axes)
        return figure

    def plot(self, result: pd.DataFrame = None, xaxis: str = 'minSup', yaxis: str = 'patterns',
             label: str = 'algorithm', *, title: str = None, xlabel: str = None, ylabel: str = None,
             width: float = 7, height: float = 4.5, oFile: str = None, show: bool = True):
        """Draw a line graph, one line per value of ``label``, and show it with matplotlib.

        The points of a line are sorted by the x column. The unit in which PAMI reports a column is added to the
        label of the axis: seconds for ``runtime``, bytes for ``memoryRSS`` and ``memoryUSS``.

        Parameters
        ----------
        result : pandas.DataFrame, optional
            Results of experiments, one row per run, e.g. with the columns ``algorithm``, ``minSup``, ``patterns``,
            ``runtime``, ``memoryRSS`` and ``memoryUSS``; by default the data frame given to the constructor.
        xaxis : str, default='minSup'
            Name of the column on the x axis.
        yaxis : str, default='patterns'
            Name of the column on the y axis.
        label : str, default='algorithm'
            Name of the column whose values distinguish the lines.
        title, xlabel, ylabel : str or None, default=None
            Title and axis labels; by default they are made from the names of the columns.
        width, height : float, default=7, 4.5
            Size of the figure, in inches.
        oFile : str or None, default=None
            If given, the graph is also saved to this file; the extension selects the format, e.g. png, svg or pdf.
        show : bool, default=True
            If False, the graph is not shown but returned.

        Returns
        -------
        None, or matplotlib.figure.Figure if ``show`` is False
        """
        figure = finishFigure(self._draw(result, xaxis, yaxis, label, title, xlabel, ylabel, width, height), oFile, show)
        print(f"Graph for {yaxis} vs {xaxis} is successfully generated!")
        return figure

    def save(self, result: pd.DataFrame = None, xaxis: str = 'minSup', yaxis: str = 'patterns',
             label: str = 'algorithm', oFile: str = 'graph.png', *, title: str = None, xlabel: str = None,
             ylabel: str = None, width: float = 7, height: float = 4.5) -> None:
        """Draw a line graph as :meth:`plot` does, and save it to a file.

        Parameters
        ----------
        result : pandas.DataFrame, optional
            Results of experiments, one row per run, e.g. with the columns ``algorithm``, ``minSup``, ``patterns``,
            ``runtime``, ``memoryRSS`` and ``memoryUSS``; by default the data frame given to the constructor.
        xaxis : str, default='minSup'
            Name of the column on the x axis.
        yaxis : str, default='patterns'
            Name of the column on the y axis.
        label : str, default='algorithm'
            Name of the column whose values distinguish the lines.
        oFile : str, default='graph.png'
            Name of the output file; its extension selects the image format, e.g. png, svg or pdf.
        title, xlabel, ylabel : str or None, default=None
            Title and axis labels; by default they are made from the names of the columns.
        width, height : float, default=7, 4.5
            Size of the figure, in inches.

        Returns
        -------
        None
        """
        finishFigure(self._draw(result, xaxis, yaxis, label, title, xlabel, ylabel, width, height), oFile, show=False)
        print(f"Graph saved as {oFile}!")


if __name__ == "__main__":
    # Example DataFrame
    data = {
        'algorithm': ['FPGrowth', 'FPGrowth', 'FPGrowth', 'ECLAT', 'ECLAT'],
        'minSup': [0.01, 0.02, 0.03, 0.01, 0.02],
        'patterns': [386, 155, 60, 386, 155],
        'runtime': [7.35, 4.66, 4.66, 4.57, 2.51],
        'memoryRSS': [426545152, 309182464, 241397760, 233537536, 267165696],
        'memoryUSS': [426545152, 309182464, 241397760, 233537536, 267165696]
    }
    dataFrame_ = pd.DataFrame(data)

    obj = PlotLineGraphs4DataFrame(dataFrame_)

    obj.plot(result=dataFrame_, xaxis='minSup', yaxis='patterns', label='algorithm')
    obj.plot(result=dataFrame_, xaxis='minSup', yaxis='runtime', label='algorithm')
    obj.plot(result=dataFrame_, xaxis='minSup', yaxis='memoryRSS', label='algorithm')
    obj.plot(result=dataFrame_, xaxis='minSup', yaxis='memoryUSS', label='algorithm')

    obj.save(result=dataFrame_, xaxis='minSup', yaxis='patterns', label='algorithm', oFile='patterns.png')
    obj.save(result=dataFrame_, xaxis='minSup', yaxis='runtime', label='algorithm', oFile='runtime.png')
    obj.save(result=dataFrame_, xaxis='minSup', yaxis='memoryRSS', label='algorithm', oFile='memoryRSS.png')
    obj.save(result=dataFrame_, xaxis='minSup', yaxis='memoryUSS', label='algorithm', oFile='memoryUSS.png')
