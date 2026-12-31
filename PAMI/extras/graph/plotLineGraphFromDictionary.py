"""plotLineGraphFromDictionary: line graph of a dictionary.

The graph is drawn by the class :class:`plotLineGraphFromDictionary`.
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
import numbers
from PAMI.extras.graph._style import (MARKER_LIMIT, PALETTE, figureStyle, integerTicks, isIntegral, plotlyTemplate,
                                      saveFigure, styleAxes)


class plotLineGraphFromDictionary:
    """Line graph of a dictionary, drawn with matplotlib or as an interactive plotly graph.

    The class plots the statistics that :mod:`PAMI.extras.dbStats` returns as dictionaries, such as the
    transaction-length distribution or the item frequencies. When all keys are numbers, they are the x coordinates
    and the points are sorted by key; otherwise (e.g. item names) the dictionary order is kept and the x coordinate is
    the rank of the entry, starting at 1. The graph is created by the constructor and is not shown until it is
    displayed or saved: a notebook displays it, and a script calls ``matplotlib.pyplot.show()`` or :meth:`save`.

    Parameters
    ----------
    data : dict
        The values to plot: keys are the x values (or labels), values the y values.
    end : int, default=100
        End of the plotted part of the entries, as a percentage of their number.
    start : int, default=0
        Start of the plotted part of the entries, as a percentage; ``0 <= start < end <= 100``.
    title : str, default=''
        Title of the graph.
    xlabel : str, default=''
        Label of the x axis; ``'rank'`` if empty and the keys are not numbers.
    ylabel : str, default=''
        Label of the y axis.
    interactive : bool, default=False
        If True, draw a plotly graph with hover and zoom, which is displayed directly in a Jupyter notebook.
    allTicks : bool, default=False
        If True, every x value is a tick of the x axis.
    minSup : int, float or None, default=None
        In interactive mode, a mining threshold shown in the hover text.
    patternCount : int or None, default=None
        In interactive mode, the number of patterns found with ``minSup``, shown in the hover text.

    Attributes
    ----------
    x, y : list
        The coordinates of the plotted points.
    figure : matplotlib.figure.Figure or plotly.graph_objects.Figure
        The graph.

    See Also
    --------
    PAMI.extras.dbStats.TransactionalDatabase.TransactionalDatabase : Statistics returned as dictionaries.
    PAMI.extras.graph.PlotLineGraphs4DataFrame.PlotLineGraphs4DataFrame : Line graphs of a data frame.

    Examples
    --------
    >>> from PAMI.extras.graph.plotLineGraphFromDictionary import plotLineGraphFromDictionary
    >>> graph = plotLineGraphFromDictionary({3: 3, 2: 2, 4: 1}, xlabel="Transaction length",
    ...                                     ylabel="Number of transactions")
    >>> graph.x, graph.y
    ([2, 3, 4], [2, 3, 1])
    >>> graph.save("lengths.png")

    With item names as keys, the x axis is the rank, and ``end=50`` keeps the first half of the entries:

    >>> graph = plotLineGraphFromDictionary({"bread": 5, "milk": 4, "butter": 3, "jam": 1}, end=50)
    >>> graph.x, graph.y
    ([1, 2], [5, 4])

    An interactive graph is saved as HTML:

    >>> graph = plotLineGraphFromDictionary({"bread": 5, "milk": 4}, interactive=True)
    >>> graph.save("frequencies.html")

    The item names stay in the hover text when a threshold is shown as well:

    >>> graph = plotLineGraphFromDictionary({"bread": 5, "milk": 4}, interactive=True, minSup=4)
    >>> list(graph.figure.data[0].text)
    ['bread', 'milk']
    """

    def __init__(self, data: dict, end: int = 100, start: int = 0, title: str = '', xlabel: str = '',
                 ylabel: str = '', *, interactive: bool = False, allTicks: bool = False, minSup=None, patternCount=None) -> None:
        if not isinstance(data, dict):
            raise TypeError("data must be a dict, got " + type(data).__name__)
        if not 0 <= start < end <= 100:
            raise ValueError("expected 0 <= start < end <= 100, got start=%r, end=%r" % (start, end))

        items = list(data.items())
        numericKeys = len(items) > 0 and all(
            isinstance(k, numbers.Real) and not isinstance(k, bool) for k, _ in items)
        if numericKeys:
            items.sort(key=lambda kv: kv[0])
            positions = [k for k, _ in items]
        else:
            positions = list(range(1, len(items) + 1))

        first = int(len(items) * start / 100)
        last = int(len(items) * end / 100)
        self.x = positions[first:last]
        self.y = [v for _, v in items[first:last]]
        xlabel = xlabel if xlabel or numericKeys else 'rank'
        self.interactive = interactive
        if interactive:
            import plotly.graph_objects as go

            hover = (xlabel or 'x') + ': %{x}<br>' + (ylabel or 'y') + ': %{y}'
            labels = None
            if not numericKeys:
                labels = [str(k) for k, _ in items[first:last]]
                hover = 'Item: %{text}<br>' + hover
            if patternCount is not None:
                hover = 'Pattern count: %{meta[1]}<br>' + hover
            if minSup is not None:
                hover = 'minSup = %{meta[0]}<br>' + hover
            self.figure = go.Figure(go.Scatter(
                x=self.x, y=self.y, text=labels, meta=[minSup, patternCount],
                mode='lines+markers' if len(self.x) <= MARKER_LIMIT else 'lines', marker_size=6,
                hovertemplate=hover + '<extra></extra>'))
            self.figure.update_layout(
                title=title, xaxis_title=xlabel, yaxis_title=ylabel,
                template=plotlyTemplate(), hovermode='x', hoverdistance=-1,
                spikedistance=-1)
            self.figure.update_xaxes(showspikes=True, spikemode='across+marker',
                                     spikesnap='data', spikethickness=1)
            if allTicks:
                self.figure.update_xaxes(tickmode='array', tickvals=self.x)
            self._displayInNotebook()
            return

        with figureStyle() as plt:
            self.figure, self.axes = plt.subplots(figsize=(6.8, 4.4), layout='constrained')
            self.axes.plot(self.x, self.y, color=PALETTE[0], markersize=4.5,
                           marker='o' if len(self.x) <= MARKER_LIMIT else None)
            self.axes.set_title(title)
            self.axes.set_xlabel(xlabel)
            self.axes.set_ylabel(ylabel)
            if isIntegral(self.x):
                integerTicks(self.axes.xaxis)
            if isIntegral(self.y):
                integerTicks(self.axes.yaxis)
                if min(self.y) >= 0:                                  # counts are compared from zero
                    self.axes.set_ylim(bottom=0, auto=None)
            if allTicks:
                self.axes.set_xticks(self.x)
                if len(self.x) > 15:
                    self.axes.tick_params(axis='x', rotation=90)
            styleAxes(self.axes)

    def _displayInNotebook(self) -> None:
        """Embed a self-contained plot without requiring a JupyterLab extension."""
        try:
            from IPython import get_ipython
        except ImportError:
            return
        if getattr(get_ipython(), 'kernel', None) is None:
            return

        from html import escape
        from IPython.display import HTML, display

        chart = self.figure.to_html(full_html=False, default_height='400px',
                                    config={'displaylogo': False})
        display(HTML(f'<iframe title="Interactive graph" width="100%" height="410" '
                     f'style="border:0" sandbox="allow-scripts allow-downloads" '
                     f'srcdoc="{escape(chart)}"></iframe>'))

    def save(self, oFile: str) -> None:
        """Save the graph to a file.

        Parameters
        ----------
        oFile : str
            Name of the output file. Its extension selects the image format of a matplotlib graph, e.g. png, svg or pdf;
            an interactive graph must be saved as ``.html`` or ``.htm``, otherwise ``ValueError`` is raised.

        Returns
        -------
        None
        """
        if self.interactive:
            if not str(oFile).lower().endswith(('.html', '.htm')):
                raise ValueError("Save interactive graphs as .html or .htm")
            self.figure.write_html(oFile)
        else:
            saveFigure(self.figure, oFile)


if __name__ == '__main__':
    print("Usage: import plotLineGraphFromDictionary and pass it a dictionary; see the class docstring.")
