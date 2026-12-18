# plotLineGraphFromDictionary is used to convert the given dictionary into plotLineGraph.
#
# **Importing this algorithm into a python program**
# --------------------------------------------------------
#
#     from PAMI.extras.graph import plotLineGraphFromDictionary as plt
#
#     obj = plt.plotLineGraphFromDictionary(idict, 100, 0, " ")
#
#     obj.save()
#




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

import sys
import sys
import numbers
import matplotlib.pyplot as plt


class plotLineGraphFromDictionary:
    """
    Plot a dictionary as a line graph.

    The x-axis uses the dictionary keys when they are numbers (for example,
    the output of ``getTransanctionalLengthDistribution()``); the points are
    sorted by key. When the keys are not numbers (for example, item labels from
    ``getSortedListOfItemFrequencies()``), the dictionary order is kept and the
    x-axis shows each entry's rank, starting at 1.

    ``start`` and ``end`` select a percentage range of the entries
    (0 <= start < end <= 100).

    **Importing this algorithm into a python program**
    --------------------------------------------------------
    .. code-block:: python

            from PAMI.extras.graph import plotLineGraphFromDictionary as plt

            obj = plt.plotLineGraphFromDictionary(idict, 100, 0, "title")

            obj.save("graph.png")
    """

    def __init__(self, data: dict, end: int = 100, start: int = 0, title: str = '', xlabel: str = '',
                 ylabel: str = '', *, interactive: bool = False, allTicks: bool = False, minSup=None, patternCount=None) -> None:
        """
        :param data: dictionary to plot; keys are x, values are y
        :type data: dict
        :param end: end of the plotted range, as a percentage of the entries
        :type end: int
        :param start: start of the plotted range, as a percentage of the entries
        :type start: int
        :param title: title of graph
        :type title: str
        :param xlabel: xlabel of graph
        :type xlabel: str
        :param ylabel: ylabel of graph
        :type ylabel: str
        :param interactive: Display a graph with hover and zoom in notebooks.
            Use ``obj.save("graph.html")`` to share the interactive graph.
        :param minSup: Optional mining threshold to display in the interactive tooltip.
        :param patternCount: Optional number of patterns found in the same mining run.
        :param allTicks: Label every x value.
        :return: None
        """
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
            if patternCount is not None:
                hover = 'Pattern count: %{meta[1]}<br>' + hover
            if minSup is not None:
                hover = 'minSup = %{meta[0]}<br>' + hover
            elif not numericKeys:
                labels = [str(k) for k, _ in items[first:last]]
                hover = 'Item: %{text}<br>' + hover
            self.figure = go.Figure(go.Scatter(
                x=self.x, y=self.y, text=labels, meta=[minSup, patternCount], mode='lines+markers',
                marker_size=4, hovertemplate=hover + '<extra></extra>'))
            self.figure.update_layout(
                title=title, xaxis_title=xlabel, yaxis_title=ylabel,
                template='plotly_white', hovermode='x', hoverdistance=-1,
                spikedistance=-1)
            self.figure.update_xaxes(showspikes=True, spikemode='across+marker',
                                     spikesnap='data', spikethickness=1)
            if allTicks:
                self.figure.update_xaxes(tickmode='array', tickvals=self.x)
            self._displayInNotebook()
            return

        self.figure, self.axes = plt.subplots()
        self.axes.plot(self.x, self.y, marker='.')
        self.axes.set_title(title)
        self.axes.set_xlabel(xlabel)
        self.axes.set_ylabel(ylabel)
        if allTicks:
            self.axes.set_xticks(self.x)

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
        """
        Save the graph to a file; the format follows the file extension.

        :param oFile: output file name
        :type oFile: str
        :return: None
        """
        if self.interactive:
            if not str(oFile).lower().endswith(('.html', '.htm')):
                raise ValueError("Save interactive graphs as .html or .htm")
            self.figure.write_html(oFile)
        else:
            self.figure.savefig(oFile, bbox_inches='tight')


if __name__ == '__main__':
    print("Usage: import plotLineGraphFromDictionary and pass it a dictionary; see the class docstring.")
