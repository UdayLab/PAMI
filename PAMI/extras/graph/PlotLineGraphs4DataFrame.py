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

import matplotlib.pyplot as plt
import pandas as pd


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

    def plot(self, result: pd.DataFrame = None, xaxis: str = 'minSup', yaxis: str = 'patterns',
             label: str = 'algorithm') -> None:
        """Draw a line graph, one line per value of ``label``, and show it with matplotlib.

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

        Returns
        -------
        None
        """
        if result is None:
            result = self.dataFrame
        plt.figure()
        for key, grp in result.groupby(label):
            plt.plot(grp[xaxis], grp[yaxis], label=f"{label}: {key}")
        plt.xlabel(xaxis)
        plt.ylabel(yaxis)
        plt.title(f"{yaxis} vs {xaxis}")
        plt.legend()
        plt.show()
        print(f"Graph for {yaxis} vs {xaxis} is successfully generated!")

    def save(self, result: pd.DataFrame = None, xaxis: str = 'minSup', yaxis: str = 'patterns',
             label: str = 'algorithm', oFile: str = 'graph.png') -> None:
        """Draw a line graph, one line per value of ``label``, and save it to a file.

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
            Name of the output file; its extension selects the image format.

        Returns
        -------
        None
        """
        if result is None:
            result = self.dataFrame
        plt.figure()
        for key, grp in result.groupby(label):
            plt.plot(grp[xaxis], grp[yaxis], label=f"{label}: {key}")
        plt.xlabel(xaxis)
        plt.ylabel(yaxis)
        plt.title(f"{yaxis} vs {xaxis}")
        plt.legend()
        plt.savefig(oFile)
        plt.close()
        print(f"Graph saved as {oFile}!")

if __name__ == "__main__":
    # Example DataFrame
    data = {
        'algorithm': ['FPGrowth', 'FPGrowth', 'FPGrowth', 'FPGrowth', 'FPGrowth'],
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
