"""sortedPatternFrequencyGraph: supports of the frequent patterns sorted in decreasing order.

The graph is drawn by the function :func:`generateSortedPatternFrequencyGraph`.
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

import importlib
import plotly.graph_objects as go
from PAMI.extras.graph._style import PALETTE, finishInteractive, plotlyTemplate


def generateSortedPatternFrequencyGraph(inputFile, sep="\t", algorithm="Apriori", minSupList=None, *, title=None,
                                        width=None, height=None, oFile=None, show=True):
    r"""Mine frequent patterns and plot their supports in decreasing order.

    The function mines a transactional database with a frequent-pattern miner of
    :mod:`PAMI.frequentPattern.basic` at up to five minimum supports (minSup) and plots, with plotly, the support of
    every pattern against its rank (1 is the most frequent pattern), one line per minSup. The graph shows the
    long-tail distribution of the supports and how it changes with minSup.

    Parameters
    ----------
    inputFile : str or pandas.DataFrame
        Transactional database, in any form that the miner accepts (the name or URL of a file, or a data frame).
    sep : str, default='\t'
        Separator of the items in a line of a text file.
    algorithm : str, default='Apriori'
        Name of a miner of :mod:`PAMI.frequentPattern.basic`, e.g. ``'Apriori'``, ``'FPGrowth'`` or ``'ECLAT'``; it is
        imported from the module of the same name and called as ``algorithm(inputFile, minSup, sep)``.
    minSupList : list of int or float, or None, default=None
        Minimum supports, in the units that the miner accepts; None means ``[100]``. Only the first five are used.
    title : str or None, default=None
        Title of the graph.
    width, height : int or None, default=None
        Size of the figure, in pixels; None adapts it to the page.
    oFile : str or None, default=None
        If given, the graph is also saved to this file: ``.html``, or png, svg or pdf, for which plotly needs the package
        kaleido.
    show : bool, default=True
        If False, the graph is not shown but returned.

    Returns
    -------
    None, or plotly.graph_objects.Figure if ``show`` is False

    See Also
    --------
    PAMI.extras.graph.plotFrequentPatternSetsGraph.plotFrequentPatternSetsGraph : Number of patterns per size.

    Notes
    -----
    An error while importing the miner, or while mining at one minSup, is printed and that miner or minSup is
    skipped. The patterns found at a high minSup are the first ones found at a low minSup, so the lines lie on each
    other; the line of a longer list is drawn wider and behind, and every line stays visible. The figure is shown with ``plotly.graph_objects.Figure.show``, i.e. in a notebook or a browser.

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.extras.graph.sortedPatternFrequencyGraph import generateSortedPatternFrequencyGraph
    >>> generateSortedPatternFrequencyGraph(db, algorithm="FPGrowth", minSupList=[2, 3])  # doctest: +SKIP

    From a terminal, the program draws the graph of ``Transactional_T10I4D100K.csv`` in the current directory with
    Apriori at minSup = 1000, 2000, 3000 and 4000:

    .. code-block:: console

       $ python -m PAMI.extras.graph.sortedPatternFrequencyGraph
    """
    print(f"Generating Graph using {algorithm}...")

    if minSupList is None:
        minSupList = [100]

    if len(minSupList) > 5:
        print("Warning: Only up to 5 minimum supports are supported; truncating list.")
        minSupList = minSupList[:5]

    #Import chosen algorithm dynamically
    try:
        module = importlib.import_module(f"PAMI.frequentPattern.basic.{algorithm}")
        AlgoClass = getattr(module, algorithm)
    except Exception as e:
        print("Error importing algorithm:", e)
        return

    lines = []       # (minSup, labels of the patterns, supports), one per minSup

    for minSup in minSupList:
        try:
            print(f"Mining frequent patterns with minSup = {minSup}...")
            obj = AlgoClass(inputFile, minSup, sep)
            obj.mine()
            patterns = obj.getPatterns()
        except Exception as e:
            print(f"Error running algorithm for minSup={minSup}:", e)
            continue

        if not patterns:
            print(f"No frequent patterns found for minSup={minSup}.")
            continue

        #Sort patterns by support count (descending order)
        sorted_patterns = sorted(patterns.items(), key=lambda x: x[1], reverse=True)
        pattern_labels = [
            "{" + ", ".join(map(str, p)) + "}" if isinstance(p, (list, tuple, set)) else "{" + ", ".join(str(p).split(sep)) + "}"
            for p, _ in sorted_patterns
        ]
        supports = [v for _, v in sorted_patterns]

        lines.append((minSup, pattern_labels, supports))

    figure = go.Figure()
    for depth, (number, (minSup, labels, supports)) in enumerate(
            sorted(enumerate(lines), key=lambda entry: len(entry[1][2]), reverse=True)):
        figure.add_trace(go.Scatter(
            x=list(range(1, len(supports) + 1)), y=supports, text=labels, name=f"minSup = {minSup}",
            mode="lines" if len(supports) > 1 else "markers", legendrank=1000 + number,
            line=dict(color=PALETTE[number], width=2 + 2 * (len(lines) - 1 - depth)),
            marker=dict(size=8, color=PALETTE[number]),
            hovertemplate=(
                "<b>Rank:</b> %{x}<br>"
                f"<b>MinSup:</b> {minSup}<br>"
                "<b>Pattern:</b> %{text}<br>"
                "<b>Support Count:</b> %{y}<extra></extra>"
            )))
    figure.update_layout(
        title=f"Supports of the frequent patterns in decreasing order ({algorithm})" if title is None else title,
        xaxis=dict(title="Pattern rank (by decreasing support)", showspikes=True),
        yaxis=dict(title="Support (number of transactions)", showspikes=True, rangemode="tozero"),
        hovermode="closest", legend_title="Minimum support", showlegend=True, width=width, height=height,
        template=plotlyTemplate())
    return finishInteractive(figure, oFile, show)


if __name__ == "__main__":
    inputFile = "Transactional_T10I4D100K.csv"
    generateSortedPatternFrequencyGraph(inputFile, "\t", "Apriori", [1000, 2000, 3000, 4000])