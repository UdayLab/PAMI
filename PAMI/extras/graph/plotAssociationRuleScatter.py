"""plotAssociationRuleScatter: scatter plot of association rules by support and an interestingness measure.

The plot is drawn by the class :class:`plotAssociationRuleScatter`.
"""

__copyright__ = """
Copyright (C)  2026 Rage Uday Kiran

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

import warnings
import pandas as pd
from typing import Optional
from PAMI.extras.graph._style import PALETTE, figureStyle, finishFigure, styleAxes


class plotAssociationRuleScatter:
    """Scatter plot of association rules by support and an interestingness measure.

    Every rule is a point whose x coordinate is its support and whose y coordinate is an interestingness measure
    (confidence, lift or leverage); a third measure can colour the points. The plot shows at a glance which rules are
    both frequent and interesting, and how the measures are related.

    Parameters
    ----------
    dataFrame : pandas.DataFrame
        Association rules, one row per rule, e.g. the result of ``getPatternsAsDataFrame()`` of an association-rule
        miner, with a support column and at least one of the columns ``Confidence``, ``Lift`` and ``Leverage``.
    xColumn : str, default='Support'
        Name of the column on the x axis.
    yColumn : str or None, default=None
        Name of the column on the y axis; None selects the first of ``Confidence``, ``Lift`` and ``Leverage`` that
        exists.
    colorColumn : str or None, default=None
        Name of the column that colours the points; None selects the next of these measures that exists, and the
        points have one colour if there is none.

    Attributes
    ----------
    yColumn, colorColumn : str or None
        The columns used, resolved again from the data frame whenever a plot is drawn.

    See Also
    --------
    PAMI.extras.graph.plotItemCooccurrenceHeatmap.plotItemCooccurrenceHeatmap : Pairwise co-occurrence of items.
    PAMI.extras.graph.plotFrequentPatternSetsGraph.plotFrequentPatternSetsGraph : Number of patterns per size.

    Examples
    --------
    >>> import pandas as pd
    >>> rules = pd.DataFrame([
    ...     {"Antecedent": "milk", "Consequent": "bread", "Support": 0.8, "Confidence": 1.0, "Lift": 1.0},
    ...     {"Antecedent": "butter", "Consequent": "bread", "Support": 0.6, "Confidence": 1.0, "Lift": 1.0},
    ...     {"Antecedent": "bread", "Consequent": "milk", "Support": 0.8, "Confidence": 0.8, "Lift": 1.0}])
    >>> from PAMI.extras.graph.plotAssociationRuleScatter import plotAssociationRuleScatter
    >>> scatter = plotAssociationRuleScatter(rules)
    >>> scatter.getStatistics()
    Statistics:
      Number of rules: 3
      Support: min=0.6000  max=0.8000
      Confidence: min=0.8000  max=1.0000
      Lift: min=1.0000  max=1.0000
    >>> scatter.save("rules.png")
    Association-rule scatter saved as rules.png!
    >>> scatter
    plotAssociationRuleScatter(rules=3, x='Support', y='Confidence', color='Lift')
    >>> scatter.plot()  # doctest: +SKIP

    From a terminal, the program saves the plot of a built-in example as ``sampleRuleScatter.png``:

    .. code-block:: console

       $ python -m PAMI.extras.graph.plotAssociationRuleScatter
    """

    _MEASURES = ('Confidence', 'Lift', 'Leverage')

    def __init__(self, dataFrame: pd.DataFrame, xColumn: str = 'Support',
                 yColumn: Optional[str] = None, colorColumn: Optional[str] = None) -> None:
        self.dataFrame = dataFrame
        self.xColumn = xColumn
        self._userYColumn = yColumn
        self._userColorColumn = colorColumn
        self.yColumn = yColumn
        self.colorColumn = colorColumn

    def __repr__(self) -> str:
        nRules = len(self.dataFrame) if self.dataFrame is not None else 0
        return (f"plotAssociationRuleScatter(rules={nRules}, "
                f"x={self.xColumn!r}, y={self.yColumn!r}, "
                f"color={self.colorColumn!r})")

    def _resolveColumns(self) -> None:
        """
        Decide which columns drive the y-axis and point colour. Re-resolves
        from the live DataFrame each time so that post-construction mutations
        are handled correctly.
        """
        if self.dataFrame is None or self.dataFrame.empty:
            return

        present = [m for m in self._MEASURES if m in self.dataFrame.columns]

        yColumn = self._userYColumn
        colorColumn = self._userColorColumn

        if yColumn is None:
            yColumn = present[0] if present else None
        if colorColumn is None:
            remaining = [m for m in present if m != yColumn]
            colorColumn = remaining[0] if remaining else None

        self.yColumn = yColumn
        self.colorColumn = colorColumn

    def _renderFigure(self):
        """
        Return the figure of the scatter plot, or None when there is nothing to draw.
        """
        df = self.dataFrame
        if df is None or df.empty:
            warnings.warn("No association rules to plot.")
            return None

        self._resolveColumns()

        if self.xColumn not in df.columns:
            warnings.warn(f"x-axis column '{self.xColumn}' not found in DataFrame "
                          f"(available: {list(df.columns)})")
            return None
        if self.yColumn is None:
            warnings.warn(f"No measure column found (expected one of: {list(self._MEASURES)})")
            return None
        if self.yColumn not in df.columns:
            warnings.warn(f"y-axis column '{self.yColumn}' not found in DataFrame "
                          f"(available: {list(df.columns)})")
            return None

        with figureStyle() as plt:
            figure, axes = plt.subplots(figsize=(6.8, 4.8), layout="constrained")
            style = dict(s=42, alpha=0.8, edgecolors="white", linewidths=0.6)
            if self.colorColumn is not None and self.colorColumn in df.columns:
                points = axes.scatter(df[self.xColumn], df[self.yColumn], c=df[self.colorColumn], cmap='viridis',
                                      **style)
                figure.colorbar(points, ax=axes, label=self.colorColumn).outline.set_visible(False)
            else:
                if self.colorColumn is not None:
                    warnings.warn(f"Colour column '{self.colorColumn}' not found; "
                                  f"using uniform colour.")
                axes.scatter(df[self.xColumn], df[self.yColumn], color=PALETTE[0], **style)
            axes.set_xlabel(self.xColumn)
            axes.set_ylabel(self.yColumn)
            axes.set_title(f"{self.yColumn} vs {self.xColumn} of {len(df)} association rules")
            styleAxes(axes, "both")
        return figure

    def plot(self, *, oFile: str = None, show: bool = True):
        """Draw the scatter plot and show it with matplotlib.

        Nothing is drawn, and a warning is issued, if the data frame is empty or a column is missing.

        Parameters
        ----------
        oFile : str or None, default=None
            If given, the graph is also saved to this file; the extension selects the format, e.g. png, svg or pdf.
        show : bool, default=True
            If False, the graph is not shown but returned.

        Returns
        -------
        None, or matplotlib.figure.Figure if ``show`` is False
        """
        figure = self._renderFigure()
        return None if figure is None else finishFigure(figure, oFile, show)

    def save(self, oFile: str = 'ruleScatter.png') -> None:
        """Draw the scatter plot and save it to a file.

        Parameters
        ----------
        oFile : str, default='ruleScatter.png'
            Name of the output file; its extension selects the image format, e.g. png, svg or pdf.

        Returns
        -------
        None
        """
        figure = self._renderFigure()
        if figure is not None:
            finishFigure(figure, oFile, show=False)
            print(f"Association-rule scatter saved as {oFile}!")

    def getStatistics(self) -> None:
        """Print the number of rules and the minimum and maximum of the support and of every measure.

        Returns
        -------
        None
        """
        df = self.dataFrame
        if df is None or df.empty:
            print("No association rules.")
            return
        print("Statistics:")
        print(f"  Number of rules: {len(df)}")
        for col in [self.xColumn, *self._MEASURES]:
            if col in df.columns:
                print(f"  {col}: min={df[col].min():.4f}  max={df[col].max():.4f}")


if __name__ == "__main__":
    sample = pd.DataFrame([
        {"Antecedent": "milk",  "Consequent": "bread",  "Support": 0.40, "Confidence": 0.80, "Lift": 1.6},
        {"Antecedent": "bread", "Consequent": "butter", "Support": 0.30, "Confidence": 0.60, "Lift": 1.2},
        {"Antecedent": "milk",  "Consequent": "butter", "Support": 0.25, "Confidence": 0.50, "Lift": 0.9},
        {"Antecedent": "jam",   "Consequent": "bread",  "Support": 0.20, "Confidence": 0.90, "Lift": 2.1},
    ])
    obj = plotAssociationRuleScatter(sample)
    obj.save('sampleRuleScatter.png')
    obj.getStatistics()