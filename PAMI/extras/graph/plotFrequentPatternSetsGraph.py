"""plotFrequentPatternSetsGraph: bar chart of the number of frequent patterns of each size.

The chart is drawn by the class :class:`plotFrequentPatternSetsGraph`.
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

import matplotlib.pyplot as plt
from typing import Dict, Union


class plotFrequentPatternSetsGraph:
    r"""Bar chart of the number of frequent patterns of each size.

    A frequent pattern of size :math:`k` (a :math:`k`-pattern) contains :math:`k` items. The chart shows how many
    patterns of every size a miner has found, which describes the shape of the pattern lattice at a given minimum
    support.

    Parameters
    ----------
    patterns : dict
        Patterns, e.g. the result of ``getPatterns()`` of a frequent-pattern miner. A key is a tuple (or list) of
        items, or a string of items separated by ``sep``; the size of a pattern is its number of items.
    sep : str, default='\t'
        Separator of the items of a key that is a string.

    Attributes
    ----------
    patternCounts : dict of int to int
        Maps every pattern size to the number of patterns of that size, in increasing order of size.

    See Also
    --------
    PAMI.extras.graph.sortedPatternFrequencyGraph.generateSortedPatternFrequencyGraph : Supports of the patterns by
        rank.
    PAMI.extras.graph.plotItemCooccurrenceHeatmap.plotItemCooccurrenceHeatmap : Pairwise co-occurrence of items.

    Examples
    --------
    >>> patterns = {("bread",): 5, ("milk",): 4, ("butter",): 3,
    ...             ("bread", "milk"): 4, ("bread", "butter"): 3}
    >>> from PAMI.extras.graph.plotFrequentPatternSetsGraph import plotFrequentPatternSetsGraph
    >>> chart = plotFrequentPatternSetsGraph(patterns)
    >>> chart.patternCounts
    {1: 3, 2: 2}
    >>> chart.getStatistics()
    Statistics:
     Length range: 1-2
     Pattern Size Distribution <size: #count>:
       1:3
       2:2
    >>> chart.save("patternSizes.png")
    >>> chart.plot()  # doctest: +SKIP
    >>> plotFrequentPatternSetsGraph({"a\tb": 1, "a": 2}).patternCounts
    {1: 1, 2: 1}

    From a terminal, the program reads a pattern file written by the ``save`` method of a miner (one
    ``item<sep>item...:support`` line per pattern), prints the statistics and plots the chart:

    .. code-block:: console

       $ python -m PAMI.extras.graph.plotFrequentPatternSetsGraph patternFile [sep]
    """

    def __init__(self, patterns: Dict, sep: str = '\t') -> None:
        self.patterns = patterns
        self.sep = sep
        self.patternCounts = self._calculatePatternCounts()

    def _size(self, pattern) -> int:
        if isinstance(pattern, str):
            return len([item for item in pattern.split(self.sep) if item.strip()])
        return len(pattern)

    def _calculatePatternCounts(self) -> Dict[int, int]:
        counts = {}
        for pattern in self.patterns.keys():
            size = self._size(pattern)
            counts[size] = counts.get(size, 0) + 1
        return dict(sorted(counts.items()))

    def _plot(self) -> None:
        sizes = list(self.patternCounts.keys())
        counts = list(self.patternCounts.values())
        labels = [f"{size}-FPS" for size in sizes]

        plt.figure()
        plt.bar(labels, counts)
        plt.xlabel("Frequent Pattern Set Size")
        plt.ylabel("Count")
        plt.title("Distribution of Frequent Pattern Sets")
        plt.tight_layout()

        for i, count in enumerate(counts):
            plt.text(i, count, str(count), ha='center', va='bottom')

    def plot(self) -> None:
        """Draw the bar chart and show it with matplotlib; nothing is drawn if there are no patterns.

        Returns
        -------
        None
        """
        if not self.patternCounts:
            return
        self._plot()
        plt.show()

    def save(self, oFile: str) -> None:
        """Draw the bar chart and save it to a file; nothing is written if there are no patterns.

        Parameters
        ----------
        oFile : str
            Name of the output file; its extension selects the image format.

        Returns
        -------
        None
        """
        if not self.patternCounts:
            return
        self._plot()
        plt.savefig(oFile)
        plt.close()

    def getStatistics(self) -> None:
        """Print the range of the pattern sizes and the number of patterns of every size.

        Returns
        -------
        None
        """
        if not self.patternCounts:
            return None

        minLen = min(self.patternCounts.keys())
        maxLen = max(self.patternCounts.keys())

        print("Statistics:")
        print(f" Length range: {minLen}-{maxLen}")
        print(" Pattern Size Distribution <size: #count>:")
        for size, count in sorted(self.patternCounts.items()):
            print(f"   {size}:{count}")
        return None


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print("Usage: python -m PAMI.extras.graph.plotFrequentPatternSetsGraph patternFile [sep]")
        sys.exit(1)
    _sep = sys.argv[2] if len(sys.argv) == 3 else '\t'
    _patterns = {}
    with open(sys.argv[1]) as _f:
        for _line in _f:
            if _line.strip():
                _pattern, _, _support = _line.strip().rpartition(':')
                _patterns[_pattern] = _support
    obj = plotFrequentPatternSetsGraph(_patterns, _sep)
    obj.plot()
    obj.getStatistics()
