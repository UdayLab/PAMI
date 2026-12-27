"""plotItemCooccurrenceHeatmap: heat map of the pairwise co-occurrence of the most frequent items.

The heat map is drawn by the class :class:`plotItemCooccurrenceHeatmap`.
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
import matplotlib.pyplot as plt
import numpy as np
from urllib.request import urlopen as _urlopen
from collections import Counter
from itertools import combinations
from typing import Dict, List, Tuple


class plotItemCooccurrenceHeatmap:
    r"""Heat map of the pairwise co-occurrence of the most frequent items.

    The heat map is a symmetric item-by-item matrix whose cell :math:`(a, b)` is the support of the pair
    :math:`\{a, b\}` and whose diagonal cell :math:`(a, a)` is the support of the item :math:`a`. It is computed
    either from the patterns of a miner or directly from a transactional database, and it shows which items are
    bought (or occur) together.

    Parameters
    ----------
    iFile : dict or str
        Either patterns, e.g. the result of ``getPatterns()`` of a frequent-pattern miner, whose keys are tuples of
        items and whose values are supports (only the patterns of one and two items are used); or the name or URL of
        a transactional database in which every line is a transaction whose items are separated by ``sep``.
    sep : str, default='\t'
        Separator of the items in a line of a database file.
    maxItems : int, default=20
        Number of the most frequent items shown; must be at least 1.

    See Also
    --------
    PAMI.extras.graph.plotAssociationRuleScatter.plotAssociationRuleScatter : Association rules by support and
        measure.
    PAMI.extras.graph.plotFrequentPatternSetsGraph.plotFrequentPatternSetsGraph : Number of patterns per size.

    Notes
    -----
    From a database, the support of a pair is the number of transactions that contain both items. From patterns, a
    pair that is missing from the dictionary (because it is infrequent) has the value 0, and if the dictionary has no
    pattern of one item, the items are ranked by the number of pairs that contain them and the diagonal is 0. Items are
    compared as strings. The values are written in the cells when at most 15 items are shown.

    Examples
    --------
    >>> patterns = {("bread",): 5, ("milk",): 4, ("butter",): 3,
    ...             ("bread", "milk"): 4, ("bread", "butter"): 3}
    >>> from PAMI.extras.graph.plotItemCooccurrenceHeatmap import plotItemCooccurrenceHeatmap
    >>> heatmap = plotItemCooccurrenceHeatmap(patterns)
    >>> items, matrix = heatmap.getMatrix()
    >>> items
    ['bread', 'milk', 'butter']
    >>> matrix
    array([[5., 4., 3.],
           [4., 4., 0.],
           [3., 0., 3.]])
    >>> heatmap.getStatistics()
    Statistics:
      Items shown: 3
      Strongest pair: bread & milk (support 4)
    >>> heatmap.save("cooccurrence.png")
    Co-occurrence heatmap saved as cooccurrence.png!

    From a transactional database, the pair milk and butter, which is infrequent above, is counted as well:

    >>> _ = open("transactions.txt", "w").write(
    ...     "bread\tmilk\nbread\tbutter\tmilk\nbread\tbutter\nbread\tmilk\tjam\nbread\tbutter\tmilk\n")
    >>> plotItemCooccurrenceHeatmap("transactions.txt", maxItems=3).getMatrix()[1]
    array([[5., 4., 3.],
           [4., 4., 2.],
           [3., 2., 3.]])

    From a terminal, the program saves the heat map of a built-in example as ``sampleCooccurrence.png``:

    .. code-block:: console

       $ python -m PAMI.extras.graph.plotItemCooccurrenceHeatmap
    """

    def __init__(self, iFile, sep: str = '\t', maxItems: int = 20) -> None:
        if maxItems < 1:
            raise ValueError(f"maxItems must be >= 1, got {maxItems}")
        self._iFile = iFile
        self._sep = sep
        self._maxItems = maxItems
        self._items: List[str] = []
        self._matrix = None

    def __repr__(self) -> str:
        computed = self._matrix is not None
        n = len(self._items) if computed else '?'
        return (f"plotItemCooccurrenceHeatmap(maxItems={self._maxItems}, "
                f"itemsShown={n}, computed={computed})")

    def _pairSupportFromPatterns(self) -> Tuple[Dict[str, int], Dict[frozenset, int]]:
        """Extract single-item supports and pair supports from a patterns dict."""
        singles: Dict[str, int] = {}
        pairs: Dict[frozenset, int] = {}
        for pattern, support in self._iFile.items():
            items = tuple(pattern) if isinstance(pattern, (tuple, list, frozenset)) else (pattern,)
            if len(items) == 1:
                singles[str(items[0])] = support
            elif len(items) == 2:
                pairs[frozenset(str(i) for i in items)] = support
        return singles, pairs

    def _readTransactions(self):
        """Yield transactions (lists of item strings) from a file or URL."""
        if self._iFile.startswith(('http:', 'https:')):
            data = _urlopen(self._iFile)
            for line in data:
                line = line.decode("utf-8").strip()
                yield [i for i in (t.rstrip() for t in line.split(self._sep)) if i]
        else:
            with open(self._iFile, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    yield [i for i in (t.rstrip() for t in line.split(self._sep)) if i]

    def _buildMatrix(self) -> bool:
        """
        Compute self._items (top-N by frequency) and the symmetric
        co-occurrence self._matrix. Returns False when there is no data.
        """
        singles: Dict[str, int] = {}
        pairs: Dict[frozenset, int] = {}

        if isinstance(self._iFile, dict):
            singles, pairs = self._pairSupportFromPatterns()
            if singles:
                freq = singles
            else:
                freq = Counter(i for pair in pairs for i in pair)
                if freq:
                    warnings.warn("No single-item supports in patterns dict; "
                                  "diagonal values will be zero.")
        else:
            freq = Counter()
            for transaction in self._readTransactions():
                freq.update(set(transaction))
                for a, b in combinations(sorted(set(transaction)), 2):
                    pairs[frozenset((a, b))] = pairs.get(frozenset((a, b)), 0) + 1
            singles = dict(freq)

        if not freq:
            warnings.warn("No items found; cannot build heatmap.")
            return False

        self._items = [item for item, _ in
                       sorted(freq.items(), key=lambda x: -x[1])[:self._maxItems]]
        index = {item: k for k, item in enumerate(self._items)}

        n = len(self._items)
        matrix = np.zeros((n, n), dtype=float)
        for k, item in enumerate(self._items):
            matrix[k][k] = singles.get(item, 0)
        for pair, support in pairs.items():
            a, b = tuple(pair)
            if a in index and b in index:
                matrix[index[a]][index[b]] = support
                matrix[index[b]][index[a]] = support

        self._matrix = matrix
        return True

    def _ensureMatrix(self) -> bool:
        """Build the matrix if it has not been computed yet."""
        if self._matrix is not None:
            return True
        return self._buildMatrix()

    def _renderFigure(self) -> bool:
        """
        Create a matplotlib figure from the current matrix.
        Returns False when there is nothing to draw.
        """
        if not self._ensureMatrix():
            return False

        n = len(self._items)
        plt.figure(figsize=(max(6, n * 0.5), max(5, n * 0.5)))
        im = plt.imshow(self._matrix, cmap='YlOrRd')
        plt.colorbar(im, label='Co-occurrence support')
        plt.xticks(range(n), self._items, rotation=90)
        plt.yticks(range(n), self._items)
        plt.title("Item Co-occurrence Heatmap")
        if n <= 15:
            for i in range(n):
                for j in range(n):
                    value = self._matrix[i][j]
                    if value:
                        plt.text(j, i, int(value), ha='center', va='center', fontsize=7)
        plt.tight_layout()
        return True

    def plot(self) -> None:
        """Draw the heat map and show it with matplotlib.

        Returns
        -------
        None
        """
        if self._renderFigure():
            plt.show()

    def save(self, oFile: str = 'cooccurrence.png') -> None:
        """Draw the heat map and save it to a file.

        Parameters
        ----------
        oFile : str, default='cooccurrence.png'
            Name of the output file; its extension selects the image format.

        Returns
        -------
        None
        """
        if self._renderFigure():
            plt.savefig(oFile)
            plt.close()
            print(f"Co-occurrence heatmap saved as {oFile}!")

    def getMatrix(self) -> Tuple[List[str], "np.ndarray"]:
        """Return the items shown and the co-occurrence matrix, computing them on the first call.

        Returns
        -------
        tuple of (list of str, numpy.ndarray or None)
            The items in decreasing order of support, and the symmetric matrix of shape (n, n) of float; None if there are no items.
        """
        self._ensureMatrix()
        return self._items, self._matrix

    def getStatistics(self) -> None:
        """Print the number of items shown and the pair of distinct items with the largest support.

        Returns
        -------
        None
        """
        items, matrix = self.getMatrix()
        if matrix is None or len(items) == 0:
            print("No items.")
            return
        best, bestPair = 0, None
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if matrix[i][j] > best:
                    best, bestPair = matrix[i][j], (items[i], items[j])
        print("Statistics:")
        print(f"  Items shown: {len(items)}")
        if bestPair:
            print(f"  Strongest pair: {bestPair[0]} & {bestPair[1]} (support {int(best)})")


if __name__ == "__main__":
    samplePatterns = {
        ('a',): 6, ('b',): 5, ('c',): 4, ('d',): 3,
        ('a', 'b'): 4, ('a', 'c'): 3, ('b', 'c'): 2, ('c', 'd'): 2, ('a', 'd'): 1,
    }
    obj = plotItemCooccurrenceHeatmap(samplePatterns, maxItems=10)
    obj.save('sampleCooccurrence.png')
    obj.getStatistics()