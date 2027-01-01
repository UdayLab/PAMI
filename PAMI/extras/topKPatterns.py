"""topKPatterns: selection of the k longest patterns of a pattern file.

The selection is implemented by the class :class:`topKPatterns`.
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


class topKPatterns:
    r"""Selection of the k longest patterns of a pattern file.

    The class reads a file of patterns, as written by the ``save`` method of a miner, sorts the patterns by their number
    of items and returns or writes the first k of them, so that the largest patterns can be inspected without loading all of them.

    Parameters
    ----------
    inputFile : str
        Name of the pattern file. Every line is ``item<sep>item<sep>...:measure``; the text before the first colon is
        split at ``sep`` into the items, and empty fields (e.g. a separator before the colon) are ignored.
    k : int, default=10
        Number of patterns to keep; if the file has fewer patterns, all of them are kept.
    sep : str, default='\t'
        Separator of the items of a pattern.

    Notes
    -----
    The patterns are sorted by decreasing number of items; patterns with the same number of items keep the order of the
    file. :meth:`save` writes the rank of every pattern as its identifier.

    Examples
    --------
    >>> from PAMI.extras.topKPatterns import topKPatterns
    >>> _ = open("patterns.txt", "w").write("a\tb\tc\t:3\nbread\t:5\nx\ty\t:4\n")
    >>> top = topKPatterns("patterns.txt", k=2)
    >>> top.getTopKPatterns()
    {1: ['a', 'b', 'c'], 2: ['x', 'y']}
    >>> top.save("topPatterns.txt")
    >>> print(open("topPatterns.txt").read(), end="")
    1	a
    1	b
    1	c
    2	x
    2	y
    >>> _ = open("saved.txt", "w").write("bread:5\nbread\tmilk:4\n")
    >>> topKPatterns("saved.txt", k=5).getTopKPatterns()
    {1: ['bread', 'milk'], 2: ['bread']}
    """
    def __init__(self, inputFile: str, k: int=10, sep: str='\t') -> None:
        self.inputFile = inputFile
        self.k = k
        self.sep = sep

    def _readPatterns(self) -> list:
        """Return the patterns of the input file, longest first; patterns of equal length keep their order."""
        patterns = []
        with open(self.inputFile, 'r', encoding='utf-8-sig') as f:
            for line in f:
                items = [item.strip() for item in line.strip().split(':')[0].split(self.sep)]
                items = [item for item in items if item]
                if items:
                    patterns.append(items)
        return sorted(patterns, key=len, reverse=True)

    def getTopKPatterns(self) -> dict:
        """Return the first k patterns after sorting.

        Returns
        -------
        dict of int to list of str
            Maps the rank 1, ..., k to the items of the pattern.
        """
        patterns = self._readPatterns()[:int(self.k)]
        return {patternId: pattern for patternId, pattern in enumerate(patterns, start=1)}

    def save(self, outputFile: str) -> None:
        """Write the first k patterns after sorting, one ``id<TAB>item`` line per item.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        patterns = self._readPatterns()[:int(self.k)]
        with open(outputFile, 'w', encoding='utf-8') as f:
            for patternId, pattern in enumerate(patterns, start=1):
                for item in pattern:
                    f.write(f'{patternId}\t{item}\n')
