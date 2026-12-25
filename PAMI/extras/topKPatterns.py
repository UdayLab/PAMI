"""topKPatterns: selection of the k longest patterns of a pattern file.

The selection is implemented by the class :class:`topKPatterns`.
"""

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


class topKPatterns:
    r"""Selection of the k longest patterns of a pattern file.

    The class reads a file of patterns, as written by the ``save`` method of a miner, sorts the patterns by length and
    returns or writes the first k of them, so that the largest patterns can be inspected without loading all of them.

    Parameters
    ----------
    inputFile : str
        Name of the pattern file. Every line is ``item<sep>item<sep>...<sep>:measure``; the text before the first colon
        is split at ``sep`` and its last field is discarded, so every pattern must end with a separator before the
        colon (a line ``bread:5`` without it gives an empty pattern and raises IndexError).
    k : int, default=10
        Number of patterns to keep; it must not exceed the number of lines.
    sep : str, default='\t'
        Separator of the items of a pattern.

    Notes
    -----
    In the current version the patterns are sorted by the number of characters of their first item, not by their
    number of items, and every pattern written by :meth:`save` has the identifier 1 (see the bug list).

    Examples
    --------
    >>> from PAMI.extras.topKPatterns import topKPatterns
    >>> _ = open("patterns.txt", "w").write("a\tb\tc\t:3\nbread\t:5\nx\ty\t:4\n")
    >>> top = topKPatterns("patterns.txt", k=2)
    >>> top.getTopKPatterns()
    {1: ['bread'], 2: ['a', 'b', 'c']}
    >>> top.save("topPatterns.txt")
    >>> print(open("topPatterns.txt").read(), end="")
    1	bread
    1	a
    1	b
    1	c
    """
    def __init__(self, inputFile: str, k: int=10, sep: str='\t') -> None:
        self.inputFile = inputFile
        self.k = k
        self.sep = sep

    def getTopKPatterns(self) -> dict:
        """Return the first k patterns after sorting.

        Returns
        -------
        dict of int to list of str
            Maps the rank 1, ..., k to the items of the pattern.
        """
        with open(self.inputFile, 'r') as f:
            patterns = [[item for item in line.strip().split(':')][0].split(self.sep)[:-1] for line in f]
        patterns = sorted(patterns, key=lambda x: len(x[0]), reverse=True)
        return {patternId: patterns[patternId - 1] for patternId in range(1, int(self.k)+1)}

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
        with open(self.inputFile, 'r') as f:
            patterns = [[item for item in line.strip().split(':')][0].split(self.sep)[:-1] for line in f]
            patterns = sorted(patterns, key=lambda x: len(x[0]), reverse=True)
        with open(outputFile, 'w') as f:
            patternId = 1
            for pattern in patterns[:self.k]:
                for item in pattern:
                    f.write(f'{patternId}\t{item}\n')
