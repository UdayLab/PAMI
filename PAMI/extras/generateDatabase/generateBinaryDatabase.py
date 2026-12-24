"""generateBinaryDatabase: generator of synthetic binary (0/1) transactional databases.

The generator is implemented by the class :class:`generateBinaryDatabase`.
"""

__copyright__ = """
Copyright (C)  2026 Rage Uday Kiran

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


import numpy as np
import pandas as pd
import sys


class generateBinaryDatabase:
    """Generator of a synthetic binary transactional database with Poisson lengths.

    The generator builds a 0/1 matrix in which every row is a transaction and every column an item, for the binary
    frequent-pattern miners. It differs from
    :class:`~PAMI.extras.syntheticDataGenerator.BinaryDatabase.BinaryDatabase` in the distribution of the number of
    items per transaction, which here is Poisson.

    Parameters
    ----------
    numLines : int
        Number of transactions (rows).
    avgItemsPerLine : int or float
        Rate of the Poisson distribution of the number of 1s per row, i.e. its mean before clipping.
    numItems : int
        Number of items (columns).

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.BinaryDatabase.BinaryDatabase : Binary generator with weighted lengths.

    Notes
    -----
    The number of 1s of a row is drawn from a Poisson distribution with rate ``avgItemsPerLine`` and clipped to
    [1, ``numItems``]; the columns that hold a 1 are chosen uniformly without replacement. The generator uses
    ``numpy.random``, so that ``numpy.random.seed`` makes the output reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.generateDatabase.generateBinaryDatabase import generateBinaryDatabase
    >>> np.random.seed(0)
    >>> generator = generateBinaryDatabase(4, 3, 6)
    >>> generator.create()
    >>> generator.save(",", "binaryDatabase.csv")
    >>> print(open("binaryDatabase.csv").read())
    1,1,1,0,1,1
    1,1,1,1,1,1
    0,0,1,0,0,1
    0,0,0,1,0,0
    <BLANKLINE>
    >>> generator.getTransactions().shape
    (4, 6)

    From a terminal, the program writes the database to ``outputFile`` with tab-separated values; without these four
    arguments it writes a demonstration database to ``binaryDB.txt``:

    .. code-block:: console

       $ python -m PAMI.extras.generateDatabase.generateBinaryDatabase numLines avgItemsPerLine numItems outputFile
    """

    def __init__(self, numLines, avgItemsPerLine, numItems) -> None:

        self.numLines = numLines
        self.avgItemsPerLine = avgItemsPerLine
        self.numItems = numItems
        self.db = None

    def create(self) -> None:
        """Generate the binary database as a (numLines, numItems) 0/1 matrix.

        Returns
        -------
        None
        """
        # Per-line 1-counts averaging avgItemsPerLine, bounded by [1, numItems].
        counts = np.random.poisson(self.avgItemsPerLine, self.numLines)
        counts = np.clip(counts, 1, self.numItems)

        matrix = np.zeros((self.numLines, self.numItems), dtype=np.uint8)
        for i in range(self.numLines):
            chosen = np.random.choice(self.numItems, counts[i], replace=False)
            matrix[i, chosen] = 1
        self.db = matrix

    def save(self, sep, filename) -> None:
        """Write the binary database to a text file, one row of 0/1 values per line.

        Parameters
        ----------
        sep : str
            Separator of the values of a row.
        filename : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(filename, 'w') as f:
            for row in self.db:
                f.write(sep.join(map(str, row.tolist())) + '\n')

    def getTransactions(self) -> pd.DataFrame:
        """Return the binary database as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame of shape (numLines, numItems) with the columns ``item1``, ..., ``itemN`` and 0/1 values.
        """
        columns = ["item" + str(j + 1) for j in range(self.numItems)]
        return pd.DataFrame(self.db, columns=columns)


if __name__ == "__main__":
    if len(sys.argv) == 5:
        obj = generateBinaryDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
        obj.create()
        obj.save('\t', sys.argv[4])
    else:
        # default demonstration
        obj = generateBinaryDatabase(10, 5, 10)
        obj.create()
        obj.save('\t', 'binaryDB.txt')
        print(obj.getTransactions())
