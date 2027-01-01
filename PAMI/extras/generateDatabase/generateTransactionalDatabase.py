"""generateTransactionalDatabase: generator of synthetic transactional databases.

The generator is implemented by the class :class:`generateTransactionalDatabase`.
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


import numpy as np
import pandas as pd
import sys
from PAMI.extras.syntheticDataGenerator._generatorUtils import boundedLengths


class generateTransactionalDatabase:
    """Generator of a synthetic transactional database with an exact average length.

    The generator is meant to create ``numLines`` transactions over the items 1, ..., ``numItems`` whose average length
    is exactly ``avgItemsPerLine``: the lengths are drawn by :meth:`generateArray` so that their sum is
    ``numLines * avgItemsPerLine``.

    Parameters
    ----------
    numLines : int
        Number of transactions.
    avgItemsPerLine : int
        Average number of items per transaction; the sum of the lengths is ``numLines * avgItemsPerLine``.
    numItems : int
        Number of items; the items are the integers 1, ..., ``numItems``.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.TransactionalDatabase.TransactionalDatabase : Transactional generator with weighted lengths.

    Notes
    -----
    The lengths are drawn from [1, ``numItems``] and adjusted by single units, within these bounds, until their sum is
    ``numLines * avgItemsPerLine``; they are not all equal unless they must be. The items of a transaction are chosen
    uniformly without replacement. The generator uses ``numpy.random``, so that ``numpy.random.seed`` makes the output
    reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.generateDatabase.generateTransactionalDatabase import generateTransactionalDatabase
    >>> np.random.seed(0)
    >>> generator = generateTransactionalDatabase(5, 3, 8)
    >>> generator.create()
    >>> generator.save("\t", "transactional.txt")
    >>> print(open("transactional.txt").read())
    2        7        4        8
    6
    3        6        7
    5        6        2
    5        3        8        2
    <BLANKLINE>
    >>> lengths = generator.generateArray(5, 3, 8)
    >>> int(lengths.sum()), bool(lengths.min() >= 1 and lengths.max() <= 8)
    (15, True)

    From a terminal, the program generates a database from the arguments and writes it to ``outputFile``, with the
    items separated by ``sep``:

    .. code-block:: console

       $ python -m PAMI.extras.generateDatabase.generateTransactionalDatabase numLines avgItemsPerLine numItems outputFile sep
    """

    def __init__(self, numLines, avgItemsPerLine, numItems) -> None:

        self.numLines = numLines
        self.avgItemsPerLine = avgItemsPerLine
        self.numItems = numItems
        self._itemIds = np.arange(1, numItems + 1)
        self.db = []
    
    def tuning(self, array, sumRes) -> list:
        """Change random entries of ``array`` by one until its sum equals ``sumRes``.

        A random entry is decreased while the sum is too large and increased while it is too small; no bound is enforced, so that entries may become 0 or negative.

        Parameters
        ----------
        array : numpy.ndarray of int
            Values to adjust in place.
        sumRes : int
            Required sum.

        Returns
        -------
        numpy.ndarray of int
            ``array``, whose sum is now ``sumRes``.
        """

        while np.sum(array) != sumRes:
            # get index of largest value
            randIndex = np.random.randint(0, len(array))
            # if sum is too large, decrease the largest value
            if np.sum(array) > sumRes:
                array[randIndex] -= 1
            # if sum is too small, increase the smallest value
            else:
                #minIndex = np.argmin(array)
                array[randIndex] += 1
        return array
        

    def generateArray(self, nums, avg, maxItems) -> list:
        """Return ``nums`` random integers whose average is ``avg``.

        The values are drawn from [1, ``maxItems``] and adjusted by single units, within these bounds, until their sum is ``nums * avg`` (rounded to an integer); if all values are equal although they need not be, one is increased and another decreased.

        Parameters
        ----------
        nums : int
            Number of values.
        avg : int or float
            Required average; the sum is ``nums * avg``.
        maxItems : int
            Upper bound of the values.

        Returns
        -------
        numpy.ndarray of int
            The ``nums`` values.

        Raises
        ------
        ValueError
            If ``avg`` lies outside [1, ``maxItems``], so that no such values exist.
        """
        return boundedLengths(nums, nums * avg, 1, maxItems)

    def create(self) -> None:
        """Generate the transactions and store them in :attr:`db`, replacing those of an earlier call.

        Returns
        -------
        None
        """
        self.db = []
        values = self.generateArray(self.numLines, self.avgItemsPerLine, self.numItems)

        for value in values:
            line = np.random.choice(self._itemIds, value, replace=False)
            self.db.append(line)

    def save(self,sep,filename) -> None:
        """Write the transactions to a text file, one transaction per line.

        Parameters
        ----------
        sep : str
            Separator of the items of a line.
        filename : str
            Name of the output file.

        Returns
        -------
        None
        """

        with open(filename, 'w', encoding='utf-8') as f:
            for line in self.db:
                f.write(sep.join(map(str, line)) + '\n')

    def getTransactions(self) -> pd.DataFrame:
        """Return the transactions as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame with one row per transaction and one column per item position; shorter transactions are padded with NaN.
        """
        df = pd.DataFrame(self.db)
        return df
        

if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Usage: python generateTransactionalDatabase.py numLines avgItemsPerLine numItems outputFile sep")
        sys.exit(1)
    obj = generateTransactionalDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    obj.create()
    obj.save(sys.argv[5], sys.argv[4])
    # print(obj.getTransactions())
    