"""BinaryDatabase: generator of synthetic binary (0/1) transactional databases.

The generator is implemented by the class :class:`BinaryDatabase`.
"""

import numpy as np
import pandas as pd
import sys, psutil, os, time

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


class BinaryDatabase:
    r"""Generator of a synthetic binary transactional database.

    The generator builds a 0/1 matrix in which every row is a transaction and every column an item; a 1 in column
    :math:`j` of row :math:`k` means that item :math:`j` occurs in transaction :math:`k`. This matrix is the native input
    of the binary frequent-pattern miners (BinaryApriori, BinaryECLAT and BinaryFPGrowth) and of the binary data-frame
    converters, so that the generator makes test databases of a chosen size and density for them.

    Parameters
    ----------
    databaseSize : int
        Number of transactions (rows).
    avgItemsPerTransaction : int or float
        Desired average number of items (1s) per transaction; the realised average is approximate (see Notes).
    numItems : int
        Number of items (columns). No transaction holds more than ``numItems`` items.
    sep : str, default='\t'
        Separator of the 0/1 values of a row in the file written by :meth:`save`.

    See Also
    --------
    PAMI.extras.generateDatabase.generateBinaryDatabase.generateBinaryDatabase : Binary generator with Poisson lengths.
    PAMI.extras.syntheticDataGenerator.TransactionalDatabase.TransactionalDatabase : The same lengths as item lists.

    Notes
    -----
    The number of items of every transaction is drawn by a weighting scheme: :math:`n` values
    :math:`u_1, \ldots, u_n` are drawn uniformly from [0, 1), and transaction :math:`k` receives
    :math:`\mathrm{round}(u_k \cdot avg \cdot n / \sum_j u_j)` items, where :math:`avg` is ``avgItemsPerTransaction``;
    a transaction that receives 0 items receives 1 instead. The average length is therefore approximately, not
    exactly, :math:`avg`, and the lengths vary widely (from 1 to several times :math:`avg`). The number of 1s of a row is then clipped to [1, ``numItems``], and the columns that hold a 1
    are chosen uniformly at random without replacement. The generator uses ``numpy.random``, so that
    ``numpy.random.seed`` makes the output reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.syntheticDataGenerator.BinaryDatabase import BinaryDatabase
    >>> np.random.seed(0)
    >>> generator = BinaryDatabase(4, 3, 6)
    >>> generator.create()
    >>> generator.getTransactions()
       item1  item2  item3  item4  item5  item6
    0      1      0      1      0      1      0
    1      0      1      1      1      1      0
    2      0      0      1      1      0      1
    3      0      0      1      1      1      0
    >>> generator.save("binaryDatabase.txt")
    >>> print(open("binaryDatabase.txt").read().splitlines()[0])
    1	0	1	0	1	0

    From a terminal, the program generates the database and, if ``outputFile`` is given, writes it; the optional
    ``sep`` comes before ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.extras.syntheticDataGenerator.BinaryDatabase databaseSize avgItemsPerTransaction numItems [sep] [outputFile]
    """

    def __init__(self, databaseSize, avgItemsPerTransaction, numItems, sep="\t") -> None:

        self.databaseSize = databaseSize
        self.avgItemsPerTransaction = avgItemsPerTransaction
        self.numItems = numItems
        self.sep = sep
        self._matrix = None
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()

    @staticmethod
    def _generateArray(databaseSize, avgItemsPerTransaction):
        """
        Generate per-row 1-counts whose average equals avgItemsPerTransaction (same weighting scheme used by
        the other synthetic generators in this package).
        """
        transactionSize = np.random.rand(databaseSize)
        sumTransactions = np.sum(transactionSize)
        weights = transactionSize / sumTransactions
        sumResultant = avgItemsPerTransaction * databaseSize
        valuesInt = np.round(weights * sumResultant).astype(int)

        indexZero = np.where(valuesInt == 0)[0]
        for i in indexZero:
            valuesInt[i] += 1
        return valuesInt

    def create(self) -> None:
        """Generate the binary database as a (databaseSize, numItems) 0/1 matrix.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        counts = self._generateArray(self.databaseSize, self.avgItemsPerTransaction)
        # A transaction cannot hold more distinct items than exist.
        counts = np.clip(counts, 1, self.numItems)

        matrix = np.zeros((self.databaseSize, self.numItems), dtype=np.uint8)
        for i in range(self.databaseSize):
            chosen = np.random.choice(self.numItems, counts[i], replace=False)
            matrix[i, chosen] = 1
        self._matrix = matrix
        self._endTime = time.time()

    def save(self, filename) -> None:
        """Write the binary database to a text file.

        Every line holds one transaction as ``numItems`` 0/1 values separated by ``sep``; the file has no header.

        Parameters
        ----------
        filename : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(filename, 'w') as f:
            for row in self._matrix:
                f.write(str(self.sep).join(map(str, row.tolist())) + '\n')

    def getTransactions(self) -> pd.DataFrame:
        """Return the binary database as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame of shape (databaseSize, numItems) with the columns ``item1``, ..., ``itemN`` and 0/1 values of type uint8.
        """
        columns = ["item" + str(j + 1) for j in range(self.numItems)]
        return pd.DataFrame(self._matrix, columns=columns)

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) of the process.

        Returns
        -------
        float
            USS memory of the current process, in bytes, measured when this method is called.
        """
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) of the process.

        Returns
        -------
        float
            RSS memory of the current process, in bytes, measured when this method is called.
        """
        process = psutil.Process(os.getpid())
        self._memoryRSS = process.memory_info().rss
        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the time taken by :meth:`create`.

        Returns
        -------
        float
            Wall-clock time of the last call of :meth:`create`, in seconds.
        """
        return self._endTime - self._startTime


if __name__ == "__main__":
    if len(sys.argv) == 5:
        obj = BinaryDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
        obj.create()
        obj.save(sys.argv[4])
        print("Total Memory in USS:", obj.getMemoryUSS())
        print("Total Memory in RSS", obj.getMemoryRSS())
        print("Total ExecutionTime in seconds:", obj.getRuntime())
    elif len(sys.argv) == 6:
        obj = BinaryDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
        obj.create()
        obj.save(sys.argv[5])
        print("Total Memory in USS:", obj.getMemoryUSS())
        print("Total Memory in RSS", obj.getMemoryRSS())
        print("Total ExecutionTime in seconds:", obj.getRuntime())
    elif len(sys.argv) == 4:
        obj = BinaryDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
        obj.create()
        print("Total Memory in USS:", obj.getMemoryUSS())
        print("Total Memory in RSS", obj.getMemoryRSS())
        print("Total ExecutionTime in seconds:", obj.getRuntime())
    else:
        raise ValueError(
            "Invalid number of arguments. Args: <databaseSize> <avgItemsPerTransaction> <numItems> <filename> "
            "or Args: <databaseSize> <avgItemsPerTransaction> <numItems> <sep> <filename>")
