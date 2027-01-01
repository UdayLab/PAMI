"""TransactionalDatabase: generator of synthetic transactional databases.

The generator is implemented by the class :class:`TransactionalDatabase`.
"""

import numpy as np
import pandas as pd
import sys, psutil, os, time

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


class TransactionalDatabase:
    r"""Generator of a synthetic transactional database.

    The generator creates a database of ``databaseSize`` transactions over the items 1, ..., ``numItems``, whose average
    transaction length is approximately ``avgItemsPerTransaction``. Such databases are used to test the frequent-pattern
    miners and to measure how their runtime and memory grow with the size of the database, the number of items and the
    transaction length.

    Parameters
    ----------
    databaseSize : int
        Number of transactions.
    avgItemsPerTransaction : int or float
        Desired average number of items per transaction; the realised average is approximate (see Notes).
    numItems : int
        Number of items; the items are the integers 1, ..., ``numItems``.
    sep : str, default='\t'
        Separator of the items in a line of the file written by :meth:`save`.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.TemporalDatabase.TemporalDatabase : Transactions with timestamps.
    PAMI.extras.syntheticDataGenerator.BinaryDatabase.BinaryDatabase : The same lengths as a 0/1 matrix.
    PAMI.extras.dbStats.TransactionalDatabase.TransactionalDatabase : Statistics of the generated database.

    Notes
    -----
    The number of items of every transaction is drawn by a weighting scheme: :math:`n` values
    :math:`u_1, \ldots, u_n` are drawn uniformly from [0, 1), and transaction :math:`k` receives
    :math:`\mathrm{round}(u_k \cdot avg \cdot n / \sum_j u_j)` items, where :math:`avg` is ``avgItemsPerTransaction``;
    a transaction that receives 0 items receives 1 instead. The average length is therefore approximately, not
    exactly, :math:`avg`, and the lengths vary widely (from 1 to several times :math:`avg`). As in :class:`~PAMI.extras.syntheticDataGenerator.BinaryDatabase.BinaryDatabase`, the
    length is then clipped to [1, ``numItems``]. The items of a transaction are chosen uniformly at random without
    replacement, so that a transaction never repeats an item. The generator uses ``numpy.random``, so that ``numpy.random.seed`` makes the
    output reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.syntheticDataGenerator.TransactionalDatabase import TransactionalDatabase
    >>> np.random.seed(0)
    >>> generator = TransactionalDatabase(5, 3, 8)
    >>> generator.create()
    >>> generator.save("transactionalDatabase.txt")
    >>> print(open("transactionalDatabase.txt").read())
    2	7	4
    6	3	4	5
    3	6	7
    5	6	2
    5	3
    <BLANKLINE>
    >>> generator.getTransactions().shape
    (5, 1)

    From a terminal, the program generates the database and, if ``outputFile`` is given, writes it; the optional
    ``sep`` comes before ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.extras.syntheticDataGenerator.TransactionalDatabase databaseSize avgItemsPerTransaction numItems [sep] [outputFile]
    """

    def __init__(self, databaseSize, avgItemsPerTransaction, numItems,sep = "\t") -> None:


        self.databaseSize = databaseSize
        self.avgItemsPerTransaction = avgItemsPerTransaction
        self.numItems = numItems
        self._itemIds = np.arange(1, numItems + 1)
        self.sep = sep
        self.db = []
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()


    @staticmethod
    def _generateArray(databaseSize, avgItemsPerTransaction):

        #generating random numbers with size of dataBaseSize
        transactionSize = np.random.rand(databaseSize)

        #sum of the values in the transactionSize array - sumTransactions
        sumTransactions = np.sum(transactionSize)

        #weights of the values in the array - transactionSize
        weights = transactionSize/sumTransactions

        #sumResultant -> whose average is equal to averageItemsPerTransaction's value
        sumResultant = avgItemsPerTransaction*databaseSize

        #Getting new values whose average is averageItemsPerTransaction
        newValues = np.round(weights*sumResultant)

        #changing the values in numpy array to int
        valuesInt = newValues.astype(int)

        #finding if there are any 0's in the array
        indexZero = np.where(valuesInt==0)[0]

        #Adding +1 to the transactions which have 0
        if len(indexZero)==0:
            return valuesInt
        else:
            for i in indexZero:
                valuesInt[i]+=1

        return valuesInt

    def create(self):
        """Generate the transactions and store them in :attr:`db`, replacing those of an earlier call.

        The runtime and the memory of the process are recorded at the end.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        self.db = []
        noofItemsperTrans = self._generateArray(self.databaseSize, self.avgItemsPerTransaction)
        # A transaction cannot hold more distinct items than exist.
        noofItemsperTrans = np.clip(noofItemsperTrans, 1, self.numItems)
        for i in range(self.databaseSize):
            self.db.append(np.random.choice(self._itemIds, noofItemsperTrans[i], replace=False))
        self._endTime = time.time()
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def save(self, filename):
        """Write the transactions to a text file, one transaction per line.

        Parameters
        ----------
        filename : str
            Name of the output file; the items of a line are separated by ``sep``.

        Returns
        -------
        None
        """
        with open(filename, 'w', encoding='utf-8') as f:
            for line in self.db:
                f.write(str(self.sep).join(map(str, line)) + '\n')


    def getTransactions(self):
        """Return the transactions as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame with one column, ``Transactions``, whose cells are numpy arrays of item numbers.
        """
        transactions = []
        for line in self.db:
            transactions.append(line)

        dataFrame = pd.DataFrame([transactions], index=['Transactions']).T
        return dataFrame


    def getMemoryUSS(self) -> float:

        """Return the unique set size (USS) recorded by the generation.

        Returns
        -------
        float
            USS memory of the process, in bytes, measured at the end of :meth:`create`.
        """
        return self._memoryUSS

    def getMemoryRSS(self) -> float:

        """Return the resident set size (RSS) recorded by the generation.

        Returns
        -------
        float
            RSS memory of the process, in bytes, measured at the end of :meth:`create`.
        """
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
        obj = TransactionalDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
        obj.create()
        obj.save(sys.argv[4])
        print("Total Memory in USS:", obj.getMemoryUSS())
        print("Total Memory in RSS", obj.getMemoryRSS())
        print("Total ExecutionTime in seconds:", obj.getRuntime())
    elif len(sys.argv) == 6:
        obj = TransactionalDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
        obj.create()
        obj.save(sys.argv[5])
        print("Total Memory in USS:", obj.getMemoryUSS())
        print("Total Memory in RSS", obj.getMemoryRSS())
        print("Total ExecutionTime in seconds:", obj.getRuntime())
    elif len(sys.argv) == 4:
        obj = TransactionalDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
        obj.create()
        print("Total Memory in USS:", obj.getMemoryUSS())
        print("Total Memory in RSS", obj.getMemoryRSS())
        print("Total ExecutionTime in seconds:", obj.getRuntime())
    else:
        print("Usage: python TransactionalDatabase.py databaseSize avgItemsPerTransaction numItems [sep] [outputFile]")
        sys.exit(1)

