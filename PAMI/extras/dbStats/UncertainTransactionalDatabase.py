"""UncertainTransactionalDatabase: statistics of an uncertain transactional database.

The statistics are computed by the class :class:`UncertainTransactionalDatabase`.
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
import os
import sys
import statistics
import pandas as pd
import validators
import numpy as np
from urllib.request import urlopen
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from PAMI.extras.dbStats._density import matrixCells as _matrixCells
from PAMI.extras.dbStats._frequencyRanges import frequencyRanges as _frequencyRanges
import PAMI.extras.graph.plotLineGraphFromDictionary as plt

class UncertainTransactionalDatabase:
    r"""Statistics of an uncertain transactional database.

    In an uncertain transactional database every item of a transaction carries the probability of its existence. The
    class reports the number of transactions, the number of distinct items, the minimum, average and maximum transaction
    length, their spread, the sparsity and the frequency of every item. The probabilities are read but not used: every
    statistic counts the occurrences of the items, as for a transactional database.

    Parameters
    ----------
    inputFile : str or pandas.DataFrame
        Input database: the name or URL of a text file, or a data frame. In a file, every line is one transaction of the
        form ``item1<sep>item2<sep>...:p1<sep>p2<sep>...``; only the part before the first colon, the items, is used,
        and the transaction identifier is the line number, starting at 1. A data frame must have the columns ``tid`` and
        ``Transactions`` (or ``tid`` and ``Patterns``), where every cell of ``Transactions`` is a list of items; for
        other data frames :meth:`run` raises ``ValueError``.
    sep : str, default='\t'
        Separator of the items (and of the probabilities) in a line of a text file.

    Attributes
    ----------
    database : dict of int to list of str
        The items of every transaction, keyed by transaction identifier; filled by :meth:`run`.
    lengthList : list of int
        The length of every transaction, in the order of ``database``.

    See Also
    --------
    PAMI.extras.dbStats.TransactionalDatabase.TransactionalDatabase : Statistics of a transactional database.
    PAMI.extras.dbStats.UncertainTemporalDatabase.UncertainTemporalDatabase : Statistics of an uncertain temporal
        database.

    Notes
    -----
    Let :math:`D = \{t_1, \ldots, t_n\}` be a database of :math:`n` transactions over a set of items :math:`I`. The
    length of a transaction is :math:`|t_k|`, and the frequency of an item is the number of transactions that contain
    it. The sparsity of the database is the proportion of empty cells of its binary transaction-by-item matrix,

    .. math:: sparsity(D) = 1 - \frac{\sum_{k=1}^{n} |t_k|}{n \cdot |I|}.

    :meth:`getStandardDeviationTransactionLength` and :meth:`getVarianceTransactionLength` return the population
    standard deviation and the population variance (divisor :math:`n`) of the transaction lengths.

    Examples
    --------
    >>> from PAMI.extras.dbStats.UncertainTransactionalDatabase import UncertainTransactionalDatabase
    >>> _ = open("uncertain.txt", "w").write("a\tb:0.9\t0.6\nb\tc\td:0.5\t0.4\t0.8\na\tc:0.7\t0.2\n")
    >>> stats = UncertainTransactionalDatabase("uncertain.txt", sep="\t")
    >>> stats.run()
    >>> stats.database
    {1: ['a', 'b'], 2: ['b', 'c', 'd'], 3: ['a', 'c']}
    >>> stats.printStats()
    Database size (total no of transactions) : 3
    Number of items : 4
    Minimum Transaction Size : 2
    Average Transaction Size : 2.3333333333333335
    Maximum Transaction Size : 3
    Standard Deviation Transaction Size : 0.4714045207910317
    Variance in Transaction Sizes : 0.2222222222222222
    Sparsity : 0.4166666666666667

    From a terminal, the program prints the statistics of ``inputFile`` and plots them:

    .. code-block:: console

       $ python -m PAMI.extras.dbStats.UncertainTransactionalDatabase inputFile sep
    """

    def __init__(self, inputFile: str, sep: str='\t') -> None:
        self.inputFile = os.fspath(inputFile) if isinstance(inputFile, os.PathLike) else inputFile
        self.lengthList = []
        self.sep = sep
        self.database = {}

    def run(self) -> None:
        """Read the database; call it before any other method.

        Returns
        -------
        None
        """
        self.readDatabase()

    def readDatabase(self) -> None:
        """Read the items of the input database into :attr:`database` and :attr:`lengthList`.

        A file that cannot be opened prints ``File Not Found`` and ends the program. In a local file the items are
        neither stripped nor filtered, so that two consecutive separators give an empty item.

        Returns
        -------
        None
        """
        # self.creatingItemSets()
        numberOfTransaction = 0
        if isinstance(self.inputFile, pd.DataFrame):
            i = self.inputFile.columns.values.tolist()
            if 'tid' not in i or ('Transactions' not in i and 'Patterns' not in i):
                raise ValueError("the data frame needs the columns 'tid' and 'Transactions' (or 'Patterns'); "
                                 "found " + str(i))
            column = 'Transactions' if 'Transactions' in i else 'Patterns'
            self.database = dict(zip(self.inputFile['tid'], self.inputFile[column]))
        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                data = urlopen(self.inputFile)
                for line in data:
                    if not line.strip():
                        continue                                         # as the uncertain miners
                    numberOfTransaction += 1
                    line = line.strip()
                    line = line.decode("utf-8")
                    temp = line.split(':')
                    temp1 = [i.rstrip() for i in temp[0].split(self.sep)]
                    temp1 = [x for x in temp1 if x]
                    self.database[numberOfTransaction] = temp1
            else:
                try:
                    with open(self.inputFile, 'r', encoding='utf-8') as f:
                        for line in f:
                            if not line.strip():
                                continue                                         # as the uncertain miners
                            numberOfTransaction += 1
                            line = line.strip()
                            temp = line.split(':')
                            temp1 = [i.strip() for i in temp[0].split(self.sep)]
                            temp1 = [x for x in temp1 if x]
                            self.database[numberOfTransaction] = temp1
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
        self.lengthList = [len(s) for s in self.database.values()]

    def getDatabaseSize(self) -> int:
        """Return the number of transactions.

        Returns
        -------
        int
            Number of transactions of the database.
        """
        return len(self.database)

    def getTotalNumberOfItems(self) -> int:
        """Return the number of distinct items.

        Returns
        -------
        int
            Number of distinct items of the database.
        """
        return len(self.getSortedListOfItemFrequencies())

    def getMinimumTransactionLength(self) -> int:
        """Return the length of the shortest transaction.

        Returns
        -------
        int
            Minimum number of items in a transaction.
        """
        return min(self.lengthList)

    def getAverageTransactionLength(self) -> float:
        """Return the average transaction length.

        Returns
        -------
        float
            Sum of the transaction lengths divided by the number of transactions.
        """
        totalLength = sum(self.lengthList)
        return totalLength / len(self.database)

    def getMaximumTransactionLength(self) -> int:
        """Return the length of the longest transaction.

        Returns
        -------
        int
            Maximum number of items in a transaction.
        """
        return max(self.lengthList)

    def getStandardDeviationTransactionLength(self) -> float:
        """Return the standard deviation of the transaction lengths.

        Returns
        -------
        float
            Population standard deviation (divisor :math:`n`) of the transaction lengths.
        """
        return statistics.pstdev(self.lengthList)

    def getVarianceTransactionLength(self) -> float:
        """Return the variance of the transaction lengths.

        Returns
        -------
        float
            Population variance (divisor :math:`n`) of the transaction lengths.
        """
        return statistics.pvariance(self.lengthList)

    def getNumberOfItems(self) -> int:
        """Return the number of distinct items.

        Returns
        -------
        int
            Number of distinct items; the same as :meth:`getTotalNumberOfItems`.
        """
        return len(self.getSortedListOfItemFrequencies())

    def convertDataIntoMatrix(self) -> np.ndarray:
        """Return the binary item-by-transaction matrix of the database.

        Returns
        -------
        numpy.ndarray
            Array of shape (number of items, number of transactions); entry :math:`(i, k)` is 1 if transaction :math:`k`
            contains the :math:`i`-th item in the order of :meth:`getSortedListOfItemFrequencies`, else 0.
        """
        singleItems = self.getSortedListOfItemFrequencies()
        # big_array = np.zeros((self.getDatabaseSize(), len(self.getSortedListOfItemFrequencies())))
        itemsets = {}
        for i in self.database:
            for item in singleItems:
                if item in itemsets:
                    if item in self.database[i]:
                        itemsets[item].append(1)
                    else:
                        itemsets[item].append(0)
                else:
                    if item in self.database[i]:
                        itemsets[item] = [1]
                    else:
                        itemsets[item] = [0]
        # new = pd.DataFrame.from_dict(itemsets)
        data = list(itemsets.values())
        an_array = np.array(data)
        return an_array

    def getSparsity(self) -> float:
        """Return the sparsity of the database.

        Returns
        -------
        float
            Proportion of empty cells of the transaction-by-item matrix, in [0, 1].
        """
        filledCells, totalCells = _matrixCells(self.database)
        return (totalCells - filledCells) / totalCells

    def getDensity(self) -> float:
        """Return the density of the database.

        Returns
        -------
        float
            Proportion of non-empty cells of the transaction-by-item matrix, in [0, 1]; equal to ``1 - getSparsity()``.
        """
        filledCells, totalCells = _matrixCells(self.database)
        return filledCells / totalCells

    def getSortedListOfItemFrequencies(self) -> dict:
        """Return the frequency of every item, most frequent first.

        Returns
        -------
        dict of str to int
            Maps every item to the number of transactions that contain it, in decreasing order of frequency.
        """
        itemFrequencies = {}
        for tid in self.database:
            for item in dict.fromkeys(self.database[tid]):
                itemFrequencies[item] = itemFrequencies.get(item, 0)
                itemFrequencies[item] += 1
        return {k: v for k, v in sorted(itemFrequencies.items(), key=lambda x: x[1], reverse=True)}

    def getFrequenciesInRange(self, numberOfRanges: int = 6) -> dict:
        """Return the number of items in equal-width ranges of item frequency.

        Parameters
        ----------
        numberOfRanges : int, default=6
            Number of ranges into which (0, maximum frequency] is divided.

        Returns
        -------
        dict of int to int
            Maps the inclusive upper bound of every range to the number of items whose frequency lies in it.
        """
        return _frequencyRanges(self.getSortedListOfItemFrequencies().values(), numberOfRanges)

    def getTransanctionalLengthDistribution(self) -> dict:
        """Return the distribution of the transaction lengths.

        Returns
        -------
        dict of int to int
            Maps every transaction length to the number of transactions of that length, in increasing order of length.
        """
        transactionLength = {}
        for length in self.lengthList:
            transactionLength[length] = transactionLength.get(length, 0)
            transactionLength[length] += 1
        return {k: v for k, v in sorted(transactionLength.items(), key=lambda x: x[0])}

    def save(self, data: dict, outputFile: str) -> None:
        """Write a dictionary to a text file, one ``key<TAB>value`` pair per line.

        Parameters
        ----------
        data : dict
            The data to write, e.g. the result of :meth:`getSortedListOfItemFrequencies`.
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(outputFile, 'w') as f:
            for key, value in data.items():
                f.write(f'{key}\t{value}\n')

    def printStats(self) -> None:
        """Print the main statistics of the database.

        Returns
        -------
        None
        """
        print(f'Database size (total no of transactions) : {self.getDatabaseSize()}')
        print(f'Number of items : {self.getNumberOfItems()}')
        print(f'Minimum Transaction Size : {self.getMinimumTransactionLength()}')
        print(f'Average Transaction Size : {self.getAverageTransactionLength()}')
        print(f'Maximum Transaction Size : {self.getMaximumTransactionLength()}')
        print(f'Standard Deviation Transaction Size : {self.getStandardDeviationTransactionLength()}')
        print(f'Variance in Transaction Sizes : {self.getVarianceTransactionLength()}')
        print(f'Sparsity : {self.getSparsity()}')

    def plotGraphs(self) -> None:
        """Plot the item frequency ranges and the transaction-length distribution.

        Returns
        -------
        None
        """
        itemFrequencies = self.getFrequenciesInRange()
        transactionLength = self.getTransanctionalLengthDistribution()
        plt.plotLineGraphFromDictionary(itemFrequencies, 100, 0, 'Frequency', 'No of items', 'frequency')
        plt.plotLineGraphFromDictionary(transactionLength, 100, 0, 'transaction length', 'transaction length', 'frequency')


if __name__ == '__main__':

    obj = UncertainTransactionalDatabase(sys.argv[1],sys.argv[2])
    obj.run()
    obj.printStats()
    obj.plotGraphs()
