"""GeoreferencedTransactionalDatabase: statistics of a geo-referenced transactional database.

The statistics are computed by the class :class:`GeoreferencedTransactionalDatabase`.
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

import sys
import statistics
import pandas as pd
import validators
import numpy as np
from urllib.request import urlopen
from typing import List, Dict, Tuple, Set, Union, Any, Generator
import PAMI.extras.graph.plotLineGraphFromDictionary as plt


class GeoreferencedTransactionalDatabase:
    r"""Statistics of a geo-referenced transactional database.

    In a geo-referenced transactional database every item is a spatial object, written as a point such as ``Point(139.7
    35.6)``, and every transaction is a set of such items. The class reports the number of transactions, the number of
    distinct items, the minimum, average and maximum transaction length, their spread, the sparsity and the frequency of
    every item. The coordinates are not parsed: an item is the text of the point, so that the statistics are those of
    :class:`PAMI.extras.dbStats.TransactionalDatabase.TransactionalDatabase` applied to the point names.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input database: the name or URL of a text file, or a data frame. In a file, every line is one transaction and
        its items are separated by ``sep``; empty fields are ignored and the transaction identifier is the line number,
        starting at 1. A data frame must have the columns ``tid`` and ``Transactions`` (or ``tid`` and ``Patterns``),
        where every cell of ``Transactions`` is a list of items; other data frames are read as an empty database.
    sep : str, default='\t'
        Separator of the items in a line of a text file. It must differ from the space inside ``Point(x y)``.

    Attributes
    ----------
    database : dict of int to list of str
        The transactions, keyed by transaction identifier; filled by :meth:`run`.
    lengthList : list of int
        The length of every transaction, in the order of ``database``.

    See Also
    --------
    PAMI.extras.dbStats.TransactionalDatabase.TransactionalDatabase : Statistics of a transactional database.
    PAMI.extras.dbStats.GeoreferencedTemporalDatabase.GeoreferencedTemporalDatabase : Statistics of a
        geo-referenced temporal database.

    Notes
    -----
    Let :math:`D = \{t_1, \ldots, t_n\}` be a database of :math:`n` transactions over a set of items :math:`I`. The
    length of a transaction is :math:`|t_k|`, and the frequency of an item is the number of transactions that contain
    it. The sparsity of the database is the proportion of empty cells of its binary transaction-by-item matrix,

    .. math:: sparsity(D) = 1 - \frac{\sum_{k=1}^{n} |t_k|}{n \cdot |I|}.

    :meth:`getStandardDeviationTransactionLength` returns the population standard deviation of the transaction lengths,
    whereas :meth:`getVarianceTransactionLength` returns the sample variance (divisor :math:`n-1`).

    Examples
    --------
    >>> from PAMI.extras.dbStats.GeoreferencedTransactionalDatabase import GeoreferencedTransactionalDatabase
    >>> _ = open("geoTransactions.txt", "w").write(
    ...     "Point(0 0)\tPoint(0 1)\nPoint(0 1)\tPoint(1 1)\tPoint(2 2)\nPoint(0 0)\tPoint(0 1)\n")
    >>> stats = GeoreferencedTransactionalDatabase("geoTransactions.txt", sep="\t")
    >>> stats.run()
    >>> stats.printStats()
    Database size (total no of transactions) : 3
    Number of items : 4
    Minimum Transaction Size : 2
    Average Transaction Size : 2.3333333333333335
    Maximum Transaction Size : 3
    Standard Deviation Transaction Size : 0.4714045207910317
    Variance in Transaction Sizes : 0.3333333333333333
    Sparsity : 0.4166666666666667
    >>> stats.getSortedListOfItemFrequencies()
    {'Point(0 1)': 3, 'Point(0 0)': 2, 'Point(1 1)': 1, 'Point(2 2)': 1}
    """

    def __init__(self, iFile: Union[str, pd.DataFrame], sep: str = '\t') -> None:
        self.inputFile = iFile
        self.lengthList = []
        self.sep = sep
        self.database = {}
        self.itemFrequencies = {}

    def run(self) -> None:
        """Read the database; call it before any other method.

        Returns
        -------
        None
        """
        self.readDatabase()

    def readDatabase(self) -> None:
        """Read the input database into :attr:`database` and :attr:`lengthList`.

        A file that cannot be opened prints ``File Not Found`` and ends the program.

        Returns
        -------
        None
        """
        # self.creatingItemSets()
        numberOfTransaction = 0
        if isinstance(self.inputFile, pd.DataFrame):
            if self.inputFile.empty:
                print("its empty..")
            i = self.inputFile.columns.values.tolist()
            if 'tid' in i and 'Transactions' in i:
                self.database = self.inputFile.set_index('tid').T.to_dict(orient='records')[0]
            if 'tid' in i and 'Patterns' in i:
                self.database = self.inputFile.set_index('tid').T.to_dict(orient='records')[0]
        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                data = urlopen(self.inputFile)
                for line in data:
                    numberOfTransaction += 1
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self.sep)]
                    temp = [x for x in temp if x]
                    self.database[numberOfTransaction] = temp
            else:
                try:
                    with open(self.inputFile, 'r', encoding='utf-8') as f:
                        for line in f:
                            numberOfTransaction += 1
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self.sep)]
                            temp = [x for x in temp if x]
                            self.database[numberOfTransaction] = temp
                except IOError:
                    print("File Not Found")
                    quit()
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
            Sample variance (divisor :math:`n-1`) of the transaction lengths.
        """
        return statistics.variance(self.lengthList)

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
        # big_array = self.convertDataIntoMatrix()
        # n_zeros = np.count_nonzero(big_array == 0)
        # return n_zeros / big_array.size

        totalCells = self.getDatabaseSize() * self.getTotalNumberOfItems()
        totalNonZeroCells = sum(self.lengthList)

        return (totalCells - totalNonZeroCells) / totalCells

    def getDensity(self) -> float:
        """Return the density of the database.

        Returns
        -------
        float
            Proportion of non-empty cells of the transaction-by-item matrix, in [0, 1]; equal to ``1 - getSparsity()``.
        """
        big_array = self.convertDataIntoMatrix()
        n_zeros = np.count_nonzero(big_array != 0)
        return n_zeros / big_array.size

    def getSortedListOfItemFrequencies(self) -> dict:
        """Return the frequency of every item, most frequent first.

        Returns
        -------
        dict of str to int
            Maps every item to the number of transactions that contain it, in decreasing order of frequency.
        """
        itemFrequencies = {}
        for tid in self.database:
            for item in self.database[tid]:
                itemFrequencies[item] = itemFrequencies.get(item, 0)
                itemFrequencies[item] += 1
        self.itemFrequencies = {k: v for k, v in sorted(itemFrequencies.items(), key=lambda x: x[1], reverse=True)}
        return self.itemFrequencies

    def getFrequenciesInRange(self) -> dict:
        r"""Return the number of items in five ranges of item frequency.

        The bounds are :math:`b_j = \lfloor j \cdot m / 6 \rfloor`, :math:`j = 1, \ldots, 5`, where :math:`m` is the
        maximum item frequency; the ranges are the open intervals :math:`(0, b_1)` and :math:`(b_{j-1}, b_j)`, so that a
        value equal to a bound or greater than :math:`b_5` is not counted.

        Returns
        -------
        dict of int to int
            Maps the number of items in a range to the upper bound :math:`b_j` of the range. Since the number is the
            key, ranges with the same number of items overwrite one another.
        """
        fre = self.getSortedListOfItemFrequencies()
        rangeFrequencies = {}
        maximum = max([i for i in fre.values()])
        values = [int(i * maximum / 6) for i in range(1, 6)]
        va = len({key: val for key, val in fre.items() if 0 < val < values[0]})
        rangeFrequencies[va] = values[0]
        for i in range(1, len(values)):
            va = len({key: val for key, val in fre.items() if values[i] > val > values[i - 1]})
            rangeFrequencies[va] = values[i]
        return rangeFrequencies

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
        # itemFrequencies = self.getFrequenciesInRange()
        """Plot the item frequencies and the transaction-length distribution.

        The item frequencies are those of the last call of :meth:`getSortedListOfItemFrequencies` (made, e.g., by
        :meth:`printStats`).

        Returns
        -------
        None
        """
        transactionLength = self.getTransanctionalLengthDistribution()
        plt.plotLineGraphFromDictionary(self.itemFrequencies, 100, 0, 'Frequency', 'No of items', 'frequency')
        plt.plotLineGraphFromDictionary(transactionLength, 100, 0, 'transaction length', 'transaction length',
                                        'frequency')


# if __name__ == '__main__':
#     data = {'tid': [1, 2, 3, 4, 5, 6, 7],
# 
#             'Transactions': [['a', 'd', 'e'], ['b', 'a', 'f', 'g', 'h'], ['b', 'a', 'd', 'f'], ['b', 'a', 'c'],
#                              ['a', 'd', 'g', 'k'],
# 
#                              ['b', 'd', 'g', 'c', 'i'], ['b', 'd', 'g', 'e', 'j']]}
# 
#     # data = pd.DataFrame.from_dict('transactional_T10I4D100K.csv')
#     import PAMI.extras.graph.plotLineGraphFromDictionary as plt
#     import pandas as pd
# 
#     # obj = TransactionalDatabase(data)
#     obj = TransactionalDatabase(sys.argv[1], sys.argv[2])
#     obj = TransactionalDatabase(pd.DataFrame(data))
#     obj.run()
#     obj.printStats()
#     obj.plotGraphs()



