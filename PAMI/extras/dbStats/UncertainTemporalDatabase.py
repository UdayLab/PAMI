"""UncertainTemporalDatabase: statistics of an uncertain temporal database.

The statistics are computed by the class :class:`UncertainTemporalDatabase`.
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
from PAMI.extras.dbStats._frequencyRanges import frequencyRanges as _frequencyRanges
from PAMI.extras.dbStats._temporalStats import readTemporalDatabase as _readTemporalDatabase, \
    interArrivalPeriods as _interArrivalPeriods, itemPeriodicities as _itemPeriodicities, \
    timeStampCounts as _timeStampCounts
from typing import List, Dict, Tuple, Set, Union, Any, Generator
import PAMI.extras.graph.plotLineGraphFromDictionary as plt


class UncertainTemporalDatabase:
    r"""Statistics of an uncertain temporal database.

    In an uncertain temporal database every transaction has a time stamp and every item carries the probability of its
    existence. The class reports the number of transactions and items, the transaction lengths, the sparsity, the item
    frequencies, the inter-arrival periods of the transactions and the number of transactions per time stamp. The
    probabilities are read but not used.

    Parameters
    ----------
    inputFile : str
        Name or URL of the input text file. Every line is one transaction of the form
        ``ts<sep>item1<sep>item2<sep>...:p1<sep>p2<sep>...``, whose first field is an integer time stamp; only the part
        before the first colon is used, and empty fields and empty lines are ignored. A data frame must have a
        time-stamp column ``ts`` (or ``TS``) and a column ``Transactions`` (or ``Patterns``) whose cells are lists of
        items; otherwise :meth:`run` raises ``ValueError``.
    sep : str, default='\t'
        Separator of the time stamp, the items and the probabilities in a line.

    Attributes
    ----------
    database : dict of int to list of str
        The items of every transaction, keyed by its line number (starting at 1); filled by :meth:`run`.
    timeStamps : dict of int to int
        The time stamp of every transaction, with the keys of ``database``.
    periodList : list of int
        The inter-arrival periods of the transactions.
    timeStampCount : dict of int to int
        The number of transactions counted for every time stamp.

    See Also
    --------
    PAMI.extras.dbStats.TemporalDatabase.TemporalDatabase : Statistics of a temporal database.
    PAMI.extras.dbStats.UncertainTransactionalDatabase.UncertainTransactionalDatabase : Statistics of an uncertain
        transactional database.

    Notes
    -----
    Let :math:`ts_1 \le \cdots \le ts_n` be the time stamps of the transactions in increasing order. The inter-arrival
    periods are :math:`ts_1 - 0, ts_2 - ts_1, \ldots, ts_n - ts_{n-1}`. The other statistics are defined as for a
    transactional database:

    Let :math:`D = \{t_1, \ldots, t_n\}` be a database of :math:`n` transactions over a set of items :math:`I`. The
    length of a transaction is :math:`|t_k|`, and the frequency of an item is the number of transactions that contain
    it. The sparsity of the database is the proportion of empty cells of its binary transaction-by-item matrix,

    .. math:: sparsity(D) = 1 - \frac{\sum_{k=1}^{n} |t_k|}{n \cdot |I|}.

    :meth:`getStandardDeviationTransactionLength` and :meth:`getVarianceTransactionLength` return the population
    standard deviation and the population variance (divisor :math:`n`) of the transaction lengths.

    Examples
    --------
    >>> from PAMI.extras.dbStats.UncertainTemporalDatabase import UncertainTemporalDatabase
    >>> _ = open("uncertainTemporal.txt", "w").write(
    ...     "1\ta\tb:0.9\t0.6\n3\tb\tc\td:0.5\t0.4\t0.8\n4\ta\tc:0.7\t0.2\n")
    >>> stats = UncertainTemporalDatabase("uncertainTemporal.txt", sep="\t")
    >>> stats.run()
    >>> stats.printStats()
    Database size : 3
    Number of items : 4
    Minimum Transaction Size : 2
    Average Transaction Size : 2.3333333333333335
    Maximum Transaction Size : 3
    Minimum period : 1
    Average period : 1.3333333333333333
    Maximum period : 2
    Standard Deviation Transaction Size : 0.4714045207910317
    Variance : 0.2222222222222222
    Sparsity : 0.4166666666666667
    >>> stats.getNumberOfTransactionsPerTimestamp()
    {1: 1, 2: 0, 3: 1, 4: 1}

    From a terminal, the program prints the statistics of ``inputFile`` and plots them:

    .. code-block:: console

       $ python -m PAMI.extras.dbStats.UncertainTemporalDatabase inputFile sep
    """

    def __init__(self, inputFile: str, sep: str='\t') -> None:
        self.inputFile = inputFile
        self.database = {}
        self.lengthList = []
        self.timeStampCount = {}
        self.timeStamps = {}
        self.periodList = []
        self.sep = sep

    def run(self) -> None:
        """Read the database; call it before any other method.

        Returns
        -------
        None
        """
        self.readDatabase()

    def readDatabase(self) -> None:
        """Read the input database and compute the inter-arrival periods and the number of transactions per time stamp.

        A file that cannot be opened prints ``File Not Found`` and ends the program.

        Returns
        -------
        None
        """
        self.database, self.timeStamps = _readTemporalDatabase(self.inputFile, self.sep, uncertain=True)
        self.lengthList = [len(s) for s in self.database.values()]
        self.timeStampCount = _timeStampCounts(self.timeStamps)
        self.periodList = _interArrivalPeriods(self.timeStamps)


    def getDatabaseSize(self) -> int:
        """Return the number of transactions.

        Returns
        -------
        int
            Number of transactions of the database.
        """
        return len(self.database)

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

    def convertDataIntoMatrix(self) -> np.ndarray:
        """Return the binary item-by-transaction matrix of the database.

        Returns
        -------
        numpy.ndarray
            Array of shape (number of items, number of transactions); entry :math:`(i, k)` is 1 if transaction :math:`k`
            contains the :math:`i`-th item in the order of :meth:`getSortedListOfItemFrequencies`, else 0.
        """
        singleItems = self.getSortedListOfItemFrequencies()
        itemsets = {}
        for tid in self.database:
            for item in singleItems:
                if item in itemsets:
                    if item in self.database[tid]:
                        itemsets[item].append(1)
                    else:
                        itemsets[item].append(0)
                else:
                    if item in self.database[tid]:
                        itemsets[item] = [1]
                    else:
                        itemsets[item] = [0]
        data_ = list(itemsets.values())
        an_array = np.array(data_)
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
        n_ones = np.count_nonzero(big_array == 1)
        return n_ones / big_array.size

    def getTotalNumberOfItems(self) -> int:
        """Return the number of distinct items.

        Returns
        -------
        int
            Number of distinct items of the database.
        """
        return len(self.getSortedListOfItemFrequencies())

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
        return {k: v for k, v in sorted(itemFrequencies.items(), key=lambda x: x[1], reverse=True)}
    
    def getFrequenciesInRange(self, numberOfRanges: int = 6) -> dict:
        r"""Return the number of items in equal-width ranges of item frequency.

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

    def save(self, data_: dict, outputFile: str) -> None:
        r"""Write a dictionary to a text file, one ``key<TAB>value`` pair per line.

        Parameters
        ----------
        data\_ : dict
            The data to write, e.g. the result of :meth:`getSortedListOfItemFrequencies`.
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(outputFile, 'w') as f:
            for key, value in data_.items():
                f.write(f'{key}\t{value}\n')

    def getMinimumPeriod(self) -> int:
        """Return the smallest inter-arrival period.

        Returns
        -------
        int
            Minimum difference of consecutive time stamps (see Notes).
        """
        return min(self.periodList)

    def getAveragePeriod(self) -> float:
        """Return the average inter-arrival period.

        Returns
        -------
        float
            Sum of the inter-arrival periods divided by their number.
        """
        totalPeriod = sum(self.periodList)
        return totalPeriod / len(self.periodList)

    def getMaximumPeriod(self) -> int:
        """Return the largest inter-arrival period.

        Returns
        -------
        int
            Maximum difference of consecutive time stamps (see Notes).
        """
        return max(self.periodList)

    def getStandardDeviationPeriod(self) -> float:
        """Return the standard deviation of the inter-arrival periods.

        Returns
        -------
        float
            Population standard deviation of the inter-arrival periods.
        """
        return statistics.pstdev(self.periodList)

    def getNumberOfTransactionsPerTimestamp(self) -> dict:
        """Return the number of transactions of every time stamp.

        Returns
        -------
        dict of int to int
            Maps every time stamp from 1 to the largest time stamp to the number of transactions with that time stamp
            (0 if none).
        """
        maxTS = max(list(self.timeStampCount.keys()))
        return {ts: self.timeStampCount.get(ts, 0) for ts in range(1, maxTS + 1)}
   
    def printStats(self) -> None:
        """Print the main statistics of the database.

        Returns
        -------
        None
        """
        print(f'Database size : {self.getDatabaseSize()}')
        print(f'Number of items : {self.getTotalNumberOfItems()}')
        print(f'Minimum Transaction Size : {self.getMinimumTransactionLength()}')
        print(f'Average Transaction Size : {self.getAverageTransactionLength()}')
        print(f'Maximum Transaction Size : {self.getMaximumTransactionLength()}')
        print(f'Minimum period : {self.getMinimumPeriod()}')
        print(f'Average period : {self.getAveragePeriod()}')
        print(f'Maximum period : {self.getMaximumPeriod()}')
        print(f'Standard Deviation Transaction Size : {self.getStandardDeviationTransactionLength()}')
        print(f'Variance : {self.getVarianceTransactionLength()}')
        print(f'Sparsity : {self.getSparsity()}')
  
    def plotGraphs(self) -> None:
        """Plot the item frequency ranges and the transaction-length distribution.

        Returns
        -------
        None
        """
        itemFrequencies = self.getFrequenciesInRange()
        transactionLength = self.getTransanctionalLengthDistribution()
        #numberOfTransactionPerTimeStamp = self.getNumberOfTransactionsPerTimestamp()
        plt.plotLineGraphFromDictionary(itemFrequencies, 100, 0, 'Frequency', 'no of items', 'frequency')
        plt.plotLineGraphFromDictionary(transactionLength, 100, 0, 'transaction length', 'transaction length', 'frequency')
        #plt.plotLineGraphFromDictionary(numberOfTransactionPerTimeStamp, 100)


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        print("Usage: python -m PAMI.extras.dbStats.UncertainTemporalDatabase inputFile [sep]")
        sys.exit(1)
    obj = UncertainTemporalDatabase(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else '\t')
    obj.run()
    if obj.getDatabaseSize() > 0:
        obj.printStats()
        obj.plotGraphs()
    else:
        print("No data found in the database.")
