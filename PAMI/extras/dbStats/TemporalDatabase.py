"""TemporalDatabase: statistics of a temporal database.

The statistics are computed by the class :class:`TemporalDatabase`.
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
from typing import Dict, Union
import PAMI.extras.graph.plotLineGraphFromDictionary as plt

class TemporalDatabase:
    r"""Statistics of a temporal database.

    In a temporal database every transaction carries a time stamp. Besides the statistics of a transactional database
    (number of transactions and items, transaction lengths, sparsity, item frequencies), the class reports the
    inter-arrival periods of the transactions, the periodicity of the items and the number of transactions per time
    stamp, which help to choose a maximum periodicity (maxPer) before periodic-frequent pattern mining.

    Parameters
    ----------
    inputFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a text file. Every line is one transaction of the form
        ``ts<sep>item1<sep>item2<sep>...``, whose first field is an integer time stamp; empty fields are ignored. A data
        frame is accepted by the signature but cannot be read: a column ``TS`` raises ``KeyError`` and a column ``ts``
        gives an empty database.
    sep : str, default='\t'
        Separator of the time stamp and the items in a line.

    Attributes
    ----------
    database : dict of int to list of str
        The items of every transaction, keyed by its line number (starting at 1); filled by :meth:`run`.
    periods : dict of str to int
        The periodicity of every item.
    timeStampCount : dict of int to int
        The number of transactions counted for every time stamp.

    See Also
    --------
    PAMI.extras.dbStats.TransactionalDatabase.TransactionalDatabase : Statistics of a transactional database.
    PAMI.extras.dbStats.UncertainTemporalDatabase.UncertainTemporalDatabase : Statistics of an uncertain
        temporal database.

    Notes
    -----
    Let :math:`D = \langle t_1, \ldots, t_n \rangle` be the transactions in the order of the lines of the input. The
    code measures time by the position :math:`k` of a transaction (its line number), not by its time stamp:

    * the inter-arrival periods are :math:`k - (k-1) = 1` for all transactions, so that their minimum, average and
      maximum are 1;
    * the periodicity of an item :math:`i` that occurs at positions :math:`k_1 < \cdots < k_m` is the largest gap
      :math:`\max(k_1, k_2 - k_1, \ldots, k_m - k_{m-1}, n - k_m)`, as defined for periodic-frequent patterns;
      :meth:`getMinimumPeriodOfItem`, :meth:`getAveragePeriodOfItem` and :meth:`getMaximumPeriodOfItem` summarise it
      over the items.

    The time stamps are used only by :meth:`getNumberOfTransactionsPerTimestamp`. The sparsity, the transaction lengths
    and the item frequencies are defined as for a transactional database:

    Let :math:`D = \{t_1, \ldots, t_n\}` be a database of :math:`n` transactions over a set of items :math:`I`. The
    length of a transaction is :math:`|t_k|`, and the frequency of an item is the number of transactions that contain
    it. The sparsity of the database is the proportion of empty cells of its binary transaction-by-item matrix,

    .. math:: sparsity(D) = 1 - \frac{\sum_{k=1}^{n} |t_k|}{n \cdot |I|}.

    :meth:`getStandardDeviationTransactionLength` returns the population standard deviation of the transaction lengths,
    whereas :meth:`getVarianceTransactionLength` returns the sample variance (divisor :math:`n-1`).

    Examples
    --------
    >>> from PAMI.extras.dbStats.TemporalDatabase import TemporalDatabase
    >>> _ = open("temporal.txt", "w").write("1\ta\tb\n2\tb\tc\td\n4\ta\tc\n5\ta\tb\tc\n7\tb\n")
    >>> stats = TemporalDatabase("temporal.txt", sep="\t")
    >>> stats.run()
    >>> stats.printStats()
    Database size : 5
    Number of items : 4
    Minimum Transaction Size : 1
    Average Transaction Size : 2.2
    Maximum Transaction Size : 3
    Minimum Inter Arrival Period : 1
    Average Inter Arrival Period : 1.0
    Maximum Inter Arrival Period : 1
    Minimum periodicity : 2
    Average periodicity : 2.25
    Maximum periodicicty : 3
    Standard Deviation Transaction Size : 0.7483314773547883
    Variance : 0.7
    Sparsity : 0.45
    >>> stats.periods
    {'a': 2, 'b': 2, 'c': 2, 'd': 3}
    >>> stats.getNumberOfTransactionsPerTimestamp()
    {1: 1, 2: 1, 3: 0, 4: 1, 5: 1, 6: 0, 7: 1}

    From a terminal, the program reads ``inputFile`` with the separator ``sep``; it then prints and plots the statistics
    of a built-in example data frame, which fails (see Notes):

    .. code-block:: console

       $ python -m PAMI.extras.dbStats.TemporalDatabase inputFile sep
    """

    def __init__(self, inputFile: Union[str, pd.DataFrame], sep: str = '\t') -> None:
        self.inputFile = inputFile
        self.database = {}
        self.lengthList = []
        self.timeStampCount = {}
        self.periodList = []
        self.sep = sep
        self.periods = {}

    def run(self) -> None:
        """Read the database; call it before any other method.

        Returns
        -------
        None
        """
        self.readDatabase()

    def readDatabase(self) -> None:
        """Read the input database and compute the inter-arrival periods, the item periodicities and the number of
        transactions per time stamp.

        A file that cannot be opened prints ``File Not Found`` and ends the program.

        Returns
        -------
        None
        """
        numberOfTransaction = 0
        if isinstance(self.inputFile, pd.DataFrame):
            if self.inputFile.empty:
                print("its empty..")
            i = self.inputFile.columns.values.tolist()
            if 'TS' in i and 'Transactions' in i:
                self.database = self.inputFile.set_index('ts').T.to_dict(orient='records')[0]
            if 'TS' in i and 'Patterns' in i:
                self.database = self.inputFile.set_index('ts').T.to_dict(orient='records')[0]
            self.timeStampCount = self.inputFile.groupby('ts').count().T.to_dict(orient='records')[0]

        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                data_ = urlopen(self.inputFile)
                for line in data_:
                    numberOfTransaction += 1
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self.sep)]
                    temp = [x for x in temp if x]
                    self.database[numberOfTransaction] = temp[1:]
                    self.timeStampCount[int(temp[0])] = self.timeStampCount.get(int(line[0]), 0)
                    self.timeStampCount[int(temp[0])] += 1
            else:
                try:
                    with open(self.inputFile, 'r', encoding='utf-8') as f:
                        for line in f:
                            numberOfTransaction += 1
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self.sep)]
                            temp = [x for x in temp if x]
                            if len(temp) > 0:
                                self.database[numberOfTransaction] = temp[1:]
                                self.timeStampCount[int(temp[0])] = self.timeStampCount.get(int(line[0]), 0)
                                self.timeStampCount[int(temp[0])] += 1
                except IOError:
                    print("File Not Found")
                    quit()
        self.lengthList = [len(s) for s in self.database.values()]
        timeStampList = sorted(list(self.database.keys()))
        preTimeStamp = 0
        for ts in timeStampList:
            self.periodList.append(int(ts) - preTimeStamp)
            preTimeStamp = ts

        for x, y in self.database.items():
            for i in y:
                if i not in self.periods:
                    self.periods[i] = [x, x]
                else:
                    self.periods[i][0] = max(self.periods[i][0], x - self.periods[i][1])
                    self.periods[i][1] = x
        for key in self.periods:
            self.periods[key][0] = max(self.periods[key][0], abs(len(self.database) - self.periods[key][1]))
        self.periods = {k: v[0] for k, v in self.periods.items()}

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
            Sample variance (divisor :math:`n-1`) of the transaction lengths.
        """
        return statistics.variance(self.lengthList)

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
        _data = list(itemsets.values())
        an_array = np.array(_data)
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
        """Return one minus the proportion of non-empty cells of the item matrix.

        Returns
        -------
        float
            ``1 - (number of 1 entries) / (matrix size)`` of :meth:`convertDataIntoMatrix`. This equals the sparsity,
            not the density, of the database.
        """
        big_array = self.convertDataIntoMatrix()
        n_zeros = np.count_nonzero(big_array == 1)
        return 1.0 - n_zeros / big_array.size

    def getTotalNumberOfItems(self) -> int:
        """Return the number of distinct items.

        Returns
        -------
        int
            Number of distinct items of the database.
        """
        return len(self.getSortedListOfItemFrequencies())

    def getSortedListOfItemFrequencies(self) -> Dict[str, int]:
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

    def getFrequenciesInRange(self) -> Dict[int, int]:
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
        # print(maximum)
        va = len({key: val for key, val in fre.items() if 0 < val < values[0]})
        rangeFrequencies[va] = values[0]
        for i in range(1, len(values)):
            va = len({key: val for key, val in fre.items() if values[i] > val > values[i - 1]})
            rangeFrequencies[va] = values[i]
        return rangeFrequencies

    def getPeriodsInRange(self) -> Dict[int, int]:
        r"""Return the number of items in five ranges of periodicity.

        The bounds are :math:`b_j = \lfloor j \cdot m / 6 \rfloor`, :math:`j = 1, \ldots, 5`, where :math:`m` is the
        maximum item periodicity; the ranges are the open intervals :math:`(0, b_1)` and :math:`(b_{j-1}, b_j)`, so that
        a value equal to a bound or greater than :math:`b_5` is not counted.

        Returns
        -------
        dict of int to int
            Maps the number of items in a range to the upper bound :math:`b_j` of the range. Since the number is the
            key, ranges with the same number of items overwrite one another.
        """
        fre = {k: v for k, v in sorted(self.periods.items(), key=lambda x: x[1])}
        rangePeriods = {}
        maximum = max([i for i in fre.values()])
        values = [int(i * maximum / 6) for i in range(1, 6)]
        # print(maximum)
        va = len({key: val for key, val in fre.items() if 0 < val < values[0]})
        rangePeriods[va] = values[0]
        for i in range(1, len(values)):
            va = len({key: val for key, val in fre.items() if values[i] > val > values[i - 1]})
            rangePeriods[va] = values[i]
        return rangePeriods

    def getTransanctionalLengthDistribution(self) -> Dict[int, int]:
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

    def getMinimumInterArrivalPeriod(self) -> int:
        """Return the smallest inter-arrival period.

        Returns
        -------
        int
            Minimum difference of the positions of consecutive transactions.
        """
        return min(self.periodList)

    def getAverageInterArrivalPeriod(self) -> float:
        """Return the average inter-arrival period.

        Returns
        -------
        float
            Sum of the inter-arrival periods divided by their number.
        """
        totalPeriod = sum(self.periodList)
        return totalPeriod / len(self.periodList)

    def getMaximumInterArrivalPeriod(self) -> int:
        """Return the largest inter-arrival period.

        Returns
        -------
        int
            Maximum difference of the positions of consecutive transactions.
        """
        return max(self.periodList)

    def getMinimumPeriodOfItem(self) -> int:
        """Return the smallest periodicity of an item.

        Returns
        -------
        int
            Minimum over the items of their periodicity (see Notes).
        """
        return min([i for i in self.periods.values()])

    def getAveragePeriodOfItem(self) -> float:
        """Return the average periodicity of an item.

        Returns
        -------
        float
            Sum of the item periodicities divided by the number of items.
        """
        return sum([i for i in self.periods.values()]) / len(self.periods)

    def getMaximumPeriodOfItem(self) -> int:
        """Return the largest periodicity of an item.

        Returns
        -------
        int
            Maximum over the items of their periodicity (see Notes).
        """
        return max([i for i in self.periods.values()])

    def getStandardDeviationPeriod(self) -> float:
        """Return the standard deviation of the inter-arrival periods.

        Returns
        -------
        float
            Population standard deviation of the inter-arrival periods.
        """
        return statistics.pstdev(self.periodList)

    def getNumberOfTransactionsPerTimestamp(self) -> Dict[int, int]:
        """Return the number of transactions of every time stamp.

        Returns
        -------
        dict of int to int
            Maps every time stamp from 1 to the largest time stamp to the number of transactions counted for it (0 if
            none). For a time stamp that shares its first digit with an earlier, different time stamp the count is wrong
            (see the bug list of the module).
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
        print(f'Minimum Inter Arrival Period : {self.getMinimumInterArrivalPeriod()}')
        print(f'Average Inter Arrival Period : {self.getAverageInterArrivalPeriod()}')
        print(f'Maximum Inter Arrival Period : {self.getMaximumInterArrivalPeriod()}')
        print(f'Minimum periodicity : {self.getMinimumPeriodOfItem()}')
        print(f'Average periodicity : {self.getAveragePeriodOfItem()}')
        print(f'Maximum periodicicty : {self.getMaximumPeriodOfItem()}')
        print(f'Standard Deviation Transaction Size : {self.getStandardDeviationTransactionLength()}')
        print(f'Variance : {self.getVarianceTransactionLength()}')
        print(f'Sparsity : {self.getSparsity()}')

    def plotGraphs(self, *, interactive=False) -> None:
        """Plot the item frequency ranges and the transaction-length distribution.

        Parameters
        ----------
        interactive : bool, default=False
            If True, draw notebook graphs with hover and zoom through
            :class:`PAMI.extras.graph.plotLineGraphFromDictionary.plotLineGraphFromDictionary`.

        Returns
        -------
        None
        """
        itemFrequencies = self.getFrequenciesInRange()
        transactionLength = self.getTransanctionalLengthDistribution()
        plt.plotLineGraphFromDictionary(itemFrequencies, 100, 0, 'Frequency', 'no of items', 'frequency', interactive=interactive)
        plt.plotLineGraphFromDictionary(transactionLength, 100, 0, 'transaction length', 'transaction length',
                                        'frequency', interactive=interactive)


if __name__ == '__main__':
    data = {'tid': [1, 2, 3, 4, 5, 6, 7],

            'Transactions': [['a', 'd', 'e'], ['b', 'a', 'f', 'g', 'h'], ['b', 'a', 'd', 'f'], ['b', 'a', 'c'],
                             ['a', 'd', 'g', 'k'],

                             ['b', 'd', 'g', 'c', 'i'], ['b', 'd', 'g', 'e', 'j']]}

    # data = pd.DataFrame.from_dict('temporal_T10I4D100K.csv')


    if len(sys.argv) < 3:
        print("Please provide two arguments.")
    else:
        obj = TemporalDatabase(sys.argv[1], sys.argv[2])
        obj1 = TemporalDatabase(pd.DataFrame(data))
        obj1.run()
        if obj1.getDatabaseSize() > 0:
            obj1.printStats()
            obj1.plotGraphs()
        else:
            print("No data found in the database.")
