"""FuzzyDatabase: statistics of a fuzzy transactional database.

The statistics are computed by the class :class:`FuzzyDatabase`.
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
from PAMI.extras.dbStats._density import matrixCells as _matrixCells
import sys
import statistics
import validators
from urllib.request import urlopen
import pandas as pd
import PAMI.extras.graph.plotLineGraphFromDictionary as plt
from PAMI.extras.dbStats._frequencyRanges import frequencyRanges as _frequencyRanges

def _number(value: str):
    """Parse a value as int if it is a whole number, else as float."""
    try:
        return int(value)
    except ValueError:
        return float(value)


class FuzzyDatabase:
    r"""Statistics of a fuzzy transactional database.

    In a fuzzy transactional database every item of a transaction carries a value, such as a quantity or a fuzzy
    membership. The class reports the number of transactions, the number of distinct items, the minimum, average and
    maximum transaction length, their spread, the sparsity, the frequency of every item and the total value of every
    item. A value is parsed as an integer if it is a whole number and as a float otherwise, so that fractional
    membership values (e.g. ``0.5``) are accepted.

    Parameters
    ----------
    inputFile : str or pandas.DataFrame
        Input database: the name or URL of a text file, or a data frame. In a file, every line is one transaction of
        the form ``item1<sep>item2<sep>...:v1<sep>v2<sep>...``, the items and the value of every item, in the order of
        the items; empty lines are skipped and the transaction identifier is the number of the transaction, starting at
        1. A data frame must have the columns ``Transactions`` (or ``Patterns``) and ``Utility``, whose cells are the
        list of items and the list of their values; for other data frames :meth:`run` raises ``ValueError``.
    sep : str, default='\t'
        Separator of the items and of the values in a line of a text file.

    Attributes
    ----------
    database : dict of int to list of str
        The items of every transaction, keyed by transaction identifier; filled by :meth:`run`.
    utility : dict of str to int
        The total value of every item, in decreasing order.
    lengthList : list of int
        The length of every transaction, in the order of ``database``.

    See Also
    --------
    PAMI.extras.dbStats.UtilityDatabase.UtilityDatabase : Statistics of a utility database.
    PAMI.extras.dbStats.MultipleTimeSeriesFuzzyDatabaseStats.MultipleTimeSeriesFuzzyDatabaseStats : Statistics of a
        multiple time-series fuzzy database.

    Notes
    -----
    Let :math:`D = \{t_1, \ldots, t_n\}` be a utility database over a set of items :math:`I`, in which :math:`u(i, t_k)`
    is the value of item :math:`i` in transaction :math:`t_k`. The total value of an item is :math:`u(i) = \sum_{t_k \ni
    i} u(i, t_k)`; :meth:`getSortedUtilityValuesOfItem` returns these totals and :meth:`getMinimumUtility`,
    :meth:`getAverageUtility` and :meth:`getMaximumUtility` summarise them over the items. :meth:`getTotalUtility` is
    :math:`\sum_{i \in I} u(i)`. The sparsity is the proportion of empty cells of the binary transaction-by-item matrix,
    :math:`1 - \sum_k |t_k| / (n \cdot |I|)`. A value of zero is kept, so that the values stay aligned with the
    items.

    The method names and printed labels say "utility" for these values.

    Examples
    --------
    >>> from PAMI.extras.dbStats.FuzzyDatabase import FuzzyDatabase
    >>> _ = open("fuzzy.txt", "w").write("a\tb:5\t2\nb\tc\td:3\t4\t2\na\tc:6\t2\n")
    >>> stats = FuzzyDatabase("fuzzy.txt", sep="\t")
    >>> stats.run()
    >>> stats.printStats()
    Database size : 3
    Number of items : 4
    Minimum Transaction Size : 2
    Average Transaction Size : 2.3333333333333335
    Maximum Transaction Size : 3
    Minimum utility : 2
    Average utility : 6.0
    Maximum utility : 11
    Standard Deviation Transaction Size : 0.4714045207910317
    Variance : 0.2222222222222222
    Sparsity : 0.4166666666666667
    >>> stats.getSortedUtilityValuesOfItem()
    {'a': 11, 'c': 6, 'b': 5, 'd': 2}

    From a terminal, the program prints the statistics of ``inputFile`` and plots them:

    .. code-block:: console

       $ python -m PAMI.extras.dbStats.FuzzyDatabase inputFile sep
    """
    def __init__(self, inputFile: str, sep: str='\t'):
        self.inputFile = os.fspath(inputFile) if isinstance(inputFile, os.PathLike) else inputFile
        self.database = {}
        self.lengthList = []
        self.utility = {}
        self.sep = sep
        self.Database = None
        self.utilityValues = None

    def run(self) -> None:
        """Read the database; call it before any other method.

        Returns
        -------
        None
        """
        self.readDatabase()

    def creatingItemSets(self) -> None:
        """Read the items and the value values of every transaction of the input.

        A file that cannot be opened prints ``File Not Found`` and ends the program.

        Returns
        -------
        None
        """
        self.Database = []
        self.utilityValues = []
        if isinstance(self.inputFile, pd.DataFrame):
            i = self.inputFile.columns.values.tolist()
            if 'Utility' not in i or ('Transactions' not in i and 'Patterns' not in i):
                raise ValueError("the data frame needs the columns 'Transactions' (or 'Patterns') and 'Utility'; "
                                 "found " + str(i))
            if 'Transactions' in i:
                self.Database = self.inputFile['Transactions'].tolist()
            if 'Patterns' in i:
                self.Database = self.inputFile['Patterns'].tolist()
            if 'Utility' in i:
                self.utilityValues = self.inputFile['Utility'].tolist()

        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                _data = urlopen(self.inputFile)
                for line in _data:
                    line = line.decode("utf-8")
                    if not line.strip():
                        continue
                    temp = [i.rstrip() for i in line.split(":")]
                    transaction = [s for s in temp[0].split(self.sep)]
                    self.Database.append([x for x in transaction if x])
                    utilities = [_number(s) for s in temp[1].split(self.sep) if s.strip()]
                    self.utilityValues.append(utilities)
            else:
                try:
                    with open(self.inputFile, 'r', encoding='utf-8') as f:
                        for line in f:
                            if not line.strip():
                                continue
                            temp = [i.rstrip() for i in line.split(":")]
                            transaction = [s for s in temp[0].split(self.sep)]
                            self.Database.append([x for x in transaction if x])
                            utilities = [_number(s) for s in temp[1].split(self.sep) if s.strip()]
                            self.utilityValues.append(utilities)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def readDatabase(self) -> None:
        """Read the input database and compute the total value of every item.

        Returns
        -------
        None
        """
        numberOfTransaction = 0
        self.database, self.utility = {}, {}
        self.creatingItemSets()
        for k in range(len(self.Database)):
            numberOfTransaction += 1
            transaction = self.Database[k]
            utilities = self.utilityValues[k]
            self.database[numberOfTransaction] = transaction
            for i in range(len(transaction)):
                self.utility[transaction[i]] = self.utility.get(transaction[i],0)
                self.utility[transaction[i]] += utilities[i]
        self.lengthList = [len(s) for s in self.database.values()]
        self.utility = {k: v for k, v in sorted(self.utility.items(), key=lambda x:x[1], reverse=True)}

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

    def getSparsity(self) -> float:
        # percentage of 0 dense dataframe
        """Return the sparsity of the database.

        Returns
        -------
        float
            Proportion of empty cells of the transaction-by-item matrix, in [0, 1].
        """
        filledCells, totalCells = _matrixCells(self.database)
        return (totalCells - filledCells) / totalCells

    def getSortedListOfItemFrequencies(self) -> dict:
        """Return the frequency of every item, most frequent first.

        Returns
        -------
        dict of str to int
            Maps every item to the number of transactions that contain it, in decreasing order of frequency.
        """
        itemFrequencies = {}
        #rangeFrequencies = {}
        for tid in self.database:
            for item in dict.fromkeys(self.database[tid]):
                itemFrequencies[item] = itemFrequencies.get(item, 0)
                itemFrequencies[item] += 1
        return {k: v for k, v in sorted(itemFrequencies.items(), key=lambda x:x[1], reverse=True)}
    
    def getFrequenciesInRange(self, numberOfRanges: int = 6) -> dict:
        """Return the number of items in equal-width ranges of frequency.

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
        return {k: v for k, v in sorted(transactionLength.items(), key=lambda x:x[0])}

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

    def getTotalUtility(self) -> int:
        """Return the sum of the value values of all items.

        Returns
        -------
        int
            Sum over all transactions of the value of every item.
        """
        return sum(list(self.utility.values()))

    def getMinimumUtility(self) -> int:
        """Return the smallest total value of an item.

        Returns
        -------
        int
            Minimum over the items of their total value.
        """
        return min(list(self.utility.values()))

    def getAverageUtility(self) -> float:
        """Return the average total value of an item.

        Returns
        -------
        float
            Sum of the total value values divided by the number of items.
        """
        return sum(list(self.utility.values())) / len(self.utility)

    def getMaximumUtility(self) -> int:
        """Return the largest total value of an item.

        Returns
        -------
        int
            Maximum over the items of their total value.
        """
        return max(list(self.utility.values()))

    def getSortedUtilityValuesOfItem(self) -> dict:
        """Return the total value of every item, largest first.

        Returns
        -------
        dict of str to int
            Maps every item to the sum of its value values over the transactions, in decreasing order.
        """
        return self.utility
    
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
        print(f'Minimum utility : {self.getMinimumUtility()}')
        print(f'Average utility : {self.getAverageUtility()}')
        print(f'Maximum utility : {self.getMaximumUtility()}')
        print(f'Standard Deviation Transaction Size : {self.getStandardDeviationTransactionLength()}')
        print(f'Variance : {self.getVarianceTransactionLength()}')
        print(f'Sparsity : {self.getSparsity()}')
        
    def plotGraphs(self) -> None:
        """Plot the item frequency ranges and the transaction-length distribution.

        Returns
        -------
        None
        """
        rangeFrequencies = self.getFrequenciesInRange()
        transactionLength = self.getTransanctionalLengthDistribution()
        plt.plotLineGraphFromDictionary(rangeFrequencies, 100, 0, 'Item frequency distribution', 'Frequency (inclusive upper bound)', 'Number of items')
        plt.plotLineGraphFromDictionary(transactionLength, 100, 0, 'transaction length', 'transaction length', 'frequency')


if __name__ == '__main__':
    data = {'ts': [1, 1, 3, 4, 5, 6, 7],

            'Transactions': [['a', 'd', 'e'], ['b', 'a', 'f', 'g', 'h'], ['b', 'a', 'd', 'f'], ['b', 'a', 'c'],
                             ['a', 'd', 'g', 'k'],

                             ['b', 'd', 'g', 'c', 'i'], ['b', 'd', 'g', 'e', 'j']]}

    data = pd.DataFrame.from_dict(data)
    #import PAMI.extras.dbStats.UtilityDatabase as uds
    import PAMI.extras.graph.plotLineGraphFromDictionary as plt

    #obj = UtilityDatabase(data)
    obj = FuzzyDatabase(sys.argv[1], sys.argv[2])
    obj.run()
    obj.printStats()
    obj.plotGraphs()

    """
        print(f'Database size : {obj.getDatabaseSize()}')
        print(f'Minimum Transaction Size : {obj.getMinimumTransactionLength()}')
        print(f'Average Transaction Size : {obj.getAverageTransactionLength()}')
        print(f'Maximum Transaction Size : {obj.getMaximumTransactionLength()}')
        print(f'Standard Deviation Transaction Size : {obj.getStandardDeviationTransactionLength()}')
        print(f'Variance : {obj.getVarianceTransactionLength()}')
        print(f'Sparsity : {obj.getSparsity()}')
        print(f'Number of items : {obj.getTotalNumberOfItems()}')
        print(f'Minimum utility : {obj.getMinimumUtility()}')
        print(f'Average utility : {obj.getAverageUtility()}')
        print(f'Maximum utility : {obj.getMaximumUtility()}')
        print(f'sorted utility value each item : {obj.getSortedUtilityValuesOfItem()}')itemFrequencies = obj.getSortedListOfItemFrequencies()
        transactionLength = obj.getTransanctionalLengthDistribution()
        numberOfTransactionPerTimeStamp = obj.getNumberOfTransactionsPerTimestamp()
        plt.plotLineGraphFromDictionary(itemFrequencies, 100, 'itemFrequencies', 'item rank', 'frequency')
        plt.plotLineGraphFromDictionary(transactionLength, 100, 'transaction length', 'transaction length', 'frequency')
        plt.plotLineGraphFromDictionary(numberOfTransactionPerTimeStamp, 100)"""

