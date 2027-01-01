"""MultipleTimeSeriesFuzzyDatabaseStats: statistics of a multiple time-series fuzzy database.

The statistics are computed by the class :class:`MultipleTimeSeriesFuzzyDatabaseStats`.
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
import statistics
import pandas as pd
from PAMI._databaseIO import cellItems as _cellItems
import validators
import numpy as np
from urllib.request import urlopen
from PAMI.extras.dbStats._plots import plotStatistics, runProgram
from PAMI.extras.dbStats._density import matrixCells as _matrixCells
from PAMI.extras.dbStats._frequencyRanges import frequencyRanges as _frequencyRanges


class MultipleTimeSeriesFuzzyDatabaseStats:
    r"""Statistics of a multiple time-series fuzzy database.

    A multiple time-series fuzzy database is obtained by transforming several time series into fuzzy terms (e.g. with
    :mod:`PAMI.extras.convertMultiTSIntoFuzzy`): every line holds, for a set of time stamps, the fuzzy terms observed at
    them and their membership values. The class combines every time stamp with its term into the item ``(ts,term)`` and
    reports the number of lines, the number of distinct items, the minimum, average and maximum line length, their
    spread, the sparsity and the total membership value (fuzzy frequency) of every item.

    Parameters
    ----------
    inputFile : str or pandas.DataFrame
        Name or URL of the input text file, or a data frame. Every line of a file has three parts separated by colons,
        ``ts1<sep>ts2<sep>...:term1<sep>term2<sep>...:v1<sep>v2<sep>...``, the time stamps, the fuzzy terms and their
        membership values (floats), in the same order; empty lines are skipped. A data frame must have the columns
        ``Transactions``, whose cells are lists of items, and ``fuzzyValues``, whose cells are the lists of their
        membership values; for other data frames :meth:`run` raises ``ValueError``.
    sep : str, default='\t'
        Separator of the values inside each part of a line.

    Attributes
    ----------
    database : dict of int to list of str
        The items ``(ts,term)`` of every line, keyed by line number (starting at 1); filled by :meth:`run`.
    lengthList : list of int
        The number of items of every line.

    See Also
    --------
    PAMI.extras.dbStats.FuzzyDatabase.FuzzyDatabase : Statistics of a fuzzy transactional database.

    Notes
    -----
    The fuzzy frequency of an item :math:`i` is the sum of its membership values :math:`\sum_k \mu_k(i)` over the lines
    that contain it; :meth:`getSortedListOfItemFrequencies` returns these sums. The other statistics are defined as for
    a transactional database, a line playing the role of a transaction:

    Let :math:`D = \{t_1, \ldots, t_n\}` be a database of :math:`n` transactions over a set of items :math:`I`. The
    length of a transaction is :math:`|t_k|`, and the frequency of an item is the number of transactions that contain
    it. The sparsity of the database is the proportion of empty cells of its binary transaction-by-item matrix,

    .. math:: sparsity(D) = 1 - \frac{\sum_{k=1}^{n} |t_k|}{n \cdot |I|}.

    :meth:`getStandardDeviationTransactionLength` and :meth:`getVarianceTransactionLength` return the population
    standard deviation and the population variance (divisor :math:`n`) of the transaction lengths.

    Examples
    --------
    >>> from PAMI.extras.dbStats.MultipleTimeSeriesFuzzyDatabaseStats import MultipleTimeSeriesFuzzyDatabaseStats
    >>> _ = open("multiTSFuzzy.txt", "w").write(
    ...     "1\t1:a.L\tb.H:0.5\t0.8\n2\t2\t2:a.H\tb.L\tc.M:1.0\t0.4\t0.6\n")
    >>> stats = MultipleTimeSeriesFuzzyDatabaseStats("multiTSFuzzy.txt", sep="\t")
    >>> stats.run()
    >>> stats.database
    {1: ['(1,a.L)', '(1,b.H)'], 2: ['(2,a.H)', '(2,b.L)', '(2,c.M)']}
    >>> stats.printStats()
    Database size (total no of transactions) : 2
    Number of items : 5
    Minimum Transaction Size : 2
    Average Transaction Size : 2.5
    Maximum Transaction Size : 3
    Standard Deviation Transaction Size : 0.5
    Variance in Transaction Sizes : 0.25
    Sparsity : 0.5
    >>> stats.getSortedListOfItemFrequencies()
    {'(2,a.H)': 1.0, '(1,b.H)': 0.8, '(2,c.M)': 0.6, '(1,a.L)': 0.5, '(2,b.L)': 0.4}

    From a terminal, the program prints the statistics of ``inputFile`` (separated by tabs) and plots them:

    .. code-block:: console

       $ python -m PAMI.extras.dbStats.MultipleTimeSeriesFuzzyDatabaseStats inputFile [sep]
    """

    def __init__(self, inputFile: str, sep: str='\t'):
        self.inputFile = os.fspath(inputFile) if isinstance(inputFile, os.PathLike) else inputFile
        self.lengthList = []
        self.sep = sep
        self.database = {}
        self.itemFrequencies = {}
        self._transactions, self._fuzzyValues, self._Database, self._ts = [], [], [], []

    def run(self) -> None:
        """Read the database; call it before any other method.

        Returns
        -------
        None
        """
        self.readDatabase()

    def readDatabase(self) -> None:
        """Read the input database into :attr:`database`, the membership values and :attr:`lengthList`.

        A file that cannot be opened prints ``File Not Found`` and ends the program.

        Returns
        -------
        None
        """
        self._transactions, self._fuzzyValues, self._Database, self._ts = [], [], [], []
        numberOfTransaction = 0
        if isinstance(self.inputFile, pd.DataFrame):
            i = self.inputFile.columns.values.tolist()
            if 'Transactions' not in i or 'fuzzyValues' not in i:
                raise ValueError("the data frame needs the columns 'Transactions' and 'fuzzyValues'; found " + str(i))
            for items, quantities in zip(self.inputFile['Transactions'], self.inputFile['fuzzyValues']):
                numberOfTransaction += 1
                items = _cellItems(items, self.sep)
                self._transactions.append(items)
                self._fuzzyValues.append([float(x) for x in _cellItems(quantities, self.sep)])
                self.database[numberOfTransaction] = items
        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                lines = [line.decode('utf-8-sig') for line in urlopen(self.inputFile)]
            else:
                try:
                    with open(self.inputFile, 'r', encoding='utf-8-sig') as f:
                        lines = f.readlines()
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                parts = [part.strip() for part in line.split(":")]
                numberOfTransaction += 1
                _time = [x for x in parts[0].split(self.sep) if x]
                items = [x for x in parts[1].split(self.sep) if x]
                quantities = [float(x) for x in parts[2].split(self.sep) if x]
                tempList = ["(" + _time[k] + "," + items[k] + ")" for k in range(len(_time))]
                self._ts.append(_time)
                self._transactions.append(tempList)
                self._fuzzyValues.append(quantities)
                self.database[numberOfTransaction] = tempList
        self.lengthList = [len(s) for s in self._transactions]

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
        """Return the fuzzy frequency of every item, largest first.

        Returns
        -------
        dict of str to float
            Maps every item ``(ts,term)`` to the sum of its membership values, in decreasing order.
        """
        itemFrequencies = {}
        for line in range(len(self._transactions)):
            #times = self._ts[line]
            items = self._transactions[line]
            quantities = self._fuzzyValues[line]
            for i in range(0, len(items)):
                item = items[i]
                if item in itemFrequencies:
                    itemFrequencies[item] += quantities[i]
                else:
                    itemFrequencies[item] = quantities[i]
        self.itemFrequencies = {k: v for k, v in sorted(itemFrequencies.items(), key=lambda x: x[1], reverse=True)}
        return self.itemFrequencies
    
    def getFrequenciesInRange(self, numberOfRanges: int = 6) -> dict:
        """Return the number of items in equal-width ranges of fuzzy frequency.

        Parameters
        ----------
        numberOfRanges : int, default=6
            Number of ranges into which (0, maximum fuzzy frequency] is divided.

        Returns
        -------
        dict of float to int
            Maps the inclusive upper bound of every range to the number of items whose fuzzy frequency lies in it.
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
        with open(outputFile, 'w', encoding='utf-8') as f:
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

    def plotGraphs(self, *, interactive: bool = False, oFile: str = None) -> None:
        """Plot the fuzzy item frequencies and the line-length distribution.

        The graphs are matplotlib figures. A notebook displays them; in a script, call ``matplotlib.pyplot.show()``
        afterwards or pass ``oFile``.

        Parameters
        ----------
        interactive : bool, default=False
            If True, draw notebook graphs with hover and zoom through
            :class:`PAMI.extras.graph.plotLineGraphFromDictionary.plotLineGraphFromDictionary`.
        oFile : str or None, default=None
            If given, the graphs are also saved: ``statistics.png`` gives ``statistics_frequency.png`` and
            ``statistics_length.png``. The extension selects the format, e.g. png, svg or pdf; interactive graphs need the extension ``.html``.

        Returns
        -------
        None
        """
        plotStatistics([
            (self.getSortedListOfItemFrequencies(), ("frequency", "Fuzzy item frequencies", "Fuzzy item rank",
                                                     "Fuzzy frequency (sum of the memberships)")),
            (self.getTransanctionalLengthDistribution(), ("length", "Line length distribution",
                                                          "Line length (number of fuzzy items)", "Number of lines")),
        ], oFile, interactive)


if __name__ == '__main__':
    runProgram(MultipleTimeSeriesFuzzyDatabaseStats, 'PAMI.extras.dbStats.MultipleTimeSeriesFuzzyDatabaseStats')
