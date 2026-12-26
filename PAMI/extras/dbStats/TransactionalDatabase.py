"""TransactionalDatabase: statistics of a transactional database.

The statistics are computed by the class :class:`TransactionalDatabase`.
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
from PAMI.extras.dbStats._frequencyRanges import frequencyRanges as _frequencyRanges
import sys
import statistics
import pandas as pd
import validators
import numpy as np
from urllib.request import urlopen
from typing import List, Dict, Tuple, Set, Union, Any, Generator


class TransactionalDatabase:
    r"""Statistics of a transactional database.

    The class reads a transactional database, in which every transaction is a set of items, and reports the measures
    that characterise it: the number of transactions, the number of distinct items, the minimum, average and maximum
    transaction length, the spread of the transaction lengths, the sparsity, the frequency of every item and the
    distribution of the transaction lengths. These statistics help to choose a minimum support (minSup) before mining
    and to describe a database in a paper, where it is classified as sparse or dense.

    Parameters
    ----------
    inputFile : str or pandas.DataFrame
        Input transactional database: the name or URL of a text file, or a data frame. In a file, every line is one
        transaction and its items are separated by ``sep``; empty fields are ignored and the transaction identifier is
        the line number, starting at 1. A data frame must have the columns ``tid`` and ``Transactions`` (or ``tid`` and
        ``Patterns``), where every cell of ``Transactions`` is a list of items; for other data frames :meth:`run`
        raises ``ValueError``.
    sep : str, default='\t'
        Separator of the items in a line of a text file.

    Attributes
    ----------
    database : dict of int to list of str
        The transactions, keyed by transaction identifier; filled by :meth:`run`.
    lengthList : list of int
        The length of every transaction, in the order of ``database``.

    See Also
    --------
    PAMI.extras.dbStats.TemporalDatabase.TemporalDatabase : Statistics of a temporal database.
    PAMI.extras.dbStats.UtilityDatabase.UtilityDatabase : Statistics of a utility database.

    Notes
    -----
    Let :math:`TDB = \{t_1, \ldots, t_n\}` be a database of :math:`n` transactions over a set of items :math:`I`. The
    length of a transaction is :math:`|t_k|`, and the frequency of an item :math:`i` is the number of transactions that
    contain it. The sparsity of the database is the proportion of empty cells of its binary transaction-by-item matrix,

    .. math:: sparsity(TDB) = 1 - \frac{\sum_{k=1}^{n} |t_k|}{n \cdot |I|},

    and the density, :meth:`getDensity`, is :math:`1 - sparsity(TDB)`. :meth:`getStandardDeviationTransactionLength`
    and :meth:`getVarianceTransactionLength` return the population standard deviation and the population
    variance (divisor :math:`n`) of the transaction lengths.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase
    >>> db = pd.DataFrame({"tid": [1, 2, 3, 4, 5], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> stats = TransactionalDatabase(db)
    >>> stats.run()
    >>> stats.printStats()
    Database size (total no of transactions) : 5
    Number of items : 4
    Minimum Transaction Size : 2
    Average Transaction Size : 2.6
    Maximum Transaction Size : 3
    Standard Deviation Transaction Size : 0.4898979485566356
    Variance in Transaction Sizes : 0.24
    Sparsity : 0.35
    >>> stats.getSortedListOfItemFrequencies()
    {'bread': 5, 'milk': 4, 'butter': 3, 'jam': 1}
    >>> stats.getTransanctionalLengthDistribution()
    {2: 2, 3: 3}

    A text file is read in the same way:

    >>> _ = open("transactions.txt", "w").write("a\tb\nb\tc\td\n")
    >>> stats = TransactionalDatabase("transactions.txt", sep="\t")
    >>> stats.run()
    >>> stats.database
    {1: ['a', 'b'], 2: ['b', 'c', 'd']}

    From a terminal, the program prints the statistics of ``inputFile`` and plots them:

    .. code-block:: console

       $ python -m PAMI.extras.dbStats.TransactionalDatabase inputFile sep
    """

    def __init__(self, inputFile: Union[str, pd.DataFrame], sep: str='\t') -> None:
        self.inputFile = inputFile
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
            i = self.inputFile.columns.values.tolist()
            if 'tid' not in i or ('Transactions' not in i and 'Patterns' not in i):
                raise ValueError("the data frame needs the columns 'tid' and 'Transactions' (or 'Patterns'); "
                                 "found " + str(i))
            if 'tid' in i and 'Transactions' in i:
                self.database = self.inputFile.set_index('tid').T.to_dict(orient='records')[0]
            if 'tid' in i and 'Patterns' in i:
                self.database = self.inputFile.set_index('tid').T.to_dict(orient='records')[0]
        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                data_ = urlopen(self.inputFile)
                for line in data_:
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
            Array of shape (number of items, number of transactions); entry :math:`(i, k)` is 1 if transaction :math:`k` contains the :math:`i`-th item in the order of :meth:`getSortedListOfItemFrequencies`, else 0.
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
  
    def plotGraphs(self, allTicks: bool = False, *, interactive: bool = False, minSup=None, patternCount=None) -> None:
        """Plot the item frequencies and the transaction-length distribution with plotly.

        Parameters
        ----------
        allTicks : bool, default=False
            If True, every transaction length is a tick of the x axis of the second graph.
        interactive : bool, default=False
            If True, draw notebook graphs with a hover guide through
            :class:`PAMI.extras.graph.plotLineGraphFromDictionary.plotLineGraphFromDictionary`.
        minSup : int, float or None, default=None
            In interactive mode, a mining threshold shown in the hover text of the item frequency graph.
        patternCount : int or None, default=None
            In interactive mode, the number of patterns found with ``minSup``, shown in the hover text.

        Returns
        -------
        None
        """
        if interactive:
            from PAMI.extras.graph.plotLineGraphFromDictionary import plotLineGraphFromDictionary

            frequencies = self.getSortedListOfItemFrequencies()
            plotLineGraphFromDictionary(
                frequencies, title='Item frequency', xlabel='Item rank',
                ylabel='Frequency', interactive=True, minSup=minSup, patternCount=patternCount)
            plotLineGraphFromDictionary(
                self.getTransanctionalLengthDistribution(), title='Transaction length distribution',
                xlabel='Transaction length', ylabel='Number of transactions',
                interactive=True, allTicks=allTicks)
            return

        import plotly.express as px
        # itemFrequencies = self.getFrequenciesInRange()
        itemFrequencies = self.getSortedListOfItemFrequencies()
        items = list(itemFrequencies.keys())
        frequencies = list(itemFrequencies.values())
        ranks = list(range(1, len(items) + 1))
        itemDf = pd.DataFrame({'Rank': ranks, 'Item': items, 'Frequency': frequencies})
        itemFig = px.line(
            itemDf, x='Rank', y='Frequency', markers=True, title='Item frequencies',
            hover_name='Item', hover_data={'Item': False, 'Rank': True, 'Frequency': True},
        )
        itemFig.update_layout(xaxis_title='No of items (rank)', yaxis_title='Frequency')
        itemFig.show()

        trx_len_dist = self.getTransanctionalLengthDistribution()
        lengths = list(trx_len_dist.keys())  # real X values: 6, 10, 11, …
        counts = list(trx_len_dist.values())  # Y values:      1,  1,  1, …
        lengthDf = pd.DataFrame({'Length': lengths, 'Frequency': counts})
        lengthFig = px.line(
            lengthDf, x='Length', y='Frequency', markers=True, title='Transaction length',
            hover_data={'Length': True, 'Frequency': True},
        )
        lengthFig.update_layout(xaxis_title='Length (#items)', yaxis_title='Frequency')
        if allTicks:
            lengthFig.update_xaxes(tickmode='array', tickvals=lengths)  # show every actual length
        lengthFig.show()

if __name__ == '__main__':
    data = {'tid': [1, 2, 3, 4, 5, 6, 7],

            'Transactions': [['a', 'd', 'e'], ['b', 'a', 'f', 'g', 'h'], ['b', 'a', 'd', 'f'], ['b', 'a', 'c'],
                             ['a', 'd', 'g', 'k'],

                             ['b', 'd', 'g', 'c', 'i'], ['b', 'd', 'g', 'e', 'j']]}

    # data = pd.DataFrame.from_dict('transactional_T10I4D100K.csv')
    import PAMI.extras.graph.plotLineGraphFromDictionary as plt
    import pandas as pd
    # obj = TransactionalDatabase(data)
    obj = TransactionalDatabase(sys.argv[1], sys.argv[2])
    #obj = TransactionalDatabase(pd.DataFrame(data))
    obj.run()
    obj.printStats()
    obj.plotGraphs()



