"""SequentialDatabase: statistics of a sequential database.

The statistics are computed by the class :class:`SequentialDatabase`.
"""

import statistics
import pandas as pd
import validators
import numpy as np
from urllib.request import urlopen
import PAMI.extras.graph.plotLineGraphFromDictionary as plt


class SequentialDatabase:
    r"""Statistics of a sequential database.

    In a sequential database every line is a sequence, an ordered list of itemsets. The class reports the number of
    sequences, the number of distinct items, the number of itemsets per sequence, the number of item occurrences per
    sequence (its length), their spread, the sparsity and the frequency of every item, which help to choose a minimum
    support (minSup) before sequential pattern mining.

    Parameters
    ----------
    inputFile : str or pandas.DataFrame
        Input sequential database: the name or URL of a text file, or a data frame. In a file, every line is one
        sequence whose tokens are separated by ``sep``; a token equal to ``seqSep`` ends an itemset and every other
        token is an item. The sequence identifier is the line number, starting at 1. A data frame must have the columns
        ``tid`` and ``Transactions`` (or ``tid`` and ``Patterns``), where every cell is the list of tokens of a
        sequence.
    sep : str, default='\t'
        Separator of the tokens in a line of a text file.
    seqSep : str, default='-1'
        Token that separates the itemsets of a sequence. Any other token, including the end-of-sequence marker ``-2`` of
        the SPMF format, is counted as an item.

    Attributes
    ----------
    database : dict of int to list of str
        The items of every sequence, in order, keyed by sequence identifier; filled by :meth:`run`.
    lengthList : list of int
        The number of item occurrences of every sequence.
    NumOfSeqList : list of int
        The number of itemsets of every sequence, i.e. one more than the number of ``seqSep`` tokens.

    See Also
    --------
    PAMI.extras.stats.sequentialDatabase.sequentialDatabase : Statistics of a sequential database whose itemsets
        are lists.
    PAMI.extras.dbStats.TransactionalDatabase.TransactionalDatabase : Statistics of a transactional database.

    Notes
    -----
    A sequence is an ordered list of itemsets (events), :math:`s = \langle X_1, \ldots, X_m \rangle`. In a line of the
    input the itemsets are separated by the itemset separator. For every sequence the class records

    * its length :math:`|s|`, the number of item occurrences in it, used by the ``...TransactionLength`` methods, and
    * its number of itemsets :math:`m`, used by the ``...SequenceLength`` methods, which is one more than the number of
      ``seqSep`` tokens of the line.

    :meth:`getTotalNumberOfISeq` is the sum of :math:`m` over all sequences and :meth:`getAverageItemsInSequenceLength`
    is the number of item occurrences divided by it, i.e. the average size of an itemset. The standard deviations are
    population values and the variances sample values (divisor :math:`n-1`). The sparsity is :math:`1 - \sum_s |s| / (n
    \cdot |I|)` for :math:`n` sequences over the items :math:`I`, an item counted once per occurrence.

    Examples
    --------
    >>> from PAMI.extras.dbStats.SequentialDatabase import SequentialDatabase
    >>> _ = open("sequences.txt", "w").write("a\tb\t-1\tc\nb\t-1\ta\tc\t-1\td\na\n")
    >>> stats = SequentialDatabase("sequences.txt", sep="\t", seqSep="-1")
    >>> stats.run()
    >>> stats.database
    {1: ['a', 'b', 'c'], 2: ['b', 'a', 'c', 'd'], 3: ['a']}
    >>> stats.printStats()
    Database size (total no of transactions) : 3
    Number of items : 4
    Number of sequence : 6
    Average items in sequence : 1.3333333333333333
    Minimum number of events in sequence : 1
    Average number of events in sequence : 2.0
    Maximum number of events in sequence: 3
    Variance in sequence Sizes : 1
    Minimum Transaction Size : 1
    Average Transaction Size : 2.6666666666666665
    Maximum Transaction Size : 4
    Standard Deviation Transaction Size : 1.247219128924647
    Variance in Transaction Sizes : 2.3333333333333335
    Sparsity : 0.3333333333333333

    From a terminal, the program prints and plots the statistics of the file ``retail.txt`` (separated by spaces) of the
    current directory; it takes no arguments:

    .. code-block:: console

       $ python -m PAMI.extras.dbStats.SequentialDatabase
    """

    def __init__(self, inputFile, sep='\t',seqSep="-1"):
        self.inputFile = inputFile
        self.lengthList = []
        self.sep = sep
        self.seqSep = seqSep
        self.database = {}
        self.NumOfSeqList=[]

    def run(self):
        """Read the database; call it before any other method.

        Returns
        -------
        None
        """
        self.readDatabase()

    def readDatabase(self):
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
            for data_ in self.database.keys():
                numberOfTransaction=numberOfTransaction+1
                seqlist = []
                NumOfSeq = 0
                for i in self.database[data_]:
                    if i == self.seqSep:
                        NumOfSeq = NumOfSeq + 1
                    else:
                        seqlist.append(i)
                self.NumOfSeqList.append(NumOfSeq+1)
                self.database[numberOfTransaction] = seqlist


        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                data_ = urlopen(self.inputFile)
                for line in data_:
                    numberOfTransaction += 1
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self.sep)]
                    seqlist = []
                    NumOfSeq = 0
                    for i in temp:
                        if i == self.seqSep:
                            NumOfSeq = NumOfSeq + 1
                        else:
                            seqlist.append(i)
                    self.NumOfSeqList.append(NumOfSeq+1)
                    self.database[numberOfTransaction] = seqlist
            else:
                try:
                    with open(self.inputFile, 'r', encoding='utf-8') as f:
                        for line in f:
                            numberOfTransaction += 1
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self.sep)]
                            seqlist=[]
                            NumOfSeq=0
                            for i in temp:
                                if i==self.seqSep:
                                    NumOfSeq=NumOfSeq+1
                                else:
                                    seqlist.append(i)
                            self.NumOfSeqList.append(NumOfSeq+1)
                            self.database[numberOfTransaction] = seqlist
                except IOError:
                    print("File Not Found")
                    quit()
        self.lengthList = [len(s) for s in self.database.values()]

    def getDatabaseSize(self):
        """Return the number of sequences.

        Returns
        -------
        int
            Number of sequences of the database.
        """
        return len(self.database)

    def getTotalNumberOfItems(self):
        """Return the number of distinct items.

        Returns
        -------
        int
            Number of distinct items of the database.
        """
        return len(self.getSortedListOfItemFrequencies())

    def getTotalNumberOfISeq(self):
        """Return the total number of itemsets.

        Returns
        -------
        int
            Sum over the sequences of their number of itemsets.
        """
        return sum(self.NumOfSeqList)

    def getMinimumTransactionLength(self):
        """Return the length of the shortest sequence.

        Returns
        -------
        int
            Minimum number of items in a sequence.
        """
        return min(self.lengthList)

    def getMinimumSequenceLength(self):
        """Return the smallest number of itemsets of a sequence.

        Returns
        -------
        int
            Minimum number of itemsets of a sequence.
        """
        return min(self.NumOfSeqList)

    def getAverageTransactionLength(self):
        """Return the average sequence length.

        Returns
        -------
        float
            Sum of the sequence lengths divided by the number of sequences.
        """
        totalLength = sum(self.lengthList)
        return totalLength / len(self.database)

    def getAverageItemsInSequenceLength(self):
        """Return the average number of items of an itemset.

        Returns
        -------
        float
            Total number of item occurrences divided by the total number of itemsets.
        """
        totalLength = sum(self.NumOfSeqList)
        return sum(self.lengthList)/totalLength

    def getAverageSequenceLength(self):
        """Return the average number of itemsets of a sequence.

        Returns
        -------
        float
            Total number of itemsets divided by the number of sequences.
        """
        totalLength = sum(self.NumOfSeqList)
        return totalLength / len(self.database)

    def getMaximumTransactionLength(self):
        """Return the length of the longest sequence.

        Returns
        -------
        int
            Maximum number of items in a sequence.
        """
        return max(self.lengthList)

    def getMaximumSequenceLength(self):
        """Return the largest number of itemsets of a sequence.

        Returns
        -------
        int
            Maximum number of itemsets of a sequence.
        """
        return max(self.NumOfSeqList)

    def getStandardDeviationTransactionLength(self):
        """Return the standard deviation of the sequence lengths.

        Returns
        -------
        float
            Population standard deviation (divisor :math:`n`) of the sequence lengths.
        """
        return statistics.pstdev(self.lengthList)

    def getStandardDeviationSequenceLength(self):
        """Return the standard deviation of the number of itemsets of a sequence.

        Returns
        -------
        float
            Population standard deviation of the numbers of itemsets.
        """
        return statistics.pstdev(self.NumOfSeqList)

    def getVarianceTransactionLength(self):
        """Return the variance of the sequence lengths.

        Returns
        -------
        float
            Sample variance (divisor :math:`n-1`) of the sequence lengths.
        """
        return statistics.variance(self.lengthList)

    def getVarianceSequenceLength(self):
        """Return the variance of the number of itemsets of a sequence.

        Returns
        -------
        float
            Sample variance (divisor :math:`n-1`) of the numbers of itemsets.
        """
        return statistics.variance(self.NumOfSeqList)

    def getNumberOfItems(self):
        """Return the number of distinct items.

        Returns
        -------
        int
            Number of distinct items; the same as :meth:`getTotalNumberOfItems`.
        """
        return len(self.getSortedListOfItemFrequencies())

    def convertDataIntoMatrix(self):
        """Return the binary item-by-sequence matrix of the database.

        Returns
        -------
        numpy.ndarray
            Array of shape (number of items, number of sequences); entry :math:`(i, k)` is 1 if sequence :math:`k`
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
        data_ = list(itemsets.values())
        an_array = np.array(data_)
        return an_array

    def getSparsity(self) -> float:
        """Return the sparsity of the database.

        Returns
        -------
        float
            Proportion of empty cells of the sequence-by-item matrix, in [0, 1].
        """
        # big_array = self.convertDataIntoMatrix()
        # n_zeros = np.count_nonzero(big_array == 0)
        # return n_zeros / big_array.size

        totalCells = self.getDatabaseSize() * self.getTotalNumberOfItems()
        totalNonZeroCells = sum(self.lengthList)

        return (totalCells - totalNonZeroCells) / totalCells

    def getDensity(self):
        """Return the density of the database.

        Returns
        -------
        float
            Proportion of non-empty cells of the sequence-by-item matrix, in [0, 1]; equal to ``1 - getSparsity()``.
        """
        big_array = self.convertDataIntoMatrix()
        n_zeros = np.count_nonzero(big_array != 0)
        return n_zeros / big_array.size

    def getSortedListOfItemFrequencies(self):
        """Return the frequency of every item, most frequent first.

        Returns
        -------
        dict of str to int
            Maps every item to the number of sequences that contain it, in decreasing order of frequency.
        """
        itemFrequencies = {}
        for tid in self.database:
            for item in self.database[tid]:
                itemFrequencies[item] = itemFrequencies.get(item, 0)
                itemFrequencies[item] += 1
        return {k: v for k, v in sorted(itemFrequencies.items(), key=lambda x: x[1], reverse=True)}

    def getFrequenciesInRange(self):
        r"""Print and return the number of items in five ranges of item frequency.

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
        print(rangeFrequencies)
        return rangeFrequencies

    def getSequentialLengthDistribution(self):
        """Return the distribution of the sequence lengths.

        Returns
        -------
        dict of int to int
            Maps every sequence length (number of item occurrences) to the number of sequences of that length, in
            increasing order of length.
        """
        transactionLength = {}
        for length in self.lengthList:
            transactionLength[length] = transactionLength.get(length, 0)
            transactionLength[length] += 1
        return {k: v for k, v in sorted(transactionLength.items(), key=lambda x: x[0])}

    def save(self, data_, outputFile):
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

    def printStats(self):
        """Print the main statistics of the database.

        Returns
        -------
        None
        """
        print(f'Database size (total no of transactions) : {self.getDatabaseSize()}')
        print(f'Number of items : {self.getNumberOfItems()}')
        print(f'Number of sequence : {self.getTotalNumberOfISeq()}')
        print(f'Average items in sequence : {self.getAverageItemsInSequenceLength()}')
        print(f'Minimum number of events in sequence : {self.getMinimumSequenceLength()}')
        print(f'Average number of events in sequence : {self.getAverageSequenceLength()}')
        print(f'Maximum number of events in sequence: {self.getMaximumSequenceLength()}')
        print(f'Variance in sequence Sizes : {self.getVarianceSequenceLength()}')
        print(f'Minimum Transaction Size : {self.getMinimumTransactionLength()}')
        print(f'Average Transaction Size : {self.getAverageTransactionLength()}')
        print(f'Maximum Transaction Size : {self.getMaximumTransactionLength()}')
        print(f'Standard Deviation Transaction Size : {self.getStandardDeviationTransactionLength()}')
        print(f'Variance in Transaction Sizes : {self.getVarianceTransactionLength()}')
        print(f'Sparsity : {self.getSparsity()}')


    def plotGraphs(self, *, interactive=False):
        """Plot the item frequency ranges and the sequence-length distribution.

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
        transactionLength = self.getSequentialLengthDistribution()
        plt.plotLineGraphFromDictionary(itemFrequencies, 100, title='Frequency', xlabel='No of items', ylabel='frequency', interactive=interactive)
        plt.plotLineGraphFromDictionary(transactionLength, 100, title='transaction length', xlabel='transaction length', ylabel='frequency', interactive=interactive)


if __name__ == '__main__':

    data = {'tid': [1, 2, 3, 4, 5, 6, 7],

            'Transactions': [['a', 'd', 'e'], ['b', 'a', 'f', 'g', 'h'], ['b', 'a', 'd', 'f'], ['b', 'a', 'c'],
                             ['a', 'd', 'g', 'k'],

                             ['b', 'd', 'g', 'c', 'i'], ['b', 'd', 'g', 'e', 'j']]}

    # data = pd.DataFrame.from_dict('transactional_T10I4D100K.csv')
    import PAMI.extras.graph.plotLineGraphFromDictionary as plt

    # obj = transactionalDatabaseStats(data)
    obj = SequentialDatabase('retail.txt', ' ')
    obj.run()
    obj.printStats()
    obj.plotGraphs()