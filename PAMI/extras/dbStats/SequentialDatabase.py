"""SequentialDatabase: statistics of a sequential database.

The statistics are computed by the class :class:`SequentialDatabase`.
"""

import os
import statistics
import pandas as pd
from PAMI._databaseIO import cellItems as _cellItems
import validators
import numpy as np
from urllib.request import urlopen
from PAMI.extras.dbStats._density import matrixCells as _matrixCells
from PAMI.extras.dbStats._frequencyRanges import frequencyRanges as _frequencyRanges
from PAMI.extras.dbStats._plots import FREQUENCY_RANGES, SEQUENCE_LENGTHS, plotStatistics, runProgram


def _splitSequence(tokens, seqSep='-1'):
    """Return the items of a sequence and its number of non-empty itemsets.

    Empty tokens are ignored, a token equal to ``seqSep`` ends an itemset and the SPMF end-of-sequence marker ``-2``
    ends the sequence.
    """
    items, itemsets, current = [], 0, 0
    for token in tokens:
        token = str(token).strip()
        if not token:
            continue
        if token == '-2':
            break
        if token == seqSep:
            if current:
                itemsets += 1
            current = 0
        else:
            items.append(token)
            current += 1
    if current:
        itemsets += 1
    return items, itemsets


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
        Token that ends an itemset of a sequence. The token ``-2``, the end-of-sequence marker of the SPMF format, ends
        the sequence; every other non-empty token is an item.

    Attributes
    ----------
    database : dict of int to list of str
        The items of every sequence, in order, keyed by sequence identifier; filled by :meth:`run`.
    lengthList : list of int
        The number of item occurrences of every sequence.
    NumOfSeqList : list of int
        The number of non-empty itemsets of every sequence.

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
    * its number of non-empty itemsets :math:`m`, used by the ``...SequenceLength`` methods, so that a trailing
      ``seqSep`` before the end of the line (as in the SPMF format) does not count as an empty itemset.

    :meth:`getTotalNumberOfISeq` is the sum of :math:`m` over all sequences and :meth:`getAverageItemsInSequenceLength`
    is the number of item occurrences divided by it, i.e. the average size of an itemset. The standard deviations are
    population values (divisor :math:`n`), and so are the variances. The sparsity is :math:`1 - \sum_s d(s) / (n
    \cdot |I|)` for :math:`n` sequences over the items :math:`I`, where :math:`d(s)` is the number of distinct items of
    :math:`s`.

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
    Total number of itemsets : 6
    Average items in sequence : 1.3333333333333333
    Minimum number of events in sequence : 1
    Average number of events in sequence : 2.0
    Maximum number of events in sequence: 3
    Variance in sequence Sizes : 0.6666666666666666
    Minimum Transaction Size : 1
    Average Transaction Size : 2.6666666666666665
    Maximum Transaction Size : 4
    Standard Deviation Transaction Size : 1.247219128924647
    Variance in Transaction Sizes : 1.5555555555555556
    Sparsity : 0.3333333333333333

    From a terminal, the program prints and plots the statistics of ``inputFile``, whose tokens are separated by ``sep``
    (default: a tab):

    .. code-block:: console

       $ python -m PAMI.extras.dbStats.SequentialDatabase inputFile [sep]
    """

    def __init__(self, inputFile, sep='\t',seqSep="-1"):
        self.inputFile = os.fspath(inputFile) if isinstance(inputFile, os.PathLike) else inputFile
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
        self.database, self.NumOfSeqList = {}, []
        if isinstance(self.inputFile, pd.DataFrame):
            i = self.inputFile.columns.values.tolist()
            if 'tid' not in i or ('Transactions' not in i and 'Patterns' not in i):
                raise ValueError("the data frame needs the columns 'tid' and 'Transactions' (or 'Patterns'); "
                                 "found " + str(i))
            column = 'Transactions' if 'Transactions' in i else 'Patterns'
            for tid, tokens in zip(self.inputFile['tid'], self.inputFile[column]):
                seqlist, NumOfSeq = _splitSequence(_cellItems(tokens, self.sep), self.seqSep)
                if seqlist:
                    self.NumOfSeqList.append(NumOfSeq)
                    self.database[tid] = seqlist
        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                lines = (line.decode('utf-8-sig') for line in urlopen(self.inputFile))
            else:
                try:
                    with open(self.inputFile, 'r', encoding='utf-8-sig') as f:
                        lines = f.readlines()
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
            for line in lines:
                numberOfTransaction += 1
                seqlist, NumOfSeq = _splitSequence(line.split(self.sep), self.seqSep)
                if seqlist:
                    self.NumOfSeqList.append(NumOfSeq)
                    self.database[numberOfTransaction] = seqlist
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
            Population variance (divisor :math:`n`) of the sequence lengths.
        """
        return statistics.pvariance(self.lengthList)

    def getVarianceSequenceLength(self):
        """Return the variance of the number of itemsets of a sequence.

        Returns
        -------
        float
            Population variance (divisor :math:`n`) of the numbers of itemsets.
        """
        return statistics.pvariance(self.NumOfSeqList)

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
        filledCells, totalCells = _matrixCells(self.database)
        return (totalCells - filledCells) / totalCells

    def getDensity(self):
        """Return the density of the database.

        Returns
        -------
        float
            Proportion of non-empty cells of the sequence-by-item matrix, in [0, 1]; equal to ``1 - getSparsity()``.
        """
        filledCells, totalCells = _matrixCells(self.database)
        return filledCells / totalCells

    def getSortedListOfItemFrequencies(self):
        """Return the frequency of every item, most frequent first.

        Returns
        -------
        dict of str to int
            Maps every item to the number of sequences that contain it, in decreasing order of frequency.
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
        with open(outputFile, 'w', encoding='utf-8') as f:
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
        print(f'Total number of itemsets : {self.getTotalNumberOfISeq()}')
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

    def plotGraphs(self, *, interactive: bool = False, oFile: str = None) -> None:
        """Plot the item frequency ranges and the sequence-length distribution.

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
        plotStatistics([(self.getFrequenciesInRange(), FREQUENCY_RANGES),
                        (self.getSequentialLengthDistribution(), SEQUENCE_LENGTHS)], oFile, interactive)


if __name__ == '__main__':
    runProgram(SequentialDatabase, 'PAMI.extras.dbStats.SequentialDatabase')
