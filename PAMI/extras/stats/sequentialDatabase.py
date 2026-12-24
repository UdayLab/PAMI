"""sequentialDatabase: statistics of a sequential database with itemsets.

The statistics are computed by the class :class:`sequentialDatabase`.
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

import statistics
import validators
from urllib.request import urlopen
import PAMI.extras.graph.plotLineGraphFromDictionary as plt
import sys
from typing import List, Dict, Tuple, Set, Union, Any, Generator
# import counter
from collections import Counter

class sequentialDatabase:
    r"""Statistics of a sequential database whose itemsets are kept as lists.

    In a sequential database every line is a sequence, an ordered list of itemsets (here called subsequences). Unlike
    :class:`PAMI.extras.dbStats.SequentialDatabase.SequentialDatabase`, the class keeps every itemset of a sequence as a
    list, so that it reports the number of itemsets per sequence (the sequence size) and the number of items per itemset
    (the subsequence size), their minimum, average, maximum and spread, and the frequency of every item.

    Parameters
    ----------
    inputFile : str
        Name of the input text file in the SPMF format: every line is a sequence whose itemsets end with ``-1`` and
        whose end is marked by ``-2``, e.g. ``a b -1 c -1 -2``. The line is split at ``-1``, the last part (normally
        ``-2``) is dropped, and every remaining part is split at white space into the items of an itemset; an item of a
        single character is kept as is. A line without the final ``-2`` therefore loses its last itemset. A URL is
        accepted by the code but fails, since the downloaded bytes are not decoded.
    sep : str, default='\t'
        Characters stripped from the right of every itemset; the items of an itemset are separated by white space.

    Attributes
    ----------
    database : dict of int to list of list of str
        The itemsets of every sequence, keyed by line number (starting at 1); filled by :meth:`run`.
    seqLengthList : list of int
        The number of itemsets of every sequence.
    subSeqLengthList : list of list of int
        The number of items of every itemset of every sequence.

    See Also
    --------
    PAMI.extras.dbStats.SequentialDatabase.SequentialDatabase : Statistics of a sequential database with configurable
        separators.

    Notes
    -----
    For a database of :math:`n` sequences :math:`s = \langle X_1, \ldots, X_m \rangle`, the sequence size is :math:`m`
    and the subsequence size is :math:`|X_j|`. :meth:`getAverageSubsequencePerSequenceLength` is :math:`\sum_s m / n`,
    :meth:`getAverageItemPerSubsequenceLength` is :math:`\sum_s \sum_j |X_j| / \sum_s m`, and
    :meth:`getAverageItemPerSequenceLength` is :math:`\sum_s \sum_j |X_j| / n`. The standard deviations are population
    values and the variances sample values (divisor :math:`n-1`). The frequency of an item counts its occurrences in the
    itemsets.

    The program was written by Shota Suzuki under the supervision of Professor Rage Uday Kiran.

    Examples
    --------
    >>> from PAMI.extras.stats.sequentialDatabase import sequentialDatabase
    >>> _ = open("sequences.txt", "w").write("a b -1 c -1 -2\nb -1 a c -1 d -1 -2\nab cd -1 e -1 -2\n")
    >>> stats = sequentialDatabase("sequences.txt")
    >>> stats.run()
    >>> stats.database
    {1: [['a', 'b'], ['c']], 2: [['b'], ['a', 'c'], ['d']], 3: [['ab', 'cd'], ['e']]}
    >>> stats.printStats()
    Database size (total no of sequence) : 3
    Number of items : 7
    Minimum Sequence Size : 2
    Total Length of all sequences: 7 and number of sequences: 3
    Average Sequence Size : 2.3333333333333335
    Maximum Sequence Size : 3
    Standard Deviation Sequence Size : 0.4714045207910317
    Variance in Sequence Sizes : 0.3333333333333333
    Sequence size (total no of subsequence) : 7
    Minimum subSequence Size : 1
    Average subSequence Size : 1.4285714285714286
    Maximum subSequence Size : 2
    Standard Deviation Sequence Size : 0.4948716593053935
    Variance in Sequence Sizes : 0.2857142857142857
    >>> stats.getSubsequencialLengthDistribution()
    {1: 4, 2: 3}

    From a terminal, the program prints and plots the statistics of ``inputFile``; ``sep`` is optional:

    .. code-block:: console

       $ python -m PAMI.extras.stats.sequentialDatabase inputFile [sep]
    """

    def __init__(self, inputFile: str, sep: str='\t') -> None:
        self.inputFile = inputFile
        self.seqLengthList = []
        self.subSeqLengthList = []
        self.sep = sep
        self.database = {}

    def readDatabase(self) -> None:
        """Read the input database into :attr:`database` and the size lists.

        Returns
        -------
        None
        """
        if isinstance(self.inputFile, str):
            if validators.url(self.inputFile):
                data = urlopen(self.inputFile)
                rowNum=0
                for line in data:
                    line.strip()
                    temp = [i.rstrip() for i in line.split('-1')]
                    temp = [x for x in temp if x]
                    temp.pop()
                    seq = []
                    self.seqLengthList.append(len(temp))
                    self.subSeqLengthList.append([len(i) for i in temp])
                    for i in temp:
                        if len(i) > 1:
                            tempSorted=list(sorted(set(i.split())))
                            seq.append(tempSorted)
                        else:
                            seq.append(i)
                    rowNum+=1
                    if seq:
                        self.database[rowNum]=seq
            else:
                with open(self.inputFile, 'r') as f:
                    rowNum = 0
                    for line in f:
                        temp = [i.rstrip(self.sep) for i in line.strip().split('-1')]
                        temp = [x for x in temp if x]

                        temp.pop()
                        seq = []
                        self.seqLengthList.append(len(temp))
                        subseq=[]
                        for i in temp:
                            if len(i) > 1:
                                tempSorted = list(sorted(set(i.split())))
                                subseq.append(len(tempSorted))
                                seq.append(tempSorted)
                            else:
                                seq.append(i)
                                subseq.append(len(i))
                        if subseq:
                            self.subSeqLengthList.append(subseq)
                        rowNum += 1
                        if seq:
                            self.database[rowNum] = seq



    def getDatabaseSize(self) -> int:
        """Return the number of sequences.

        Returns
        -------
        int
            Number of non-empty sequences.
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

    def getMinimumSequenceLength(self) -> int:
        """Return the smallest number of itemsets of a sequence.

        Returns
        -------
        int
            Minimum sequence size.
        """
        return min(self.seqLengthList)

    def getAverageSubsequencePerSequenceLength(self) -> float:
        """Print the totals, then return the average number of itemsets of a sequence.

        Returns
        -------
        float
            Total number of itemsets divided by the number of sequences.
        """
        totalLength = sum(self.seqLengthList)
        print(f"Total Length of all sequences: {totalLength} and number of sequences: {len(self.database)}")
        return totalLength / len(self.database)

    def getAverageItemPerSubsequenceLength(self) -> float:

        """Return the average number of items of an itemset.

        Returns
        -------
        float
            Total number of item occurrences divided by the total number of itemsets.
        """

        totalLength = sum(list(map(sum,self.subSeqLengthList)))
        return totalLength / sum(self.seqLengthList)

    def getMaximumSequenceLength(self) -> int:
        """Return the largest number of itemsets of a sequence.

        Returns
        -------
        int
            Maximum sequence size.
        """
        return max(self.seqLengthList)

    def getStandardDeviationSequenceLength(self) -> float:
        """Return the standard deviation of the sequence sizes.

        Returns
        -------
        float
            Population standard deviation of the numbers of itemsets.
        """
        return statistics.pstdev(self.seqLengthList)

    def getVarianceSequenceLength(self) -> float:
        """Return the variance of the sequence sizes.

        Returns
        -------
        float
            Sample variance (divisor :math:`n-1`) of the numbers of itemsets.
        """
        return statistics.variance(self.seqLengthList)

    def getSequenceSize(self) -> int:
        """Return the total number of itemsets.

        Returns
        -------
        int
            Sum of the sequence sizes.
        """
        return sum(self.seqLengthList)

    def getMinimumSubsequenceLength(self) -> int:
        """Return the smallest number of items of an itemset.

        Returns
        -------
        int
            Minimum subsequence size.
        """
        return min(list(map(min,self.subSeqLengthList)))

    def getAverageItemPerSequenceLength(self) -> float:
        """Return the average number of item occurrences of a sequence.

        Returns
        -------
        float
            Total number of item occurrences divided by the number of sequences.
        """
        totalLength = sum(list(map(sum,self.subSeqLengthList)))
        return totalLength / len(self.database)

    def getMaximumSubsequenceLength(self) -> int:
        """Return the largest number of items of an itemset.

        Returns
        -------
        int
            Maximum subsequence size.
        """
        return max(list(map(max,self.subSeqLengthList)))

    def getStandardDeviationSubsequenceLength(self) -> float:
        """Return the standard deviation of the subsequence sizes.

        Returns
        -------
        float
            Population standard deviation of the numbers of items of all itemsets.
        """
        allList=[]
        for i in self.subSeqLengthList:
            allList=allList+i
        return statistics.pstdev(allList)

    def getVarianceSubsequenceLength(self) -> float:
        """Return the variance of the subsequence sizes.

        Returns
        -------
        float
            Sample variance (divisor :math:`n-1`) of the numbers of items of all itemsets.
        """
        allList = []
        for i in self.subSeqLengthList:
            allList = allList + i
        return statistics.variance(allList)

    def getSortedListOfItemFrequencies(self) -> Dict[str, int]:
        """Return the frequency of every item, most frequent first.

        Returns
        -------
        dict of str to int
            Maps every item to its number of occurrences in the itemsets, in decreasing order.
        """
        itemFrequencies = {}
        for seq in self.database:
            for sub in self.database[seq]:
                for item in sub:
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
            Maps the upper bound :math:`b_j` of every range to the number of items in it. Ranges with the same bound
            (possible when the maximum is small) overwrite one another.
        """
        fre = self.getSortedListOfItemFrequencies()
        rangeFrequencies = {}
        maximum = max([i for i in fre.values()])
        values = [int(i * maximum / 6) for i in range(1, 6)]
        va = len({key: val for key, val in fre.items() if 0 < val < values[0]})
        rangeFrequencies[values[0]] = va
        for i in range(1, len(values)):
            va = len({key: val for key, val in fre.items() if values[i] > val > values[i - 1]})
            rangeFrequencies[values[i]] = va
        return rangeFrequencies

    def getSequencialLengthDistribution(self) -> Dict[int, int]:
        """Return the distribution of the sequence sizes.

        Returns
        -------
        dict of int to int
            Maps every number of itemsets to the number of sequences of that size, in increasing order.
        """
        transactionLength = {}
        for length in self.seqLengthList:
            transactionLength[length] = transactionLength.get(length, 0)
            transactionLength[length] += 1
        return {k: v for k, v in sorted(transactionLength.items(), key=lambda x: x[0])}

    def getSubsequencialLengthDistribution(self) -> Dict[int, int]:
        """Return the distribution of the subsequence sizes.

        Returns
        -------
        dict of int to int
            Maps every number of items to the number of itemsets of that size, in increasing order.
        """
        transactionLength = {}
        for sublen in self.subSeqLengthList:
            for length in sublen:
                transactionLength[length] = transactionLength.get(length, 0)
                transactionLength[length] += 1
        return {k: v for k, v in sorted(transactionLength.items(), key=lambda x: x[0])}

    def run(self) -> None:
        """Read the database; call it before any other method.

        Returns
        -------
        None
        """
        self.readDatabase()

    def printStats(self) -> None:
        """Print the statistics of the sequences and of their itemsets.

        Returns
        -------
        None
        """
        print(f'Database size (total no of sequence) : {self.getDatabaseSize()}')
        print(f'Number of items : {self.getTotalNumberOfItems()}')
        print(f'Minimum Sequence Size : {self.getMinimumSequenceLength()}')
        print(f'Average Sequence Size : {self.getAverageSubsequencePerSequenceLength()}')
        print(f'Maximum Sequence Size : {self.getMaximumSequenceLength()}')
        print(f'Standard Deviation Sequence Size : {self.getStandardDeviationSequenceLength()}')
        print(f'Variance in Sequence Sizes : {self.getVarianceSequenceLength()}')
        print(f'Sequence size (total no of subsequence) : {self.getSequenceSize()}')
        print(f'Minimum subSequence Size : {self.getMinimumSubsequenceLength()}')
        print(f'Average subSequence Size : {self.getAverageItemPerSubsequenceLength()}')
        print(f'Maximum subSequence Size : {self.getMaximumSubsequenceLength()}')
        print(f'Standard Deviation Sequence Size : {self.getStandardDeviationSubsequenceLength()}')
        print(f'Variance in Sequence Sizes : {self.getVarianceSubsequenceLength()}')

    def plotGraphs(self) -> None:
        """Plot the item frequencies, the sequence sizes and the subsequence sizes.

        Returns
        -------
        None
        """
        itemFrequencies = self.getFrequenciesInRange()
        seqLen = self.getSequencialLengthDistribution()
        subLen=self.getSubsequencialLengthDistribution()

        custom_counter = Counter()
        for seq in self.database.values():
            for sub in seq:
                custom_counter.update(sub)

        # print(custom_counter)

        # print(itemFrequencies)
        plt.plotLineGraphFromDictionary(custom_counter, 100, 0, 'No of items', 'frequency')
        plt.plotLineGraphFromDictionary(seqLen, 100, 0, 'sequence length', 'frequency')
        plt.plotLineGraphFromDictionary(subLen, 100, 0, 'subsequence length', 'frequency')

if __name__ == '__main__':
    _ap=str()
    if len(sys.argv)==3 or len(sys.argv)==2:
        if len(sys.argv)==3:
            _ap=sequentialDatabase(sys.argv[1],sys.argv[2])
        if len(sys.argv) == 2:
            _ap = sequentialDatabase(sys.argv[1])
        _ap.run()
        _ap.printStats()
        _ap.plotGraphs()
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
