#  ParallelPFPGrowth is one of the fundamental distributed algorithm to discover periodic-frequent patterns in a temporal database. It is based PySpark framework.
#
# *Importing this algorithm into a python program*
# --------------------------------------------------------
#
#
#             from PAMI.periodicFrequentPattern.pyspark import parallelPFPGrowth as alg
#
#             obj = alg.Parallel_PPFP(iFile, minSup, maxPer, numWorkers, sep='\t')
#
#             obj.mine()
#
#             periodicFrequentPatterns = obj.getPatterns()
#
#             print("Total number of Periodic Frequent Patterns:", len(periodicFrequentPatterns))
#
#             obj.save(oFile)
#
#             Df = obj.getPatternsAsDataFrame()
#
#             memUSS = obj.getMemoryUSS()
#
#             print("Total Memory in USS:", memUSS)
#
#             memRSS = obj.getMemoryRSS()
#
#             print("Total Memory in RSS", memRSS)
#
#             run = obj.getRuntime()
#
#             print("Total ExecutionTime in seconds:", run)
#


_copyright_ = """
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
     Copyright (C)  2021 Rage Uday Kiran

"""

import sys
import time
import psutil
import os
import pandas as pd
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI import _sparkStorage as _storage
from PAMI._candidatePatterns import CandidatePatternsMixin


class Node:
    """
    A class used to represent the node of a periodic-frequent pattern tree

    :Attributes:

        item : int or None
            Storing item of a node (the rank of the item; None for the root)
        parent : Node
            To maintain the parent of every node
        children : dict
            To maintain the children of a node
        timeStamps : list
            The timestamps of the transactions that end at this node

    """

    __slots__ = ('item', 'parent', 'children', 'timeStamps')

    def __init__(self, item, parent=None):
        """
        Initializing the Node class

        :param item: item of a node
        :param parent: parent of a node

        """
        self.item = item
        self.parent = parent
        self.children = {}
        self.timeStamps = []


class Tree:
    """
    A periodic-frequent pattern tree: a prefix tree of transactions in which the last node of a transaction keeps
    the timestamps of the transaction.

    :Attributes:

        root : Node
            The root node of the tree
        nodeLink : dict
            The nodes of every item

    :Methods:

        addTransaction(transaction, timeStamps)
            Adds a transaction that occurs at the given timestamps
        timeStamps(item)
            The timestamps of the transactions that contain an item at the bottom of the tree
        conditionalPatternBase(item)
            The prefixes of an item at the bottom of the tree, each with its timestamps
        removeItem(item)
            Removes an item at the bottom of the tree
    """

    def __init__(self):
        self.root = Node(None)
        self.nodeLink = {}

    def addTransaction(self, transaction, timeStamps):
        """
        Adds a transaction to the tree.

        :param transaction: The items of the transaction, in the order of the tree.
        :param timeStamps: The timestamps at which the transaction occurs.
        :return: None
        """
        current = self.root
        for item in transaction:
            child = current.children.get(item)
            if child is None:
                child = Node(item, current)
                current.children[item] = child
                self.nodeLink.setdefault(item, []).append(child)
            current = child
        current.timeStamps.extend(timeStamps)

    def timeStamps(self, item):
        """
        The timestamps of the transactions that contain an item. The item must be at the bottom of the tree: the
        items below it have been removed with removeItem.

        :param item: The item.
        :return: list of timestamps
        """
        stamps = []
        for node in self.nodeLink[item]:
            stamps.extend(node.timeStamps)
        return stamps

    def conditionalPatternBase(self, item):
        """
        The prefixes of an item at the bottom of the tree.

        :param item: The item.
        :return: list of (items of the prefix, timestamps)
        """
        base = []
        for node in self.nodeLink[item]:
            path = []
            parent = node.parent
            while parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                path.reverse()
                base.append((path, node.timeStamps))
        return base

    def removeItem(self, item):
        """
        Removes an item at the bottom of the tree; its timestamps move to the parents of its nodes.

        :param item: The item.
        :return: None
        """
        for node in self.nodeLink.pop(item):
            node.parent.timeStamps.extend(node.timeStamps)
            del node.parent.children[item]


def _supportAndPeriodicity(timeStamps, lno):
    """
    The support of a pattern and its periodicity: the largest time between two consecutive occurrences, where the
    start of the database (0) and its end (the number of transactions) count as occurrences, as in PFPGrowth.

    :param timeStamps: The timestamps of the transactions that contain the pattern.
    :param lno: The number of transactions of the database.
    :return: (support, periodicity)
    """
    stamps = sorted(timeStamps)
    stamps.append(lno)
    stamps.sort()
    periodicity = 0
    previous = 0
    for stamp in stamps:
        if stamp - previous > periodicity:
            periodicity = stamp - previous
        previous = stamp
    return len(timeStamps), periodicity


def _parseLine(line, sep):
    """A line of a temporal database: (timestamp, items). None for an empty line."""
    fields = [x.strip() for x in line.strip().split(sep)]
    fields = [x for x in fields if x]
    if not fields:
        return None
    return int(fields[0]), fields[1:]


def _genCondTransaction(transaction, rank, numPartitions):
    """
    The conditional transactions of a transaction: for every group of items (the rank of an item modulo the number
    of groups) the part of the transaction that the group needs, up to its last item of the group.

    :param transaction: (timestamp, items)
    :param rank: rank of the periodic-frequent items
    :param numPartitions: number of groups
    :return: list of (group, (timestamp, ranks of the items))
    """
    timeStamp, items = transaction
    ranks = sorted({rank[item] for item in items if item in rank})
    condTrans = {}
    for position in range(len(ranks) - 1, -1, -1):
        partition = ranks[position] % numPartitions
        if partition not in condTrans:
            condTrans[partition] = (timeStamp, ranks[:position + 1])
            if len(condTrans) == numPartitions:
                break
    return list(condTrans.items())


def _genPeriodicPatterns(tree, suffix, minSup, maxPer, lno, isResponsible=None):
    """
    Generates the periodic-frequent patterns of a tree by pattern growth.

    :param tree: The periodic-frequent pattern tree (it is consumed).
    :param suffix: The items that every pattern of this tree is extended with.
    :param minSup: The minimum support.
    :param maxPer: The maximum periodicity.
    :param lno: The number of transactions of the database.
    :param isResponsible: None, or a function that tells whether the patterns of an item are generated here.
    :return: A generator of (ranks of the items, support, periodicity).
    """
    for item in sorted(tree.nodeLink, reverse=True):
        if isResponsible is None or isResponsible(item):
            support, periodicity = _supportAndPeriodicity(tree.timeStamps(item), lno)
            if support >= minSup and periodicity <= maxPer:
                pattern = suffix + [item]
                yield pattern, support, periodicity
                base = tree.conditionalPatternBase(item)
                stamps = {}
                for path, pathStamps in base:
                    for other in path:
                        if other in stamps:
                            stamps[other].extend(pathStamps)
                        else:
                            stamps[other] = list(pathStamps)
                keep = set()
                for other, otherStamps in stamps.items():
                    if len(otherStamps) >= minSup and _supportAndPeriodicity(otherStamps, lno)[1] <= maxPer:
                        keep.add(other)
                if keep:
                    conditionalTree = Tree()
                    for path, pathStamps in base:
                        path = [other for other in path if other in keep]
                        if path:
                            conditionalTree.addTransaction(path, pathStamps)
                    for found in _genPeriodicPatterns(conditionalTree, pattern, minSup, maxPer, lno):
                        yield found
        tree.removeItem(item)


def _minePartition(partition, transactions, minSup, maxPer, lno, numPartitions):
    """
    Builds the tree of a group of items and generates the periodic-frequent patterns that end with an item of the
    group.

    :param partition: The number of the group.
    :param transactions: The conditional transactions of the group: (timestamp, ranks of the items).
    :return: A generator of (ranks of the items, support, periodicity).
    """
    tree = Tree()
    for timeStamp, ranks in transactions:
        tree.addTransaction(ranks, [timeStamp])
    return _genPeriodicPatterns(tree, [], minSup, maxPer, lno, lambda item: item % numPartitions == partition)


class Parallel_PPFP(CandidatePatternsMixin):
    """
    :Description:   Parallel_PPFP discovers the periodic-frequent patterns of a temporal database with Apache Spark:
                    the patterns whose support is no less than minSup and whose periodicity (the largest time
                    between two consecutive occurrences, the start and the end of the database included) is no more
                    than maxPeriod. The periodic-frequent items are divided into numWorkers groups; every group
                    gets the transactions it needs, builds a periodic-frequent pattern tree and mines it
                    independently of the other groups.

    :param  inputData: str or RDD :
                   Name of a temporal database (one transaction per line: timestamp, then the items, separated by
                   sep; a local file or a file of HDFS or of an object store), or an RDD of such lines.
    :param  minSup: int or float or str :
                   The minimum support. An integer (10, "10") is a number of transactions; a float (0.01, "0.01")
                   is a proportion of the number of transactions.
    :param  maxPeriod: int or float or str :
                   The maximum periodicity, as a number or as a proportion of the number of transactions.
    :param  numWorkers: int :
                   The number of groups the periodic-frequent items are divided into (and the least number of
                   partitions the database is read into).
    :param  sep: str :
                   The separator of the items in a transaction. The default is a tab.

    :Attributes:

        finalPatterns : dict
            the periodic-frequent patterns: {items joined by a tab: [support, periodicity]}
        startTime, endTime : float
            the times at which the mining started and ended
        memoryUSS, memoryRSS : float
            the memory of the driver process after mining

    :Methods:

        mine()
            Mining process will start from here
        getPatterns()
            Complete set of patterns will be retrieved with this function
        save(oFile, fileFormat)
            Complete set of periodic-frequent patterns will be loaded in to an output file
        getPatternsAsDataFrame()
            Complete set of periodic-frequent patterns will be loaded in to a dataframe
        getMemoryUSS()
            Total amount of USS memory consumed by the mining process will be retrieved from this function
        getMemoryRSS()
            Total amount of RSS memory consumed by the mining process will be retrieved from this function
        getRuntime()
            Total amount of runtime taken by the mining process will be retrieved from this function

    **Executing the code on terminal:**
    ----------------------------------------

    .. code-block:: console

      Format:

      (.venv) $ python3 parallelPFPGrowth.py <inputFile> <outputFile> <minSup> <maxPeriod> <numWorkers> [sep]

      Example Usage:

      (.venv) $ python3 parallelPFPGrowth.py sampleTDB.txt patterns.txt 0.3 0.4 4

    **Importing this algorithm into a python program**
    --------------------------------------------------------

    .. code-block:: python

            from PAMI.periodicFrequentPattern.pyspark import parallelPFPGrowth as alg

            obj = alg.Parallel_PPFP(iFile, minSup, maxPer, numWorkers)

            obj.mine()

            periodicFrequentPatterns = obj.getPatterns()

            print("Total number of Periodic Frequent Patterns:", len(periodicFrequentPatterns))

            obj.save(oFile)

            Df = obj.getPatternsAsDataFrame()

            memUSS = obj.getMemoryUSS()

            print("Total Memory in USS:", memUSS)

            memRSS = obj.getMemoryRSS()

            print("Total Memory in RSS", memRSS)

            run = obj.getRuntime()

            print("Total ExecutionTime in seconds:", run)

    """

    def __init__(self, inputData, minSup, maxPeriod, numWorkers, sep='\t'):
        self._oFile = None
        self._minSup = minSup
        self._maxPeriod = maxPeriod
        self._minSupInput = minSup
        self._maxPeriodInput = maxPeriod
        self._numPartitions = max(1, int(numWorkers))
        self._startTime = 0.0
        self._endTime = 0.0
        self._finalPatterns = {}
        self._FPList = []
        self._inputData = inputData
        self._sep = sep
        self._memoryUSS = 0.0
        self._memoryRSS = 0.0
        self._lno = 0
        self.sc = None

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self):
        """
        Start the mining process

        """
        self.mine()

    def mine(self):
        """
        Start the mining process

        """
        self._resetCandidatePatterns()
        self._startTime = time.time()
        self._finalPatterns = {}

        # Initialize SparkContext
        # The database may be a local file or a file of HDFS or of an object store (s3a://, abfss://, gs://, ...);
        # see PAMI/_sparkStorage.py. The master is local[*] unless one is configured (spark-submit).
        self._inputData = _storage.normalize(self._inputData)
        sc, createdContext = _storage.sparkContext("Parallel_PPFP", None, [self._inputData])

        # The functions that run on the executors use these variables, not self (an RDD cannot be sent to them)
        sep, numPartitions = self._sep, self._numPartitions
        if isinstance(self._inputData, str):  # Check if input is a file path
            lines = sc.textFile(self._inputData, numPartitions)
        else:  # Assume input is already an RDD
            lines = self._inputData
        rdd = lines.map(lambda line: _parseLine(line, sep)).filter(lambda trans: trans is not None).persist()

        self._lno = lno = rdd.count()
        self._minSup = minSup = self._convert(self._minSupInput)
        self._maxPeriod = maxPer = self._convert(self._maxPeriodInput)

        # Get the items that are frequent and periodic, the most frequent one first
        freqItems = rdd.flatMap(lambda trans: [(item, trans[0]) for item in set(trans[1])]) \
            .groupByKey() \
            .map(lambda x: (x[0],) + _supportAndPeriodicity(x[1], lno)) \
            .filter(lambda x: x[1] >= minSup and x[2] <= maxPer) \
            .collect()
        freqItems.sort(key=lambda x: (-x[1], x[0]))

        self._FPList = FPList = [x[0] for x in freqItems]
        rank = dict([(item, index) for (index, item) in enumerate(FPList)])

        if rank:
            # Generate conditional transactions by partition
            workByPartition = rdd.flatMap(lambda x: _genCondTransaction(x, rank, numPartitions)).groupByKey()

            # Build the tree of every partition and generate its periodic frequent patterns
            freqPatterns = workByPartition.flatMap(
                lambda x: _minePartition(x[0], x[1], minSup, maxPer, lno, numPartitions))

            result = freqPatterns.map(
                lambda found: ("\t".join(FPList[z] for z in sorted(found[0])), [found[1], found[2]])).collect()

            # Update final patterns with results from frequent patterns
            self._finalPatterns.update(dict(result))
        rdd.unpersist()

        # Track execution time and memory usage
        self._endTime = time.time()
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

        # Stop the SparkContext (one that the user started is kept)
        if createdContext:
            sc.stop()

        print("Periodic frequent patterns were generated successfully using Parallel Periodic FPGrowth algorithm")

    def _convert(self, value):
        """
        to convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        elif type(value) is float:
            value = (self._lno * value)
        elif type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._lno * value)
            else:
                value = int(value)
        else:
            print("minSup is not correct")
        return value

    def getPartitionId(self, value):
        """
        The group of an item

        :param value: rank of the item
        :return: number of the group

        """
        return value % self._numPartitions

    def getMemoryUSS(self):
        """Total amount of USS memory consumed by the mining process will be retrieved from this function

        :return: returning USS memory consumed by the mining process
        :rtype: float
        """
        return self._memoryUSS

    def getMemoryRSS(self):
        """Total amount of RSS memory consumed by the mining process will be retrieved from this function

        :return: returning RSS memory consumed by the mining process
        :rtype: float
        """
        return self._memoryRSS

    def getRuntime(self):
        """Calculating the total amount of runtime taken by the mining process


        :return: returning total amount of runtime taken by the mining process
        :rtype: float
        """
        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self):
        """Storing final periodic-frequent patterns in a dataframe

        :return: returning periodic-frequent patterns in a dataframe
        :rtype: pd.DataFrame
        """
        data = [[pattern, values[0], values[1]] for pattern, values in self._finalPatterns.items()]
        return pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])

    def save(self, outFile, fileFormat="csv"):
        """Complete set of periodic-frequent patterns will be loaded in to a output file

        :param outFile: name of the output file
        :type outFile: file
        :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default is csv.
        :type fileFormat: str
        """
        if _storage.isRemote(outFile):
            # a file of HDFS or of an object store (s3a://, abfss://, gs://, ...): written here, then moved there
            _storage.saveRemote(lambda name: self.save(name, fileFormat), outFile, "Parallel_PPFP")
            self._oFile = _storage.normalize(outFile)
            return
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        with open(self._oFile, 'w+') as writer:
            for x, y in self._finalPatterns.items():
                s1 = x + ":" + str(y[0]) + ":" + str(y[1])
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """ Function to send the set of periodic-frequent patterns after completion of the mining process

        :return: returning periodic-frequent patterns: {items joined by a tab: [support, periodicity]}

        :rtype: dict
        """
        return self._finalPatterns

    def printResults(self):
        """
        This function is used to print the results
        """
        print("Total number of Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:", self.getRuntime())


if __name__ == "__main__":
    if len(sys.argv) == 6 or len(sys.argv) == 7:
        if len(sys.argv) == 7:
            pp_fp = Parallel_PPFP(sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
        else:
            pp_fp = Parallel_PPFP(sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5])
        pp_fp.mine()
        finalPatterns = pp_fp.getPatterns()
        print("Total number of Periodic Frequent Patterns:", len(finalPatterns))
        pp_fp.save(sys.argv[2])
        memUSS = pp_fp.getMemoryUSS()
        print("Total Memory in USS:", memUSS)
        memRSS = pp_fp.getMemoryRSS()
        print("Total Memory in RSS", memRSS)
        run = pp_fp.getRuntime()
        print("Total ExecutionTime in ms:", run)
    else:
        print("Error! The number of input parameters does not match the total number of parameters provided")
