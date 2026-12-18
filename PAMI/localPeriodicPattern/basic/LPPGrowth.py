# Local Periodic Patterns, which are patterns (sets of events) that have a periodic behavior in some non predefined
# time-intervals. A pattern is said to be a local periodic pattern if it appears regularly and continuously in some
# time-intervals. The maxSoPer (maximal period of spillovers) measure allows detecting time-intervals of variable
# lengths where a pattern is continuously periodic, while the minDur (minimal duration) measure ensures that those
# time-intervals have a minimum duration.
#
#
# **Importing this algorithm into a python program**
# --------------------------------------------------------
#
#             from PAMI.localPeriodicPattern.basic import LPPGrowth as alg
#
#             obj = alg.LPPGrowth(iFile, maxPer, maxSoPer, minDur)
#
#             obj.mine()
#
#             localPeriodicPatterns = obj.getPatterns()
#
#             print(f'Total number of local periodic patterns: {len(localPeriodicPatterns)}')
#
#             obj.save(oFile)
#
#             Df = obj.getPatternsAsDataFrame()
#
#             memUSS = obj.getMemoryUSS()
#
#             print(f'Total memory in USS: {memUSS}')
#
#             memRSS = obj.getMemoryRSS()
#
#             print(f'Total memory in RSS: {memRSS}')
#
#             runtime = obj.getRuntime()
#
#             print(f'Total execution time in seconds: {runtime})
#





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
     Copyright (C)  2021 Rage Uday Kiran

"""



from PAMI.localPeriodicPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO

def _rowsOfBits(bits: int) -> List[int]:
    """
    Row indexes, in increasing order, of the set bits of a bit vector (bit r stands for row r of the database).
    """
    s = bin(bits)[:1:-1]
    rows = []
    i = s.find('1')
    while i != -1:
        rows.append(i)
        i = s.find('1', i + 1)
    return rows


def _bitsOfRows(rows: List[int], size: int) -> int:
    """
    Bit vector of a list of row indexes.
    """
    vector = bytearray((size + 7) // 8)
    for r in rows:
        vector[r >> 3] |= 1 << (r & 7)
    return int.from_bytes(bytes(vector), 'little')


def _periodicTimeIntervals(stamps: List[int], tsMax: int, maxPer: float, maxSoPer: float, minDur: float) -> Set[Tuple[int, int]]:
    """
    Periodic time-intervals (PTL) of a pattern from its timestamps (Fournier-Viger et al., Information Sciences 2020).

    stamps are the timestamps of the transactions that contain the pattern, in increasing order and with repetition
    (two transactions with the same timestamp give a period of 0). An interval opens at ts_{k-1} when the period
    ts_k - ts_{k-1} is at most maxPer; while it is open the spillover is soPer = max(0, soPer + per - maxPer). When
    soPer exceeds maxSoPer, the interval closes at the last occurrence before that period. The period from the last
    occurrence to the last timestamp of the database (tsMax) is processed the same way, and an interval that is
    still open after it ends at tsMax. An interval is kept if its end minus its start is at least minDur; the
    reported end is the end used for this duration test.

    As in the earlier PAMI implementations, soPer is set to maxSoPer when an interval opens (before the opening
    period is added), so the spillover a pattern can absorb is built up by periods shorter than maxPer.
    """
    PTL = set()
    if not stamps:
        return PTL
    start = None
    soPer = 0
    tsPre = stamps[0]
    for ts in stamps[1:]:
        per = ts - tsPre
        if start is None:
            if per > maxPer:
                tsPre = ts
                continue
            start = tsPre
            soPer = maxSoPer
        soPer = max(0, soPer + per - maxPer)
        if soPer > maxSoPer:
            if tsPre - start >= minDur:
                PTL.add((start, tsPre))
            start = None
        tsPre = ts
    if start is not None:
        soPer = max(0, soPer + tsMax - tsPre - maxPer)
        if soPer > maxSoPer:
            if tsPre - start >= minDur:
                PTL.add((start, tsPre))
        elif tsMax - start >= minDur:
            PTL.add((start, tsMax))
    return PTL


def _patternItems(pattern: Union[Tuple[str, ...], str]) -> List[str]:
    """
    Items of a pattern key (a single item is stored as a string, an itemset as a tuple).
    """
    return [pattern] if isinstance(pattern, str) else list(pattern)


class Node:
    """
    A node of the local periodic pattern tree (LPP-tree).

    :Attributes:
        item : str
            item of the node (None for the root)
        parent : Node
            parent node
        children : dict
            child nodes by item
        tidList : list
            row indexes of the transactions whose (filtered and ordered) items end at this node
    """
    __slots__ = ('item', 'parent', 'children', 'tidList')

    def __init__(self, item: Any = None, parent: 'Node' = None) -> None:
        self.item = item
        self.parent = parent
        self.children = {}
        self.tidList = []

    def getChild(self, item: Any) -> Any:
        """
        :return: the child node of item, or None
        """
        return self.children.get(item)


class Tree:
    """
    The LPP-tree: a prefix tree of the transactions, each restricted to its local periodic items in a fixed order;
    the row indexes of a transaction are stored in the node where its path ends.

    :Attributes:
        root : Node
            root node
        nodeLinks : dict
            the nodes of each item
    """

    def __init__(self) -> None:
        self.root = Node()
        self.nodeLinks = {}

    def addTransaction(self, transaction: List[Any], tidList: List[int]) -> None:
        """
        Adds a path for the ordered items of a transaction (or of a prefix path) with its row indexes.
        """
        current = self.root
        for item in transaction:
            child = current.children.get(item)
            if child is None:
                child = Node(item, current)
                current.children[item] = child
                self.nodeLinks.setdefault(item, []).append(child)
            current = child
        current.tidList.extend(tidList)

    def removeItem(self, item: Any) -> None:
        """
        Removes the nodes of item, which are leaves once every later item has been processed, and passes their row
        indexes to their parents.
        """
        for node in self.nodeLinks.pop(item, []):
            node.parent.tidList.extend(node.tidList)
            del node.parent.children[item]


from PAMI._candidatePatterns import CandidatePatternsMixin


class LPPGrowth(CandidatePatternsMixin, _ab._localPeriodicPatterns):
    """
    :Description:

        Local Periodic Patterns, which are patterns (sets of events) that have a periodic behavior in some non predefined
        time-intervals. A pattern is said to be a local periodic pattern if it appears regularly and continuously in some
        time-intervals. The maxSoPer (maximal period of spillovers) measure allows detecting time-intervals of variable
        lengths where a pattern is continuously periodic, while the minDur (minimal duration) measure ensures that those
        time-intervals have a minimum duration.

    :Reference:

        Fournier-Viger, P., Yang, P., Kiran, R. U., Ventura, S., Luna, J. M.. (2020). Mining Local Periodic Patterns in
        a Discrete Sequence. Information Sciences, Elsevier, to appear. [ppt] DOI: 10.1016/j.ins.2020.09.044

    :param  iFile: str :
                   Name of the Input file to mine complete set of local periodic pattern's
    :param  oFile: str :
                   Name of the output file to store complete set of local periodic patterns
    :param  minDur: str:
                   Minimal duration in seconds between consecutive periods of time-intervals where a pattern is continuously periodic.
    :param  maxPer: float:
                   Controls the maximum number of transactions in which any two items within a pattern can reappear.
    :param  maxSoPer: float:
                   Controls the maximum number of time periods between consecutive periods of time-intervals where a pattern is continuously periodic.

    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.

    :Attributes:

            iFile : str
                Input file name or path of the input file
            oFile : str
                Output file name or path of the output file
            maxPer : float
                User defined maxPer value.
            maxSoPer : float
                User defined maxSoPer value.
            minDur : float
                User defined minDur value.
            tsMin : int / date
                First time stamp of input data.
            tsMax : int / date
                Last time stamp of input data.
            startTime : float
                Time when start of execution the algorithm.
            endTime : float
                Time when end of execution the algorithm.
            finalPatterns : dict
                To store local periodic patterns and its PTL.
            tsList : dict
                To store items and its time stamp as bit vector.
            root : Tree
                It is root node of transaction tree of whole input data.
            PTL : dict
                Storing the item and its PTL.
            items : list
                Storing local periodic item list.
            sep: str
                separator used to distinguish items from each other. The default separator is tab space.

    :Methods:

            findSeparator(line)
                Find the separator of the line which split strings.
            creteLPPlist()
                Create the local periodic patterns list from input data.
            createTSList()
                Create the tsList as bit vector from input data.
            generateLPP()
                Generate 1 length local periodic pattens by tsList and execute depth first search.
            createLPPTree()
                Create LPPTree of local periodic item from input data.
            patternGrowth(tree, prefix, prefixPFList)
                Execute pattern growth algorithm. It is important function in this program.
            calculatePTL(tsList)
                Calculate PTL from input tsList as integer list.
            calculatePTLbit(tsList)
                Calculate PTL from input tsList as bit vector.
            mine()
                Mining process will start from here.
            getMemoryUSS()
                Total amount of USS memory consumed by the mining process will be retrieved from this function.
            getMemoryRSS()
                Total amount of RSS memory consumed by the mining process will be retrieved from this function.
            getRuntime()
                Total amount of runtime taken by the mining process will be retrieved from this function.
            getLocalPeriodicPatterns()
                return local periodic patterns and its PTL
            save(oFile)
                Complete set of local periodic patterns will be loaded in to an output file.
            getPatternsAsDataFrame()
                Complete set of local periodic patterns will be loaded in to a dataframe.

    **Executing the code on terminal:**
    ---------------------------------------

    .. code-block:: console

      Format:

      (.venv) $ python3 LPPMGrowth.py <inputFile> <outputFile> <maxPer> <minSoPer> <minDur>

      Example Usage:

      (.venv) $ python3 LPPMGrowth.py sampleDB.txt patterns.txt 0.3 0.4 0.5

    .. note: minDur will be considered as time interval between two consecutive periods


    **Sample run of importing the code:**
    ----------------------------------------
    .. code-block:: python

            from PAMI.localPeriodicPattern.basic import LPPGrowth as alg

            obj = alg.LPPGrowth(iFile, maxPer, maxSoPer, minDur)

            obj.mine()

            localPeriodicPatterns = obj.getPatterns()

            print(f'Total number of local periodic patterns: {len(localPeriodicPatterns)}')

            obj.save(oFile)

            Df = obj.getPatternsAsDataFrame()

            memUSS = obj.getMemoryUSS()

            print(f'Total memory in USS: {memUSS}')

            memRSS = obj.getMemoryRSS()

            print(f'Total memory in RSS: {memRSS}')

            runtime = obj.getRuntime()

            print(f'Total execution time in seconds: {runtime})

    **Credits:**
    --------------
        The complete program was written by So Nakamura under the supervision of Professor Rage Uday Kiran.
    """
    _localPeriodicPatterns__iFile = ' '
    _localPeriodicPatterns__oFile = ' '
    _localPeriodicPatterns__maxPer = str()
    _localPeriodicPatterns__maxSoPer = str()
    _localPeriodicPatterns__minDur = str()
    __tsMax = 0
    _localPeriodicPatterns__startTime = float()
    _localPeriodicPatterns__endTime = float()
    _localPeriodicPatterns__memoryUSS = float()
    _localPeriodicPatterns__memoryRSS = float()
    _localPeriodicPatterns__finalPatterns = {}
    __times = []
    _localPeriodicPatterns__sep = ' '
    __Database = []

    def __creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self.__Database = []
        if isinstance(self._localPeriodicPatterns__iFile, str) and _ab._validators.url(self._localPeriodicPatterns__iFile):
            data = _dbIO.openUrl(self._localPeriodicPatterns__iFile, self._localPeriodicPatterns__sep)
            for line in data:
                line.strip()
                line = line.decode("utf-8")
                temp = [i.rstrip() for i in line.split(self._localPeriodicPatterns__sep)]
                temp = [x for x in temp if x]
                self.__Database.append(temp)
        else:
            try:
                with _dbIO.openDatabase(self._localPeriodicPatterns__iFile, self._localPeriodicPatterns__sep) as f:
                    for line in f:
                        line.strip()
                        temp = [i.rstrip() for i in line.split(self._localPeriodicPatterns__sep)]
                        temp = [x for x in temp if x]
                        self.__Database.append(temp)
            except IOError:
                print("File Not Found")
                quit()

    def __init__(self, iFile: Any, maxPer: Union[int, float, str], maxSoPer: Union[int, float, str],
                 minDur: Union[int, float, str], sep: str = '\t') -> None:
        super().__init__(iFile, maxPer, maxSoPer, minDur, sep)
        # the user inputs are kept so that every run converts them afresh
        self._maxPerInput = maxPer
        self._maxSoPerInput = maxSoPer
        self._minDurInput = minDur

    def __convert(self, value: Union[int, float, str]) -> Union[int, float]:
        """
        Converts a user-specified threshold: an int is a count (of time units), a float a fraction of the number of
        transactions in the database.

        :param value: user specified threshold
        :type value: int or float or str
        :return: converted value
        :rtype: int or float
        """
        if type(value) is str:
            value = float(value) if '.' in value else int(value)
        if type(value) is float:
            value = len(self.__times) * value
        return value

    def __createTimeline(self) -> Dict[str, List[int]]:
        """
        Reads the timestamp of every transaction (rows are ordered by timestamp, a timestamp may repeat), the last
        timestamp of the database (tsMax), the converted thresholds, and the rows that contain each item.

        :return: the row indexes of each item
        :rtype: dict
        """
        rows = []
        for line in self.__Database:
            if line:
                rows.append((int(line[0]), line[1:]))
        rows.sort(key=lambda row: row[0])
        self.__times = [ts for ts, _ in rows]
        self.__tsMax = self.__times[-1] if self.__times else 0
        self._localPeriodicPatterns__maxPer = self.__convert(getattr(self, '_maxPerInput', self._localPeriodicPatterns__maxPer))
        self._localPeriodicPatterns__maxSoPer = self.__convert(getattr(self, '_maxSoPerInput', self._localPeriodicPatterns__maxSoPer))
        self._localPeriodicPatterns__minDur = self.__convert(getattr(self, '_minDurInput', self._localPeriodicPatterns__minDur))
        itemRows = {}
        for r, (_, items) in enumerate(rows):
            for item in items:
                tids = itemRows.setdefault(item, [])
                if not tids or tids[-1] != r:
                    tids.append(r)
        return itemRows

    def __calculatePTL(self, rows: List[int]) -> Set[Tuple[int, int]]:
        """
        Periodic time-intervals of a pattern from the (increasing) row indexes of the transactions that contain it.

        :param rows: row indexes
        :type rows: list
        :return: PTL
        :rtype: set
        """
        times = self.__times
        return _periodicTimeIntervals([times[r] for r in rows], self.__tsMax, self._localPeriodicPatterns__maxPer,
                                      self._localPeriodicPatterns__maxSoPer, self._localPeriodicPatterns__minDur)

    def __search(self, itemRows: Dict[str, List[int]]) -> None:
        """
        Finds the local periodic items, builds the LPP-tree of the transactions restricted to them (items ordered by
        decreasing support, then by name) and mines it by pattern growth.

        :param itemRows: row indexes of each item
        :type itemRows: dict
        """
        self._recordCandidates((item,) for item in itemRows)
        PTL = {}
        for item, rows in itemRows.items():
            itemPTL = self.__calculatePTL(rows)
            if itemPTL:
                PTL[item] = itemPTL
        order = sorted(PTL, key=lambda item: (-len(itemRows[item]), item))
        rank = {item: index for index, item in enumerate(order)}
        tree = Tree()
        transactions = {}
        for item in order:
            for r in itemRows[item]:
                transactions.setdefault(r, []).append(item)
        for r in sorted(transactions):
            tree.addTransaction(sorted(transactions[r], key=rank.__getitem__), [r])
        self.__patternGrowth(tree, (), order, PTL)

    def __patternGrowth(self, tree: 'Tree', prefix: Tuple[str, ...], order: List[str], PTL: Dict[str, Set[Tuple[int, int]]]) -> None:
        """
        Mines the conditional LPP-tree of prefix: for each item, from the last in the order, prefix plus the item is
        a local periodic pattern; its conditional pattern base (the paths above the item's nodes, with their row
        indexes) gives the items that extend it, which form its conditional tree.

        :param tree: conditional tree of prefix
        :param prefix: local periodic pattern (empty for the whole tree)
        :param order: items of tree in tree order
        :param PTL: periodic time-intervals of prefix plus each item of order
        """
        for item in reversed(order):
            pattern = prefix + (item,)
            self._localPeriodicPatterns__finalPatterns[pattern[0] if len(pattern) == 1 else pattern] = PTL[item]
            base = []
            rowsOf = {}
            for node in tree.nodeLinks.get(item, []):
                path = []
                parent = node.parent
                while parent.item is not None:
                    path.append(parent.item)
                    parent = parent.parent
                if path:
                    path.reverse()
                    base.append((path, node.tidList))
                    for other in path:
                        rowsOf.setdefault(other, []).extend(node.tidList)
            subPTL = {}
            for other, rows in rowsOf.items():
                self._recordCandidate(pattern + (other,))
                otherPTL = self.__calculatePTL(sorted(rows))
                if otherPTL:
                    subPTL[other] = otherPTL
            if subPTL:
                subOrder = [other for other in order if other in subPTL]
                subTree = Tree()
                for path, rows in base:
                    kept = [other for other in path if other in subPTL]
                    if kept:
                        subTree.addTransaction(kept, rows)
                self.__patternGrowth(subTree, pattern, subOrder, subPTL)
            tree.removeItem(item)

    @deprecated("It is recommended to use 'mine()' instead of 'mine()' for mining process. Starting from January 2025, 'mine()' will be completely terminated.")
    def startMine(self) -> None:
        """
        Mining process start from here.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """
        Mining process start from here.
        """
        self._resetCandidatePatterns()
        self._localPeriodicPatterns__startTime = _ab._time.time()
        self._localPeriodicPatterns__finalPatterns = {}
        self.__creatingItemSets()
        itemRows = self.__createTimeline()
        self.__search(itemRows)
        self._localPeriodicPatterns__endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._localPeriodicPatterns__memoryUSS = process.memory_full_info().uss
        self._localPeriodicPatterns__memoryRSS = process.memory_info().rss

    def getMemoryUSS(self) -> float:
        """
        Total amount of USS memory consumed by the mining process will be retrieved from this function

        :return: returning USS memory consumed by the mining process
        :rtype: float
        """

        return self._localPeriodicPatterns__memoryUSS

    def getMemoryRSS(self) -> float:
        """
        Total amount of RSS memory consumed by the mining process will be retrieved from this function

        :return: returning RSS memory consumed by the mining process
        :rtype: float
        """

        return self._localPeriodicPatterns__memoryRSS

    def getRuntime(self) -> float:
        """
        Calculating the total amount of runtime taken by the mining process

        :return: returning total amount of runtime taken by the mining process
        :rtype: float
        """

        return self._localPeriodicPatterns__endTime - self._localPeriodicPatterns__startTime

    def getPatternsAsDataFrame(self) -> '_ab._pd.DataFrame':
        """
        Storing final local periodic patterns in a dataframe

        :return: returning local periodic patterns in a dataframe
        :rtype: pd.DataFrame
        """

        dataFrame = {}
        data = []
        for a, b in self._localPeriodicPatterns__finalPatterns.items():
            data.append([' '.join(_patternItems(a)), b])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'PTL'])
        return dataFrame

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """
        Complete set of local periodic patterns will be loaded in to an output file

        :param outFile: name of the output file
        :type outFile: csv file
        :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default is csv.
        :type fileFormat: str
        :return: None
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._localPeriodicPatterns__oFile = outFile
        with open(self._localPeriodicPatterns__oFile, 'w+') as writer:
            for x, y in self._localPeriodicPatterns__finalPatterns.items():
                pat = '\t'.join(_patternItems(x)) + '\t:'
                for i in sorted(y):
                    pat = pat + str(i) + '\t'
                patternsAndPTL = pat.strip()
                writer.write("%s \n" % patternsAndPTL)

    def getPatterns(self) -> Dict:
        """
        Function to send the set of local periodic patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """
        return self._localPeriodicPatterns__finalPatterns

    def printResults(self) -> None:
        """
        This function is used to print the results
        """
        print("Total number of Local Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:",  self.getRuntime())


if __name__ == '__main__':
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = LPPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
            _ap.mine()
            _ap.save(_ab._sys.argv[2])
        if len(_ab._sys.argv) == 5:
            _ap = LPPGrowth(_ab._sys.argv[1], _ab._sys.argv[2], _ab._sys.argv[3],_ab._sys.argv[4])
            _ap.mine()

        print("Total number of Local Periodic Patterns:", len(_ap.getPatterns()))
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
