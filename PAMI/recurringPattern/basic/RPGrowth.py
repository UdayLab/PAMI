"""RPGrowth: recurring pattern mining in temporal databases.

The algorithm is implemented by the class :class:`RPGrowth`.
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
     Copyright (C)  2021 Rage Uday Kiran

"""

from PAMI.recurringPattern.basic import abstract as _ab
import pandas as pd
from deprecated import deprecated
from PAMI.recurringPattern.basic import abstract as _ab
from PAMI import _databaseIO as _dbIO

_maxPer = float()
_minPS = float()
_minRec = float()
_lno = int()


class _Node(object):
    """
        A class used to represent the node of frequentPatternTree

        :Attributes:

            item : int or None
                Storing item of a node
            timeStamps : list
                To maintain the timestamps of a database at the end of the branch
            parent : node
                To maintain the parent of every node
            children : list
                To maintain the children of a node

        :Methods:

            addChild(itemName)
                Storing the children to their respective parent nodes
        """

    def __init__(self, item, children):
        """ Initializing the Node class

        :param item: Storing the item of a node
        :type item: int or None
        :param children: To maintain the children of a node
        :type children: dict
        """

        self.item = item
        self.children = children
        self.parent = None
        self.timeStamps = []

    def addChild(self, node):
        """
        To add the children to a node

        :param node: parent node in the tree
        """

        self.children[node.item] = node
        node.parent = self


class _Tree(object):
    """
        A class used to represent the frequentPatternGrowth tree structure

        :Attributes:

            root : Node
                Represents the root node of the tree
            summaries : dictionary
                Storing the nodes with same item name
            info : dictionary
                Stores the support of the items

        :Methods:

            addTransactions(Database)
                Creating transaction as a branch in Recurring PatternTree
            getConditionalPatterns(Node)
                Generates the conditional patterns from tree for specific node
            conditionalTransaction(prefixPaths,Support)
                Takes the prefixPath of a node and support at child of the path and extract the frequent patterns from
                prefixPaths and generates prefixPaths with items which are frequent
            remove(Node)
                Removes the node from tree once after generating all the patterns respective to the node
            generatePatterns(Node)
                Starts from the root node of the tree and mines the periodic-frequent patterns

        """

    def __init__(self):
        self.root = _Node(None, {})
        self.summaries = {}
        self.info = {}

    def addTransaction(self, transaction, tid):
        """
        Adding a transaction into tree

        :param transaction: To represent the complete database
        :type transaction: list
        :param tid: To represent the timestamp of a database
        :type tid: list
        :return: rp-tree
        """

        currentNode = self.root
        for i in range(len(transaction)):
            if transaction[i] not in currentNode.children:
                newNode = _Node(transaction[i], {})
                currentNode.addChild(newNode)
                if transaction[i] in self.summaries:
                    self.summaries[transaction[i]].append(newNode)
                else:
                    self.summaries[transaction[i]] = [newNode]
                currentNode = newNode
            else:
                currentNode = currentNode.children[transaction[i]]
        currentNode.timeStamps = currentNode.timeStamps + tid

    def getConditionalPatterns(self, alpha):
        """
        Generates all the conditional patterns of a respective node

        :param alpha: To represent a Node in the tree
        :type alpha: Node
        :return: A tuple consisting of finalPatterns, conditional pattern base and information
        """
        finalPatterns = []
        finalSets = []
        for i in self.summaries[alpha]:
            set1 = i.timeStamps
            set2 = []
            while i.parent.item is not None:
                set2.append(i.parent.item)
                i = i.parent
            if len(set2) > 0:
                set2.reverse()
                finalPatterns.append(set2)
                finalSets.append(set1)
        finalPatterns, finalSets, info = self.conditionalDatabases(finalPatterns, finalSets)
        return finalPatterns, finalSets, info

    @staticmethod
    def generateTimeStamps(node):
        """
        To get the timestamps of a node

        :param node: A node in the tree
        :return: Timestamps of a node
        """

        finalTimeStamps = node.timeStamps
        return finalTimeStamps

    def removeNode(self, nodeValue):
        """
        Removing the node from tree

        :param nodeValue: To represent a node in the tree
        :type nodeValue: node
        :return: Tree with their nodes updated with timestamps
        """

        for i in self.summaries[nodeValue]:
            i.parent.timeStamps = i.parent.timeStamps + i.timeStamps
            del i.parent.children[nodeValue]

    def getTimeStamps(self, alpha):
        """
        To get all the timestamps of the nodes which share same item name

        :param alpha: Node in a tree
        :return: Timestamps of a  node
        """
        temporary = []
        for i in self.summaries[alpha]:
            temporary += i.timeStamps
        return temporary

    @staticmethod
    def getSupportAndPeriod(timeStamps):
        """
        To calculate the recurrence and support

        :param timeStamps: Timestamps of an item set
        :return: recurring intervals with corresponding periodic support, summation of support of periodic intervals, support
        """

        global _maxPer,_minPS
        timeStamps.sort()
        cur = ' '
        st = ' '
        end = ' '
        if len(timeStamps) > 0:
            cur = timeStamps[0]
            st = timeStamps[0]
            end = timeStamps[0]
        ps = 0
        lps = 1
        recli = []
        for i in range(1, len(timeStamps)):
            if abs(timeStamps[i] - cur) <= _maxPer:
                lps += 1
            else:
                if lps >= _minPS:
                    recli.append([st, end, lps])
                    ps += lps
                lps = 1
                st = timeStamps[i]
            cur = timeStamps[i]
            end = cur
        if lps >= _minPS:
            recli.append([st, end, lps])
            ps+=lps
        # print(recli)
        return [recli, ps, len(timeStamps)]

    def conditionalDatabases(self, conditionalPatterns, conditionalTimeStamps):
        """
        It generates the conditional patterns with periodic-frequent items

        :param conditionalPatterns: conditionalPatterns generated from conditionPattern method of a respective node
        :type conditionalPatterns: list
        :param conditionalTimeStamps: Represents the timestamps of a conditional patterns of a node
        :type conditionalTimeStamps: list
        :returns: Returns conditional transactions by removing non recurring items
        """

        global _maxPer, _minPS, _minRec
        pat = []
        timeStamps = []
        data1 = {}
        for i in range(len(conditionalPatterns)):
            for j in conditionalPatterns[i]:
                if j in data1:
                    data1[j] = data1[j] + conditionalTimeStamps[i]
                else:
                    data1[j] = conditionalTimeStamps[i]
        updatedDictionary = {}
        for m in data1:
            updatedDictionary[m] = self.getSupportAndPeriod(data1[m])
        # print(updatedDictionary)
        updatedDictionary = {k: [v[0],v[2]] for k, v in updatedDictionary.items() if v[1] >= (_minPS*_minRec)}
        count = 0
        for p in conditionalPatterns:
            p1 = [v for v in p if v in updatedDictionary]
            trans = sorted(p1, key=lambda x: (updatedDictionary.get(x)[1], -x), reverse=True)
            if len(trans) > 0:
                pat.append(trans)
                timeStamps.append(conditionalTimeStamps[count])
            count += 1
        return pat, timeStamps, updatedDictionary

    def generatePatterns(self, prefix):
        """
        Generates the patterns

        :param prefix: Forms the combination of items
        :type prefix: list
        :returns: yields patterns with their recurrence and support
        """
        global _minRec
        for i in sorted(self.summaries, key=lambda x: (self.info.get(x)[1], -x)):
            pattern = prefix[:]
            pattern.append(i)
            if len(self.info.get(i)[0]) >= _minRec:
                yield pattern, self.info[i]
            patterns, timeStamps, info = self.getConditionalPatterns(i)
            conditionalTree = _Tree()
            conditionalTree.info = info.copy()
            for pat in range(len(patterns)):
                conditionalTree.addTransaction(patterns[pat], timeStamps[pat])
            if len(patterns) > 0:
                for q in conditionalTree.generatePatterns(pattern):
                    yield q
            self.removeNode(i)


from PAMI._candidatePatterns import CandidatePatternsMixin


class RPGrowth(CandidatePatternsMixin, _ab._recurringPatterns):
    r"""Recurring pattern mining with the RP-growth algorithm.

    RP-growth [1]_ discovers the complete set of recurring patterns in a temporal database: the patterns that occur
    periodically in at least minRec time-intervals, each holding at least minPS periodic occurrences. Unlike the
    periodic-frequent model, which requires periodicity over the whole database, the recurring model captures
    patterns that are periodic only in some intervals, such as seasonal behaviour. RP-growth compresses the database
    into a prefix tree whose tail nodes carry timestamps and grows the patterns from conditional trees.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    maxPer : int, float or str
        Maximum period (maxPer), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    minPS : int, float or str
        Minimum periodic support (minPS). An int is used as it is, and a float is multiplied by the number of
        transactions (lines) of the database. A str is read as a float if it contains a decimal point and as an int
        otherwise.
    minRec : int or str
        Minimum recurrence (minRec), a number of periodic-intervals; it is converted with ``int``, so that a str
        with a decimal point raises a ValueError.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    PFPGrowth : Periodic-frequent patterns over the whole database.
    LPPGrowth : Local periodic patterns with spillover.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions
    :math:`t_k = (ts_k, Y_k)`, where :math:`ts_k` is an integer timestamp and :math:`Y_k \subseteq I`; several
    transactions may share a timestamp. The ts-list :math:`TS^X = (ts^X_1, \ldots, ts^X_m)` of a pattern
    :math:`X \subseteq I` is the list of the timestamps of the transactions that contain :math:`X`, in increasing
    order and with repetition, and the support of :math:`X` is :math:`sup(X) = m`. Two consecutive occurrences are
    periodic if :math:`ts^X_k - ts^X_{k-1} \leq maxPer`. A periodic-interval of :math:`X` is a maximal run of
    consecutive occurrences in which every two neighbours are periodic; its periodic support is the number of
    occurrences in the run, and the interval is interesting if its periodic support is at least minPS. The
    recurrence :math:`rec(X)` is the number of interesting periodic-intervals, and :math:`X` is a recurring pattern
    if :math:`rec(X) \geq minRec`.

    The recurrence is not anti-monotone. The program therefore keeps an item (or an extension in a conditional tree)
    only if the sum of the periodic supports of its interesting intervals is at least :math:`minPS \cdot minRec`, an
    upper bound that holds for all supersets, and reports a pattern if its recurrence reaches minRec. Every line is
    one transaction; repeated items of a line are dropped, and the lines are ordered by timestamp.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. With maxPer = 1 and minPS = 2, bread has the
    periodic-intervals [1, 3] (periodic support 3) and [5, 6] (periodic support 2), so that its recurrence is 2,
    whereas butter has only [2, 3].

    The keys of :meth:`getPatterns` are str, which :meth:`getPatternsAsDataFrame` and :meth:`save` iterate as
    sequences of items, so that they write the characters of a pattern separated by spaces (or tabs).

    The complete program was written by C. Saideep under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] R. U. Kiran, H. Shang, M. Toyoda and M. Kitsuregawa, "Discovering recurring patterns in time series," in
       *Proc. 18th International Conference on Extending Database Technology (EDBT)*, 2015.
       https://doi.org/10.5441/002/edbt.2015.10

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.recurringPattern.basic.RPGrowth import RPGrowth
    >>> miner = RPGrowth(db, maxPer=1, minPS=2, minRec=2)
    >>> miner.mine()
    Recurring patterns were generated successfully using RPGrowth algorithm
    >>> for pattern, (intervals, support) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split(), support, intervals)
    ['bread'] 5 [[1, 3, 3], [5, 6, 2]]
    ['milk'] 4 [[1, 2, 2], [5, 6, 2]]
    ['milk', 'bread'] 4 [[1, 2, 2], [5, 6, 2]]

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``,
    ``Support``, ``Recurrance`` and ``intervals``:

    >>> miner.save("recurringPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (3, 4)

    From a terminal, the program reads ``inputFile``, mines it with ``maxPer``, ``minPS`` and ``minRec`` and writes
    the patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.recurringPattern.basic.RPGrowth inputFile outputFile maxPer minPS minRec [sep]
    """
    _startTime = float()
    _endTime = float()
    _minPS = str()
    _maxPer = float()
    _minRec = str()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _rank = {}
    _rankedUp = {}
    _lno = 0

    def _creatingItemSets(self):
        """
        Storing the complete values of the database/input file in a database variable
        """

        self._Database = []
        if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
            data = _dbIO.openUrl(self._iFile, self._sep)
            for line in data:
                line.strip()
                line = line.decode("utf-8")
                temp = [i.rstrip() for i in line.split(self._sep)]
                temp = [x for x in temp if x]
                self._Database.append(temp)
        else:
            try:
                with _dbIO.openDatabase(self._iFile, self._sep) as f:
                    for line in f:
                        line.strip()
                        temp = [i.rstrip() for i in line.split(self._sep)]
                        temp = [x for x in temp if x]
                        self._Database.append(temp)
            except IOError:
                print("File Not Found")
                quit()
        # every line is one transaction: drop the empty lines and the repeated items of a line, and order the
        # transactions by timestamp (a stable sort keeps the order of the lines that share a timestamp)
        self._Database = [[row[0]] + list(dict.fromkeys(row[1:])) for row in self._Database if row]
        self._Database.sort(key=lambda row: int(row[0]))

    def _OneItems(self):
        """
        Calculates the maxRec and support of each item in the database and assign ranks to the items
        by decreasing support and returns the RP-list

        :return: return the RP-list
        """
        #global rank
        data = {}
        for tr in self._Database:
            for i in range(1, len(tr)):
                if tr[i] not in data:
                    data[tr[i]] = [[], int(tr[0]), int(tr[0]), 1, 0, 1]
                else:
                    lp = int(tr[0]) - data[tr[i]][2]
                    if lp <= self._maxPer:
                        data[tr[i]][3] += 1

                    else:
                        if data[tr[i]][3] >= self._minPS:
                            data[tr[i]][0].append([data[tr[i]][1], data[tr[i]][2], data[tr[i]][3]])
                            data[tr[i]][4] += data[tr[i]][3]
                        data[tr[i]][3] = 1
                        data[tr[i]][1] = int(tr[0])
                    data[tr[i]][2] = int(tr[0])
                    data[tr[i]][5] += 1
            # print(data)
           
        for ri in data:
            if data[ri][3] >= self._minPS:
                data[ri][0].append([data[ri][1], data[ri][2], data[ri][3]])
                data[ri][4] += data[ri][3]
        data = {k: [v[0], v[5]] for k, v in data.items() if v[4] >= (self._minPS*self._minRec)}
        genList = [k for k, v in sorted(data.items(), key=lambda x: (x[1][1], x[0]), reverse=True)]
        self._rank = dict([(index, item) for (item, index) in enumerate(genList)])
        return data, genList

    def _updateDatabases(self, dict1):
        """
        Remove the items which does not  satisfy maxRec from database and updates the database with rank of items

        :param dict1: Recurring items with support and recurrence
        :type dict1: dictionary
        :return: Sorted and updated transactions
        """
        list1 = []
        for tr in self._Database:
            list2 = [int(tr[0])]
            for i in range(1, len(tr)):
                if tr[i] in dict1:
                    list2.append(self._rank[tr[i]])
            if len(list2) >= 2:
                basket = list2[1:]
                basket.sort()
                list2[1:] = basket[0:]
                list1.append(list2)
                # print(list2)
        return list1

    @staticmethod
    def _buildTree(data, info):
        """
        It takes the database and construct the main tree by setting root node as a null

        :param data: it represents the one items in database
        :type data: list
        :param info: it represents the support and recurrence of each item
        :type info: dictionary
        :return: returns root node of tree
        """

        rootNode = _Tree()
        rootNode.info = info.copy()
        for i in range(len(data)):
            set1 = [data[i][0]]
            rootNode.addTransaction(data[i][1:], set1)
        return rootNode

    def _savePeriodic(self, itemSet):
        """
        To convert the ranks of items in to their original item names

        :param itemSet: recurring pattern.
        :return: recurring pattern with original item names
        """
        t1 = str()
        for i in itemSet:
            t1 = t1 + self._rankedUp[i] + "\t"
        return t1

    def _convert(self, value):
        """
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (len(self._Database) * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (len(self._Database) * value)
            else:
                value = int(value)
        return value

    @deprecated("It is recommended to use mine() instead of mine() for mining process")
    def startMine(self):
        """Mine the complete set of recurring patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        global _minPS, _minRec, _maxPer, _lno
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        self._creatingItemSets()
        if not hasattr(self, '_inputs'):
            self._inputs = (self._minPS, self._maxPer, self._minRec)
        self._minPS = self._convert(self._inputs[0])
        self._maxPer = self._convert(self._inputs[1])
        self._minRec = int(self._inputs[2])
        self._finalPatterns = {}
        _maxPer, _minPS, _minRec, _lno = self._maxPer, self._minPS, self._minRec, len(self._Database)
        generatedItems, pfList = self._OneItems()
        updatedDatabases = self._updateDatabases(generatedItems)
        self._rankedUp = {}
        for x, y in self._rank.items():
            self._rankedUp[y] = x
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedDatabases, info)
        patterns = Tree.generatePatterns([])
        for i in patterns:
            sample = self._savePeriodic(i[0])
            self._finalPatterns[sample] = i[1]
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Recurring patterns were generated successfully using RPGrowth algorithm ")

    def mine(self):
        """Mine the complete set of recurring patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        global _minPS, _minRec, _maxPer, _lno
        self._startTime = _ab._time.time()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        self._creatingItemSets()
        if not hasattr(self, '_inputs'):
            self._inputs = (self._minPS, self._maxPer, self._minRec)
        self._minPS = self._convert(self._inputs[0])
        self._maxPer = self._convert(self._inputs[1])
        self._minRec = int(self._inputs[2])
        self._finalPatterns = {}
        _maxPer, _minPS, _minRec, _lno = self._maxPer, self._minPS, self._minRec, len(self._Database)
        generatedItems, pfList = self._OneItems()
        updatedDatabases = self._updateDatabases(generatedItems)
        self._rankedUp = {}
        for x, y in self._rank.items():
            self._rankedUp[y] = x
        info = {self._rank[k]: v for k, v in generatedItems.items()}
        Tree = self._buildTree(updatedDatabases, info)
        patterns = Tree.generatePatterns([])
        for i in patterns:
            sample = self._savePeriodic(i[0])
            self._finalPatterns[sample] = i[1]
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Recurring patterns were generated successfully using RPGrowth algorithm ")

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self):
        """Return the recurring patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the characters of the pattern key separated by spaces, see the class Notes) and ``Support``, ``Recurrance``, ``intervals``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Recurrance`` (int) -- recurrence of the pattern (number of periodic-intervals)
            * ``intervals`` (str) -- the periodic-intervals ``[start, end]`` and their periodic supports
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            s = str()
            for i in a:
                s = s + i + ' '
            #z = []
            str1 = '{'
            for z in b[0]:
                str1 += '{' + str([z[0], z[1]]) + ' : ' + str(z[2]) + '}'
            str1 += '}'
            data.append([s.replace('\t', ' '), b[1], len(b[0]), str1])
        dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Recurrance', 'intervals'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the recurring patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s = str()
            for i in x:
                s = s + i + '\t'
            str1 = '{'
            for z in y[0]:
                str1 += '{'+str([z[0], z[1]])+' : ' + str(z[2]) + '}'
            str1 += '}'
            s1 = s.strip() + ":" + str(y[1]) + ":" + str(len(y[0])) + ":" + str1
            writer.write("%s \n" % s1)
        writer.close()

    def getPatterns(self):
        """Return the recurring patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern, each followed by a tab) to the list ``[intervals, support]``, where ``intervals`` holds a list ``[start, end, periodic support]`` for each periodic-interval (list).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of recurring patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of recurrent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 6 or len(_ab._sys.argv) == 7:
        if len(_ab._sys.argv) == 7:
            _ap = RPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5], _ab._sys.argv[6])
        if len(_ab._sys.argv) == 6:
            _ap = RPGrowth(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        _ap.mine()
        print("Total number of Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
