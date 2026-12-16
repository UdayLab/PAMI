# CHARM is an algorithm to discover closed frequent patterns in a transactional database. Closed frequent patterns are patterns if there exists no superset that has the same support count as this original itemset . This algorithm employs depth-first search technique to find the complete set of closed frequent patterns in a transactional database.
#
# **Importing this algorithm into a python program**
#
#             from PAMI.frequentPattern.closed import CHARM as alg
#
#             iFile = 'sampleDB.txt'
#
#             minSup = 10  # can also be specified between 0 and 1
#
#             obj = alg.CHARM(iFile, minSup)
#
#             obj.mine()
#
#             frequentPatterns = obj.getPatterns()
#
#             print("Total number of Closed Frequent Patterns:", len(frequentPatterns))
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


from PAMI.frequentPattern.closed import abstract as _ab
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI.frequentPattern import _tidsets


class CHARM(CandidatePatternsMixin, _ab._frequentPatterns):
    """
    **About this algorithm**

    :**Description**: CHARM is an algorithm to discover closed frequent patterns in a transactional database. Closed frequent patterns are patterns if there exists no superset that has the same support count as this original itemset. This algorithm employs depth-first search technique to find the complete set of closed frequent patterns in a transactional database.

    :**Reference**:  Mohammed J. Zaki and Ching-Jui Hsiao, CHARM: An Efficient Algorithm for Closed Itemset Mining,
                     Proceedings of the 2002 SIAM, SDM. 2002, 457-473, https://doi.org/10.1137/1.9781611972726.27

    :**Parameters**:    - **iFile** (*str or URL or dataFrame*) -- *Name of the Input file to mine complete set of frequent patterns.*
                        - **oFile** (*str*) -- *Name of the output file to store complete set of frequent patterns.*
                        - **minSup** (*int or float or str*) -- *The user can specify minSup either in count or proportion of database size. If the program detects the data type of minSup is integer, then it treats minSup is expressed in count. Otherwise, it will be treated as float.*
                        - **sep** (*str*) -- *This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.*

    :**Attributes**:    - **startTime** (*float*) -- *To record the start time of the mining process.*
                        - **endTime** (*float*) -- *To record the completion time of the mining process.*
                        - **finalPatterns** (*dict*) -- *Storing the complete set of patterns in a dictionary variable.*
                        - **memoryUSS** (*float*) -- *To store the total amount of USS memory consumed by the program.*
                        - **memoryRSS** (*float*) -- *To store the total amount of RSS memory consumed by the program.*
                        - **Database** (*list*) -- *To store the transactions of a database in list.*
                        - **mapSupport** (*Dictionary*) -- *To maintain the information of item and their frequency.*
                        - **tree** (*class*) -- *It represents the Tree class.*
                        - **itemSetCount** (*int*) -- *It represents the total no of patterns.*
                        - **tidList** (*dict*) -- *Stores the transactions of every frequent item, as sets or as bitsets.*
                        - **hashing** (*dict*) -- *Stores the patterns with their support to check for the closed property.*


    **Execution methods**

    **Terminal command**

    .. code-block:: console

      Format:

      (.venv) $ python3 CHARM.py <inputFile> <outputFile> <minSup>

      Example Usage:

      (.venv) $ python3 CHARM.py sampleDB.txt patterns.txt 10.0

    .. note:: minSup can be specified  in support count or a value between 0 and 1.


    **Calling from a python program**

    .. code-block:: python

            from PAMI.frequentPattern.closed import CHARM as alg

            iFile = 'sampleDB.txt'

            minSup = 10  # can also be specified between 0 and 1

            obj = alg.CHARM(iFile, minSup)

            obj.mine()

            frequentPatterns = obj.getPatterns()

            print("Total number of Closed Frequent Patterns:", len(frequentPatterns))

            obj.save(oFile)

            Df = obj.getPatternsAsDataFrame()

            memUSS = obj.getMemoryUSS()

            print("Total Memory in USS:", memUSS)

            memRSS = obj.getMemoryRSS()

            print("Total Memory in RSS", memRSS)

            run = obj.getRuntime()

            print("Total ExecutionTime in seconds:", run)


    **Credits:**

    The complete program was written by P.Likhitha and revised by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    """

    _startTime = float()
    _endTime = float()
    _minSup = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _tidList = {}
    _lno = 0
    _mapSupport = {}
    _hashing = {}
    _itemSetCount = 0
    _maxItemId = 0
    _tableSize = 10000
    _writer = None
    _bitsets = False
    _size = len

    def _convert(self, value):
        """

        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :type value: int or float or str
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._lno * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._lno * value)
            else:
                value = int(value)
        return value

    def _creatingItemsets(self):
        """
        Storing the transactions of every frequent item of the database/input file.

        The input can be a dataframe, a URL or a file. The format of a file (csv, tsv, txt, parquet, feather, json,
        jsonl or xlsx) is detected from its extension. A file with any other extension is read as a text file.

        :return: the frequent items as (item, tidset, support), in increasing order of support
        :rtype: list
        """
        self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep)
        self._lno = len(self._Database)
        self._minSup = self._convert(self._minSupInput)
        tidLists = _tidsets.tidLists(self._Database)
        self._Database = []
        self._recordCandidates((item,) for item in tidLists)
        frequent = {item: tids for item, tids in tidLists.items() if len(tids) >= self._minSup}
        del tidLists
        # the tidsets are stored as sets or as bitsets (see PAMI.frequentPattern._tidsets), whichever is
        # expected to be faster for this database
        self._bitsets = _tidsets.preferBitsets([len(tids) for tids in frequent.values()], self._lno)
        self._tidList, self._size = _tidsets.vertical(frequent, self._lno, self._bitsets)
        size = self._size
        nodes = [(item, tids, size(tids)) for item, tids in self._tidList.items()]
        nodes.sort(key=lambda node: node[2])
        return nodes

    def _calculate(self, tidSet):
        """

        To calculate the hashcode of pattern

        :param tidSet: the transactions of a pattern
        :type tidSet: set or int
        :rtype: int
        """

        return hash(tidSet) if self._bitsets else sum(tidSet)

    def _contains(self, itemSet, value, hashcode):
        """

        Check for the closed property: a pattern is not closed if a pattern found earlier holds all of its items
        and has the same support. Such a pattern occurs in the same transactions, therefore it has the same
        hashcode.

        :param itemSet: frequent pattern
        :type itemSet: list
        :param value: support of the pattern
        :type value: int
        :param hashcode: calculated from the transactions of the pattern
        :type hashcode: int
        :return: True if a superset with the same support was found earlier
        :rtype: bool
        """
        for other, support in self._hashing.get(hashcode, ()):
            if support == value and other.issuperset(itemSet):
                return True
        return False

    def _save(self, itemSet, tidSet, support):
        """

        Saves the pattern if it is closed, that is, if no superset with the same support was found earlier.

        :param itemSet: the items of the pattern
        :type itemSet: list
        :param tidSet: the transactions of the pattern
        :type tidSet: set or int
        :param support: the number of transactions of the pattern
        :type support: int
        """
        hashcode = self._calculate(tidSet)
        if self._contains(itemSet, support, hashcode):
            return
        self._hashing.setdefault(hashcode, []).append((frozenset(itemSet), support))
        self._itemSetCount += 1
        self._finalPatterns["".join([item + "\t" for item in sorted(itemSet)])] = support

    def _processEquivalenceClass(self, prefix, nodes):
        """

        The CHARM-EXTEND step. Every node of an equivalence class stands for the pattern made of the prefix and
        the item of the node. A node is combined with each of the nodes after it, and the transactions of the two
        decide what happens (the four properties of CHARM; the nodes are in increasing order of support, which
        leaves three of them):

        1. the same transactions: the other item joins the pattern, and its node is removed from the class,
           because each closed pattern that holds the other item holds this pattern as well.
        2. the transactions of the pattern are a part of the transactions of the other node: the other item joins
           the pattern, because it occurs wherever the pattern occurs.
        3. otherwise: the two make a new node in the equivalence class of the pattern, if it is frequent.

        The equivalence class of the pattern is mined first, and the pattern is then saved if it is closed.

        :param prefix: the items shared by the patterns of this equivalence class
        :type prefix: list
        :param nodes: the nodes of the class as (item, tidset, support), in increasing order of support
        :type nodes: list
        """
        size = self._size
        minSup = self._minSup
        record = self._recordCandidate
        removed = set()
        for i in range(len(nodes)):
            if i in removed:
                continue
            itemX, tidSetX, supportX = nodes[i]
            itemSetX = prefix + [itemX]
            classNodes = []
            for j in range(i + 1, len(nodes)):
                if j in removed:
                    continue
                itemY, tidSetY, supportY = nodes[j]
                record(tuple(itemSetX) + (itemY,))
                y = tidSetX & tidSetY
                supportXY = size(y)
                if supportXY < minSup:
                    continue
                if supportXY == supportX:
                    itemSetX.append(itemY)
                    if supportXY == supportY:
                        removed.add(j)
                else:
                    classNodes.append((itemY, y, supportXY))
            if classNodes:
                classNodes.sort(key=lambda node: node[2])
                self._processEquivalenceClass(itemSetX, classNodes)
            self._save(itemSetX, tidSetX, supportX)

    @deprecated("It is recommended to use 'mine()' instead of 'mine()' for mining process. Starting from January 2025, 'mine()' will be completely terminated.")
    def startMine(self):
        """
        Mining process will start from here by extracting the frequent patterns from the database. It performs prefix
        equivalence to generate the combinations and closed frequent patterns.
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """
        Mining process will start from here by extracting the frequent patterns from the database. It performs prefix
        equivalence to generate the combinations and closed frequent patterns.
        """
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        nodes = self._creatingItemsets()
        self._finalPatterns = {}
        self._hashing = {}
        self._itemSetCount = 0
        self._processEquivalenceClass([], nodes)
        self._tidList = {}
        self._hashing = {}
        print("Closed Frequent patterns were generated successfully using CHARM algorithm")
        self._endTime = _ab._time.time()
        _process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = _process.memory_full_info().uss
        self._memoryRSS = _process.memory_info().rss

    def getMemoryUSS(self):
        """

        Total amount of USS memory consumed by the mining process will be retrieved from this function

        :return: returning USS memory consumed by the mining process
        :rtype: float
        """

        return self._memoryUSS

    def getMemoryRSS(self):
        """

        Total amount of RSS memory consumed by the mining process will be retrieved from this function

        :return: returning RSS memory consumed by the mining process
        :rtype: float
        """

        return self._memoryRSS

    def getRuntime(self):
        """

        Calculating the total amount of runtime taken by the mining process

        :return: returning total amount of runtime taken by the mining process
        :rtype: float
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self):
        """

        Storing final frequent patterns in a dataframe

        :return: returning frequent patterns in a dataframe
        :rtype: pd.DataFrame
        """

        # dataframe = {}
        # data = []
        # for a, b in self._finalPatterns.items():
        #     data.append([a.replace('\t', ' '), b])
        #     dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])

        dataframe = _ab._pd.DataFrame(list([[x.replace('\t', ' '), y] for x,y in self._finalPatterns.items()]), columns=['Patterns', 'Support'])

        return dataframe

    def save(self, outFile, fileFormat="csv"):
        """

        Complete set of frequent patterns will be loaded in to an output file

        :param outFile: name of the output file
        :type outFile: csvfile
        :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default is csv.
        :type fileFormat: str
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """

        Function to send the set of frequent patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """

        return self._finalPatterns

    def printResults(self):
        """
        This function is used to print the results
        """
        print("Total number of Closed Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = CHARM(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = CHARM(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Closed Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in ms:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
