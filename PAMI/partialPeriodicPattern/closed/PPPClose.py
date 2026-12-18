

# **Importing this algorithm into a python program**
# --------------------------------------------------------
#
#             from PAMI.partialPeriodicPattern.closed import PPPClose as alg
#
#             obj = alg.PPPClose("../basic/sampleTDB.txt", "2", "6")
#
#             obj.mine()
#
#             periodicFrequentPatterns = obj.getPatterns()
#
#             print("Total number of Frequent Patterns:", len(periodicFrequentPatterns))
#
#             obj.save("patterns")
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
#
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



import sys as _sys
import validators as _validators
from urllib.request import urlopen as _urlopen
from PAMI.partialPeriodicPattern.closed import abstract as _abstract
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class PPPClose(CandidatePatternsMixin, _abstract._partialPeriodicPatterns):
    """
    :Description:

    PPPClose algorithm is used to discover the closed partial periodic patterns in temporal databases.
    It uses depth-first search.

    :Reference: R. Uday Kiran1 , J. N. Venkatesh2 , Philippe Fournier-Viger3 , Masashi Toyoda1 , P. Krishna Reddy2 and Masaru Kitsuregawa
                 https://www.tkl.iis.u-tokyo.ac.jp/new/uploads/publication_file/file/799/PAKDD.pdf

    :param  iFile: str :
                   Name of the Input file to mine complete set of periodic frequent pattern's
    :param  oFile: str :
                   Name of the output file to store complete set of periodic frequent pattern's
    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.


    :param  iFile: str :
                   Name of the Input file to mine complete set of frequent pattern's
    :param  oFile: str :
                   Name of the output file to store complete set of frequent patterns
    :param  period: float:
                   Minimum partial periodic...
    :param  periodicSupport: float:
                   Minimum partial periodic...

    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.

    :Attributes:

        iFile : str
            Input file name or path of the input file
        oFile : str
            Name of the output file or path of the input file
        periodicSupport: int or float or str
            The user can specify periodicSupport either in count or proportion of database size.
            If the program detects the data type of periodicSupport is integer, then it treats periodicSupport is expressed in count.
            Otherwise, it will be treated as float.
            Example: periodicSupport=10 will be treated as integer, while periodicSupport=10.0 will be treated as float
        period: int or float or str
            The user can specify period either in count or proportion of database size.
            If the program detects the data type of period is integer, then it treats period is expressed in count.
            Otherwise, it will be treated as float.
            Example: period=10 will be treated as integer, while period=10.0 will be treated as float
        sep : str
            This variable is used to distinguish items from one another in a transaction. The default separator is tab space or \t.
            However, the users can override their default separator.
        startTime:float
            To record the start time of the mining process
        endTime:float
            To record the completion time of the mining process
        finalPatterns: dict
            Storing the complete set of patterns in a dictionary variable
        memoryUSS : float
            To store the total amount of USS memory consumed by the program
        memoryRSS : float
            To store the total amount of RSS memory consumed by the program

    :Methods:

        mine()
            Mining process will start from here
        getPatterns()
            Complete set of patterns will be retrieved with this function
        save(oFile)
            Complete set of frequent patterns will be loaded in to a output file
        getPatternsAsDataFrame()
            Complete set of frequent patterns will be loaded in to a dataframe
        getMemoryUSS()
            Total amount of USS memory consumed by the mining process will be retrieved from this function
        getMemoryRSS()
            Total amount of RSS memory consumed by the mining process will be retrieved from this function
        getRuntime()
            Total amount of runtime taken by the mining process will be retrieved from this function

    **Executing the code on terminal:**
    -------------------------------------
    .. code-block:: console


       Format:

       (.venv) $ python3 PPPClose.py <inputFile> <outputFile> <periodicSupport> <period>

       Examples:

       (.venv) $ python3 PPPClose.py sampleTDB.txt patterns.txt 0.3 0.4


    **Sample run of the imported code:**
    --------------------------------------
    .. code-block:: python

            from PAMI.partialPeriodicPattern.closed import PPPClose as alg

            obj = alg.PPPClose("../basic/sampleTDB.txt", "2", "6")

            obj.mine()

            periodicFrequentPatterns = obj.getPatterns()

            print("Total number of Frequent Patterns:", len(periodicFrequentPatterns))

            obj.save("patterns")

            Df = obj.getPatternsAsDataFrame()

            memUSS = obj.getMemoryUSS()

            print("Total Memory in USS:", memUSS)

            memRSS = obj.getMemoryRSS()

            print("Total Memory in RSS", memRSS)

            run = obj.getRuntime()

            print("Total ExecutionTime in seconds:", run)

    **Credits:**
    --------------
        The complete program was written by P.Likhitha  under the supervision of Professor Rage Uday Kiran.\n

    """

    _periodicSupport = float()
    _period = float()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _Database = []
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _transaction = []
    _hashing = {}
    _mapSupport = {}
    _itemSetCount = 0
    _maxItemId = 0
    _tableSize = 10000
    _tidList = {}
    _lno = 0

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

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, (str, _abstract._pd.DataFrame)):
            if isinstance(self._iFile, str) and _validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    self._lno += 1
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            self._lno += 1
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            self._Database.append(temp)
                except IOError:
                    print("File Not Found")
                    quit()

    def _getPeriodicSupport(self, rows):
        """
        The periodic support of a pattern: the number of gaps between its consecutive timestamps that are at most
        period. Every line is one transaction, so two rows of the pattern sharing a timestamp give a gap of 0.

        :param rows: row indexes of the transactions containing the pattern
        :return: periodic support
        """
        timeStamps = sorted(self._rowTS[i] for i in rows)
        return sum(1 for a, b in zip(timeStamps, timeStamps[1:]) if b - a <= self._period)

    def _OneLengthPartialItems(self):
        """
        Scans the database, stores the row indexes (tid-sets) of every item and returns the partial periodic items

        :return: the partial periodic items with their tid-sets and periodic supports
        """
        if not hasattr(self, '_periodicSupportInput'):
            self._periodicSupportInput, self._periodInput = self._periodicSupport, self._period
        self._period = self._convert(self._periodInput)
        self._periodicSupport = self._convert(self._periodicSupportInput)
        self._tidList = {}
        self._rowTS = []
        for line in self._Database:
            if not line:
                continue
            row = len(self._rowTS)
            self._rowTS.append(int(line[0]))
            for item in dict.fromkeys(line[1:]):
                self._tidList.setdefault(item, set()).add(row)
        self._recordCandidates((item,) for item in self._tidList)
        self._mapSupport = {item: self._getPeriodicSupport(rows) for item, rows in self._tidList.items()}
        items = sorted((item for item, value in self._mapSupport.items() if value >= self._periodicSupport),
                       key=lambda item: (self._mapSupport[item], item))
        return items, [self._tidList[item] for item in items], [self._mapSupport[item] for item in items]

    def _processEquivalenceClass(self, prefix, itemSets, tidSets, values):
        """
        Depth-first search that finds every partial periodic pattern with prefix. The periodic support is
        anti-monotone (removing timestamps merges gaps, which never increases the number of gaps at most period),
        so an extension below periodicSupport is pruned with its subtree.

        :param prefix: the prefix pattern (tuple of items)
        :param itemSets: the items that extend prefix
        :param tidSets: the row indexes of prefix + (item,) for every item in itemSets
        :param values: the periodic support of prefix + (item,) for every item in itemSets
        """
        for i in range(len(itemSets)):
            pattern = prefix + (itemSets[i],)
            self._patterns[frozenset(pattern)] = values[i]
            classItemSets, classTidSets, classValues = [], [], []
            for j in range(i + 1, len(itemSets)):
                self._recordCandidate(pattern + (itemSets[j],))
                y = tidSets[i] & tidSets[j]
                if len(y) <= self._periodicSupport:
                    continue  # a pattern with n transactions has at most n - 1 gaps
                value = self._getPeriodicSupport(y)
                if value >= self._periodicSupport:
                    classItemSets.append(itemSets[j])
                    classTidSets.append(y)
                    classValues.append(value)
            if classItemSets:
                self._processEquivalenceClass(pattern, classItemSets, classTidSets, classValues)

    @deprecated("It is recommended to use mine() instead of mine() for mining process")
    def startMine(self):
        """
        Mining process will start from here
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """
        Mining process will start from here.

        A partial periodic pattern X is closed if no proper superset of X has the same periodic support. Since the
        periodic support is anti-monotone, a superset Y of X with ps(Y) = ps(X) implies ps(X + {i}) = ps(X) for
        every item i of Y - X, and X + {i} is then itself partial periodic. Hence X is closed if and only if no
        partial periodic pattern X + {i} has the periodic support of X, which is checked after the search.
        """
        self._resetCandidatePatterns()
        self._startTime = _abstract._time.time()
        self._creatingItemSets()
        self._hashing = {}
        self._finalPatterns = {}
        self._patterns = {}
        items, tidSets, values = self._OneLengthPartialItems()
        self._processEquivalenceClass((), items, tidSets, values)
        notClosed = set()
        for pattern, value in self._patterns.items():
            if len(pattern) > 1:
                for item in pattern:
                    subset = pattern - {item}
                    if self._patterns.get(subset) == value:
                        notClosed.add(subset)
        for pattern, value in self._patterns.items():
            if pattern not in notClosed:
                self._finalPatterns["".join(item + "\t" for item in sorted(pattern))] = value
        self._patterns = {}
        self._endTime = _abstract._time.time()
        process = _abstract._psutil.Process(_abstract._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Closed periodic frequent patterns were generated successfully using PPPClose algorithm ")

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
        """Storing final frequent patterns in a dataframe

        :return: returning frequent patterns in a dataframe
        :rtype: pd.DataFrame
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' '), b])
        dataFrame = _abstract._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Complete set of frequent patterns will be loaded in to a output file

        :param outFile: name of the output file
        :type outFile: file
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
        """ Function to send the set of frequent patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """
        return self._finalPatterns

    def printResults(self):
        print("Total number of  Closed Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_sys.argv) == 5 or len(_sys.argv) == 6:
        if len(_sys.argv) == 6:
            _ap = PPPClose(_sys.argv[1], _sys.argv[3], _sys.argv[4], _sys.argv[5])
        if len(_sys.argv) == 5:
            _ap = PPPClose(_sys.argv[1], _sys.argv[3], _sys.argv[4])
        _ap.mine()
        print("Total number of  Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in ms:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")

