# ECLATDiffest uses diffset to extract the frequent patterns in a transactional database.
#
# **Importing this algorithm into a python program**
#
#             import PAMI.frequentPattern.basic.ECLATDiffset as alg
#
#             iFile = 'sampleDB.txt'
#
#             minSup = 10  # can also be specified between 0 and 1
#
#             obj = alg.ECLATDiffset(iFile, minSup)
#
#             obj.mine()
#
#             frequentPatterns = obj.getPatterns()
#
#             print("Total number of Frequent Patterns:", len(frequentPatterns))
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
Copyright (C)  2026 Rage Uday Kiran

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


from PAMI.frequentPattern.basic import abstract as _ab
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class ECLATDiffset(CandidatePatternsMixin, _ab._frequentPatterns):
    """
    **About this algorithm**

    :**Description**:   ECLATDiffset uses diffset to extract the frequent patterns in a transactional database.

    :**Reference**:  KDD '03: Proceedings of the ninth ACM SIGKDD international conference on Knowledge discovery and data mining
                     August 2003 Pages 326–335 https://doi.org/10.1145/956750.956788

    :**Parameters**:    - **iFile** (*str or URL or dataFrame*) -- *Name of the Input file to mine complete set of frequent patterns. The format of the file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from its extension.*
                        - **oFile** (*str*) -- *Name of the output file to store complete set of frequent patterns. The format of the file is chosen with the fileFormat parameter of save(); the default format is csv.*
                        - **minSup** (*int or float or str*) -- *The user can specify minSup either in count or proportion of database size. If the program detects the data type of minSup is integer, then it treats minSup is expressed in count.*
                        - **sep** (*str*) -- *This variable is used to distinguish items from one another in a transaction. The default seperator is tab space. However, the users can override their default separator.*

    :**Attributes**:    - **startTime** (*float*) -- *To record the start time of the mining process.*
                        - **endTime** (*float*) -- *To record the end time of the mining process.*
                        - **finalPatterns** (*dict*) -- *Storing the complete set of patterns in a dictionary variable.*
                        - **memoryUSS** (*float*) -- *To store the total amount of USS memory consumed by the program.*
                        - **memoryRSS** *(float*) -- *To store the total amount of RSS memory consumed by the program.*
                        - **Database** (*list*) -- *To store the transactions of a database in list.*


    **Execution methods**

    **Terminal command**

    .. code-block:: console

      Format:

      (.venv) $ python3 ECLATDiffset.py <inputFile> <outputFile> <minSup>

      Example Usage:

      (.venv) $ python3 ECLATDiffset.py sampleDB.txt patterns.txt 10.0

    .. note:: minSup can be specified  in support count or a value between 0 and 1.


    **Calling from a python program**

    .. code-block:: python

            import PAMI.frequentPattern.basic.ECLATDiffset as alg

            iFile = 'sampleDB.txt'

            minSup = 10  # can also be specified between 0 and 1

            obj = alg.ECLATDiffset(iFile, minSup)

            obj.mine()

            frequentPatterns = obj.getPatterns()

            print("Total number of Frequent Patterns:", len(frequentPatterns))

            obj.save(oFile)

            Df = obj.getPatternsAsDataFrame()

            memUSS = obj.getMemoryUSS()

            print("Total Memory in USS:", memUSS)

            memRSS = obj.getMemoryRSS()

            print("Total Memory in RSS", memRSS)

            run = obj.getRuntime()

            print("Total ExecutionTime in seconds:", run)


    **Credits:**

    The complete program was written by Kundai and revised by Tarun Sreepada under the supervision of Professor Rage Uday Kiran.

    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _Database = []
    _diffSets = {}
    _trans_set = set()

    def __init__(self, iFile, minSup, sep="\t"):
        super().__init__(iFile, minSup, sep)
        self._db = None

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable.

        The input can be a dataframe, a URL or a file. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension. A file with any other extension is read as a text file.
        """
        self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep)

    def _convert(self, value):
        """

        To convert the user specified minSup value

        :param value: user specified minSup value
        :return: converted type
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

    @deprecated("It is recommended to use 'mine()' instead of 'mine()' for mining process. Starting from January 2025, 'mine()' will be completely terminated.")
    def startMine(self):
        """
        Frequent pattern mining process will start from here
        """
        self._resetCandidatePatterns()
        self.mine()

    def __recursive(self, cands, diffSets, supports, tidSets=False):
        """
        This function generates new candidates by taking input as original candidates.

        The candidates given to this function share a prefix P. The diffset of a candidate PX is the set of
        the transactions that hold P but not X. A candidate PX is joined with every candidate PY that
        follows it:

            diffset(PXY) = diffset(PY) - diffset(PX)        support(PXY) = support(PX) - len(diffset(PXY))

        The diffsets shrink at every level, and they are released when the candidates they belong to
        have been extended.

        :param cands: candidates sharing a prefix
        :type cands: list
        :param diffSets: the diffset of every candidate. For the single items, whose prefix is empty,
                         the tidsets are given instead, and diffset(XY) = tidset(X) - tidset(Y).
        :type diffSets: list
        :param supports: the support of every candidate
        :type supports: list
        :param tidSets: True when diffSets holds the tidsets of the single items
        :type tidSets: bool
        :return: None
        """
        minSup = self._minSup
        finalPatterns = self._finalPatterns
        recordCandidate = self._recordCandidate
        for i in range(len(cands)):
            cand, diffSet, support = cands[i], diffSets[i], supports[i]
            newCands, newDiffSets, newSupports = [], [], []
            for j in range(i + 1, len(cands)):
                newCand = cand + (cands[j][-1],)
                recordCandidate(newCand)
                if tidSets:
                    # two single items: the support is counted on the tidsets, and the diffset is built
                    # only when the pair is frequent
                    supp = len(diffSet & diffSets[j])
                    if supp < minSup:
                        continue
                    newDiffSet = diffSet - diffSets[j]
                else:
                    newDiffSet = diffSets[j] - diffSet
                    supp = support - len(newDiffSet)
                if supp >= minSup:
                    newCands.append(newCand)
                    newDiffSets.append(newDiffSet)
                    newSupports.append(supp)
                    finalPatterns[newCand] = supp
            if len(newCands) > 1:
                self.__recursive(newCands, newDiffSets, newSupports)

    def mine(self):
        """
        Frequent pattern mining process will start from here
        """
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._Database = []
        self._finalPatterns = {}
        self._diffSets = {}
        self._trans_set = set()
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)
        tids = {}
        for index, line in enumerate(self._Database):
            for item in line:
                if item in tids:
                    tids[item].append(index)
                else:
                    tids[item] = [index]
        items = {(item,): tidList for item, tidList in tids.items()}
        del tids
        items = dict(sorted(items.items(), key=lambda x: len(x[1]), reverse=True))
        self._recordCandidates(items)
        keys, tidSets, supports = [], [], []
        for item, tidList in items.items():
            if len(tidList) < self._minSup:
                continue
            self._finalPatterns[item] = len(tidList)
            keys.append(item)
            tidSets.append(set(tidList))
            supports.append(len(tidList))
        del items
        self._db = None
        self.__recursive(keys, tidSets, supports, True)
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using ECLAT Diffset algorithm")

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

        Storing final frequent patterns in a dataframe.

        :return: returning frequent patterns in a dataframe
        :rtype: pd.DataFrame
        """

        # dataFrame = {}
        # data = []
        # for a, b in self._finalPatterns.items():
        #     data.append([a.replace('\t', ' '), b[0]])
        #     dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])

        dataFrame = _ab._pd.DataFrame(list([[self._sep.join(x), y] for x,y in self._finalPatterns.items()]), columns=['Patterns', 'Support'])

        return dataFrame

    def save(self, outFile: str, seperator = "\t", fileFormat = "csv") -> None:
        """
        Complete set of frequent patterns will be loaded in to an output file

        :param outFile: name of the output file
        :type outFile: str
        :param seperator: separator of the items of a pattern in a csv, tsv or txt file. The default separator is tab space.
        :type seperator: str
        :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default format is csv.
        :type fileFormat: str
        :return: None
        """
        _dbIO.savePatterns(self._finalPatterns, outFile, fileFormat, seperator)

    def getPatterns(self):
        """

        This function returns the frequent patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """
        return self._finalPatterns

    def printResults(self):
        """
        This function is used to print the results.
        """
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = ECLATDiffset(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = ECLATDiffset(_ab._sys.argv[1], _ab._sys.argv[3])

        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print(_ap.getPatternsAsDataFrame())
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in ms:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
