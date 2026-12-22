# BinaryApriori discovers the complete set of frequent patterns directly from a binary (0/1) transactional dataset, where rows are transactions and columns are items. It avoids flattening the data to text by packing each item column into a bitset and counting support with a vectorised pop-count, while pruning the search space with the apriori (downward closure) property.
#
# **Importing this algorithm into a python program**
#
#             import PAMI.frequentPattern.basic.BinaryApriori as alg
#
#             import numpy as np
#
#             iFile = np.array([[1, 0, 1, 1], [0, 1, 1, 0]])  # rows = transactions, cols = items
#
#             minSup = 1  # can also be specified between 0 and 1
#
#             obj = alg.BinaryApriori(iFile, minSup)
#
#             obj.mine()
#
#             frequentPattern = obj.getPatterns()
#
#             print("Total number of Frequent Patterns:", len(frequentPattern))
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
from typing import Dict, List, Tuple, Union
from itertools import combinations as _combinations
from deprecated import deprecated
import numpy as _np


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI.frequentPattern.binary import _bitsets


class BinaryApriori(CandidatePatternsMixin, _ab._frequentPatterns):
    """
    **About this algorithm**

    :**Description**: BinaryApriori discovers the complete set of frequent patterns directly from a *binary* (0/1) transactional dataset
                      in which rows represent transactions and columns represent items. Unlike the text-based :class:`Apriori`, it accepts
                      one-hot / boolean input as-is (the native format produced by tools such as ``mlxtend``) and therefore does not require
                      the user to flatten the matrix into an item-token file first. Internally every item column is packed into a bitset
                      (``numpy.packbits``) and the support of an itemset is obtained with a fully vectorised pop-count over the bitwise-AND
                      of the participating columns. Candidate generation uses the classic apriori join-and-prune so that only itemsets whose
                      every subset is frequent are ever counted.

    :**Reference**:  Agrawal, R., Imieli ́nski, T., Swami, A.: Mining association rules between sets of items in large databases.
                     In: SIGMOD. pp. 207–216 (1993), https://doi.org/10.1145/170035.170072

    :**Parameters**:    - **iFile** (*numpy.ndarray or pandas.DataFrame or str*) -- *The binary dataset. A 2D 0/1 (or boolean) NumPy array, a binary/one-hot pandas DataFrame (column labels are used as item names), or a path to a whitespace/sep-separated 0/1 matrix file with an optional header row of item names. A DataFrame holding a single ``'Transactions'`` column is also accepted and one-hot encoded automatically.*
                        - **oFile** (*str*) -- *Name of the output file to store complete set of frequent patterns.*
                        - **minSup** (*int or float or str*) -- *The user can specify minSup either in count or proportion of database size. If the program detects the data type of minSup is integer, then it treats minSup is expressed in count. Otherwise, it will be treated as float.*
                        - **sep** (*str*) -- *This variable is used to distinguish items from one another while reading a matrix file. The default separator is tab space. However, the users can override their default separator.*

    :**Attributes**:    - **startTime** (*float*) -- *To record the start time of the mining process.*
                        - **endTime** (*float*) -- *To record the completion time of the mining process.*
                        - **finalPatterns** (*dict*) -- *Storing the complete set of patterns in a dictionary variable.*
                        - **memoryUSS** (*float*) -- *To store the total amount of USS memory consumed by the program.*
                        - **memoryRSS** (*float*) -- *To store the total amount of RSS memory consumed by the program.*


    **Execution methods**

    **Terminal command**

    .. code-block:: console

      Format:

      (.venv) $ python3 BinaryApriori.py <inputFile> <outputFile> <minSup>

      Example Usage:

      (.venv) $ python3 BinaryApriori.py binaryDB.txt patterns.txt 10.0

    .. note:: minSup can be specified  in support count or a value between 0 and 1.


    **Calling from a python program**

    .. code-block:: python

            import PAMI.frequentPattern.basic.BinaryApriori as alg

            import numpy as np

            iFile = np.array([[1, 0, 1, 1], [0, 1, 1, 0]])  # rows = transactions, cols = items

            minSup = 1  # can also be specified between 0 and 1

            obj = alg.BinaryApriori(iFile, minSup)

            obj.mine()

            frequentPattern = obj.getPatterns()

            print("Total number of Frequent Patterns:", len(frequentPattern))

            obj.save(oFile)

            Df = obj.getPatternsAsDataFrame()

            memUSS = obj.getMemoryUSS()

            print("Total Memory in USS:", memUSS)

            memRSS = obj.getMemoryRSS()

            print("Total Memory in RSS", memRSS)

            run = obj.getRuntime()

            print("Total ExecutionTime in seconds:", run)


    **Credits**

    The complete program was written under the supervision of Professor Rage Uday Kiran.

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

    def __init__(self, iFile, minSup, sep="\t") -> None:
        super().__init__(iFile, minSup, sep)
        self._items: List[str] = []
        self._packed = None          # uint64 bitsets, shape (nItems, nWords); row j is item j
        self._nTransactions = 0

    def _peekHeader(self, path: str) -> bool:
        """
        Returns True if the first line of ``path`` contains a token that is not 0 or 1 (a non-numeric item name or
        a numeric one such as 25), in which case it is treated as a header row carrying the item names.
        """
        with _dbIO.openDatabase(path, self._sep) as f:
            first = f.readline().strip()
        if not first:
            return False
        delimiter = None if self._sep in ('\t', ' ', '') else self._sep
        tokens = first.split() if delimiter is None else first.split(delimiter)
        for tok in tokens:
            try:
                value = float(tok)
            except ValueError:
                return True
            if value not in (0.0, 1.0):
                return True
        return False

    def _matrixFromTransactions(self, transactions: List[List[str]]) -> Tuple[_np.ndarray, List[str]]:
        """
        One-hot encode a list of item-token transactions into a boolean matrix and the sorted item vocabulary.
        """
        vocabulary = sorted({item for row in transactions for item in row})
        position = {item: idx for idx, item in enumerate(vocabulary)}
        matrix = _np.zeros((len(transactions), len(vocabulary)), dtype=bool)
        for rowIdx, row in enumerate(transactions):
            for item in row:
                matrix[rowIdx, position[item]] = True
        return matrix, vocabulary

    def _creatingItemSets(self) -> None:
        """
        Loads the binary dataset from the supported input forms, stores the item names in ``self._items`` and the
        bit-packed item columns in ``self._packed``. Each row of ``self._packed`` is the bitset of one item.
        """
        matrix = None
        names = None

        if isinstance(self._iFile, str) and not _dbIO.isTextFile(self._iFile):
            # a parquet, feather, json, jsonl or xlsx file holds the matrix with one column per item
            self._iFile = _dbIO.readDataFrame(self._iFile)

        if isinstance(self._iFile, _np.ndarray):
            matrix = self._iFile
            names = ["item" + str(j + 1) for j in range(matrix.shape[1])] if matrix.ndim == 2 else []

        elif isinstance(self._iFile, _ab._pd.DataFrame):
            if self._iFile.empty:
                self._items, self._nTransactions = [], 0
                self._packed = _np.empty((0, 0), dtype=_np.uint8)
                return
            columns = self._iFile.columns.values.tolist()
            if 'Transactions' in columns:
                rows = [str(x).split(self._sep) for x in self._iFile['Transactions'].tolist()]
                rows = [[i for i in row if i] for row in rows]
                matrix, names = self._matrixFromTransactions(rows)
            else:
                matrix = self._iFile.to_numpy()
                names = [str(c) for c in columns]

        elif isinstance(self._iFile, str):
            delimiter = None if self._sep in ('\t', ' ', '') else self._sep
            if self._peekHeader(self._iFile):
                with _dbIO.openDatabase(self._iFile, self._sep) as f:
                    header = f.readline().strip()
                names = header.split() if delimiter is None else header.split(delimiter)
                matrix = _np.loadtxt(self._iFile, delimiter=delimiter, skiprows=1, ndmin=2)
            else:
                matrix = _np.loadtxt(self._iFile, delimiter=delimiter, ndmin=2)
                names = ["item" + str(j + 1) for j in range(matrix.shape[1])]
        else:
            raise TypeError("iFile must be a numpy.ndarray, a pandas.DataFrame or a path to a binary matrix file")

        matrix = _np.asarray(matrix)
        if matrix.ndim != 2 or matrix.size == 0:
            self._items, self._nTransactions = [], 0
            self._packed = _np.empty((0, 0), dtype=_np.uint8)
            return

        boolMatrix = matrix.astype(bool, copy=False)
        self._items = [str(n) for n in names]
        self._nTransactions = boolMatrix.shape[0]
        # Pack each item column along the transaction axis -> bitset per item (row j).
        self._packed = _bitsets.packItems(boolMatrix)

    def _convert(self, value: Union[int, float, str]) -> Union[int, float]:
        """
        To convert the user specified minSup value into an absolute support count.

        :param value: user specified minSup value
        :type value: int or float or str
        :return: converted minSup
        :rtype: int or float
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._nTransactions * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._nTransactions * value)
            else:
                value = int(value)
        return value

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self) -> None:
        """
        Frequent pattern mining process will start from here
        """
        self._resetCandidatePatterns()
        self.mine()

    def mine(self) -> None:
        """
        Frequent pattern mining process will start from here.
        """
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._finalPatterns = {}
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)

        if self._nTransactions == 0 or self._packed.shape[0] == 0:
            self._endTime = _ab._time.time()
            process = _ab._psutil.Process(_ab._os.getpid())
            self._memoryUSS = process.memory_full_info().uss
            self._memoryRSS = process.memory_info().rss
            print("Frequent patterns were generated successfully using BinaryApriori algorithm ")
            return

        names = self._items
        record = self._recordCandidate

        # ---- Level 1: frequent single items ----
        itemSupports = _bitsets.supports(self._packed)               # support of every item, vectorised
        self._recordCandidates((item,) for item in names)
        frequentCols = _np.where(itemSupports >= self._minSup)[0]    # ascending column indices

        # Per-itemset state for the current level:
        #   indexTuples : sorted tuples of integer column ids (used for join / prune)
        #   nameTuples  : the same itemsets as tuples of item names
        #   bitsets     : row-major uint64 bitsets, bitsets[i] is the AND of itemset i's rows
        indexTuples: List[Tuple[int, ...]] = [(int(c),) for c in frequentCols]
        nameTuples: List[Tuple[str, ...]] = [(names[c],) for c in frequentCols]
        bitsets = self._packed[frequentCols]
        for c in frequentCols:
            self._finalPatterns[(names[c],)] = int(itemSupports[c])

        # ---- Levels k >= 2: apriori join + prune, batched AND + pop-count ----
        k = 2
        while len(indexTuples) > 1:
            prevFreq = set(indexTuples)
            leftIdx: List[int] = []
            rightIdx: List[int] = []
            candTuples: List[Tuple[int, ...]] = []

            m = len(indexTuples)
            i = 0
            while i < m:
                # Items sharing the same (k-2)-prefix are contiguous because indexTuples is sorted.
                j = i + 1
                prefix = indexTuples[i][:-1]
                while j < m and indexTuples[j][:-1] == prefix:
                    j += 1
                for a in range(i, j):
                    indexA = indexTuples[a]
                    nameA = nameTuples[a]
                    for b in range(a + 1, j):
                        last = indexTuples[b][-1]
                        candidate = indexA + (last,)
                        record(nameA + (names[last],))
                        if k > 2:
                            # Prune: every (k-1)-subset of the candidate must be frequent.
                            if any(sub not in prevFreq for sub in _combinations(candidate, k - 1)):
                                continue
                        leftIdx.append(a)
                        rightIdx.append(b)
                        candTuples.append(candidate)
                i = j

            if not candTuples:
                break

            # Support of every surviving candidate with batched bitwise-AND + pop-count. The candidates are
            # evaluated in chunks, and only the bitsets of the frequent ones are kept for the next level.
            supports, bitsets = _bitsets.intersect(bitsets, leftIdx, rightIdx, self._minSup)

            nextTuples: List[Tuple[int, ...]] = []
            nextNames: List[Tuple[str, ...]] = []
            for pos in _np.where(supports >= self._minSup)[0]:
                candidate = candTuples[pos]
                nextTuples.append(candidate)
                nameTuple = nameTuples[leftIdx[pos]] + (names[candidate[-1]],)
                nextNames.append(nameTuple)
                self._finalPatterns[nameTuple] = int(supports[pos])

            if not nextTuples:
                break
            indexTuples = nextTuples
            nameTuples = nextNames
            k += 1

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using BinaryApriori algorithm ")

    def getMemoryUSS(self) -> float:
        """
        Total amount of USS memory consumed by the mining process will be retrieved from this function

        :return: returning USS memory consumed by the mining process
        :rtype: float
        """
        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """
        Total amount of RSS memory consumed by the mining process will be retrieved from this function

        :return: returning RSS memory consumed by the mining process
        :rtype: float
        """
        return self._memoryRSS

    def getRuntime(self) -> float:
        """
        Calculating the total amount of runtime taken by the mining process

        :return: returning total amount of runtime taken by the mining process
        :rtype: float
        """
        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """
        Storing final frequent patterns in a dataframe

        :return: returning frequent patterns in a dataframe
        :rtype: pd.DataFrame
        """
        dataFrame = _ab._pd.DataFrame(list([[self._sep.join(x), y] for x, y in self._finalPatterns.items()]),
                                      columns=['Patterns', 'Support'])
        return dataFrame

    def save(self, oFile: str, seperator="\t", fileFormat: str = "csv") -> None:
        """
        Complete set of frequent patterns will be loaded in to an output file

        :param oFile: name of the output file
        :type oFile: csvfile
        :param seperator: variable to store separator value
        :type seperator: string
        :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default is csv.
        :type fileFormat: str
        :return: None
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), oFile, fileFormat)
            return
        with open(oFile, 'w') as f:
            for x, y in self._finalPatterns.items():
                x = seperator.join(x)
                f.write(f"{x}:{y}\n")

    def getPatterns(self) -> Dict[Tuple[str, ...], int]:
        """
        Function to send the set of frequent patterns after completion of the mining process

        :return: returning frequent patterns
        :rtype: dict
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """
        This function is used to print the result
        """
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in ms:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = BinaryApriori(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = BinaryApriori(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in ms:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
