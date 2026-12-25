"""ECLAT: frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`ECLAT`.
"""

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


class ECLAT(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining with the ECLAT algorithm.

    ECLAT (Equivalence CLAss Transformation) [1]_ discovers the complete set of frequent patterns in a
    transactional database by a depth-first search over the vertical layout of the database, in which each item
    is stored with its tid-set (the set of identifiers of the transactions that contain it). The patterns that
    share a prefix form an equivalence class, and the tid-set of an extension is the intersection of the tid-sets
    of two members of the class, so that the support is obtained without rescanning the database.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. The format of a file (csv, tsv,
        txt, parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as
        text.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    ECLATbitset : ECLAT over bit vectors.
    ECLATDiffset : ECLAT over diffsets.
    Apriori : Breadth-first search.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    The database is scanned once to build the tid-sets of the items. A pattern is extended only if it is
    frequent, which applies the downward-closure property at every node of the search.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by Kundai and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    References
    ----------
    .. [1] M. J. Zaki, "Scalable algorithms for association mining," *IEEE Transactions on Knowledge and Data Engineering*, vol. 12, no. 3, pp. 372-390, 2000. https://doi.org/10.1109/69.846291

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.ECLAT import ECLAT
    >>> miner = ECLAT(db, minSup=3)
    >>> miner.mine()
    Frequent patterns were generated successfully using ECLAT algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread',) 5
    ('butter',) 3
    ('butter', 'bread') 3
    ('milk',) 4
    ('milk', 'bread') 4

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("frequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to
    ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.basic.ECLAT inputFile outputFile minSup [sep]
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

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable.

        The input can be a dataframe, a URL or a file. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension. A file with any other extension is read as a text file.
        """
        self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep)

    def _convert(self, value) -> float:
        """

        To convert the user specified minSup value

        :param value: user specified minSup value
        :return: converted type
        :rtype: float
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

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self) -> None:
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """

        self._resetCandidatePatterns()
        self.mine()

    def __recursive(self, items, cands, memorySaver, candTids=None, prefixTids=None):
        """

        This function generates new candidates by taking input as original candidates.

        :param items: A dictionary containing items and their corresponding support values.
        :type items: dict
        :param cands: A list of candidate itemsets.
        :type cands: list
        :return: None
        """

        if not memorySaver:
            if candTids is None:
                candTids = {cand: items[cand] for cand in cands}
            for i in range(len(cands)):
                newCands = []
                newTids = {}
                for j in range(i + 1, len(cands)):
                    self._recordCandidate(cands[i] + (cands[j][-1],))
                    intersection = candTids[cands[i]].intersection(candTids[cands[j]])
                    if len(intersection) >= self._minSup:
                        newCand = cands[i] + (cands[j][-1],)
                        newCands.append(newCand)
                        newTids[newCand] = intersection
                        self._finalPatterns[newCand] = len(intersection)
                if len(newCands) > 1:
                    self.__recursive(items, newCands, memorySaver, newTids)
        else:
            for i in range(len(cands) - 1):
                newCands = []
                parent = cands[i]
                # Reuse the common prefix without storing every candidate's TIDs.
                parentTids = items[(parent[-1],)]
                if prefixTids is not None:
                    parentTids = prefixTids.intersection(parentTids)
                for j in range(i + 1, len(cands)):
                    newCand = parent + (cands[j][-1],)
                    self._recordCandidate(newCand)
                    intersection = parentTids.intersection(items[(cands[j][-1],)])
                    if len(intersection) >= self._minSup:
                        newCands.append(newCand)
                        self._finalPatterns[newCand] = len(intersection)
                if len(newCands) > 1:
                    self.__recursive(items, newCands, memorySaver, prefixTids=parentTids)

    def mine(self, memorySaver = True) -> None:
        """Mine the complete set of frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.

        Parameters
        ----------
        memorySaver : bool, default=True
            If True, the candidates of each level are joined within groups that share a prefix and only the item and prefix tid-sets are kept, which reduces memory at the cost of recomputing intersections. If False, the tid-set of every pattern of the previous level is kept.

        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """

        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._finalPatterns = {}
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        if self._minSup is None:
            raise Exception("Please enter the Minimum Support")
        self._creatingItemSets()

        self._minSup = self._convert(self._minSupInput)


        items = {}
        index = 0
        for line in self._Database:
            for item in line:
                if item not in items:
                    items[item] = []
                items[item].append(index)
            index += 1

        self._recordCandidates((k,) for k in items)
        items = {tuple([k]): set(v) for k, v in items.items() if len(v) >= self._minSup}
        items = {k: v for k, v in sorted(items.items(), key=lambda item_: len(item_[1]), reverse=False)}
        for k, v in items.items():
            self._finalPatterns[k] = len(v)

        cands = list(items.keys())

        self.__recursive(items, cands, memorySaver)


        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using ECLAT algorithm")

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._endTime - self._startTime

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """

        # time = _ab._time.time()
        # dataFrame = {}
        # data = []
        # for a, b in self._finalPatterns.items():
        #     # data.append([a.replace('\t', ' '), b])
        #     data.append([" ".join(a), b])
        #     dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        # print("Time taken to convert the frequent patterns into DataFrame is: ", _ab._time.time() - time)

        dataFrame = _ab._pd.DataFrame(list([[self._sep.join(x), y] for x,y in self._finalPatterns.items()]), columns=['Patterns', 'Support'])
        # dataFrame = _ab._pd.DataFrame(list(self._finalPatterns.items()), columns=['Patterns', 'Support'])

        return dataFrame

    def save(self, outFile: str, seperator = "\t", fileFormat = "csv") -> None:
        r"""Write the frequent patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        seperator : str, default='\t'
            Separator of the items of a pattern in a csv, tsv or txt file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        _dbIO.savePatterns(self._finalPatterns, outFile, fileFormat, seperator)

    def getPatterns(self) -> dict:
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = ECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = ECLAT(_ab._sys.argv[1], _ab._sys.argv[3])

        _ap.mine()
        print("Total number of Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print(_ap.getPatternsAsDataFrame())
        print("Total Memory in USS:",  _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.basic.ECLAT inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
