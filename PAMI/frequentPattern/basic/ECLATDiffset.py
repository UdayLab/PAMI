"""ECLATDiffset: frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`ECLATDiffset`.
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


class ECLATDiffset(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining with ECLAT over diffsets (dECLAT).

    ECLATDiffset discovers the complete set of frequent patterns in a transactional database by the depth-first
    search of ECLAT, but stores each pattern with its diffset instead of its tid-set [1]_. The diffset of an
    extension :math:`PX` of a prefix :math:`P` is :math:`d(PX) = t(P) \setminus t(PX)`, the transactions that
    contain the prefix but not the extension, so that :math:`sup(PX) = sup(P) - |d(PX)|`.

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
    ECLAT : ECLAT over tid-sets.
    ECLATbitset : ECLAT over bit vectors.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    On dense databases the diffsets are much smaller than the tid-sets, which reduces both the memory and the cost
    of the intersections. For two extensions :math:`PX` and :math:`PY` of the same class,
    :math:`d(PXY) = d(PY) \setminus d(PX)`.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by Kundai and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    References
    ----------
    .. [1] M. J. Zaki and K. Gouda, "Fast vertical mining using diffsets," in *Proc. ACM SIGKDD*, 2003,
       pp. 326-335. https://doi.org/10.1145/956750.956788

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.ECLATDiffset import ECLATDiffset
    >>> miner = ECLATDiffset(db, minSup=3)
    >>> miner.mine()
    Frequent patterns were generated successfully using ECLAT Diffset algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    ('bread',) 5
    ('bread', 'butter') 3
    ('bread', 'milk') 4
    ('butter',) 3
    ('milk',) 4

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("frequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to
    ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.basic.ECLATDiffset inputFile outputFile minSup [sep]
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

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self):
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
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
        """Mine the complete set of frequent patterns from the input database.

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
        """Return the frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by ``sep``) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """

        # dataFrame = {}
        # data = []
        # for a, b in self._finalPatterns.items():
        #     data.append([a.replace('\t', ' '), b[0]])
        #     dataFrame = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])

        dataFrame = _ab._pd.DataFrame(list([[self._sep.join(x), y] for x,y in self._finalPatterns.items()]), columns=['Patterns', 'Support'])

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

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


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
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.basic.ECLATDiffset inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
