"""CorrelatedECLAT: correlated pattern mining in transactional databases.

The algorithm is implemented by the class :class:`CorrelatedECLAT`.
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

from PAMI.correlatedPattern.basic import abstract as _ab
import pandas as _pd
from typing import List, Dict, Tuple, Union
from deprecated import deprecated

_ab._sys.setrecursionlimit(20000)


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class CorrelatedECLAT(CandidatePatternsMixin, _ab._correlatedPatterns):
    r"""Correlated pattern mining with the ECLAT strategy over tid-sets.

    CorrelatedECLAT discovers the complete set of correlated patterns in a transactional database, the patterns
    whose support reaches minSup and whose all-confidence [1]_ reaches minAllConf. Instead of the frequent-pattern
    tree of CoMine [2]_, it stores the tid-set (the set of identifiers of the transactions that contain a pattern) of
    every pattern and searches the prefix equivalence classes depth-first, as ECLAT does; the support of an
    extension is the size of the intersection of two tid-sets. It returns the same patterns as CoMine.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame. A text file holds one transaction
        per line, the items separated by ``sep``; a data frame holds one transaction per row, as a list of items or
        as a string of items joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl
        or xlsx) is detected from its extension.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1) is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    minAllConf : float
        Minimum all-confidence (minAllConf), a proportion in [0, 1]. A pattern is reported only if its all-
        confidence is at least minAllConf.
    sep : str, default='\t'
        Separator of the items in a line of a text file, and of the items of a pattern in the output.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    CoMine : Correlated pattern growth over an FP-tree.
    CoMinePlus : CoMine with an additional item bound.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`. The all-confidence [1]_ of :math:`X` is

    .. math::

       allConf(X) = \frac{sup(X)}{\max_{i \in X} sup(\{i\})},

    and :math:`X` is a correlated pattern if :math:`sup(X) \geq minSup` and :math:`allConf(X) \geq minAllConf`. A
    single item has all-confidence 1. Both measures are anti-monotone (no superset of a pattern has a larger value), so a
    pattern that fails either threshold is never extended.

    The database is scanned once to build the tid-sets of the items. The items whose support reaches minSup are
    ordered by ascending support (ties by item), and two members of a prefix equivalence class are joined into a
    candidate whose tid-set is the intersection of theirs. A candidate is recorded and extended only if its support
    reaches minSup and its all-confidence reaches minAllConf.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example

       The running example of the transactional miners: five transactions over the items bread, butter, jam and milk.

    The complete program was written under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    .. [1] E. R. Omiecinski, "Alternative interest measures for mining associations in databases," *IEEE
       Transactions on Knowledge and Data Engineering*, vol. 15, no. 1, pp. 57-69, 2003.
       https://doi.org/10.1109/TKDE.2003.1161582
    .. [2] Y.-K. Lee, W.-Y. Kim, D. Cai and J. Han, "CoMine: efficient mining of correlated patterns," in
       *Proc. IEEE International Conference on Data Mining (ICDM)*, 2003, pp. 581-584.
       https://doi.org/10.1109/ICDM.2003.1250982

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.correlatedPattern.basic.CorrelatedECLAT import CorrelatedECLAT
    >>> miner = CorrelatedECLAT(db, minSup=2, minAllConf=0.5)
    >>> miner.mine()
    Correlated patterns were generated successfully using CorrelatedECLAT algorithm
    >>> for pattern, (support, allConf) in sorted(miner.getPatterns().items()):
    ...     print(pattern, support, round(allConf, 2))
    ('bread',) 5 1.0
    ('butter',) 3 1.0
    ('butter', 'bread') 3 0.6
    ('butter', 'milk') 2 0.5
    ('milk',) 4 1.0
    ('milk', 'bread') 4 0.8

    Each value is the list ``[support, allConfidence]``. The patterns can also be written to a file, or returned as a
    data frame with the columns ``Patterns``, ``Support`` and ``Confidence``:

    >>> miner.save("correlatedPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (6, 3)

    From a terminal, the arguments are read in the following order:

    .. code-block:: console

       $ python -m PAMI.correlatedPattern.basic.CorrelatedECLAT inputFile outputFile minSup minAllConf [sep]
    """

    _startTime = float()
    _endTime = float()
    _minSup = float()
    _finalPatterns = {}
    _iFile = " "
    _oFile = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _minAllConf = 0.0
    _Database = []
    _mapSupport = {}
    _sep = "\t"

    def __init__(self, iFile: Union[str, _pd.DataFrame], minSup: Union[int, float, str], minAllConf: float, sep: str = "\t") -> None:
        super().__init__(iFile, minSup, minAllConf, sep)

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            # a dataframe holds the transactions as lists of items or as strings joined by the separator
            self._Database = _dbIO.readTransactionalDatabase(self._iFile, self._sep)
        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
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

    def _convert(self, value: Union[int, float, str]):
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :type value: int or float or str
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

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self) -> None:
        """Mine the complete set of correlated patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _maxSup(self, itemSet: Tuple[str, ...]) -> int:
        """
        Maximum single-item support among the items of ``itemSet`` (the all-confidence denominator).
        """
        return max(self._mapSupport[i] for i in itemSet)

    def _recursive(self, members: List[Tuple[Tuple[str, ...], set]]) -> None:
        """
        Depth-first ECLAT over a prefix-equivalence class. Member ``i`` is extended with the last item of each later
        member ``j``; the extension's tidset is the intersection of the two tidsets and its all-confidence is
        ``support / maxSup(items)``. Only correlated itemsets are extended (support and all-confidence are anti-monotone).
        """
        for i in range(len(members)):
            children: List[Tuple[Tuple[str, ...], set]] = []
            for j in range(i + 1, len(members)):
                candidate = members[i][0] + (members[j][0][-1],)
                self._recordCandidate(candidate)
                tidset = members[i][1] & members[j][1]
                support = len(tidset)
                if support >= self._minSup:
                    allConf = support / self._maxSup(candidate)
                    if allConf >= self._minAllConf:
                        self._finalPatterns[candidate] = [support, allConf]
                        children.append((candidate, tidset))
            if len(children) > 1:
                self._recursive(children)

    def mine(self) -> None:
        """Mine the complete set of correlated patterns from the input database.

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
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        self._finalPatterns = {}
        self._creatingItemSets()
        self._minSup = self._convert(self._minSupInput)

        # Build the vertical representation: tidset (set of transaction ids) of every item.
        tidsets: Dict[str, set] = {}
        for tid, transaction in enumerate(self._Database):
            for item in transaction:
                if item not in tidsets:
                    tidsets[item] = set()
                tidsets[item].add(tid)

        self._recordCandidates((k,) for k in tidsets)
        self._mapSupport = {k: len(v) for k, v in tidsets.items() if len(v) >= self._minSup}
        # Support-ascending total order (with item tiebreaker) - the ECLAT processing order.
        frequentItems = sorted(self._mapSupport.keys(), key=lambda it: (self._mapSupport[it], it))

        members: List[Tuple[Tuple[str, ...], set]] = []
        for item in frequentItems:
            self._finalPatterns[(item,)] = [self._mapSupport[item], 1.0]
            members.append(((item,), tidsets[item]))
        if len(members) > 1:
            self._recursive(members)

        print("Correlated patterns were generated successfully using CorrelatedECLAT algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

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

    def getPatternsAsDataFrame(self) -> _pd.DataFrame:
        """Return the correlated patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern, separated by a space) and ``Support``, ``Confidence``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Confidence`` (float) -- all-confidence of the pattern
        """
        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            pat = " "
            for i in a:
                pat += str(i) + " "
            data.append([pat.strip(), b[0], b[1]])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support', 'Confidence'])
        return dataframe

    def save(self, outFile, fileFormat="csv") -> None:
        """Write the correlated patterns to a file.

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
        with open(self._oFile, 'w+') as writer:
            for x, y in self._finalPatterns.items():
                pat = ""
                for i in x:
                    pat += str(i) + "\t"
                patternsAndSupport = pat.strip() + ":" + str(y[0]) + ":" + str(y[1])
                writer.write("%s \n" % patternsAndSupport)

    def getPatterns(self) -> Dict[Tuple[str, ...], List[Union[int, float]]]:
        """Return the correlated patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (tuple of str, the items of the pattern) to the list ``[support, allConfidence]`` of the pattern (list of an int and a float).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of correlated patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Correlated Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = CorrelatedECLAT(_ab._sys.argv[1], _ab._sys.argv[3], float(_ab._sys.argv[4]), _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = CorrelatedECLAT(_ab._sys.argv[1], _ab._sys.argv[3], float(_ab._sys.argv[4]))
        _ap.mine()
        print("Total number of Correlated-Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.correlatedPattern.basic.CorrelatedECLAT inputFile outputFile minSup minAllConf [sep]")
        _ab._sys.exit(1)
