"""PPP_ECLAT: partial periodic pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PPP_ECLAT`.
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



from PAMI.partialPeriodicPattern.basic import abstract as _ab
from typing import List, Dict, Tuple, Set, Union, Any, Generator
import pandas as pd
import numpy as np
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


class PPP_ECLAT(CandidatePatternsMixin, _ab._partialPeriodicPatterns):
    r"""Partial periodic pattern mining with the 3P-ECLAT algorithm.

    3P-ECLAT discovers the complete set of partial periodic patterns in a temporal database by a depth-first search
    over the vertical layout of the database [1]_: each pattern is kept with the set of transactions that contain
    it, and the set of an extension is the intersection of the sets of two patterns with the same prefix, from
    which the periodic support is computed without rescanning the database.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction: its timestamp (an int) followed by its items, all separated by ``sep``. A data frame has a
        column ``TS`` with the timestamps and a column ``Transactions`` with the items of each transaction, as a
        list or as a string joined by ``sep``. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or
        xlsx) is detected from its extension; any other extension is read as text.
    minPS : int, float or str
        Minimum periodic support (minPS): the least number of inter-arrival times of the pattern that are at most
        ``maxPer``. An int is a count; a float, or a str with a decimal point, is multiplied by the number of
        transactions, and a str without a decimal point is read as an int.
    maxPer : int, float or str
        Maximum inter-arrival time (period) of a periodic occurrence, in the unit of the timestamps. An int is used
        as it is; a float, or a str with a decimal point, is multiplied by the largest timestamp.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file, and of the items of a string in the
        ``Transactions`` column of a data frame. It does not change the output: the keys of :meth:`getPatterns` are
        the items joined by a tab.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.
    keepCandidates : bool or None, default=None
        True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them,
        and False does not keep them; None, the default, takes the class attribute ``keepCandidates``, which is
        False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    keepCandidates : bool
        Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
        :meth:`getNumberOfCandidates`).

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PPP_ECLAT", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``period`` (use ``maxPer``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    PPPGrowth : Pattern growth over a tree.
    k3PMiner : Top-k partial periodic patterns.

    Notes
    -----
    Let :math:`I` be a set of items and let a temporal database :math:`TDB` be a list of transactions
    :math:`(ts, Y)` with a timestamp :math:`ts` and :math:`Y \subseteq I`. Let :math:`TS^X = (ts_1, \ldots, ts_m)` be the
    ordered timestamps of the transactions that contain a pattern :math:`X`. The inter-arrival times of :math:`X` are
    :math:`iat_k = ts_{k+1} - ts_k` for :math:`1 \leq k < m`, and the periodic support of :math:`X` is
    :math:`PS(X) = |\{k : iat_k \leq maxPer\}|`, the number of periodic occurrences. :math:`X` is a partial periodic
    pattern if :math:`PS(X) \geq minPS`. Unlike the periodicity of a periodic-frequent pattern, a long gap only costs one
    periodic occurrence instead of disqualifying the pattern, and the gaps before the first and after the last
    occurrence are not counted. The periodic support is anti-monotone, so that a pattern whose periodic support is below
    minPS is never extended.

    In the running example (timestamps 1, 2, 3, 4 and 6) with period = 2, bread has the inter-arrival times 1, 1, 1 and 2
    (:math:`PS = 4`), milk has 1, 2 and 2 (:math:`PS = 3`), butter has 1 and 3 (:math:`PS = 1`), and {bread, milk} has
    :math:`PS = 3`.

    The tid-set of a pattern is the set of the row numbers of the transactions that contain it; an equivalence
    class is a set of patterns of equal length that share all their items but the last. A candidate is a pattern
    whose periodic support the algorithm computes and compares with minPS. The reference introduces partial
    periodic-frequent patterns, whose periodic support is defined as above.

    The program was written by P.RaviKumar under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    3P-ECLAT enumerates the itemset lattice depth first, one equivalence class at a time, and obtains the tid-set of
    every extension by intersecting two tid-sets of its class. The algorithm has the following steps.

    1. *Tid-sets of the items.* One scan of the database stores the tid-set of every item and the timestamp of every
       row; every line is one transaction, so that two rows with the same timestamp give an inter-arrival time of 0.
       Every item is a candidate. The items whose periodic support, computed from the sorted timestamps of their
       rows, reaches minPS are output and form the first class, in the order of their first occurrence.
    2. *Extension of a class.* Every pattern :math:`X_i` of a class is joined with every later pattern :math:`X_j`
       of the class: the candidate :math:`X_i \cup X_j` has the tid-set :math:`T(X_i) \cap T(X_j)`, from which its
       periodic support is computed, and it is output if this value reaches minPS.
    3. *Recursion.* The extensions of :math:`X_i` that reach minPS form a new class, which is extended in the same
       way when it has at least two patterns.

    *Pruning.* The periodic support is anti-monotone: removing a timestamp from :math:`TS^X` either drops a gap at an
    end of the list or merges two consecutive gaps :math:`a` and :math:`b` into :math:`a + b`, and
    :math:`[a + b \leq maxPer] \leq [a \leq maxPer] + [b \leq maxPer]`, so that :math:`PS(Y) \leq PS(X)` for every
    :math:`Y \supseteq X`. An extension below minPS is therefore discarded together with its subtree, and no partial
    periodic pattern is lost.

    *Invariant.* Every pattern of a class is partial periodic and is stored with its own tid-set, so that the
    periodic support of a candidate requires only one intersection and no scan of the database. The search stops
    when no class has two patterns, and :meth:`getPatterns` returns every pattern with its periodic support.

    *Running example* (the database of the Examples, minPS = 2, maxPer = 2). With the rows numbered 0 to 4, the
    tid-sets are bread {0, 1, 2, 3, 4} (:math:`PS = 4`), milk {0, 1, 3, 4} (:math:`PS = 3`), butter {1, 2, 4}
    (:math:`PS = 1`) and jam {3} (:math:`PS = 0`), so the first class is (bread, milk). Their join has the tid-set
    {0, 1, 3, 4}, whose timestamps 1, 2, 4 and 6 give :math:`PS = 3`, so {bread, milk} is output. Its class has a
    single pattern, so the search stops; the candidates are the four items and {bread, milk}, so
    :meth:`getNumberOfCandidates` returns 5.

    References
    ----------
    .. [1] R. U. Kiran, J. N. Venkatesh, M. Toyoda, M. Kitsuregawa and P. K. Reddy, "Discovering partial
       periodic-frequent patterns in a transactional database," *Journal of Systems and Software*, vol. 125,
       pp. 170-182, 2017. https://doi.org/10.1016/j.jss.2016.11.035

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 4, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicPattern.basic.PPP_ECLAT import PPP_ECLAT
    >>> miner = PPP_ECLAT(db, minPS=2, maxPer=2)
    >>> miner.mine()
    Partial Periodic Patterns were generated successfully using 3PEclat algorithm
    >>> for pattern, value in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), value)
    'bread' 4
    'bread\tmilk' 3
    'milk' 3

    As a data frame, with the columns ``Patterns`` and ``periodicSupport``:

    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal (arguments in the order that the ``__main__`` block of the module reads them):

    .. code-block:: console

       $ python -m PAMI.partialPeriodicPattern.basic.PPP_ECLAT inputFile outputFile minPS maxPer [sep]
    """

    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _itemsetCount = 0
    _writer = None
    _minPS = str()
    _period = str()
    _lno = 0
    _dbSize = None


    @_renamedParameters('period')
    def __init__(self, iFile, minPS, maxPer, sep='\t'):
        self._finalPatterns = {}
        self._mapSupport = {}
        self._tidList = {}
        self._Database = []
        super().__init__(iFile, minPS, maxPer, sep)

    def _convert(self, value, size=None) -> Union[int, float]:
        """
        To convert the given user specified value
        :param value: user specified value

        :return: converted value
        """
        # a count (minSup, minPS) is a proportion of the number of transactions, a time (maxPer, period)
        # of the largest timestamp: the caller passes that size
        if size is None:
            size = len(self._Database)
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (size * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (size * value)
            else:
                value = int(value)
        return value

    def _getPeriodicSupport(self, timeStamps: list) -> int:
        """
        calculates the support and periodicity with list of timestamps.

        :param timeStamps : timestamps of a pattern
        :type timeStamps : list
        :return: list
        """
        timeStamps.sort()
        per = 0
        for i in range(len(timeStamps) - 1):
            j = i + 1
            if abs(timeStamps[j] - timeStamps[i]) <= self._period:
                per += 1
        return per
    
    # def _getPerSup(self, arr):
    #     arr = list(arr)
    #     arr.append(self._maxTS)
    #     arr.append(0)
    #     arr = np.sort(arr)
    #     arr = np.diff(arr)
    #
    #     locs = len(np.where(arr <= self._period)[0])
    #
    #     return locs

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        :return: None
        """
        self._Database = []
        self._lno = 0
        if isinstance(self._iFile, (str, pd.DataFrame)):
            if isinstance(self._iFile, str) and _ab._validators.url(self._iFile):
                data = _dbIO.openUrl(self._iFile, self._sep)
                for line in data:
                    line.strip()
                    self._lno += 1
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    if temp:
                        self._Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._iFile, type(self).__name__, 'temporal', cells=True)
                    with _dbIO.openDatabase(self._iFile, self._sep) as f:
                        for line in f:
                            self._lno += 1
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._sep)]
                            temp = [x for x in temp if x]
                            if temp:
                                self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    @deprecated("It is recommended to use mine() instead of startMine() for mining process")
    def startMine(self) -> None:
        """Mine the complete set of partial periodic patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _getPerSup(self, arr):
        """periodic support of a set of row indexes: the number of gaps between consecutive timestamps that are
        at most period; rows sharing a timestamp give a gap of 0"""
        if len(arr) < 2:
            return 0
        sorted_arr = sorted(self._rowTS[i] for i in arr)
        count = 0
        for i in range(1, len(sorted_arr)):
            if sorted_arr[i] - sorted_arr[i-1] <= self._period:
                count += 1
        return count
    
    def _recursive(self, cands, items):
        for i in range(len(cands)):
            newCands = []
            nitems = {}
            for j in range(i + 1, len(cands)):
                self._recordCandidate(cands[i] + (cands[j][-1],))
                intersection = items[cands[i]].intersection(items[cands[j]])
                perSup = self._getPerSup(intersection)
                if perSup >= self._minPS:
                    nCand = cands[i] + tuple([cands[j][-1]])
                    newCands.append(nCand)
                    nitems[nCand] = intersection
                    self._finalPatterns[nCand] = perSup
                # if len(intersection) >= self._min:
                #     perSup = self._getPerSup(intersection)
                #     ratio = perSup / (len(intersection) + 1)
                #     if ratio >= self._partialPeriodicPatterns__minPR:
                #         nCand = cands[i] + tuple([cands[j][-1]])
                #         newCands.append(nCand)
                #         nitems[nCand] = intersection
                #         self._finalPatterns[nCand] = [len(intersection), ratio]
            if len(newCands) > 1:
                self._recursive(newCands, nitems)


    def mine(self) -> None:
        """Mine the complete set of partial periodic patterns from the input database.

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
        self._creatingItemSets()
        self._finalPatterns = {}


        # every line is one transaction: the tid-sets hold row indexes, so that two rows sharing a timestamp
        # are counted separately and their items do not co-occur
        items = {}
        maxTS = 0
        self._rowTS = []
        for line in self._Database:
            if not line:
                continue
            index = int(line[0])
            maxTS = max(maxTS, index)
            row = len(self._rowTS)
            self._rowTS.append(index)
            for item in line[1:]:
                if tuple([item]) not in items:
                    items[tuple([item])] = set()
                items[tuple([item])].add(row)

        # a float minPS is a fraction of the number of transactions, a float period of the largest timestamp
        self._dbSize = len(self._rowTS)

        # convert from the user's inputs, so that a second mine() gives the same result
        if not hasattr(self, '_minPSInput'):
            self._minPSInput, self._periodInput = self._minPS, self._period
        self._period = self._convert(self._periodInput, maxTS)
        self._minPS = self._convert(self._minPSInput)

        cands = []
        nitems = {}

        self._recordCandidates(items)
        for k, v in items.items():
            perSup = self._getPerSup(v)
            if perSup >= self._minPS:
                self._finalPatterns[k] = perSup
                cands.append(k)
                nitems[k] = v

        self._recursive(cands, nitems)

        temp = {}
        for k,v in self._finalPatterns.items():
            k = list(k)
            k = "\t".join(k)
            temp[k] = v
        self._finalPatterns = temp

        print("Partial Periodic Patterns were generated successfully using 3PEclat algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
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

    def getPatternsAsDataFrame(self) -> _ab._pd.DataFrame:
        """Return the partial periodic patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (str, the key of :meth:`getPatterns`) and ``periodicSupport``:

            * ``periodicSupport`` (int) -- periodic support of the pattern
        """

        #dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'periodicSupport'])
        return dataframe

    def save(self, outFile: str, fileFormat: str = "csv") -> None:
        """Write the partial periodic patterns to a file.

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
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self) -> Dict[str, int]:
        """Return the partial periodic patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the periodic support of the pattern (int).
        """
        return self._finalPatterns

    def printResults(self) -> None:
        """Print the number of partial periodic patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Partial Periodic Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:",  self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = PPP_ECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = PPP_ECLAT(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        print("Total number of Partial Periodic Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.partialPeriodicPattern.basic.PPP_ECLAT inputFile outputFile minPS maxPer [sep]")
        _ab._sys.exit(1)
