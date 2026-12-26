"""PPF_DFS: partial periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`PPF_DFS`.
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

from abc import ABC

from PAMI.partialPeriodicFrequentPattern.basic.abstract import *
import deprecated
import numpy as np
import pandas as pd


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class PPF_DFS(CandidatePatternsMixin, partialPeriodicPatterns, ABC):
    r"""Partial periodic-frequent pattern mining with the partial periodic-frequent depth-first search (PPF-DFS) algorithm.

    PPF-DFS discovers the complete set of partial periodic-frequent patterns of the model of [1]_ in a temporal
    database by a depth-first search over equivalence classes of patterns that share a prefix, in the manner of
    ECLAT. Each pattern is stored with the set of the row numbers of the transactions that contain it, so that
    transactions sharing a timestamp stay separate. Unlike GPPF_DFS, it prunes with support only.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (int timestamps)
        and ``Transactions`` (lists of items). In a text file every line is one transaction,
        ``timestamp<sep>item<sep>item...``, with an integer timestamp; several lines may share a timestamp. Lines
        need not be sorted by timestamp. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx)
        is detected from its extension; any other extension is read as text.
    minSup : int, float or str
        Minimum support (minSup). An int is used as it is, and a float is multiplied by the number of transactions
        (lines) of the database. A str is read as a float if it contains a decimal point and as an int otherwise.
    maxPer : int, float or str
        Maximum period (maxPer), in units of the timestamps. An int is used as it is, and a float is multiplied by
        the number of transactions (lines) of the database, not by the largest timestamp. A str is read as a float
        if it contains a decimal point and as an int otherwise.
    minPR : float or str
        Minimum periodic-ratio (minPR), in [0, 1]; it is converted with ``float``.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of a text file.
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
    oFile : str or None
        Name of the file written by the last call of :meth:`save` in a text format; None before.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("PPF_DFS", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
         the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         number of transactions); a str is read as a number.
       - ``minPR``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    GPPF_DFS : Depth-first search with periodic-ratio pruning.
    GPFgrowth : Pattern growth over a prefix tree.

    Notes
    -----
    Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions
    :math:`t_k = (ts_k, Y_k)`, where :math:`ts_k` is an integer timestamp and :math:`Y_k \subseteq I`; several
    transactions may share a timestamp. The ts-list :math:`TS^X = (ts^X_1, \ldots, ts^X_m)` of a pattern
    :math:`X \subseteq I` is the list of the timestamps of the transactions that contain :math:`X`, in increasing
    order and with repetition, and the support of :math:`X` is :math:`sup(X) = m`.

    The periods of :math:`X` are :math:`per_1 = ts^X_1 - ts_{initial}`, :math:`per_k = ts^X_k - ts^X_{k-1}` for
    :math:`1 < k \leq m`, and :math:`per_{m+1} = ts_{final} - ts^X_m`, where :math:`ts_{initial} = 0` and
    :math:`ts_{final}` is the largest timestamp of the database; two transactions with the same timestamp give a
    period of 0. A period is interesting if it is at most the user-specified maximum period :math:`maxPer`, and
    :math:`IP^X` is the set of the interesting periods of :math:`X`. Since :math:`X` has :math:`sup(X) + 1` periods,
    its periodic-ratio :math:`PR(X) = |IP^X| / (sup(X) + 1)` lies in [0, 1]. :math:`X` is a partial
    periodic-frequent pattern if :math:`sup(X) \geq minSup` and :math:`PR(X) \geq minPR`. Support is anti-monotone,
    whereas the periodic-ratio is not, so that a pattern whose periodic-ratio fails minPR may still have supersets
    that satisfy it.

    The running example of the temporal families is the five transactions of the frequent-pattern miners with the
    timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. For example, butter occurs at the timestamps 2, 3 and
    6, whose periods are 2, 1, 3 and 0; with maxPer = 2 three of the four periods are interesting, so that
    :math:`PR(butter) = 3/4 = 0.75`.

    The old documentation of this program gives no publication for the algorithm itself; [1]_ defines the model.

    The program was written by Nakamura and revised by Tarun Sreepada under the supervision of Professor Rage Uday
    Kiran.

    How it works
    ------------
    PPF-DFS explores the itemset lattice depth-first, one equivalence class (the extensions of a common prefix) at
    a time, in the manner of ECLAT, and obtains the occurrences of every extension by intersecting the row sets of
    two members of its class, so that the database is scanned only once. The algorithm has the following steps.

    1. *Row sets of the items.* One scan stores the timestamp of every line (row) and builds the row set of every
       item, the set of the numbers of the rows that contain it; since a row set is a set, an item repeated in a
       line is counted once, and rows that share a timestamp remain separate transactions. Every item is a
       candidate.
    2. *First equivalence class.* Every item with :math:`sup \geq minSup` is kept, in the order of its first
       occurrence in the database, and it is output if its periodic-ratio reaches minPR. The periodic-ratio is
       computed by mapping the rows to their timestamps, adding :math:`ts_{initial} = 0` and :math:`ts_{final}`,
       sorting, and counting the differences that are at most maxPer.
    3. *Depth-first search.* For every member :math:`B` of a class, in order, and every later member :math:`J`,
       the candidate :math:`C`, which is :math:`B` extended by the last item of :math:`J`, receives the row set
       :math:`R^B \cap R^J`. :math:`C` joins the class of :math:`B` if :math:`sup(C) \geq minSup`, and it is
       output if, in addition, :math:`PR(C) \geq minPR`. The class of :math:`B` is then searched recursively.
    4. *Pruning.* Only support prunes the search, which is safe since support is anti-monotone: no superset of a
       pattern with :math:`sup < minSup` is frequent. The periodic-ratio is not anti-monotone and is not used for
       pruning, so that, unlike :class:`GPPF_DFS`, an extension whose periodic-ratio cannot reach minPR in any
       superset is still explored.
    5. *Termination.* A branch ends when a class is empty. The patterns are returned by :meth:`getPatterns` with
       their items joined by a tab, the items of length one first and the longer patterns in the order in which
       the search finds them.

    *Invariant.* Every member of the class of a prefix :math:`A` is a pattern :math:`A \cup \{i\}` with its exact
    row set and support at least minSup, and the members are ordered by their last items, so that every pattern is
    generated exactly once.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2, minPR = 0.75). The rows 0-4 have the
    timestamps 1, 2, 3, 5 and 6. The row sets are bread {0, 1, 2, 3, 4}, milk {0, 1, 3, 4}, butter {1, 2, 4} and
    jam {3}; jam is removed since its support is 1, and bread (:math:`PR = 6/6 = 1.0`), milk
    (:math:`PR = 4/5 = 0.8`) and butter (:math:`PR = 3/4 = 0.75`) are output. The class of bread yields
    (bread, milk), support 4 and :math:`PR = 0.8`, and (bread, butter), support 3 and :math:`PR = 0.75`; the
    candidate (bread, milk, butter) has the row set {1, 4}, as has (milk, butter), and both are removed by
    support. The candidates are the four items and these four extensions, so that
    :meth:`getNumberOfCandidates` returns 8, and five patterns are found.

    References
    ----------
    .. [1] R. U. Kiran, J. N. Venkatesh, M. Toyoda, M. Kitsuregawa and P. K. Reddy, "Discovering partial
       periodic-frequent patterns in a transactional database," *Journal of Systems and Software*, vol. 125, pp.
       170-182, 2017. https://doi.org/10.1016/j.jss.2016.11.035

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicFrequentPattern.basic.PPF_DFS import PPF_DFS
    >>> miner = PPF_DFS(db, minSup=3, maxPer=2, minPR=0.75)
    >>> miner.mine()
    >>> for pattern, (support, ratio) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), support, ratio)
    ['bread'] 5 1.0
    ['bread', 'butter'] 3 0.75
    ['bread', 'milk'] 4 0.8
    ['butter'] 3 0.75
    ['milk'] 4 0.8

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``,
    ``Support`` and ``Periodic Ratio``:

    >>> miner.save("partialPeriodicFrequentPatterns.csv")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (5, 3)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup``, ``maxPer`` and ``minPR`` and writes
    the patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

    .. code-block:: console

       $ python -m PAMI.partialPeriodicFrequentPattern.basic.PPF_DFS inputFile outputFile minSup maxPer minPR [sep]
    """

    __path = ' '
    _partialPeriodicPatterns__iFile = ' '
    _partialPeriodicPatterns__oFile = ' '
    _partialPeriodicPatterns__sep = str()
    _partialPeriodicPatterns__minSup = str()
    _partialPeriodicPatterns__maxPer = str()
    _partialPeriodicPatterns__minPR = str()
    __tidlist = {}
    __last = 0
    __lno = 0
    __mapSupport = {}
    _partialPeriodicPatterns__finalPatterns = {}
    __runTime = float()
    _partialPeriodicPatterns__memoryUSS = float()
    _partialPeriodicPatterns__memoryRSS = float()
    _partialPeriodicPatterns__startTime = float()
    _partialPeriodicPatterns__endTime = float()
    __Database = []
    _maxTS = None
    _dbSize = None
    oFile = None


    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable

        :return: None
        """
        self._Database = []
        if isinstance(self._partialPeriodicPatterns__iFile, (str, pd.DataFrame)):
            if isinstance(self._partialPeriodicPatterns__iFile, str) and validators.url(self._partialPeriodicPatterns__iFile):
                data = _dbIO.openUrl(self._partialPeriodicPatterns__iFile, self._partialPeriodicPatterns__sep)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
            else:
                try:
                    _dbIO.checkColumns(self._partialPeriodicPatterns__iFile, type(self).__name__, 'temporal',
                                       cells=True)
                    with _dbIO.openDatabase(self._partialPeriodicPatterns__iFile, self._partialPeriodicPatterns__sep) as f:
                        for line in f:
                            line.strip()
                            temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                            temp = [x for x in temp if x]
                            self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
                    

    def _partialPeriodicPatterns__getPerSup(self, tids):
        """
        calculate ip of a pattern

        :param tids: tid list of the pattern
        :type tids: list
        :return: ip
        """
        # print(lno)
        tids = list(set(tids))
        tids.sort()
        #per = 0
        sup = 0
        #cur = 0
        if len(tids) == 0:
            return 0
        if abs(0 - tids[0]) <= self._partialPeriodicPatterns__maxPer:
            sup += 1
        for j in range(len(tids) - 1):
            i = j + 1
            per = abs(tids[i] - tids[j])
            if per <= self._partialPeriodicPatterns__maxPer:
                sup += 1
        if abs(tids[len(tids) - 1] - self.__last) <= self._partialPeriodicPatterns__maxPer:
            sup += 1
        if sup == 0:
            return 0
        return sup


    def __convert(self, value):
        """
        to convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._dbSize * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._dbSize * value)
            else:
                value = int(value)
        return value


    def startMine(self):
        """Mine the complete set of partial periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

    def _getPerSup(self, arr):
        """
        This function takes the arr as input and returns locs as output

        :param arr: an array contains the items.
        :type arr: array
        :return: locs
        """
        # arr holds row indexes: every row is one transaction, so timestamps are kept with repetition (a repeated
        # timestamp is a period of 0); the periods run from 0 to the first timestamp and from the last one to the
        # database's last timestamp
        arr = [self._rowTS[i] for i in arr]
        arr.append(self._maxTS)
        arr.append(0)
        sorted_arr = sorted(arr)
        count = 0
        for i in range(1, len(sorted_arr)):
            if sorted_arr[i] - sorted_arr[i-1] <= self._partialPeriodicPatterns__maxPer:
                count += 1
        return count
    
    def __recursive(self, cands, items):
        """
        This method processes candidate patterns, generates new candidates by intersecting
        itemsets, and filters them based on minimum support and periodic support ratio.
        If new candidates are found, the method recursively calls itself.

        :param cands: List of current candidate patterns.
        :type cands: List of tuple
        :param items: Dictionary where keys are candidate patterns and values are sets of transaction indices in which the pattern occurs.
        :type items: dict
        :return: None
        """

        for i in range(len(cands)):
            newCands = []
            nitems = {}
            for j in range(i + 1, len(cands)):
                self._recordCandidate(cands[i] + (cands[j][-1],))
                intersection = items[cands[i]].intersection(items[cands[j]])
                if len(intersection) >= self._partialPeriodicPatterns__minSup:
                    perSup = self._getPerSup(intersection)
                    ratio = perSup / (len(intersection) + 1)
                    nCand = cands[i] + tuple([cands[j][-1]])
                    newCands.append(nCand)
                    nitems[nCand] = intersection
                    if ratio >= self._partialPeriodicPatterns__minPR:
                        self._partialPeriodicPatterns__finalPatterns[nCand] = [len(intersection), ratio]
            if len(newCands):
                self.__recursive(newCands, nitems)


    def mine(self):
        """Mine the complete set of partial periodic-frequent patterns from the input database.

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
        self._partialPeriodicPatterns__startTime = time.time()
        self._creatingItemSets()
        self._partialPeriodicPatterns__finalPatterns = {}
        
        # tid-sets hold row indexes, so that rows sharing a timestamp stay separate transactions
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
        self._maxTS = maxTS
        # a float threshold is a fraction of the number of transactions (rows), for minSup and maxPer alike
        self._dbSize = len(self._rowTS)
        # convert from the user's inputs, so that a second mine() gives the same result
        if not hasattr(self, '_minSupInput'):
            self._minSupInput = self._partialPeriodicPatterns__minSup
            self._maxPerInput = self._partialPeriodicPatterns__maxPer
            self._minPRInput = self._partialPeriodicPatterns__minPR
        self._partialPeriodicPatterns__minSup = self.__convert(self._minSupInput)
        self._partialPeriodicPatterns__maxPer = self.__convert(self._maxPerInput)
        self._partialPeriodicPatterns__minPR = float(self._minPRInput)

        cands = []
        nitems = {}

        self._recordCandidates(items)
        for k, v in items.items():
            if len(v) >= self._partialPeriodicPatterns__minSup:
                perSup = self._getPerSup(v)
                cands.append(k)
                nitems[k] = v
                ratio = perSup / (len(v) + 1)
                if ratio >= self._partialPeriodicPatterns__minPR:
                    self._partialPeriodicPatterns__finalPatterns[k] = [len(v), ratio]

        self.__recursive(cands, nitems)

        temp = {}
        for k,v in self._partialPeriodicPatterns__finalPatterns.items():
            k = list(k)
            k = "\t".join(k)
            temp[k] = v
        self._partialPeriodicPatterns__finalPatterns = temp

        self._partialPeriodicPatterns__endTime = time.time()
        self.__runTime = self._partialPeriodicPatterns__endTime - self._partialPeriodicPatterns__startTime
        process = psutil.Process(os.getpid())
        self._partialPeriodicPatterns__memoryUSS = float()
        self._partialPeriodicPatterns__memoryRSS = float()
        self._partialPeriodicPatterns__memoryUSS = process.memory_full_info().uss
        self._partialPeriodicPatterns__memoryRSS = process.memory_info().rss

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._partialPeriodicPatterns__memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """

        return self._partialPeriodicPatterns__memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self.__runTime

    def getPatternsAsDataFrame(self):
        """Return the partial periodic-frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the items of the pattern joined by a tab) and ``Support``, ``Periodic Ratio``:

            * ``Support`` (int) -- number of transactions that contain the pattern
            * ``Periodic Ratio`` (float) -- periodic-ratio of the pattern
        """

        # print("Storing the patterns in a dataframe")
        dataFrame = {}
        data = []
        for a, b in self._partialPeriodicPatterns__finalPatterns.items():
            data.append([a, b[0], b[1]])
        dataFrame = pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodic Ratio'])
        return dataFrame

    def save(self, outFile, fileFormat="csv"):
        """Write the partial periodic-frequent patterns to a file.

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
        self.oFile = outFile
        with open(self.oFile, 'w') as f:
            for x, y in self._partialPeriodicPatterns__finalPatterns.items():
                # print(list(x), y)
                f.write(x + ":" + str(y[0]) + ":" + str(y[1]) + "\n")

    def getPatterns(self):
        """Return the partial periodic-frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodic-ratio]`` of the pattern (list of int and float).
        """
        return self._partialPeriodicPatterns__finalPatterns


    def printResults(self):
        """Print the number of partial periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Partial Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())

if __name__ == "__main__":
    if len(sys.argv) in (6, 7):
        _ap = PPF_DFS(sys.argv[1], *sys.argv[3:])
        _ap.mine()
        print("Total number of Partial Periodic Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.partialPeriodicFrequentPattern.basic.PPF_DFS inputFile outputFile minSup maxPer minPR [sep]")
        sys.exit(1)
