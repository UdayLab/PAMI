"""GPPF_DFS: partial periodic-frequent pattern mining in temporal databases.

The algorithm is implemented by the class :class:`GPPF_DFS`.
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
"""

import os
import sys
import time
from abc import ABC

import numpy as np
import pandas as pd
import psutil
import validators

from PAMI.partialPeriodicFrequentPattern.basic.abstract import partialPeriodicPatterns
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class GPPF_DFS(CandidatePatternsMixin, partialPeriodicPatterns, ABC):
    r"""Partial periodic-frequent pattern mining with the generalized partial periodic-frequent depth-first search (GPPF-DFS) algorithm.

    GPPF-DFS [1]_ discovers the complete set of partial periodic-frequent patterns in a temporal database by a
    depth-first search over equivalence classes of patterns that share a prefix. Every line of the database is a
    separate transaction with its own transaction identifier (tid), so that several transactions may share a
    timestamp; patterns are joined on tids, and the timestamps are used only to compute the periods. Unlike PPF_DFS,
    it prunes the search with an upper bound of the periodic-ratio as well as with support.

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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GPPF_DFS", ...)``, which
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
    PPF_DFS : Depth-first search with support pruning only.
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

    How it works
    ------------
    GPPF-DFS explores the itemset lattice depth-first, one equivalence class (the extensions of a common prefix) at
    a time, and computes the occurrences of every extension by intersecting the tid-lists of two members of its
    class, so that the database is scanned only once. The algorithm has the following steps.

    1. *Tid-lists of the items.* The transactions are sorted by timestamp (stably, so that transactions with the
       same timestamp keep their order) and numbered from 0, and one scan builds the tid-list of every item, the
       increasing list of the tids of the transactions that contain it; an item repeated in a line is counted
       once. The timestamp of every tid is kept in an array, from which the periods of any tid-list are computed.
       Every item is a candidate.
    2. *First equivalence class.* An item is kept if :math:`sup \geq minSup` and
       :math:`|IP| / (minSup + 1) \geq minPR`, and it is output if, in addition, :math:`PR \geq minPR`. The kept
       items form the class of the empty prefix, in descending order of support (ties in ascending order of name).
    3. *Depth-first search.* For every member :math:`B` of a class, in order, and every later member :math:`J`,
       the candidate :math:`C = B \cup J` receives the tid-list :math:`TID^C = TID^B \cap TID^J`, computed by a
       binary search of the shorter list in the longer one. :math:`C` is pruned if :math:`sup(C) < minSup` or
       :math:`|IP^C| / (minSup + 1) < minPR`; otherwise it joins the class of :math:`B`, and it is output if
       :math:`PR(C) = |IP^C| / (sup(C) + 1) \geq minPR`. The class of :math:`B` is then searched recursively.
    4. *Pruning.* Both conditions are safe. Support is anti-monotone, so that no superset of a pattern with
       :math:`sup < minSup` is frequent. Removing occurrences from a ts-list merges adjacent periods and therefore
       never increases the number of interesting periods, which implies :math:`|IP^Y| \leq |IP^X|` for every
       :math:`Y \supseteq X`; since every superset :math:`Y` of interest has :math:`sup(Y) \geq minSup`, its
       periodic-ratio is bounded by the probable maximum periodic-ratio,

       .. math:: PR(Y) = \frac{|IP^Y|}{sup(Y) + 1} \leq \frac{|IP^X|}{minSup + 1},

       so that a pattern whose bound is below minPR has no superset in the output.
    5. *Termination.* A branch ends when a class is empty. The patterns are returned by :meth:`getPatterns` with
       their items joined by a tab, the items of length one first and the longer patterns in the order in which
       the search finds them.

    *Invariant.* Every member of the class of a prefix :math:`A` is a pattern :math:`A \cup \{i\}` with its exact
    tid-list, its support at least minSup and its bound at least minPR; the members are in the order of their last
    items in the first class, so that every pattern is generated exactly once.

    *Running example* (the database of the Examples, minSup = 3, maxPer = 2, minPR = 0.75, so that a pattern needs
    :math:`|IP| \geq 3` to pass the bound). With :math:`ts_{final} = 6`, bread has the tids 0-4, support 5 and
    :math:`|IP| = 6`, hence :math:`PR = 1.0`; milk has the tids 0, 1, 3, 4, support 4 and :math:`|IP| = 4`,
    hence :math:`PR = 0.8`; butter has the tids 1, 2, 4, support 3 and :math:`|IP| = 3`, hence :math:`PR = 0.75`;
    and jam, with support 1, is pruned. The class of bread yields (bread, milk), support 4 and :math:`PR = 0.8`,
    and (bread, butter), support 3 and :math:`PR = 0.75`; within it, (bread, milk, butter) has the tids 1 and 4 and
    is pruned by support, as is (milk, butter) in the class of milk. The candidates are the four items and these four
    extensions, so that :meth:`getNumberOfCandidates` returns 8, and five patterns are found.

    References
    ----------
    .. [1] P. Veena, V. Kattumuri, Y. Watanobe, R. U. Kiran, S. Nakamura, P. Likhitha and K. Zettsu, "A novel
       depth-first search algorithm for partial periodic-frequent pattern mining in temporal databases," *IEEE
       Access*, vol. 13, pp. 109840-109853, 2025. https://doi.org/10.1109/ACCESS.2025.3581769

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"TS": [1, 2, 3, 5, 6], "Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.partialPeriodicFrequentPattern.basic.GPPF_DFS import GPPF_DFS
    >>> miner = GPPF_DFS(db, minSup=3, maxPer=2, minPR=0.75)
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

       $ python -m PAMI.partialPeriodicFrequentPattern.basic.GPPF_DFS inputFile outputFile minSup maxPer minPR [sep]
    """

    _partialPeriodicPatterns__iFile = ' '
    _partialPeriodicPatterns__oFile = ' '
    _partialPeriodicPatterns__sep = str()
    _partialPeriodicPatterns__minSup = str()
    _partialPeriodicPatterns__maxPer = str()
    _partialPeriodicPatterns__minPR = str()
    _partialPeriodicPatterns__finalPatterns = {}
    _partialPeriodicPatterns__memoryUSS = float()
    _partialPeriodicPatterns__memoryRSS = float()
    _partialPeriodicPatterns__startTime = float()
    _partialPeriodicPatterns__endTime = float()
    __runTime = float()
    oFile = None

    # ------------------------------------------------------------------ input

    @staticmethod
    def _parseTimestamp(value):
        """Return the timestamp as an int if possible, otherwise as a float."""
        try:
            return int(value)
        except ValueError:
            return float(value)

    def _creatingItemSets(self) -> None:
        """
        Read the database into self._Database as a list of [timestamp, item, item, ...].
        Each line is one transaction; several lines may have the same timestamp.
        """
        self._Database = []
        source = self._partialPeriodicPatterns__iFile
        sep = self._partialPeriodicPatterns__sep
        if isinstance(source, str) and validators.url(source):
            with _dbIO.openUrl(source, sep) as response:
                self._readLines(line.decode("utf-8") for line in response)
        else:
            _dbIO.checkColumns(source, type(self).__name__, 'temporal', cells=True)
            with _dbIO.openDatabase(source, sep) as stream:
                self._readLines(stream)

    def _readLines(self, lines):
        for line in lines:
            fields = [field.strip() for field in line.split(self._partialPeriodicPatterns__sep)]
            row = [field for field in fields if field]
            if row:
                self._Database.append(row)

    @staticmethod
    def _convert(value, total):
        """Convert a count (int) or a proportion (float, or str with '.') of total to a number."""
        if isinstance(value, str):
            value = float(value) if '.' in value else int(value)
        if isinstance(value, float):
            value = total * value
        return value

    # ------------------------------------------------------------- measures

    def _interestingPeriods(self, tids):
        """Return the number of interesting periods of a pattern from its tid list (a sorted numpy array).

        The periods include the first one, from :math:`ts_{initial} = 0`, and the last one, to :math:`ts_{final}`; two
        occurrences with the same timestamp give a period of 0 (Lemma 3.3 of the thesis).
        """
        ts = self._tsArr[tids]
        maxPer = self._maxPeriod
        if len(ts) == 0:
            return 1 if self._tsFinal <= maxPer else 0
        count = int(np.count_nonzero(np.diff(ts, prepend=0) <= maxPer))
        if self._tsFinal - ts[-1] <= maxPer:
            count += 1
        return count

    @staticmethod
    def _intersect(a, b):
        """Intersection of two sorted arrays of distinct tids: binary search of the shorter in the longer."""
        if len(a) > len(b):
            a, b = b, a
        if len(a) == 0:
            return a
        idx = np.searchsorted(b, a)
        np.minimum(idx, len(b) - 1, out=idx)
        return a[b[idx] == a]

    def _search(self, prefix, members):
        r"""Depth-first search over the equivalence class of ``prefix`` (Algorithm 3.2 of the thesis).

        ``prefix`` is the tuple of the items of the prefix :math:`A`, and ``members`` is the class :math:`M_A`: a list of
        ``(item, tids)`` pairs for the candidates :math:`A \cup \{i\}`, in the order of the candidate items.
        """
        minSup = self._minSupport
        minPR = self._partialPeriodicPatterns__minPR
        bound = minSup + 1
        final = self._partialPeriodicPatterns__finalPatterns
        intersect = self._intersect
        for k in range(len(members)):
            item, tidsB = members[k]
            patternB = prefix + (item,)
            classB = []
            for m in range(k + 1, len(members)):
                other, tidsJ = members[m]
                pattern = patternB + (other,)
                self._recordCandidate(pattern)
                tids = intersect(tidsB, tidsJ)                    # TID^C = TID^B n TID^J (Lemma 3.4)
                sup = len(tids)
                if sup < minSup:
                    continue
                ip = self._interestingPeriods(tids)
                if ip / bound < minPR:                            # not a candidate (Corollary 3.1)
                    continue
                classB.append((other, tids))
                ratio = ip / (sup + 1)
                if ratio >= minPR:
                    final[pattern] = [sup, ratio]
            if classB:
                self._search(patternB, classB)

    def startMine(self):
        """Mine the complete set of partial periodic-frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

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

        # Transactions in timestamp order; tids are assigned in this order (stable for equal timestamps).
        rows = [(self._parseTimestamp(line[0]), line[1:]) for line in self._Database]
        rows.sort(key=lambda row: row[0])
        self._tsOf = [ts for ts, _ in rows]
        n = len(rows)
        self._tsFinal = self._tsOf[-1] if n else 0

        # convert from the user's inputs, so that a second mine() gives the same result; a float threshold is a
        # fraction of the number of transactions (rows), for minSup and maxPer alike
        if not hasattr(self, '_minSupInput'):
            self._minSupInput = self._partialPeriodicPatterns__minSup
            self._maxPerInput = self._partialPeriodicPatterns__maxPer
            self._minPRInput = self._partialPeriodicPatterns__minPR
        self._minSupport = self._convert(self._minSupInput, n)
        self._maxPeriod = self._convert(self._maxPerInput, n)
        self._partialPeriodicPatterns__minPR = float(self._minPRInput)
        minSup = self._minSupport
        minPR = self._partialPeriodicPatterns__minPR

        # GPPF-list: item -> increasing tid list (thesis, Algorithm 3.1).
        self._tsArr = np.asarray(self._tsOf)
        tidList = {}
        for tid, (_, items) in enumerate(rows):
            for item in set(items):                       # an item counts once per transaction
                tidList.setdefault(item, []).append(tid)
        self._recordCandidates([(item,) for item in tidList])
        dtype = np.int32 if n < 2**31 else np.int64
        members = []
        for item, tids in tidList.items():
            if len(tids) < minSup:
                continue
            tids = np.asarray(tids, dtype=dtype)
            ip = self._interestingPeriods(tids)
            if ip / (minSup + 1) < minPR:
                continue
            members.append((item, tids))
            ratio = ip / (len(tids) + 1)
            if ratio >= minPR:
                self._partialPeriodicPatterns__finalPatterns[(item,)] = [len(tids), ratio]
        del tidList
        members.sort(key=lambda m: (-len(m[1]), m[0]))   # descending support, ties by item name
        sys.setrecursionlimit(max(sys.getrecursionlimit(), len(members) + 100))
        self._search((), members)
        self._partialPeriodicPatterns__finalPatterns = {
            "\t".join(k): v for k, v in self._partialPeriodicPatterns__finalPatterns.items()}

        self._partialPeriodicPatterns__endTime = time.time()
        self.__runTime = self._partialPeriodicPatterns__endTime - self._partialPeriodicPatterns__startTime
        process = psutil.Process(os.getpid())
        self._partialPeriodicPatterns__memoryUSS = process.memory_full_info().uss
        self._partialPeriodicPatterns__memoryRSS = process.memory_info().rss

    # ---------------------------------------------------------------- output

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
        data = [[a, b[0], b[1]] for a, b in self._partialPeriodicPatterns__finalPatterns.items()]
        return pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodic Ratio'])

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
        _ap = GPPF_DFS(sys.argv[1], *sys.argv[3:])
        _ap.mine()
        print("Total number of Partial Periodic Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.partialPeriodicFrequentPattern.basic.GPPF_DFS inputFile outputFile minSup maxPer minPR [sep]")
        sys.exit(1)
