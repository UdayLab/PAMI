"""UVECLAT: frequent pattern mining in uncertain transactional databases.

The algorithm is implemented by the class :class:`UVEclat`.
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

import operator as _operator
from PAMI.uncertainFrequentPattern.basic import abstract as _ab
import deprecated
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters



class _Item:
    """
    A class used to represent the item with probability in transaction of dataset

    :Attributes:

        item : int or word
          Represents the name of the item

        probability : float
          Represent the existential probability(likelihood presence) of an item
    """

    def __init__(self, item, probability):
        self.item = item
        self.probability = probability


from PAMI._candidatePatterns import CandidatePatternsMixin


class UVEclat(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining in uncertain transactional databases with the UV-Eclat algorithm.

    UV-Eclat [1]_ discovers the complete set of frequent patterns in an uncertain transactional database by the
    depth-first search of ECLAT over the vertical layout of the database. Each pattern is stored with its
    probabilistic tid-list, which maps every transaction that contains the pattern to the probability of the
    pattern in it, so that the expected support of an extension is computed from the intersection of two
    tid-lists without a scan of the database.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input uncertain transactional database: the name or URL of a file, or a data frame. In a text file every line is one
        transaction, ``item<sep>item...:probability<sep>probability...``: the items, a colon, and the existential
        probabilities of the items in the same order, e.g. ``a\tb:0.9\t0.8``. The format of a file (csv, tsv, txt,
        parquet, feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
        A data frame needs a column ``Transactions`` with the items of each transaction and a column
        ``uncertain`` with their probabilities (a list per row, or a str of values separated by ``sep``).
    minSup : int, float or str
        Minimum expected support (minSup). An int is an expected support, and a float is a proportion of the number
        of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\t'
        Separator of the items, and of the probabilities, in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("UVEclat", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not
         occur.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    UFGrowth : Pattern growth over an uncertain frequent-pattern tree.
    PUFGrowth : Pattern growth over a prefix-capped tree.

    Notes
    -----
    Let :math:`I` be a set of items. An uncertain transactional database :math:`UDB` is a list of transactions,
    in which every transaction :math:`t_k` gives each of its items :math:`i` an existential probability
    :math:`p(i, t_k) \in (0, 1]`. Assuming that items occur independently, the probability that a pattern
    :math:`X \subseteq I` occurs in :math:`t_k` is :math:`P(X, t_k) = \prod_{i \in X} p(i, t_k)`, and the expected
    support of :math:`X` is

    .. math::

       expSup(X) = \sum_{t_k \in UDB,\ X \subseteq t_k} P(X, t_k).

    :math:`X` is a frequent pattern if :math:`expSup(X) \geq minSup`. Since :math:`P(X \cup \{i\}, t_k) \leq P(X, t_k)`,
    the expected support is anti-monotone, so that no superset of an infrequent pattern is frequent.

    The running example of the uncertain miners has six transactions over the items a, b and c:

    ====  ==========================
     tid   items (probability)
    ====  ==========================
     1     a (0.9), b (0.8), c (0.6)
     2     a (0.8), b (0.9)
     3     a (0.7), b (0.9), c (0.8)
     4     a (0.9), c (0.7)
     5     b (0.8), c (0.9)
     6     a (1.0), b (0.7)
    ====  ==========================

    The exact expected supports are :math:`expSup(a) = 4.3`, :math:`expSup(b) = 4.1`, :math:`expSup(c) = 3.0`,
    :math:`expSup(ab) = 2.77`, :math:`expSup(bc) = 1.92`, :math:`expSup(ac) = 1.73` and :math:`expSup(abc) = 0.936`, so
    that a, b, c and ab are frequent at minSup = 2.

    The probabilistic tid-list of a pattern :math:`X` maps every transaction :math:`t_k` that contains :math:`X` to
    :math:`P(X, t_k)`, so that :math:`expSup(X)` is the sum of its values.

    The keys of
    :meth:`getPatterns` are the items of a pattern, joined by a tab.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    UV-Eclat traverses the itemset lattice depth-first in the vertical layout of the database, in which every
    pattern is represented by its probabilistic tid-list. The algorithm has the following steps.

    1. *Tid-lists of the items.* One scan of the database builds the tid-list of every item and its expected support.
       Every distinct item is counted as a candidate, the items with :math:`expSup(i) < minSup` are removed, and the
       remaining items are sorted in descending order of expected support.
    2. *Equivalence classes.* For every frequent item :math:`i`, the tid-list of :math:`\{i, j\}` is computed for every
       later item :math:`j` by intersecting the two tid-lists and multiplying the probabilities of the common
       transactions. Every such pair is a candidate, and the pairs with :math:`expSup \geq minSup` form the equivalence
       class of the prefix :math:`\{i\}`.
    3. *Recursion.* Within the class of a prefix :math:`P`, every member :math:`P \cup \{x\}` is combined with every
       later member :math:`P \cup \{y\}`: the tid-list of :math:`P \cup \{x\}` is intersected with the tid-list of the
       item :math:`y`, which gives the probability of :math:`P \cup \{x, y\}` in every common transaction. The
       extensions that reach minSup form the class of :math:`P \cup \{x\}`, which is processed recursively, and every
       member of a class is stored with its expected support.
    4. *Final count.* A last scan of the database recomputes the expected support of every stored pattern with two or
       more items, and the patterns that reach minSup are output.

    *Pruning.* Since the expected support is anti-monotone, an extension below minSup has no frequent superset, so
    that it is not added to the class and its branch is not explored. As the tid-lists are exact, the final count of
    step 4 confirms the stored values; it removes no pattern.

    *Termination.* The recursion ends at a class with at most one member, which is stored without further joins.

    *Running example* (the database of the Notes, minSup = 2). The items are ordered a (4.3), b (4.1), c (3.0). The
    class of a is formed from (a, b) with 2.77, which reaches minSup, and (a, c) with 1.73, which does not; the class
    of b would contain (b, c), but its expected support 1.92 is below minSup. The three items and the three pairs are
    the candidates, so :meth:`getNumberOfCandidates` returns 6, and a, b, c and (a, b) are output.

    References
    ----------
    .. [1] C. K.-S. Leung and L. Sun, "Equivalence class transformation based mining of frequent itemsets from uncertain data," in *Proc. ACM SAC*,
       2011, pp. 983-984. https://doi.org/10.1145/1982185.1982399

    Examples
    --------
    >>> _ = open("uncertainDB.txt", "w").write(
    ...     "a\tb\tc:0.9\t0.8\t0.6\na\tb:0.8\t0.9\na\tb\tc:0.7\t0.9\t0.8\n"
    ...     "a\tc:0.9\t0.7\nb\tc:0.8\t0.9\na\tb:1.0\t0.7\n")
    >>> from PAMI.uncertainFrequentPattern.basic.UVECLAT import UVEclat
    >>> miner = UVEclat("uncertainDB.txt", minSup=2)
    >>> miner.mine()
    Frequent patterns were generated from uncertain databases successfully using UVEclat algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(repr(pattern), round(support, 2))
    'a' 4.3
    'a\tb' 2.77
    'b' 4.1
    'c' 3.0

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns`` and
    ``Support``:

    >>> miner.save("uncertainPatterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (4, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` and writes the patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.uncertainFrequentPattern.basic.UVECLAT inputFile outputFile minSup [sep]
    """
    _startTime = float()
    _endTime = float()
    _minSup = str()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, minSup, sep='\t'):
        self._finalPatterns = {}
        self._Database = []
        self._tidList = {}
        self._rank = {}
        super().__init__(iFile, minSup, sep)

    def _creatingItemSets(self) -> None:
        """
        Scans the dataset and stores the transactions into Database variable
        """
        self._Database = [[_Item(item, probability) for item, probability in transaction]
                          for transaction in _ab._readUncertainDatabase(self._iFile, self._sep,
                                                                        algorithm=type(self).__name__)]

    def _frequentOneItem(self):
        """
        Takes the self.Database and calculates the support of each item in the dataset and assign the ranks to the items by decreasing support and returns the frequent items list
        """
        mapSupport = {}
        k = 0
        for i in self._Database:
            k += 1
            for j in i:
                if j.item not in mapSupport:
                    mapSupport[str(j.item)] = j.probability
                    self._tidList[str(j.item)] = {k: j.probability}
                else:
                    mapSupport[str(j.item)] += j.probability
                    self._tidList[str(j.item)].update({k: j.probability})
        mapSupport = {k: v for k, v in mapSupport.items() if v >= self._threshold.lower}
        plist = dict(sorted(mapSupport.items(), key=_operator.itemgetter(1), reverse=True))
        self._recordCandidates((item,) for item in self._tidList)
        return list(plist.keys())

    @staticmethod
    def _check(i, x):
        """To check the presence of item or pattern in transaction."""

        # This method taken a transaction as input and returns the tree
        for m in x:
            k = 0
            for n in i:
                if m == n.item:
                    k += 1
            if k == 0:
                return 0
        return 1

    def _convert(self, value):
        """
        To convert the type of user specified minSup value

        :param value: user specified minSup value
        :return: converted type minSup value
        """
        return _ab._convertMinSup(value, len(self._Database))

    def _removeFalsePositives(self):
        """
        To remove the false positive patterns generated in frequent patterns

        :return: patterns with accurate probability
        """
        periods = {}
        for i in self._Database:
            for x, y in self._candidates.items():
                if len(x) == 1:
                    periods[x] = y
                else:
                    s = 1
                    check = self._check(i, x)
                    if check == 1:
                        for j in i:
                            if j.item in x:
                                s *= j.probability
                        if x in periods:
                            periods[x] += s
                        else:
                            periods[x] = s
        for x, y in periods.items():
            y, reached = self._threshold.reaches(y, x)
            if reached:
                sample = "\t".join(x)
                self._finalPatterns[sample] = y

    @staticmethod
    def _Intersection(tidSetx, tidSetY):
        """
        This function is used to find the intersection

        :param tidSetx: the timestamp of a patterns
        :type tidSetx: dict
        :param tidSetY: the timestamp of a patterns
        :type tidSetY: dict
        """
        return {x: y * tidSetY[x] for x, y in tidSetx.items() if x in tidSetY}

    def _calculateExpSup(self, tidList):
        """
        This function is used to calculate support of tidList

        :param tidList: timestamp of a list.
        :type tidList: List
        """
        return sum(tidList.values())

    def _save(self, prefix, suffix, tidSetI):
        """
        Saves the patterns that satisfy the periodic frequent property.

        :param prefix: the prefix of a pattern
        :type prefix: list
        :param suffix: the suffix of a patterns
        :type suffix: list
        :param tidSetI: the timestamp of a patterns
        :type tidSetI: dict
        """

        if prefix is None:
            prefix = suffix
        else:
            prefix = prefix + suffix
        val = self._calculateExpSup(tidSetI)
        self._candidates[tuple(prefix)] = val

    def _Generation(self, prefix, itemSets, tidSets):
        """
        Equivalence class is followed  and checks for the patterns generated for periodic-frequent patterns.

        :param prefix:  main equivalence prefix
        :type prefix: periodic-frequent item or pattern
        :param itemSets: patterns which are items combined with prefix and satisfying the periodicity and frequent with their timestamps
        :type itemSets: list
        :param tidSets: timestamps of the items in the argument itemSets
        :type tidSets: list
        """
        if len(itemSets) == 1:
            i = itemSets[0]
            tidI = tidSets[0]
            self._save(prefix, [i], tidI)
            return
        for i in range(len(itemSets)):
            itemI = itemSets[i]
            if itemI is None:
                continue
            tidSetI = tidSets[i]
            classItemSets = []
            classTidSets = []
            itemSetX = [itemI]
            for j in range(i + 1, len(itemSets)):
                itemJ = itemSets[j]
                tidSetJ = tidSets[j]
                self._recordCandidate(tuple(prefix) + (itemI, itemJ))
                # tidSetJ already holds the probability of the prefix, so that tidSetI is joined with the
                # probabilities of the single item itemJ to give the probabilities of prefix + itemI + itemJ
                y = self._Intersection(tidSetI, self._tidList[itemJ])
                if self._calculateExpSup(y) >= self._threshold.lower:
                    classItemSets.append(itemJ)
                    classTidSets.append(y)
            newPrefix = list(set(itemSetX)) + prefix
            self._Generation(newPrefix, classItemSets, classTidSets)
            self._save(prefix, list(set(itemSetX)), tidSetI)

    def startMine(self) -> None:
        """Mine the complete set of frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self._resetCandidatePatterns()
        self.mine()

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
        self._creatingItemSets()
        self._minSup = self._convert(self._userMinSup)
        self._threshold = _ab._ExactMinSup(self._userMinSup, self._minSup, self._Database)
        self._finalPatterns = {}
        self._tidList = {}
        self._candidates = {}
        plist = self._frequentOneItem()
        for i in range(len(plist)):
            itemI = plist[i]
            tidSetI = self._tidList[itemI]
            itemSetX = [itemI]
            itemSets = []
            tidSets = []
            for j in range(i + 1, len(plist)):
                itemJ = plist[j]
                tidSetJ = self._tidList[itemJ]
                self._recordCandidate((itemI, itemJ))
                y1 = self._Intersection(tidSetI, tidSetJ)
                if self._calculateExpSup(y1) >= self._threshold.lower:
                    itemSets.append(itemJ)
                    tidSets.append(y1)
            self._Generation(itemSetX, itemSets, tidSets)
            self._save(None, itemSetX, tidSetI)
        self._removeFalsePositives()
        print("Frequent patterns were generated from uncertain databases successfully using UVEclat algorithm")
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryRSS = float()
        self._memoryUSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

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
            Columns ``Patterns`` (the items of the pattern separated by a space) and ``Support``:

            * ``Support`` (float) -- expected support of the pattern
        """

        dataframe = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a.replace('\t', ' ').strip(), b])
        dataframe = _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])
        return dataframe

    @_renamedParameters('oFile')
    def save(self, outFile, fileFormat="csv"):
        """Write the frequent patterns to a file.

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
        writer = open(self.oFile, 'w+')
        for x, y in self._finalPatterns.items():
            s1 = x.strip() + ":" + str(y)
            writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the items of the pattern joined by a tab) to the support of the pattern (float).
        """
        return self._finalPatterns

    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of  Uncertain Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = UVEclat(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = UVEclat(_ab._sys.argv[1], _ab._sys.argv[3])
        _ap.mine()
        print("Total number of Patterns:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python UVECLAT.py inputFile outputFile minSup [sep]")
        _ab._sys.exit(1)
