"""parallelApriori: frequent pattern mining in transactional databases on Apache Spark.

The algorithm is implemented by the class :class:`parallelApriori`.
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

from PAMI.frequentPattern.pyspark import abstract as _ab
from deprecated import deprecated


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _sparkStorage as _storage


class parallelApriori(CandidatePatternsMixin, _ab._frequentPatterns):
    r"""Frequent pattern mining with MapReduce Apriori on Apache Spark (parallelApriori).

    parallelApriori discovers the complete set of frequent patterns in a transactional database by the level-
    wise search of Apriori, parallelised in the map-reduce style of Li et al. [1]_. At every level the
    candidates are broadcast to the workers, every transaction emits ``(candidate, 1)`` for each candidate that
    it contains, and ``reduceByKey`` adds the counts. Unlike :class:`parallelFPGrowth` and
    :class:`parallelECLAT`, the database is scanned once per level and no work units are planned.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input transactional database: the name of a text file (local, HDFS or an object store such as s3a://), with
        one transaction per line and the items separated by ``sep``, which is read with ``SparkContext.textFile``;
        or a data frame with a column ``Transactions`` of lists of items (or of strings of items separated by
        ``sep``), which is distributed with ``SparkContext.parallelize``. The items are read as strings.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float is a proportion of the number of
        transactions (multiplied by the number of transactions and not rounded). A str is read as a float if it
        contains a decimal point and as an int otherwise.
    numWorkers : int or str
        Minimum number of partitions of the input RDD (converted with ``int()``).
    sep : str, default='\t'
        Separator of the items in a line of a text file.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("parallelApriori", ...)``,
       which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``numWorkers``: an int of at least 1 (workers).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    parallelFPGrowth : Distributed FP-growth.
    parallelECLAT : Distributed ECLAT.
    PAMI.frequentPattern.basic.Apriori.Apriori : Apriori on the CPU.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended.

    A candidate of length :math:`k` (a *k*-candidate) is a pattern of :math:`k` items whose support the algorithm
    counts and compares with minSup; :math:`L_k` denotes the set of the frequent patterns of length :math:`k` and
    :math:`C_k` the set of the *k*-candidates.

    The keys of :meth:`getPatterns` have two types: a single item is stored as a str, and a longer pattern as a
    tuple of its items in ascending order. The values are int supports.

    The class requires ``pyspark`` (and Java). When no SparkContext is running, :meth:`mine` starts one
    in local mode, unless a master is configured (for example by ``spark-submit``). The Python of the Spark
    workers (``PYSPARK_PYTHON``) must have the same version of PAMI installed as the driver; otherwise the
    workers fail to unpickle the tasks. :meth:`mine` stops a SparkContext that it
    started.

    The program was written by Yudai Masu under the supervision of Professor Rage Uday Kiran.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    How it works
    ------------
    parallelApriori performs the breadth-first, level-wise search of Apriori, in which the candidates of one level
    are generated on the driver and their supports are counted on the executors in one map-reduce job over the
    distributed database. The algorithm has the following steps.

    1. *Reading.* The transactions are distributed as an RDD of item sets, read with ``SparkContext.textFile`` or
       distributed with ``SparkContext.parallelize``, in at least ``numWorkers`` partitions; their number gives the
       absolute value of minSup.
    2. *Frequent items.* ``flatMap`` emits ``(item, 1)`` for every item of every transaction, ``reduceByKey`` adds
       the counts, and the items whose support reaches minSup form :math:`L_1`. Every distinct item is a
       1-candidate.
    3. *Candidates of length 2.* :math:`C_2` is the set of all pairs of frequent items, each sorted.
    4. *Support counting.* The list :math:`C_k` is shipped with the closure of the map function; every transaction
       emits ``(X, 1)`` for each candidate :math:`X \in C_k` that it contains, ``reduceByKey`` adds the counts, and
       the candidates whose support reaches minSup, collected on the driver, form :math:`L_k`.
    5. *Candidate generation.* The patterns of :math:`L_k`, each a tuple of its items in ascending order, are sorted
       lexicographically, so that the patterns with a common prefix of length :math:`k - 1` are consecutive. Every
       two patterns :math:`P \cup \{a\}` and :math:`P \cup \{b\}`, :math:`a < b`, with a common prefix
       :math:`P` are joined into the candidate :math:`P \cup \{a, b\}` (the Apriori join), and a candidate is
       removed when one of its other subsets of length :math:`k` is not in :math:`L_k`; the result,
       :math:`C_{k+1}`, is in lexicographic order.
    6. *Termination.* Steps 4 and 5 are repeated until :math:`C_{k+1}` is empty. The union of the :math:`L_k` is
       returned by :meth:`getPatterns`, and a SparkContext that :meth:`mine` started is stopped.

    *Pruning.* Since every subset of a frequent pattern is frequent (the downward-closure property), a candidate
    :math:`X` with :math:`X \setminus \{x\} \notin L_k` for some :math:`x \in X` satisfies :math:`sup(X) \leq
    sup(X \setminus \{x\}) < minSup`; its removal before counting loses no frequent pattern.

    *Invariant.* At the start of level :math:`k + 1`, :math:`L_k` holds exactly the frequent patterns of length
    :math:`k`, and :math:`C_{k+1}` contains every frequent pattern of length :math:`k + 1`: such a pattern, with its
    items :math:`x_1 < \dots < x_{k+1}`, is the join of its two frequent subsets that omit :math:`x_k` and
    :math:`x_{k+1}`, which share the prefix :math:`x_1, \dots, x_{k-1}`, and none of its subsets is infrequent.
    Hence :math:`C_{k+1}` is the set of the patterns of length :math:`k + 1` all of whose subsets of length
    :math:`k` are frequent, the same set as the one obtained by joining every pair of patterns of :math:`L_k`.

    *Running example* (the database of the Examples, minSup = 3). The first job gives the supports bread 5, milk 4,
    butter 3 and jam 1, so :math:`L_1` = {bread, milk, butter}, and the four distinct items are counted as
    candidates. :math:`C_2` = {(bread, butter), (bread, milk), (butter, milk)}, whose supports are 3, 4 and 2, so
    that :math:`L_2` = {(bread, butter), (bread, milk)}. The two patterns share the prefix bread, and their join
    (bread, butter, milk) has the infrequent subset (butter, milk) and is removed, so :math:`C_3` is empty and the
    search ends with five frequent patterns; :meth:`getNumberOfCandidates` returns 7.

    References
    ----------
    .. [1] N. Li, L. Zeng, Q. He and Z. Shi, "Parallel implementation of Apriori algorithm based on MapReduce,"
       in *Proc. 13th ACIS International Conference on Software Engineering, Artificial Intelligence,
       Networking and Parallel/Distributed Computing (SNPD)*, 2012, pp. 236-241.
       https://doi.org/10.1109/SNPD.2012.31

    Examples
    --------
    >>> _ = open("frequentExample.txt", "w").write(
    ...     "bread\tmilk\nbread\tbutter\tmilk\nbread\tbutter\nbread\tmilk\tjam\nbread\tbutter\tmilk\n")
    >>> import os, sys
    >>> os.environ["PYSPARK_PYTHON"] = sys.executable  # doctest: +SKIP
    >>> from PAMI.frequentPattern.pyspark.parallelApriori import parallelApriori  # doctest: +SKIP
    >>> miner = parallelApriori("frequentExample.txt", minSup=3, numWorkers=1)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    Frequent patterns were generated successfully using Parallel Apriori algorithm
    >>> miner.getPatterns()  # doctest: +SKIP
    {'bread': 5, 'milk': 4, 'butter': 3, ('bread', 'milk'): 4, ('bread', 'butter'): 3}

    From a terminal, the program reads ``inputFile``, mines it with ``minSup`` on ``numWorkers`` partitions and writes
    the patterns to ``outputFile``; the optional ``sep`` is the separator of the items.

    .. code-block:: console

       $ python -m PAMI.frequentPattern.pyspark.parallelApriori inputFile outputFile minSup numWorkers [sep]
    """

    _minSup = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _sep = " "
    _memoryUSS = float()
    _memoryRSS = float()
    _numPartitions = int()
    _lno = int()

    def __init__(self, iFile, minSup, numWorkers, sep='\t'):
        self._finalPatterns = {}
        super().__init__(iFile, minSup, int(numWorkers), sep)
        self._minSupInput = minSup

    def _creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'parallelApriori', 'transactional')
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' in i:
                self._Database = self._iFile['Transactions'].tolist()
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
                            #print(line)
                            self._Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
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
            Columns ``Patterns`` (the items of the pattern separated by spaces) and ``Support``:

            * ``Support`` (int) -- number of transactions that contain the pattern
        """

        data = []
        for a, b in self._finalPatterns.items():
            data.append([' '.join(a) if isinstance(a, tuple) else a, b])
        return _ab._pd.DataFrame(data, columns=['Patterns', 'Support'])

    def save(self, outFile, fileFormat="csv"):
        """Write the frequent patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if _storage.isRemote(outFile):
            # a file of HDFS or of an object store (s3a://, abfss://, gs://, ...): written here, then moved there
            _storage.saveRemote(lambda name: self.save(name, fileFormat), outFile, "parallelApriori")
            self._oFile = _storage.normalize(outFile)
            return
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        with open(self._oFile, 'w+') as writer:
            for x, y in self._finalPatterns.items():
                s1 = str(x) + " : " + str(y)
                writer.write("%s \n" % s1)

    def getPatterns(self):
        """Return the frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str or tuple of str, the item for a single item, and a tuple of the items for a longer pattern) to the support of the pattern (int).
        """
        return self._finalPatterns
    
    def printResults(self):
        """Print the number of frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())

    @staticmethod
    def _Mapper(transaction, candidateItemsets):
        """
        Map each candidate itemset of candidateItemsets to (itemset,1) if a candidate itemset is in transaction
        :param transaction: a transaction of database
        :type transaction: set
        :param candidateItemsets: candidate item sets
        :type candidateItemsets: list
        :return:set
        """

        candidates = set()
        if not isinstance(transaction, (set, frozenset)):
            transaction = set(transaction)
        contains = transaction.issuperset  # stops at the first missing item, and builds no set per candidate
        for itemset in candidateItemsets:
            if contains(itemset):
                candidates.add((itemset, 1))
        return candidates

    @staticmethod
    def _genCandidateItemsets(frequentPatterns, length):
        """
        Generate candidate itemsets from frequentPatterns
        :param frequentPatterns: set of all frequent patterns to generate candidate patterns of each of size is length
        :type frequentPatterns: list
        :param length: size of each candidate patterns to be generated
        :type length: int
        :return: list of candidate patterns
        :rtype: list
        """
        # the patterns as tuples of their items in ascending order, in lexicographic order, so that the patterns
        # with a common prefix of length - 2 items are consecutive
        level = sorted({tuple(sorted(p)) for p in frequentPatterns if len(p) == length - 1})
        frequent = set(level)
        candidates = []
        start, n = 0, len(level)
        while start < n:
            prefix = level[start][:-1]
            end = start + 1
            while end < n and level[end][:-1] == prefix:
                end += 1
            # Apriori join: two patterns with the common prefix give the candidate prefix + (a, b), a < b
            for i in range(start, end - 1):
                head = level[i]
                for j in range(i + 1, end):
                    item = head + (level[j][-1],)
                    # Apriori pruning: a candidate with an infrequent subset of length - 1 cannot be frequent; the
                    # two subsets that were joined are frequent, so only the others are looked up
                    if all(item[:m] + item[m + 1:] in frequent for m in range(length - 2)):
                        candidates.append(item)
            start = end
        return candidates

    def _genFrequentItems(self, database):
        """
        Get frequent items which length is 1
        :param database: database to get frequent items
        :return: frequent items which length is 1
        :rtype: dict
        """
        frequentItems = dict(database.flatMap(lambda x: [(item, 1) for item in x])
                             .reduceByKey(lambda x, y: x + y)
                             .filter(lambda c: c[1] >= self._minSup)
                             .collect())
        self._recordCandidates((item,) for item in database.flatMap(lambda row: row).distinct().collect())
        return frequentItems

    def _getAllFrequentPatterns(self, database, frequentItems):
        """
        Get all frequent patterns and save them to self.oFile
        :param database: database
        :type : RDD
        :param frequentItems: dict
        :type frequentItems: dict
        """

        # Get candidate patterns that length is 2
        candidates = [tuple(sorted(pair)) for pair in _ab._c(frequentItems.keys(), 2)]
        length = 3
        while len(candidates) != 0:
            # if each itemset of candidates is in each transaction, then create (itemset,1)
            self._recordCandidates(candidates)
            mappedDatabase = database.flatMap(lambda transaction: self._Mapper(transaction, candidates))

            # aggregate the values by key by reduceByKey() method
            frequentPatterns = dict(
                mappedDatabase.reduceByKey(lambda x, y: x + y).filter(lambda c: c[1] >= self._minSup).collect())
            self._finalPatterns.update(frequentPatterns)
            candidates = self._genCandidateItemsets(list(frequentPatterns.keys()), length)
            length += 1

    def _convert(self, value):
        """
        To convert the user specified minSup value
        :param value: user specified minSup value
        :type value: int or float or str
        :return: converted type
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._lno * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._lno * value)
            else:
                value = int(value)
        return value

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self):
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

        # setting SparkConf and SparkContext to process in parallel
        # The database may be a local file or a file of HDFS or of an object store (s3a://, abfss://, gs://, ...);
        # see PAMI/_sparkStorage.py. The master is local[*] unless one is configured (spark-submit).
        self._iFile = _storage.normalize(self._iFile)
        sc, createdContext = _storage.sparkContext("parallelApriori", None, [self._iFile])
        # sc.addFile("file:///home/hadoopuser/Spark_code/abstract.py")

        # read database from iFile
        # the closures of this run pickle self: the patterns of an earlier run must not be part of it
        self._finalPatterns = {}
        sep = self._sep
        # items are kept as strings (as by the other miners), so that items that are not integers can be mined
        if isinstance(self._iFile, _ab._pd.DataFrame):
            _dbIO.checkColumns(self._iFile, 'parallelApriori', 'transactional')
            # a column Transactions of lists of items, or of strings of items separated by sep
            rows = self._iFile['Transactions'].tolist() if 'Transactions' in self._iFile.columns else []
            rows = [{str(y) for y in (x if isinstance(x, (list, tuple, set, frozenset)) else str(x).split(sep))
                     if str(y).strip()} for x in rows]
            database = sc.parallelize(rows, max(1, int(self._numPartitions)))
        else:
            database = sc.textFile(self._iFile, self._numPartitions).map(
                lambda x: {y for y in x.rstrip().split(sep) if y})
        self._lno = database.count()
        # Calculating minSup as a percentage, from the value given by the user (a second run must not convert the
        # converted value again)
        self._minSup = self._convert(self._minSupInput)

        oneFrequentItems = self._genFrequentItems(database)
        self._finalPatterns = oneFrequentItems
        self._getAllFrequentPatterns(database, oneFrequentItems)

        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Frequent patterns were generated successfully using Parallel Apriori algorithm")
        if createdContext:
            sc.stop()


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 5 or len(_ab._sys.argv) == 6:
        if len(_ab._sys.argv) == 6:
            _ap = parallelApriori(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4], _ab._sys.argv[5])
        if len(_ab._sys.argv) == 5:
            _ap = parallelApriori(_ab._sys.argv[1], _ab._sys.argv[3], _ab._sys.argv[4])
        _ap.mine()
        _finalPatterns = _ap.getPatterns()
        print("Total number of Frequent Patterns:", len(_finalPatterns))
        _ap.save(_ab._sys.argv[2])
        _memUSS = _ap.getMemoryUSS()
        print("Total Memory in USS:", _memUSS)
        _memRSS = _ap.getMemoryRSS()
        print("Total Memory in RSS", _memRSS)
        _run = _ap.getRuntime()
        print("Total ExecutionTime in seconds:", _run)
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.pyspark.parallelApriori inputFile outputFile minSup numWorkers [sep]")
        _ab._sys.exit(1)

