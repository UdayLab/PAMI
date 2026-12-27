"""GTCP: coverage pattern mining in graph transactional databases.

The algorithm is implemented by the class :class:`GTCP`.
"""

from bitarray import bitarray
from PAMI.subgraphMining.basic import gspan as gsp
from PAMI.graphTransactionalCoveragePattern.basic import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class GTCP(CandidatePatternsMixin):
    r"""Coverage pattern mining in graph transactional databases with the GTCP algorithm.

    GTCP discovers graph transactional coverage patterns: sets of graphs of a graph database that together
    contain a large part of its frequent subgraphs while overlapping little. It first mines the frequent
    subgraphs with :class:`~PAMI.subgraphMining.basic.gspan.GSpan`, turns every graph into the bit set of the
    frequent subgraphs it contains, and then applies the level-wise search of coverage pattern mining [1]_ to
    the graphs, with the graphs as items and the subgraphs as transactions.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input graph database in the format of gSpan: ``t # <id>``, ``v <vertex id> <label>`` and ``e <vertex id>
        <vertex id> <label>`` lines. Labels need not be integers (see
        :class:`~PAMI.subgraphMining.basic.gspan.GSpan`). The frequent subgraphs are mined by :meth:`mine`.
    minSup : int, float or str
        Minimum support of the frequent subgraphs: an int is a number of graphs and a float a proportion of the
        graphs (see :class:`~PAMI.subgraphMining.basic.gspan.GSpan`); single vertices are not counted as subgraphs.
    minGTC : float
        Minimum graph transaction coverage (minGTC): the minimum proportion of the frequent subgraphs that a graph
        of a pattern must contain.
    minGTPC : float
        Minimum graph transactional pattern coverage (minGTPC): the minimum proportion of the frequent subgraphs
        that the graphs of a pattern contain together.
    maxOR : float, default=0.2
        Maximum overlap ratio (maxOR) of a pattern.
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
    iFile : str or os.PathLike
        Input graph database.
    minSup : int, float or str
        Minimum support of the frequent subgraphs, as given.
    minGTC, minGTPC, maxOR : float
        Thresholds of the coverage patterns, as given.
    numGraphs : int
        Number of graphs of the database, set by :meth:`mine`.
    Sf : list of dict
        The frequent subgraphs found by gSpan, each with its identifier ``FID`` and the ids ``GIDs`` of the graphs
        that contain it.
    Df : dict of int to bitarray
        For every graph id, the bit set of the frequent subgraphs that the graph contains.
    L : list of tuple
        The coverage patterns found by the last call of :meth:`mine`, as returned by :meth:`getPatterns`.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GTCP", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minSup``: an int of at least 1 (a count of graphs) or a float in (0, 1] (a proportion); a str is read as a
         number.
       - ``minGTC``: a number in (0, 1].
       - ``minGTPC``: a number in (0, 1].
       - ``maxOR``: a number in (0, 1].
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``minsup`` (use ``minSup``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    PAMI.subgraphMining.basic.gspan.GSpan : The frequent subgraph miner used by GTCP.

    Notes
    -----
    Let :math:`F` be the set of frequent subgraphs of the graph database and, for a graph :math:`g`, let
    :math:`F(g) \subseteq F` be the frequent subgraphs that :math:`g` contains. The graph transaction coverage of
    :math:`g` is :math:`GTC(g) = |F(g)| / |F|`. For a pattern :math:`P = \langle g_1, \ldots, g_n \rangle`, ordered by
    descending coverage, the coverage is :math:`GTPC(P) = |\bigcup_{g \in P} F(g)| / |F|` and the overlap ratio is
    :math:`OR(P) = |F(g_n) \cap \bigcup_{j < n} F(g_j)| / |F(g_n)|`. :math:`P` is a coverage pattern if
    :math:`GTC(g) \geq minGTC` for every :math:`g \in P`, :math:`GTPC(P) \geq minGTPC` and :math:`OR(P) \leq maxOR`.

    A pattern is a non-overlap pattern if its graphs satisfy minGTC and :math:`OR(P) \leq maxOR`. A candidate is a
    pattern whose coverage or overlap ratio the algorithm computes: every graph of the database and every join of
    two non-overlap patterns.

    A graph that contains no frequent subgraph has the coverage :math:`GTC(g) = 0`, and since minGTC must be greater
    than 0 (the constructor raises :class:`PAMI.InvalidThresholdError` for 0), such a graph takes part in no pattern.
    Its overlap ratio as the last graph of a pattern, :math:`0 / 0`, is nevertheless taken as 1 by the
    implementation, as for a graph whose frequent subgraphs are all covered by the earlier graphs.

    The reported patterns are those of CMine [1]_, which are not every pattern that satisfies the three conditions
    above. The graphs of minGTC are ranked by descending coverage, ties in the order of the input, and a pattern
    lists its graphs in this order. Then (i) a pattern whose coverage reaches minGTPC is reported and never
    extended, so that its supersets are not reported; (ii) only non-overlap patterns whose coverage is below minGTPC
    are joined, and two of them, of length :math:`k`, are joined only if they share their first :math:`k - 1` graphs,
    so that a pattern of length :math:`k + 1` is formed only if both of its sub-patterns without one of its last two
    graphs are such patterns; and (iii) a join with :math:`OR > maxOR` is discarded with all its extensions.

    :meth:`getPatterns` returns a list of ``(list of graph ids, coverage)`` pairs, not a dict, and the graph ids are
    the positions of the graphs in the input file (0 for the first). The module needs the ``bitarray`` package.

    How it works
    ------------
    GTCP reduces coverage pattern mining in a graph database to coverage pattern mining in a transactional database,
    in which the graphs are the items and the frequent subgraphs are the transactions, and then applies the
    level-wise search of CMine [1]_. The algorithm has the following steps.

    1. *Frequent subgraphs.* gSpan mines the frequent subgraphs of the database with minSup, without single vertices
       and with the ids of the graphs that contain each subgraph.
    2. *Bit sets of the graphs.* For every graph :math:`g`, a bit set of length :math:`|F|` records :math:`F(g)`, so
       that :math:`GTC(g)` is the number of its set bits divided by :math:`|F|`, the coverage of a pattern is the
       size of the OR of the bit sets of its graphs, and the overlap ratio is computed with one AND.
    3. *Patterns of one graph.* The graphs with :math:`GTC(g) \geq minGTC` are sorted in descending order of
       coverage. A graph whose coverage reaches minGTPC is reported as a pattern of one graph and is not extended;
       the other graphs form the non-overlap patterns of length 1.
    4. *Level-wise join.* Two non-overlap patterns of length :math:`k` that share their first :math:`k - 1` graphs
       are joined, the graph of smaller coverage being placed last. A join with :math:`OR \leq maxOR` is reported if
       its coverage reaches minGTPC and is kept as a non-overlap pattern of length :math:`k + 1` otherwise; a join
       with :math:`OR > maxOR` is discarded.
    5. *Termination.* The search stops when a level produces no non-overlap pattern, and :meth:`getPatterns` returns
       the reported patterns with their coverage.

    *Pruning.* Since the graphs of a pattern are ordered by descending coverage, the overlap ratio is measured on
    the last graph, the one of smallest coverage. Removing a graph other than the last one from a pattern shrinks
    the union of the earlier bit sets, so that the overlap ratio cannot increase: every sub-pattern that keeps the
    last graph of a non-overlap pattern is a non-overlap pattern (the sorted closure property of [1]_), which is why
    only non-overlap patterns are joined. A pattern that already reaches minGTPC is reported and not extended, as in
    CMine.

    *Invariant.* At level :math:`k`, every pattern kept for joining satisfies minGTC and maxOR, lists its graphs in
    descending order of coverage, and has a coverage below minGTPC.

    *Running example* (the database of the Examples, minSup = 0.3, minGTC = 0.4, minGTPC = 1.0, maxOR = 0.5). gSpan
    finds five frequent subgraphs, and the bit sets are 11010 for graph 0, 10000 for graph 1 and 10101 for graph 2.
    Graph 1, with the coverage 0.2, fails minGTC; graphs 0 and 2, with the coverage 0.6 each, are below minGTPC and
    form the non-overlap patterns of length 1. Their join [0, 2] has the AND 10000, so that its overlap ratio is
    1/3, and the OR 11111, so that its coverage is 1.0; it is reported, and since no non-overlap pattern is left,
    the search stops. The candidates are the three graphs and [0, 2], so :meth:`getNumberOfCandidates` returns 4.

    References
    ----------
    .. [1] P. G. Srinivas, P. K. Reddy, A. V. Trinath, S. Bhargav and R. U. Kiran, "Mining coverage patterns from transactional databases,"
       *Journal of Intelligent Information Systems*, vol. 45, pp. 423-439, 2015. https://doi.org/10.1007/s10844-014-0318-3

    Examples
    --------
    >>> _ = open("graphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 1 2 2\n"
    ...     "t # 1\nv 0 1\nv 1 2\ne 0 1 1\n"
    ...     "t # 2\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 0 2 2\n")
    >>> from PAMI.graphTransactionalCoveragePattern.basic.GTCP import GTCP
    >>> miner = GTCP("graphs.txt", minSup=0.3, minGTC=0.4, minGTPC=1.0, maxOR=0.5)
    >>> miner.mine()
    >>> miner.getPatterns()
    [([0, 2], 1.0)]

    At minSup = 0.3 the five frequent subgraphs (of one or two edges) are contained by graph 0 (three subgraphs, coverage
    0.6), graph 1 (one, 0.2) and graph 2 (three, 0.6); graphs 0 and 2 share one subgraph, so their overlap ratio is
    1/3 and together they cover all five subgraphs.

    >>> miner.getPatternsAsDataFrame()
      Patterns  Coverage
    0      0 2       1.0
    """
    @_renamedParameters('minsup')
    def __init__(self,iFile,minSup,minGTC,minGTPC,maxOR=0.2):
        """
            iFile : input file
            minSup : Minimum support 
            minGTC : Minimum Graph transaction coverage
            minGTPC : Minimum graph pattern coverage 
            maxOR : Maximum overlap ratio
            Sf : subgraphsBygraphID
            Df: Flat transactional Dataset
        """

        self.Nol = None
        self.Nol_1 = None
        self._endTime = None
        self._memoryUSS = None
        self._memoryRSS = None
        self._startTime = None
        self.Df=None
        self.Nol_1_temp = []
        self.Sf=[]
        self.L={}
        self.iFile=iFile
        self.maxOR=maxOR
        self.minGTC=minGTC 
        self.minGTPC=minGTPC
        self.minsup=minSup
        self.numGraphs=0

    def mine(self):
        """Mine the complete set of graph transactional coverage patterns from the input database.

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
        # the frequent subgraphs are mined first; the graph ids of GSpan are the positions of the graphs in the file
        gsp_obj = gsp.GSpan(self.iFile, self.minsup, outputSingleVertices=False, maxNumberOfEdges=float('inf'),
                            outputGraphIds=True)
        gsp_obj.mine()
        self.numGraphs = gsp_obj.graphCount
        self.Sf = gsp_obj.getSubgraphGraphMapping()
        self.getFIDBasedFlatTransactions()
        self.cMine()
    

    def getPatterns(self):
        """Return the coverage patterns found by the last call of :meth:`mine`.

        Returns
        -------
        list of tuple
            One ``(pattern, coverage)`` pair per pattern: the list of graph ids (int) of the pattern and its coverage
            (float).
        """
        return self.L

    def coverage(self,g):
        """Get coverage of a graph.

        Parameters
        ----------
        g
            Graph id.
        """
        return self.Df[g].count()/len(self.Sf) if self.Sf else 0.0

    Coverage = _deprecatedMethod('coverage', 'Coverage')


    def patternCoverage(self,pattern):
        """Get patternCoverage of a pattern.

        Parameters
        ----------
        pattern
            Pattern for which pattern coverage needs to be computed.
        """
        Csets=list(map(lambda x:self.Df[x] ,pattern))
        newset=bitarray(len(self.Sf))
        # bitarray(n) leaves the bits uninitialised in the versions before 3.0
        newset.setall(0)
        for coverage in Csets:
            newset=newset | coverage
        return newset

    def overlapRatio(self,pattern):
        """Get Overlap ratio of a pattern.

        Parameters
        ----------
        pattern
            Pattern for which overlap ratio needs to be computed.
        """

        lastitem=pattern[-1]
        lastbut=pattern[:-1]
        lastbutcoverage=self.patternCoverage(lastbut)
        lastcoverage=self.Df[lastitem]
        
        intersection=lastcoverage & lastbutcoverage
        cs= (lastcoverage | lastbutcoverage).count()/len(self.Sf) if self.Sf else 0.0
        if lastcoverage.count() == 0:
            # the last graph contains no frequent subgraph (possible only when minGTC is 0): it adds nothing to the
            # coverage, so that it counts as wholly overlapping, like a graph whose subgraphs are all covered
            return 1.0, cs
        return intersection.count() / lastcoverage.count(), cs

    OverlapRatio = _deprecatedMethod('overlapRatio', 'OverlapRatio')


    def getFIDBasedFlatTransactions(self):
        """
            Convert into FID based transactions
        """
        self.Df={}
        for i in range(self.numGraphs):
            bitset = bitarray(len(self.Sf))
            bitset.setall(0)
            self.Df.update({i:bitset})

        for fragment in self.Sf:
            for GID in fragment["GIDs"]:
                self.Df[GID][fragment["FID"]]=1

    GetFIDBasedFlatTransactions = _deprecatedMethod('getFIDBasedFlatTransactions', 'GetFIDBasedFlatTransactions')

    def getallFreq1(self):
        """
            Get all the Patterns of size 1

        """
        freq=[(graph,self.coverage(graph)) for graph in self.Df if self.coverage(graph)>=self.minGTC]

        sorted_list = sorted(freq, key=lambda x: x[1], reverse=True)
        final_list=list(map(lambda x: [x[0]],sorted_list))
        return final_list

    def join(self,l1,l2):
        """Join two patterns.

        Parameters
        ----------
        l1
            Pattern 1.
        l2
            Pattern 2.
        """
        #patterns=[]
        #Nol=[]
        #temp_l=[]
        #newpattern=[]
        for i in range(len(l1)):
            for j in range(i+1,len(l2)):
                if l1[i][:-1]==l2[j][:-1]:
                    if self.coverage(l1[i][-1])>=self.coverage(l2[j][-1]):
                        newpattern= l1[i]+[l2[j][-1]]
                    else:
                        newpattern=l2[j]+[l1[i][-1]]
                    
                    self._recordCandidate(newpattern)
                    ov,cs=self.overlapRatio(newpattern)
                    
                    if ov<=self.maxOR:
                        if cs>=self.minGTPC:
                            self.L.append((newpattern,cs))
                        else:
                            self.Nol.append(newpattern)
                else:
                    break
        # return (Nol,temp_l)    
    

    def getPatternsAsDataFrame(self):
        """Return the graph transactional coverage patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the graph ids of the pattern joined by a space) and ``Coverage``:

            * ``Coverage`` (float) -- coverage (GTPC) of the pattern
        """
        data = [[" ".join(str(graph) for graph in pattern), coverage] for pattern, coverage in self.L]
        return _ab._pd.DataFrame(data, columns=['Patterns', 'Coverage'])

    def save(self, outFile, fileFormat="csv"):
        """Write the graph transactional coverage patterns to a file.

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
        with open(outFile, 'w') as writer:
            for pattern, coverage in self.L:
                writer.write("%s:%s\n" % ("\t".join(str(graph) for graph in pattern), coverage))

    def writePatterns(self):
        """Write the patterns to ``<input file name>_results.txt``, one ``[graph ids], Coverage : value`` line each.

        The file is written next to the input file, whose name is used without its extension. :meth:`mine` never calls
        this method; :meth:`save` writes to a file of any name.
        """
        outf=_ab._ospath.splitext(_ab._os.fspath(self.iFile))[0]+"_results.txt"
        f=open(outf,"w+")
        for i in self.L:
            f.write(str(i[0])+", Coverage : "+str(i[1]))
            f.write("\n")
        
        f.close()
    
    def cMine(self):
        """
        Cmine Algorithm for mining coverage patterns
        """

        self._recordCandidates((graph,) for graph in self.Df)
        self.Nol_1=self.getallFreq1()
        l=1
        self.L=[]
        self.Nol_1_temp=[]

        for g in self.Nol_1:
            if self.coverage(g[0])>=self.minGTPC:
                self.L.append((g,self.coverage(g[0])))
            else:
                self.Nol_1_temp.append(g)
        l+=1
        self.Nol_1=self.Nol_1_temp
        self.Nol=[]


        while len(self.Nol_1)>0:
            self.Nol=[]
            # print(len(self.Nol_1))
            self.join(self.Nol_1,self.Nol_1)
            self.Nol_1=self.Nol
            l+=1

        process = _ab._psutil.Process(_ab._os.getpid())
        self._endTime = _ab._time.time()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    Cmine = _deprecatedMethod('cMine', 'Cmine')
    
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
        return self._endTime-self._startTime


