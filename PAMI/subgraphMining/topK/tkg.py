"""tkg: top-k frequent subgraph mining in graph databases.

The algorithm is implemented by the class :class:`TKG`.
"""

from PAMI.subgraphMining.topK import abstract as _ab
from PAMI.subgraphMining.basic import abstract as _basic


from PAMI._parameterNames import deprecatedAttributes as _deprecatedAttributes, renamedParameters as _renamedParameters
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


@_deprecatedAttributes(candidates='_candidates', current_label='_currentLabel',
                       edgeRemovedByLabel='_edgeRemovedByLabel', edge_label_mapping='_edgeLabelMapping',
                       eliminatedWithMaxSize='_eliminatedWithMaxSize', emptyGraphsRemoved='_emptyGraphsRemoved',
                       frequentVertexLabels='_frequentVertexLabels', graphCount='_graphCount', iFile='_iFile',
                       infrequentVertexPairsRemovedCount='_infrequentVertexPairsRemovedCount',
                       infrequentVerticesRemovedCount='_infrequentVerticesRemovedCount', k='_k',
                       kSubgraphs='_kSubgraphs', label_mapping='_labelMapping', maxNumberOfEdges='_maxNumberOfEdges',
                       minSup='_minSup', outputGraphIds='_outputGraphIds',
                       outputSingleVertices='_outputSingleVertices', patternCount='_patternCount',
                       pruneByEdgeCount='_pruneByEdgeCount', reverse_edge_label_mapping='_reverseEdgeLabelMapping',
                       reverse_label_mapping='_reverseLabelMapping', runtime='_runtime',
                       skipStrategyCount='_skipStrategyCount', threadCount='_threadCount')
class TKG(_ab._TKG):
    r"""Top-k frequent subgraph mining in graph databases with the TKG algorithm.

    TKG [1]_ discovers the k subgraphs with the highest support in a database of labelled graphs, so that no
    minimum support has to be chosen. It runs the gSpan search with an internal minimum support that starts
    at 1 and is raised to the support of the k-th best subgraph found so far, and it explores the most
    promising candidates first (dynamic search), which raises the threshold early and prunes the search.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input graph database: the name of a text file. In the text file every graph starts with a line ``t # <graph
        id>``, followed by one line ``v <vertex id> <label>`` per vertex and one line ``e <vertex id> <vertex id>
        <label>`` per undirected edge; the fields are separated by single spaces. Vertex and edge labels that are not
        digits are mapped to integers that no other label uses, and back in :meth:`save` and :meth:`getKSubgraphs`.
    k : int
        Number k of subgraphs to report.
    maxNumberOfEdges : int or float, default=inf
        Maximum number of edges of a reported subgraph: the search does not extend a subgraph with
        maxNumberOfEdges edges (see How it works). It is at least 1, and inf, the default, sets no limit; the
        constructor rejects 0 and a negative value with :class:`PAMI.InvalidThresholdError`.
    outputSingleVertices : bool, default=True
        If True, frequent single vertices are reported as subgraphs.
    outputGraphIds : bool, default=False
        If True, :meth:`save` writes, after every subgraph, a line ``x <graph id> ...`` with the graphs that contain
        it.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.
    keepCandidates : bool or None, default=None
        True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them,
        and False does not keep them; None, the default, takes the default of the class, which is
        False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    ELIMINATE_INFREQUENT_VERTICES, ELIMINATE_INFREQUENT_VERTEX_PAIRS, ELIMINATE_INFREQUENT_EDGE_LABELS, EDGE_COUNT_PRUNING, DYNAMIC_SEARCH, THREADED_DYNAMIC_SEARCH : bool
        Class attributes that switch the pruning techniques, the dynamic search and its thread on or off. All are on
        by default except the thread, which would outlive a time limit and has no advantage.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("TKG", ...)``, which raises
       :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named ``min...``
       or ``max...`` that is 0, negative, not a number or a ratio above 1 (:class:`PAMI.InvalidThresholdError`);
       every other threshold, such as ``k`` or ``numRegions``, and any other value outside these constraints can
       make the result empty or wrong without an error, or, as a negative ``k`` does, make ``mine()`` run until its
       timeout. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing local file (a str or os.PathLike), in the format described under
         Parameters; a URL or a pandas DataFrame is not accepted.
       - ``k``: an int of at least 1 (the number of patterns to find).
       - ``maxNumberOfEdges``: an int of at least 1, or inf (edges; inf, the default, sets no limit).
       - ``outputSingleVertices``: True or False.
       - ``outputGraphIds``: True or False.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
       DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    GSpan : All frequent subgraphs at a minimum support.

    Notes
    -----
    A graph database :math:`GDB` is a list of labelled undirected graphs. A graph :math:`S` is a subgraph of
    :math:`G` if there is an injective mapping of the vertices of :math:`S` to vertices of :math:`G` that preserves the
    vertex labels, the edges and the edge labels (a subgraph isomorphism). The support of :math:`S`, :math:`sup(S)`, is
    the number of graphs of :math:`GDB` that contain :math:`S`. The top-k frequent subgraphs are k subgraphs such that no other subgraph has a higher support.

    The running example of the graph miners has three graphs: graph 0 is the path 1 -(1)- 2 -(2)- 3, graph 1 the edge
    1 -(1)- 2, and graph 2 the vertex 1 joined to 2 by an edge with label 1 and to 3 by an edge with label 2 (vertex
    labels outside, edge labels in parentheses). The vertices 1 and 2 and the edge 1 -(1)- 2 occur in all three graphs,
    and the vertex 3 in two of them.

    How it works
    ------------
    TKG runs the gSpan search with an internal minimum support, minSup, that starts at 1 and rises during the search,
    and it replaces the depth-first order of gSpan by a best-first order over a queue of candidates. The algorithm has
    the following steps.

    1. *Reading the graphs.* The graphs are read into adjacency lists, the labels are encoded as integers, and minSup is
       set to 1; the queues ``_kSubgraphs`` (the k best subgraphs, smallest support first) and ``_candidates`` (the
       subgraphs to extend, largest support first) are emptied.
    2. *Single vertices.* The support of every vertex label is the number of graphs that contain it with an edge. A
       label whose support reaches minSup is inserted into ``_kSubgraphs``; whenever ``_kSubgraphs`` holds more than k
       subgraphs, the one with the lowest support is removed and minSup is raised to its support. The vertices of the
       labels below minSup are removed from the graphs.
    3. *Label pruning.* As in gSpan, the edges whose pair of vertex labels or edge label is contained in fewer than
       minSup graphs are removed; since minSup is still small at this point, this step removes little.
    4. *Dynamic search.* The rightmost path extensions of the empty code are computed with their graph ids. Every
       extension is a candidate; one whose support reaches the current minSup and whose code is canonical is
       inserted into ``_kSubgraphs`` (which may raise minSup) and into ``_candidates``, instead of being extended at
       once. The search then removes the subgraph with the
       highest support from ``_candidates`` and computes its extensions in the same way, so that the subgraphs most
       likely to belong to the top k are extended first and minSup rises early. Graphs with no more edges than a code
       are skipped, and a code with maxNumberOfEdges edges is not extended, so that no reported subgraph has more
       than maxNumberOfEdges edges.
    5. *Termination.* The search stops when ``_candidates`` is empty; a subgraph whose support has fallen below the
       current minSup is not extended. :meth:`getSubgraphsList` returns the content of ``_kSubgraphs``
       sorted by decreasing support, and :meth:`getMinSupport` returns the final minSup.

    *Pruning.* An extension whose support is below the current minSup is discarded, since the support of a code is
    anti-monotone, :math:`sup(c') \leq sup(c)` for every code :math:`c'` that extends :math:`c`, and since minSup never
    exceeds the support of the k-th best subgraph found so far: a subgraph with a lower support cannot be among the
    top k. A non-canonical code is discarded, because its subgraph is reached from its minimum DFS code.

    *Invariant.* ``_kSubgraphs`` holds at most k frequent canonical subgraphs, and every subgraph removed from it, or
    pruned, has a support not above minSup and at most the support of every subgraph that remains in it; ties at the
    k-th support are broken by the order of discovery.

    *Running example* (the database of the Examples, k = 3). The vertex labels 1, 2 and 3 are inserted with the
    supports 3, 3 and 2, so that minSup stays 1 and no edge is removed. The extensions of the empty code are
    1 -(1)- 2 (graphs {0, 1, 2}), 2 -(2)- 3 (graph 0) and 1 -(2)- 3 (graph 2). The insertion of 1 -(1)- 2 makes
    ``_kSubgraphs`` hold four subgraphs, so the vertex 3 is removed and minSup rises to 2, whereupon the two edges with
    label 2 fail. The extension of 1 -(1)- 2, in graphs 0 and 2 only, yields two two-edge codes with support 1, which
    fail as well. Hence :meth:`getNumberOfCandidates` returns 8, the result is the vertices 1 and 2 and the edge
    1 -(1)- 2, each with support 3, and :meth:`getMinSupport` returns 2.

    References
    ----------
    .. [1] P. Fournier-Viger, C. Cheng, J. C.-W. Lin, U. Yun and R. U. Kiran, "TKG: efficient mining of top-K frequent subgraphs," in
       *Proc. BDA*, LNCS 11932, 2019, pp. 209-226. https://doi.org/10.1007/978-3-030-37188-3_13

    Examples
    --------
    >>> _ = open("graphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 1 2 2\n"
    ...     "t # 1\nv 0 1\nv 1 2\ne 0 1 1\n"
    ...     "t # 2\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 0 2 2\n")
    >>> from PAMI.subgraphMining.topK.tkg import TKG
    >>> miner = TKG("graphs.txt", k=3)
    >>> miner.mine()
    >>> sorted((subgraph.support, str(subgraph.dfsCode)) for subgraph in miner.getSubgraphsList())
    [(3, 'DfsCode: <0,0,1,1,-1>'), (3, 'DfsCode: <0,0,2,2,-1>'), (3, 'DfsCode: <0,1,1,2,1>')]
    >>> miner.getMinSupport()
    2

    The three subgraphs with support 3 are the vertices 1 and 2 and the edge 1 -(1)- 2 (an extended edge of a DFS code
    is written ``<v1,v2,label1,label2,edge label>``, with edge label -1 for a single vertex).
    :meth:`getKSubgraphs` returns them as text:

    >>> print(miner.getKSubgraphs())
    t # 0 * 3
    v 0 1
    <BLANKLINE>
    t # 1 * 3
    v 0 2
    <BLANKLINE>
    t # 2 * 3
    v 0 1
    v 1 2
    e 0 1 1
    >>> miner.save("topKSubgraphs.txt")  # doctest: +SKIP
    """
    _resultsTitle = 'Total number of Frequent Subgraphs'
    ELIMINATE_INFREQUENT_VERTICES = True
    ELIMINATE_INFREQUENT_VERTEX_PAIRS = True
    ELIMINATE_INFREQUENT_EDGE_LABELS = True
    EDGE_COUNT_PRUNING = True
    DYNAMIC_SEARCH = True
    THREADED_DYNAMIC_SEARCH = False

    def __init__(self, iFile, k, maxNumberOfEdges=float('inf'), outputSingleVertices=True, outputGraphIds=False):
        self._memoryRSS = None
        self._memoryUSS = None
        self._runtime = None
        self._minSup = None
        self._candidates = None
        self._kSubgraphs = None
        self._iFile = iFile
        self._k = k
        self._outputGraphIds = outputGraphIds
        self._outputSingleVertices = outputSingleVertices
        self._maxNumberOfEdges = maxNumberOfEdges
        self._graphCount = 0
        self._patternCount = 0
        self._frequentVertexLabels = []
        self._infrequentVerticesRemovedCount = 0
        self._infrequentVertexPairsRemovedCount = 0
        self._skipStrategyCount = 0
        self._threadCount = 1
        self._edgeRemovedByLabel = 0
        self._eliminatedWithMaxSize = 0
        self._emptyGraphsRemoved = 0
        self._pruneByEdgeCount = 0
        self._labelMapping = {}
        self._reverseLabelMapping = {}
        self._edgeLabelMapping = {}
        self._reverseEdgeLabelMapping = {}
        self._currentLabel = 0

    def mine(self):
        """Mine the complete set of top-k frequent subgraphs from the input database.

        The results replace those of any earlier call and are read with :meth:`getKSubgraphs`,
        :meth:`getSubgraphsList` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        if self._maxNumberOfEdges < 0:
            return

        self._kSubgraphs = _ab.PriorityQueue()
        self._candidates = _ab.PriorityQueue()
        
        self._runtime = 0

        t1 = _ab.time.time()
        graphDb = self.readGraphs(self._iFile)
        self._minSup = 1

        self.gSpan(graphDb, self._outputSingleVertices)

        t2 = _ab.time.time()
        self._runtime = t2 - t1
        self._patternCount = self.getQueueSize(self._kSubgraphs)

        process = _ab._psutil.Process(_ab._os.getpid())

        self._memoryUSS = float()

        self._memoryRSS = float()

        self._memoryUSS = process.memory_full_info().uss

        self._memoryRSS = process.memory_info().rss



    def readGraphs(self, path):
        """
        Reads graph data from a file and constructs a list of graphs with vertices and edges.
        Vertex and edge labels that are not digits are mapped to integers that no other label uses.
        """
        graphs, self._labelMapping, self._edgeLabelMapping = _basic._readGraphLines(path)
        self._reverseLabelMapping = {v: k for k, v in self._labelMapping.items()}
        self._reverseEdgeLabelMapping = {v: k for k, v in self._edgeLabelMapping.items()}
        graphDatabase, self._graphIds = [], []
        for gId, vertices, edges in graphs:
            vMap = {vId: _ab.Vertex(vId, vLabel) for vId, vLabel in vertices}
            for v1, v2, eLabel in edges:
                edge = _ab.Edge(v1, v2, eLabel)
                vMap[v1].addEdge(edge)
                vMap[v2].addEdge(edge)
            if vMap:
                graphDatabase.append(_ab.Graph(len(graphDatabase), vMap))
                self._graphIds.append(gId)

        self._graphCount = len(graphDatabase)
        return graphDatabase


    def _getLabel(self, label_char):
        """
        Maps a character vertex label to a unique integer.
        If the label is already mapped, returns the existing integer.
        Otherwise, assigns a new integer to the label.
        """
        if label_char not in self._labelMapping:
            self._labelMapping[label_char] = self._currentLabel
            self._reverseLabelMapping[self._currentLabel] = label_char
            self._currentLabel += 1
        return self._labelMapping[label_char]

    get_label = _deprecatedMethod('_getLabel', 'get_label')

    @_renamedParameters('oFile')
    def save(self, outFile):
        """Write the top-k frequent subgraphs to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        """
        with open(outFile, 'w', encoding='utf-8') as bw:
            # one blank line after every subgraph
            bw.write("".join(block + "\n\n" for block in self._subgraphBlocks()))

    def _subgraphLines(self, subgraph):
        """Lines of one subgraph: its vertices and edges with the labels of the input file, and the ids of the
        graphs that contain it if ``outputGraphIds`` is set."""
        lines = []
        dfsCode = subgraph.dfsCode
        vertexLabel = self._reverseLabelMapping
        edgeLabel = self._reverseEdgeLabelMapping
        if len(dfsCode.eeList) == 1:
            ee = dfsCode.eeList[0]
            lines.append(f"v 0 {vertexLabel.get(ee.vLabel1, ee.vLabel1)}")
            if ee.edgeLabel != -1:
                lines.append(f"v 1 {vertexLabel.get(ee.vLabel2, ee.vLabel2)}")
                lines.append(f"e 0 1 {edgeLabel.get(ee.edgeLabel, ee.edgeLabel)}")
        else:
            for j, vLabel in enumerate(dfsCode.getAllVLabels()):
                lines.append(f"v {j} {vertexLabel.get(vLabel, vLabel)}")
            for ee in dfsCode.eeList:
                lines.append(f"e {ee.v1} {ee.v2} {edgeLabel.get(ee.edgeLabel, ee.edgeLabel)}")
        if self._outputGraphIds and subgraph.setOfGraphsIds:
            lines.append("x " + " ".join(str(self._graphIds[i]) for i in subgraph.setOfGraphsIds))
        return lines

    def _subgraphBlocks(self):
        """Text of every top-k subgraph, in decreasing order of support, with the labels of the input file."""
        if self._kSubgraphs is None:      # before mine()
            return []
        return ["\n".join([f"t # {i} * {subgraph.support}"] + self._subgraphLines(subgraph))
                for i, subgraph in enumerate(self.getSubgraphsList())]

    def savePattern(self, subgraph):
        # previousMinSup = self._minSup

        """Insert a subgraph into the top-k queue and raise the internal minimum support if the queue holds more than k subgraphs."""
        self._kSubgraphs.put(subgraph)
        if self._kSubgraphs.qsize() > self._k:
            while self._kSubgraphs.qsize() > self._k:
                lower = self._kSubgraphs.get()

                if lower.support > self._minSup:
                    self._minSup = lower.support


    def getQueueSize(self, queue):
        """Return the number of elements of a priority queue without emptying it."""
        size = 0
        tempQueue = _ab.PriorityQueue()
        
        while not queue.empty():
            item = queue.get()
            tempQueue.put(item)
            size += 1
        
        while not tempQueue.empty():
            queue.put(tempQueue.get())
        
        return size

    def subgraphIsomorphisms(self, c, g):
        """Return the isomorphisms (vertex mappings) of a DFS code into a graph."""
        isoms = []
        startLabel = c.getEeList()[0].vLabel1
        for vId in g.findAllWithLabel(startLabel):
            isoms.append({0: vId})
        
        for ee in c.getEeList():
            isoms = self._extendIsomorphisms(isoms, ee, g)
            if not isoms:
                break
        return isoms



    def rightMostPathExtensionsFromSingle(self, c, g, isoms=None):
        """Return the rightmost path extensions of a DFS code in one graph."""
        gid = g.getId()
        extensions = {}
    
        if c.isEmpty():
            for vertex in g.vertices:
                for e in vertex.getEdgeList():
                    v1Label = g.getVLabel(e.v1)
                    v2Label = g.getVLabel(e.v2)
                    if v1Label < v2Label:
                        ee1 = _ab.ExtendedEdge(0, 1, v1Label, v2Label, e.getEdgeLabel())
                    else:
                        ee1 = _ab.ExtendedEdge(0, 1, v2Label, v1Label, e.getEdgeLabel())
                    extensions.setdefault(ee1, set()).add(gid)
        else:
            rightMost = c.getRightMost()
            isoms = self.subgraphIsomorphisms(c, g) if isoms is None else isoms
            for iso in isoms:
                invertedIsom = {v: k for k, v in iso.items()}
                mappedRm = iso[rightMost]
                mappedRmLabel = g.getVLabel(mappedRm)
                for x in g.getAllNeighbors(mappedRm):
                    invertedX = invertedIsom.get(x.getId())
                    if invertedX is not None and c.onRightMostPath(invertedX) and not c.containEdge(rightMost, invertedX):
                        ee = _ab.ExtendedEdge(rightMost, invertedX, mappedRmLabel, x.getLabel(), g.getEdgeLabel(mappedRm, x.getId()))
                        extensions.setdefault(ee, set()).add(gid)
                mappedVertices = set(iso.values())
                for v in c.getRightMostPath():
                    mappedV = iso[v]
                    mappedVLabel = g.getVLabel(mappedV)
                    for x in g.getAllNeighbors(mappedV):
                        if x.getId() not in mappedVertices:
                            ee = _ab.ExtendedEdge(v, rightMost + 1, mappedVLabel, x.getLabel(), g.getEdgeLabel(mappedV, x.getId()))
                            extensions.setdefault(ee, set()).add(gid)
        return extensions

    def rightMostPathExtensions(self, c, graphDB, graphIds):
        """Return the rightmost path extensions of a DFS code in the given graphs, with the ids of the graphs that contain each extension."""
        extensions = {}
    
        if c.isEmpty():
            for graphId in graphIds:
                g = graphDB[graphId]
                if self.EDGE_COUNT_PRUNING and c.size >= g.getEdgeCount():
                    self._pruneByEdgeCount += 1
                    continue
                for vertex in g.vertices:
                    for e in vertex.getEdgeList():
                        v1Label = g.getVLabel(e.v1)
                        v2Label = g.getVLabel(e.v2)
                        if v1Label < v2Label:
                            ee1 = _ab.ExtendedEdge(0, 1, v1Label, v2Label, e.getEdgeLabel())
                        else:
                            ee1 = _ab.ExtendedEdge(0, 1, v2Label, v1Label, e.getEdgeLabel())
                        extensions.setdefault(ee1, set()).add(graphId)
        else:
            rightMost = c.getRightMost()
            for graphId in graphIds:
                g = graphDB[graphId]
                if self.EDGE_COUNT_PRUNING and c.size >= g.getEdgeCount():
                    self._pruneByEdgeCount += 1
                    continue
                isoms = self.subgraphIsomorphisms(c, g)
                for isom in isoms:
                    invertedIsom = {v: k for k, v in isom.items()}
                    mappedRm = isom[rightMost]
                    mappedRmLabel = g.getVLabel(mappedRm)
                    for x in g.getAllNeighbors(mappedRm):
                        invertedX = invertedIsom.get(x.getId())
                        if invertedX is not None and c.onRightMostPath(invertedX) and not c.containEdge(rightMost, invertedX):
                            ee = _ab.ExtendedEdge(rightMost, invertedX, mappedRmLabel, x.getLabel(), g.getEdgeLabel(mappedRm, x.getId()))
                            extensions.setdefault(ee, set()).add(g.getId())
                    mappedVertices = set(isom.values())
                    for v in c.getRightMostPath():
                        mappedV = isom[v]
                        mappedVLabel = g.getVLabel(mappedV)
                        for x in g.getAllNeighbors(mappedV):
                            if x.getId() not in mappedVertices:
                                ee = _ab.ExtendedEdge(v, rightMost + 1, mappedVLabel, x.getLabel(), g.getEdgeLabel(mappedV, x.getId()))
                                extensions.setdefault(ee, set()).add(g.getId())
        return extensions



    def gSpan(self, graphDB, outputFrequentVertices):
        """Run the search on a graph database: frequent vertices, label pruning, then the DFS-code growth."""
        if outputFrequentVertices or self.ELIMINATE_INFREQUENT_VERTICES:
            self.findAllOnlyOneVertex(graphDB, outputFrequentVertices)
        
        for g in graphDB:
            g.precalculateVertexList()
    
        if self.ELIMINATE_INFREQUENT_VERTEX_PAIRS or self.ELIMINATE_INFREQUENT_EDGE_LABELS:
            self.removeInfrequentVertexPairs(graphDB)
    
        graphIds = set()
        for i, g in enumerate(graphDB):
            if g.vertices and len(g.vertices) != 0:
                if self._infrequentVerticesRemovedCount > 0:
                    g.precalculateVertexList()
    
                graphIds.add(i)
                g.precalculateVertexNeighbors()
                g.precalculateLabelsToVertices()
            else:
                self._emptyGraphsRemoved += 1
    
        if not outputFrequentVertices or self._frequentVertexLabels:
            if self.DYNAMIC_SEARCH:
                self.gspanDynamicDFS(_ab.DfsCode(), graphDB, graphIds)
                
                if self.THREADED_DYNAMIC_SEARCH:
                    self.startThreads(graphDB, self._candidates, self._minSup)

                else:
                    while not self._candidates.empty():
                        _, candidate = self._candidates.get()
                        if len(candidate.setOfGraphsIds) < self._minSup:
                            continue
                        self.gspanDynamicDFS(candidate.dfsCode, graphDB, candidate.setOfGraphsIds)
            else:
                self.gspanDfs(_ab.DfsCode(), graphDB, graphIds)

    def startThreads(self, graphDB, candidates, minSup):
        """Start the threads that explore the candidate queue and wait for them."""
        threads = []
        for _ in range(self._threadCount):
            thread = _ab.DfsThread(graphDB, candidates, minSup, self)
            thread.start()
            threads.append(thread)
    
        for thread in threads:
            thread.join()

    def gspanDfs(self, c: _ab.DfsCode, graphDB, subgraphId):
        """Grow a DFS code depth-first by its frequent rightmost path extensions."""
        if c.size >= self._maxNumberOfEdges:
            return
        extensions = self.rightMostPathExtensions(c, graphDB, subgraphId)
        for extension, newGraphIds in extensions.items():
            self._recordCandidate(tuple((edge.v1, edge.v2, edge.vLabel1, edge.vLabel2, edge.edgeLabel)
                                    for edge in c.getEeList() + [extension]))
            sup = len(newGraphIds)
            if sup >= self._minSup:
                newC = c.copy()
                newC.add(extension)
    
                if self.isCanonical(newC):
                    self.savePattern(_ab.FrequentSubgraph(newC, newGraphIds, sup))
                    self.gspanDfs(newC, graphDB, newGraphIds)

    
    def gspanDynamicDFS(self, c, graphDB, graphIds):
        """Grow a DFS code by its extensions, registering them as candidates for the dynamic search."""
        if c.size >= self._maxNumberOfEdges:
            return

        extensions = self.rightMostPathExtensions(c, graphDB, graphIds)
        for extension, newGraphIds in extensions.items():
            self._recordCandidate(tuple((edge.v1, edge.v2, edge.vLabel1, edge.vLabel2, edge.edgeLabel)
                                    for edge in c.getEeList() + [extension]))
            support = len(newGraphIds)

            if support >= self._minSup:
                newC = c.copy()
                newC.add(extension)
                if self.isCanonical(newC):
                    subgraph = _ab.FrequentSubgraph(newC, newGraphIds, support)
                    self.savePattern(subgraph)
                    self.registerAsCandidate(subgraph)
    
    def registerAsCandidate(self, subgraph):
        """Put a subgraph into the queue of candidates of the dynamic search."""
        self._candidates.put((-subgraph.support, subgraph))

    
    @staticmethod
    def _extendIsomorphisms(isoms, ee, g):
        """The isomorphisms of a code extended by the edge ee, from those of the code."""
        v1, v2, v2Label, eLabel = ee.v1, ee.v2, ee.vLabel2, ee.edgeLabel
        extended = []
        for iso in isoms:
            mappedV1 = iso[v1]
            if v1 < v2:
                mapped = iso.values()
                for x, label, edgeLabel in g.adjacency.get(mappedV1, ()):
                    if label == v2Label and edgeLabel == eLabel and x not in mapped:
                        new = iso.copy()
                        new[v2] = x
                        extended.append(new)
            else:
                mappedV2 = iso[v2]
                if g.isNeighboring(mappedV1, mappedV2) and eLabel == g.getEdgeLabel(mappedV1, mappedV2):
                    extended.append(iso)
        return extended

    def isCanonical(self, c: _ab.DfsCode):
        """Return True if a DFS code is the minimum DFS code of its graph."""
        # the graph of the code is built once, and the isomorphisms of the growing code are extended by one edge
        g = _ab.Graph(-1, None, c)
        canC, isoms = _ab.DfsCode(), None
        for i in range(c.size):
            minEe = None
            for ee in self.rightMostPathExtensionsFromSingle(canC, g, isoms):
                if minEe is None or ee.smallerThan(minEe):
                    minEe = ee
            if minEe is not None and minEe.smallerThan(c.getAt(i)):
                return False
            if minEe is not None:
                canC.add(minEe)
                if i == 0:
                    isoms = [{0: v} for v in g.findAllWithLabel(minEe.vLabel1)]
                isoms = self._extendIsomorphisms(isoms, minEe, g)
        return True


    class Pair:
        def __init__(self, x, y):
            if x < y:
                self.x = x
                self.y = y
            else:
                self.x = y
                self.y = x

        def __eq__(self, other):
            if isinstance(other, TKG.Pair):
                return self.x == other.x and self.y == other.y
            return False

        def __hash__(self):
            return self.x + 100 * self.y


    def findAllOnlyOneVertex(self, graphDB, outputFrequentVertices):
        """Find the frequent single vertices and save them as subgraphs if requested."""
        self._frequentVertexLabels = []
        labelM = {} 
        for g in graphDB:
            for v in g.getNonPrecalculatedAllVertices():
                if v.getEdgeList():
                    vLabel = v.getLabel()
                    labelM.setdefault(vLabel, set()).add(g.getId())
        for label, tempSupG in labelM.items():                
            self._recordCandidate(((0, 0, label, label, -1),))
            sup = len(tempSupG)
            if sup >= self._minSup:
                self._frequentVertexLabels.append(label)
                if outputFrequentVertices:
                    tempD = _ab.DfsCode()
                    tempD.add(_ab.ExtendedEdge(0, 0, label, label, -1))
                    self.savePattern(_ab.FrequentSubgraph(tempD, tempSupG, sup))
            elif TKG.ELIMINATE_INFREQUENT_VERTICES:
                for graphId in tempSupG:
                    g = graphDB[graphId]
                    g.removeInfrequentLabel(label)
                    self._infrequentVerticesRemovedCount += 1

    def removeInfrequentVertexPairs(self, graphDB):

        """Remove the edges whose pair of vertex labels or edge label is infrequent."""
        alreadySeenPair = None
        matrix = None
        mapEdgeLabelToSupport = None
        alreadySeenEdgeLabel = None

        if TKG.ELIMINATE_INFREQUENT_EDGE_LABELS:
            matrix = _ab.SparseTriangularMatrix()
            alreadySeenPair = set()

        if TKG.ELIMINATE_INFREQUENT_EDGE_LABELS:
            mapEdgeLabelToSupport = {}
            alreadySeenEdgeLabel = set()

        for g in graphDB:
            vertices = g.getAllVertices()

            for v1 in vertices:
                labelV1 = v1.getLabel()

                for edge in v1.getEdgeList():
                    v2 = edge.another(v1.getId())
                    labelV2 = g.getVLabel(v2)

                    if TKG.ELIMINATE_INFREQUENT_EDGE_LABELS:
                        pair = self.Pair(labelV1, labelV2)
                        if pair not in alreadySeenPair:
                            matrix.incrementCount(labelV1, labelV2)
                            alreadySeenPair.add(pair)

                    if TKG.ELIMINATE_INFREQUENT_EDGE_LABELS:
                        edgeLabel = edge.getEdgeLabel()
                        if edgeLabel not in alreadySeenEdgeLabel:
                            alreadySeenEdgeLabel.add(edgeLabel)
                            edgeSupport = mapEdgeLabelToSupport.get(edgeLabel, 0)
                            mapEdgeLabelToSupport[edgeLabel] = edgeSupport + 1

            if TKG.ELIMINATE_INFREQUENT_VERTEX_PAIRS:
                alreadySeenPair.clear()
            if TKG.ELIMINATE_INFREQUENT_EDGE_LABELS:
                alreadySeenEdgeLabel.clear()

        if TKG.ELIMINATE_INFREQUENT_VERTEX_PAIRS:
            matrix.removeInfrequentEntriesFromMatrix(self._minSup)

        if TKG.ELIMINATE_INFREQUENT_VERTEX_PAIRS or TKG.ELIMINATE_INFREQUENT_EDGE_LABELS:
            for g in graphDB:
                vertices = g.getAllVertices()

                for v1 in vertices:
                    iterEdges = iter(v1.getEdgeList())
                    for edge in iterEdges:
                        v2 = edge.another(v1.getId())
                        labelV2 = g.getVLabel(v2)
                        count = matrix.getSupportForItems(v1.getLabel(), labelV2)

                        if TKG.ELIMINATE_INFREQUENT_VERTEX_PAIRS and count < self._minSup:
                            v1.removeEdge(edge)
                            self._infrequentVertexPairsRemovedCount += 1

                        elif TKG.ELIMINATE_INFREQUENT_EDGE_LABELS and \
                                mapEdgeLabelToSupport.get(edge.getEdgeLabel(), 0) < self._minSup:
                            v1.removeEdge(edge)
                            self._edgeRemovedByLabel += 1

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self._runtime
    
    def getMinSupport(self):
        """Return the internal minimum support reached by the last call of :meth:`mine`.

        Returns
        -------
        int
            The support at which the search stopped; it is at most the support of the k-th subgraph.
        """
        return self._minSup
    
    def getKSubgraphs(self):
        """ Return the formatted subgraphs as a single string with correct formatting and newlines. """
        return '\n\n'.join(self._subgraphBlocks())

    def getPatterns(self):
        """Return the top-k subgraphs found by the last call of :meth:`mine`, as the other miners of PAMI do.

        Returns
        -------
        dict
            One entry per subgraph, in decreasing order of support: the key is the tuple of its lines (the
            ``v <vertex> <label>`` and ``e <vertex> <vertex> <label>`` lines of :meth:`getKSubgraphs`, and the
            ``x`` line of graph ids if ``outputGraphIds`` is set) and the value its support (int).
        """
        if self._kSubgraphs is None:      # before mine()
            return {}
        return {tuple(self._subgraphLines(subgraph)): subgraph.support for subgraph in self.getSubgraphsList()}

    def getSubgraphsList(self):
        """Creates a copy of the queue's contents without emptying the original queue."""
        subgraphsList = list(self._kSubgraphs.queue) if self._kSubgraphs is not None else []
        subgraphsList.sort(key=lambda sg: sg.support, reverse=True)
        return subgraphsList



if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) == 4:
        _ap = TKG(_sys.argv[1], int(_sys.argv[3]))
        _ap.mine()
        print("Total number of top-k Subgraphs:", len(_ap.getSubgraphsList()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python tkg.py inputFile outputFile k")
        _sys.exit(1)
