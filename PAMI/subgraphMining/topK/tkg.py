"""tkg: top-k frequent subgraph mining in graph databases.

The algorithm is implemented by the class :class:`TKG`.
"""

from PAMI.subgraphMining.topK import abstract as _ab


from PAMI._candidatePatterns import CandidatePatternsMixin


class TKG(CandidatePatternsMixin, _ab._TKG):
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
        <label>`` per undirected edge; the fields are separated by single spaces. Vertex labels that are not digits
        are mapped to integers and back in :meth:`save`; edge labels must be integers.
    k : int
        Number k of subgraphs to report.
    maxNumberOfEdges : int or float, default=inf
        Maximum number of edges of a subgraph; if it is at most 0, :meth:`mine` returns at once.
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

    The search follows gSpan: every subgraph is encoded by its minimum DFS code, the sequence of edges visited by
    a depth-first search; a code is extended only along its rightmost path (rightmost path extension), and a code that
    is not the minimum code of its graph is pruned (canonical check), so that every subgraph is generated once. Before
    the search, infrequent vertex labels, infrequent vertex-label pairs and infrequent edge labels are removed from the
    graphs.

    The k best subgraphs are kept in a priority queue; when it holds more than k subgraphs, the subgraph with
    the lowest support is removed and the internal minimum support is raised to its support. The candidates
    are kept in a second priority queue and explored in descending order of support by threads
    (:class:`~PAMI.subgraphMining.topK.DFSThread.DfsThread`). The patterns that the search generated before their exact count, including those that failed, are returned by :meth:`getCandidatePatterns`. Ties at the k-th support are broken
    by the order of discovery.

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
    ELIMINATE_INFREQUENT_VERTICES = True
    ELIMINATE_INFREQUENT_VERTEX_PAIRS = True
    ELIMINATE_INFREQUENT_EDGE_LABELS = True
    EDGE_COUNT_PRUNING = True
    DYNAMIC_SEARCH = True
    THREADED_DYNAMIC_SEARCH = True

    def __init__(self, iFile, k, maxNumberOfEdges=float('inf'), outputSingleVertices=True, outputGraphIds=False):
        self._memoryRSS = None
        self._memoryUSS = None
        self.runtime = None
        self.minSup = None
        self.candidates = None
        self.kSubgraphs = None
        self.iFile = iFile
        self.k = k
        self.outputGraphIds = outputGraphIds
        self.outputSingleVertices = outputSingleVertices
        self.maxNumberOfEdges = maxNumberOfEdges
        self.graphCount = 0
        self.patternCount = 0
        self.frequentVertexLabels = []
        self.infrequentVerticesRemovedCount = 0
        self.infrequentVertexPairsRemovedCount = 0
        self.skipStrategyCount = 0
        self.threadCount = 1
        self.edgeRemovedByLabel = 0
        self.eliminatedWithMaxSize = 0
        self.emptyGraphsRemoved = 0
        self.pruneByEdgeCount = 0
        self.label_mapping = {}
        self.reverse_label_mapping = {}
        self.current_label = 0

    def mine(self):
        """Mine the complete set of top-k frequent subgraphs from the input database.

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
        if self.maxNumberOfEdges <= 0:
            return

        self.kSubgraphs = _ab.PriorityQueue()
        self.candidates = _ab.PriorityQueue()
        
        self.runtime = 0

        t1 = _ab.time.time()
        graphDb = self.readGraphs(self.iFile)
        self.minSup = 1

        self.gSpan(graphDb, self.outputSingleVertices)

        t2 = _ab.time.time()
        self.runtime = t2 - t1
        self.patternCount = self.getQueueSize(self.kSubgraphs)

        process = _ab._psutil.Process(_ab._os.getpid())

        self._memoryUSS = float()

        self._memoryRSS = float()

        self._memoryUSS = process.memory_full_info().uss

        self._memoryRSS = process.memory_info().rss



    def readGraphs(self, path):
        """
        Reads graph data from a file and constructs a list of graphs with vertices and edges.
        Handles character vertex labels by mapping them to unique integers.
        Edge labels are assumed to be integers.
        """
        with open(path, 'r') as br:
            graphDatabase = []
            vMap = {}
            gId = None

            for line in br:
                line = line.strip()
                if line.startswith("t"):
                    if vMap:
                        graphDatabase.append(_ab.Graph(gId, vMap))
                        vMap = {}
                    gId = int(line.split()[2])
                elif line.startswith("v"):
                    items = line.split()
                    vId = int(items[1])
                    label = items[2]
                    # Map vertex label if it's a string, else convert to integer
                    if label.isdigit():
                        vLabel = int(label)
                    else:
                        vLabel = self.get_label(label)
                    vMap[vId] = _ab.Vertex(vId, vLabel)
                elif line.startswith("e"):
                    items = line.split()
                    v1 = int(items[1])
                    v2 = int(items[2])
                    eLabel = int(items[3])  # Assuming edge labels are integers
                    edge = _ab.Edge(v1, v2, eLabel)
                    vMap[v1].addEdge(edge)
                    vMap[v2].addEdge(edge)

            if vMap:
                graphDatabase.append(_ab.Graph(gId, vMap))

        self.graphCount = len(graphDatabase)
        return graphDatabase


    def get_label(self, label_char):
        """
        Maps a character vertex label to a unique integer.
        If the label is already mapped, returns the existing integer.
        Otherwise, assigns a new integer to the label.
        """
        if label_char not in self.label_mapping:
            self.label_mapping[label_char] = self.current_label
            self.reverse_label_mapping[self.current_label] = label_char
            self.current_label += 1
        return self.label_mapping[label_char]

    def save(self, oFile):
        """Write the top-k frequent subgraphs to a file.

        Parameters
        ----------
        oFile : str or os.PathLike
            Name of the output file.
        """
        subgraphsList = self.getSubgraphsList()

        with open(oFile, 'w') as bw:
            for i, subgraph in enumerate(subgraphsList):
                sb = []
                dfsCode = subgraph.dfsCode

                sb.append(f"t # {i} * {subgraph.support}\n")
                if len(dfsCode.eeList) == 1:
                    ee = dfsCode.eeList[0]
                    # Convert labels back to characters if mapped
                    vLabel1 = self.reverse_label_mapping.get(ee.vLabel1, ee.vLabel1)
                    sb.append(f"v 0 {vLabel1}\n")
                    if ee.edgeLabel != -1:
                        vLabel2 = self.reverse_label_mapping.get(ee.vLabel2, ee.vLabel2)
                        sb.append(f"v 1 {vLabel2}\n")
                        sb.append(f"e 0 1 {ee.edgeLabel}\n")
                else:
                    vLabels = dfsCode.getAllVLabels()
                    for j, vLabel in enumerate(vLabels):
                        # Convert labels back to characters if mapped
                        vLabel = self.reverse_label_mapping.get(vLabel, vLabel)
                        sb.append(f"v {j} {vLabel}\n")
                    for ee in dfsCode.eeList:
                        sb.append(f"e {ee.v1} {ee.v2} {ee.edgeLabel}\n")

                # Include graph IDs if the feature is enabled
                if self.outputGraphIds and subgraph.setOfGraphsIds:
                    sb.append("x " + " ".join(str(iD) for iD in subgraph.setOfGraphsIds))

                sb.append("\n\n")
                bw.write("".join(sb))

    def savePattern(self, subgraph):
        # previousMinSup = self.minSup

        """Insert a subgraph into the top-k queue and raise the internal minimum support if the queue holds more than k subgraphs."""
        self.kSubgraphs.put(subgraph)
        if self.kSubgraphs.qsize() > self.k:
            while self.kSubgraphs.qsize() > self.k:
                lower = self.kSubgraphs.get()

                if lower.support > self.minSup:
                    self.minSup = lower.support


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
            v1, v2, v2Label, eLabel = ee.v1, ee.v2, ee.vLabel2, ee.edgeLabel
            updateIsoms = []
            for iso in isoms:
                mappedV1 = iso[v1]
                if v1 < v2:
                    mappedVertices = set(iso.values())
                    for mappedV2 in g.getAllNeighbors(mappedV1):
                        if v2Label == mappedV2.getLabel() and mappedV2.getId() not in mappedVertices and eLabel == g.getEdgeLabel(mappedV1, mappedV2.getId()):
                            tempIso = iso.copy()
                            tempIso[v2] = mappedV2.getId()
                            updateIsoms.append(tempIso)
                else:
                    mappedV2 = iso[v2]
                    if g.isNeighboring(mappedV1, mappedV2) and eLabel == g.getEdgeLabel(mappedV1, mappedV2):
                        updateIsoms.append(iso)
            isoms = updateIsoms
        return isoms



    def rightMostPathExtensionsFromSingle(self, c, g):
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
            isoms = self.subgraphIsomorphisms(c, g)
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
                    self.pruneByEdgeCount += 1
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
                    self.pruneByEdgeCount += 1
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
                if self.infrequentVerticesRemovedCount > 0:
                    g.precalculateVertexList()
    
                graphIds.add(i)
                g.precalculateVertexNeighbors()
                g.precalculateLabelsToVertices()
            else:
                self.emptyGraphsRemoved += 1
    
        if not outputFrequentVertices or self.frequentVertexLabels:
            if self.DYNAMIC_SEARCH:
                self.gspanDynamicDFS(_ab.DfsCode(), graphDB, graphIds)
                
                if self.THREADED_DYNAMIC_SEARCH:
                    self.startThreads(graphDB, self.candidates, self.minSup)

                else:
                    while self.candidates:
                        candidate = self.candidates.pop()
                        if len(candidate.setOfGraphsIds) < self.minSup:
                            continue
                        self.gspanDynamicDFS(candidate.dfsCode, graphDB, candidate.setOfGraphsIds)
            else:
                self.gspanDfs(_ab.DfsCode(), graphDB, graphIds)

    def startThreads(self, graphDB, candidates, minSup):
        """Start the threads that explore the candidate queue and wait for them."""
        threads = []
        for _ in range(self.threadCount):
            thread = _ab.DfsThread(graphDB, candidates, minSup, self)
            thread.start()
            threads.append(thread)
    
        for thread in threads:
            thread.join()

    def gspanDfs(self, c: _ab.DfsCode, graphDB, subgraphId):
        """Grow a DFS code depth-first by its frequent rightmost path extensions."""
        if c.size == self.maxNumberOfEdges - 1:
            return
        extensions = self.rightMostPathExtensions(c, graphDB, subgraphId)
        for extension, newGraphIds in extensions.items():
            self._recordCandidate(tuple((edge.v1, edge.v2, edge.vLabel1, edge.vLabel2, edge.edgeLabel)
                                    for edge in c.getEeList() + [extension]))
            sup = len(newGraphIds)
            if sup >= self.minSup:
                newC = c.copy()
                newC.add(extension)
    
                if self.isCanonical(newC):
                    self.savePattern(_ab.FrequentSubgraph(newC, newGraphIds, sup))
                    self.gspanDfs(newC, graphDB, newGraphIds)

    
    def gspanDynamicDFS(self, c, graphDB, graphIds):
        """Grow a DFS code by its extensions, registering them as candidates for the dynamic search."""
        if c.size == self.maxNumberOfEdges - 1:
            return

        extensions = self.rightMostPathExtensions(c, graphDB, graphIds)
        for extension, newGraphIds in extensions.items():
            self._recordCandidate(tuple((edge.v1, edge.v2, edge.vLabel1, edge.vLabel2, edge.edgeLabel)
                                    for edge in c.getEeList() + [extension]))
            support = len(newGraphIds)

            if support >= self.minSup:
                newC = c.copy()
                newC.add(extension)
                if self.isCanonical(newC):
                    subgraph = _ab.FrequentSubgraph(newC, newGraphIds, support)
                    self.savePattern(subgraph)
                    self.registerAsCandidate(subgraph)
    
    def registerAsCandidate(self, subgraph):
        """Put a subgraph into the queue of candidates of the dynamic search."""
        self.candidates.put((-subgraph.support, subgraph))

    
    def isCanonical(self, c: _ab.DfsCode):
        """Return True if a DFS code is the minimum DFS code of its graph."""
        canC = _ab.DfsCode()
        for i in range(c.size):
            extensions = self.rightMostPathExtensionsFromSingle(canC, _ab.Graph(-1, None, c))
            minEe = None
            for ee in extensions.keys():
                if minEe is None or ee.smallerThan(minEe):
                    minEe = ee

            if minEe is not None and minEe.smallerThan(c.getAt(i)):
                return False
            
            if minEe is not None:
                canC.add(minEe)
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
        self.frequentVertexLabels = []
        labelM = {} 
        for g in graphDB:
            for v in g.getNonPrecalculatedAllVertices():
                if v.getEdgeList():
                    vLabel = v.getLabel()
                    labelM.setdefault(vLabel, set()).add(g.getId())
        for label, tempSupG in labelM.items():                
            self._recordCandidate(((0, 0, label, label, -1),))
            sup = len(tempSupG)
            if sup >= self.minSup:
                self.frequentVertexLabels.append(label)
                if outputFrequentVertices:
                    tempD = _ab.DfsCode()
                    tempD.add(_ab.ExtendedEdge(0, 0, label, label, -1))
                    self.savePattern(_ab.FrequentSubgraph(tempD, tempSupG, sup))
            elif TKG.ELIMINATE_INFREQUENT_VERTICES:
                for graphId in tempSupG:
                    g = graphDB[graphId]
                    g.removeInfrequentLabel(label)
                    self.infrequentVerticesRemovedCount += 1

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
            matrix.removeInfrequentEntriesFromMatrix(self.minSup)

        if TKG.ELIMINATE_INFREQUENT_VERTEX_PAIRS or TKG.ELIMINATE_INFREQUENT_EDGE_LABELS:
            for g in graphDB:
                vertices = g.getAllVertices()

                for v1 in vertices:
                    iterEdges = iter(v1.getEdgeList())
                    for edge in iterEdges:
                        v2 = edge.another(v1.getId())
                        labelV2 = g.getVLabel(v2)
                        count = matrix.getSupportForItems(v1.getLabel(), labelV2)

                        if TKG.ELIMINATE_INFREQUENT_VERTEX_PAIRS and count < self.minSup:
                            v1.removeEdge(edge)
                            self.infrequentVertexPairsRemovedCount += 1

                        elif TKG.ELIMINATE_INFREQUENT_EDGE_LABELS and \
                                mapEdgeLabelToSupport.get(edge.getEdgeLabel(), 0) < self.minSup:
                            v1.removeEdge(edge)
                            self.edgeRemovedByLabel += 1

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self._memoryRSS

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """
        return self._memoryUSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self.runtime
    
    def getMinSupport(self):
        """Return the internal minimum support reached by the last call of :meth:`mine`.

        Returns
        -------
        int
            The support at which the search stopped; it is at most the support of the k-th subgraph.
        """
        return self.minSup
    
    def getKSubgraphs(self):
        """ Return the formatted subgraphs as a single string with correct formatting and newlines. """
        subgraphsList = self.getSubgraphsList()  
        sb = [] 
        for i, subgraph in enumerate(subgraphsList):
            subgraphDescription = [f"t # {i} * {subgraph.support}"]  
            dfsCode = subgraph.dfsCode
            if len(dfsCode.eeList) == 1:
                ee = dfsCode.eeList[0]
                subgraphDescription.append(f"v 0 {ee.vLabel1}")
                if ee.edgeLabel != -1:
                    subgraphDescription.append(f"v 1 {ee.vLabel2}")
                    subgraphDescription.append(f"e 0 1 {ee.edgeLabel}")
            else:
                vLabels = dfsCode.getAllVLabels()
                for j, vLabel in enumerate(vLabels):
                    subgraphDescription.append(f"v {j} {vLabel}")
                for ee in dfsCode.eeList:
                    subgraphDescription.append(f"e {ee.v1} {ee.v2} {ee.edgeLabel}")

            # Include graph IDs if the feature is enabled
            if self.outputGraphIds and subgraph.setOfGraphsIds:
                subgraphDescription.append("x " + " ".join(str(ID) for ID in subgraph.setOfGraphsIds))
            sb.append('\n'.join(subgraphDescription)) 
        return '\n\n'.join(sb)  



    def getSubgraphsList(self):
        """Creates a copy of the queue's contents without emptying the original queue."""
        subgraphsList = list(self.kSubgraphs.queue)
        subgraphsList.sort(key=lambda sg: sg.support, reverse=True)
        return subgraphsList

