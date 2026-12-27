"""gspan: frequent subgraph mining in graph databases.

The algorithm is implemented by the class :class:`GSpan`.
"""

from PAMI.subgraphMining.basic import abstract as _ab

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI._parameterNames import renamedParameters as _renamedParameters
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class GSpan(CandidatePatternsMixin, _ab._gSpan):

    r"""Frequent subgraph mining in graph databases with the gSpan algorithm.

    gSpan (graph-based Substructure pattern mining) [1]_ discovers the complete set of frequent subgraphs of a
    database of labelled graphs. It maps every subgraph to a minimum DFS code, orders the codes
    lexicographically and grows them depth-first by rightmost path extensions, so that every subgraph is
    generated once and no candidate subgraphs have to be tested for isomorphism with each other.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input graph database: the name of a text file. In the text file every graph starts with a line ``t # <graph
        id>``, followed by one line ``v <vertex id> <label>`` per vertex and one line ``e <vertex id> <vertex id>
        <label>`` per undirected edge; the fields are separated by single spaces. Vertex and edge labels that are
        not digits are mapped to integers that no other label uses; :meth:`save` and :meth:`getFrequentSubgraphs`
        map them back.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of graphs, and a float a proportion of the graphs, for which
        :meth:`mine` uses ``ceil(minSup * number of graphs)``. A str is read as a float if it contains a
        decimal point and as an int otherwise.
    outputSingleVertices : bool, default=True
        If True, frequent single vertices are reported as subgraphs.
    maxNumberOfEdges : int or float, default=inf
        Maximum number of edges of a reported subgraph: the search does not extend a subgraph with
        maxNumberOfEdges edges (see How it works). It is at least 1, and inf, the default, sets no limit; the
        constructor rejects 0 and a negative value with :class:`PAMI.InvalidThresholdError`.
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
    minSup : int
        Minimum support as a number of graphs; it holds the converted threshold after :meth:`mine`.
    outputSingleVertices, maxNumberOfEdges, outputGraphIds
        The constructor arguments of the same names.
    frequentSubgraphs : list of FrequentSubgraph
        The frequent subgraphs of the last call of :meth:`mine`, each with its DFS code, support and graph ids.
    patternCount : int
        Number of frequent subgraphs found by the last call of :meth:`mine`.
    graphCount : int
        Number of graphs read from the input file.
    frequentVertexLabels : list of int
        Codes of the frequent vertex labels.
    label_mapping, edge_label_mapping : dict
        Maps from the vertex labels and edge labels of the input file to their integer codes.
    infrequentVerticesRemovedCount, infrequentVertexPairsRemoved, edgeRemovedByLabel, emptyGraphsRemoved, pruneByEdgeCount : int
        Statistics of the pruning: the removed occurrences of infrequent vertex labels, the edge entries removed
        because their pair of vertex labels or their edge label is infrequent, the graphs left without vertices, and
        the graphs skipped during an extension because they have no more edges than the DFS code.
    eliminate_infrequent_vertices, eliminate_infrequent_vertex_pairs, eliminate_infrequent_edge_labels, edge_count_pruning : bool
        Class attributes that switch the four pruning techniques on (the default) or off.

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("GSpan", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing local file (a str or os.PathLike), in the format described under
         Parameters; a URL or a pandas DataFrame is not accepted.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``outputSingleVertices``: True or False.
       - ``maxNumberOfEdges``: an int of at least 1, or inf (edges; inf, the default, sets no limit).
       - ``outputGraphIds``: True or False.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``minSupport`` (use ``minSup``) and ``oFile`` of save() (use ``outFile``). They
       are still accepted, with a DeprecationWarning, and will be removed in a future version.

    See Also
    --------
    TKG : The k most frequent subgraphs, without a minimum support.
    PAMI.uncertainGraphMining.muse.muse.Muse : Frequent subgraphs of uncertain graphs.

    Notes
    -----
    A graph database :math:`GDB` is a list of labelled undirected graphs. A graph :math:`S` is a subgraph of
    :math:`G` if there is an injective mapping of the vertices of :math:`S` to vertices of :math:`G` that preserves the
    vertex labels, the edges and the edge labels (a subgraph isomorphism). The support of :math:`S`, :math:`sup(S)`, is
    the number of graphs of :math:`GDB` that contain :math:`S`. :math:`S` is a frequent subgraph if :math:`sup(S) \geq \lceil minSup \cdot |GDB| \rceil`.

    The running example of the graph miners has three graphs: graph 0 is the path 1 -(1)- 2 -(2)- 3, graph 1 the edge
    1 -(1)- 2, and graph 2 the vertex 1 joined to 2 by an edge with label 1 and to 3 by an edge with label 2 (vertex
    labels outside, edge labels in parentheses). The vertices 1 and 2 and the edge 1 -(1)- 2 occur in all three graphs,
    and the vertex 3 in two of them.

    The results are read with :meth:`getFrequentSubgraphs` (text), :meth:`getSubgraphGraphMapping` (the graphs
    that contain each subgraph) and :meth:`save`; there is no ``getPatterns``. In both texts every subgraph is a
    block ``t # <id> * <support>`` followed by its ``v`` and ``e`` lines; :meth:`save` writes one blank line after
    every block.

    How it works
    ------------
    gSpan performs a depth-first search over the DFS-code tree, in which every node is a DFS code and its children are
    its rightmost path extensions, and visits a node only if its code is frequent and canonical. The algorithm has the
    following steps.

    1. *Reading the graphs.* The graphs are read into adjacency lists, and the vertex and edge labels are encoded as
       integers, and minSup is converted into a number of graphs.
    2. *Frequent vertices.* The support of every vertex label (counting only vertices with an edge) is the number of
       graphs that contain it. The frequent labels are kept, and reported as one-vertex subgraphs if
       outputSingleVertices is True; the vertices of infrequent labels are removed from the graphs, since a subgraph
       that contains an infrequent vertex label is infrequent.
    3. *Frequent edges.* The support of every unordered pair of vertex labels joined by an edge is counted in a sparse
       triangular matrix, and the support of every edge label in a dictionary; an edge whose pair or label has a
       support below minSup is removed, by the same anti-monotonicity argument.
    4. *Rightmost path extension.* Starting from the empty code, the extensions of a code :math:`c` are found in the
       graphs that contain :math:`c`: every embedding (subgraph isomorphism) of :math:`c` is enumerated, and the
       backward edges from the rightmost vertex to a vertex of the rightmost path and the forward edges from a vertex
       of the rightmost path to a new vertex are collected, each with the set of graph ids in which it occurs. A graph
       with no more edges than :math:`c` is skipped, since it cannot contain an extension. Every extension is a
       candidate, and its support is the size of its set of graph ids.
    5. *Pruning.* An extension whose support is below minSup is discarded, since
       :math:`sup(c') \leq sup(c)` for every code :math:`c'` that extends :math:`c`. A frequent extension :math:`c'`
       is then checked for canonicity: its minimum DFS code is rebuilt edge by edge by choosing the smallest rightmost
       extension of :math:`c'` itself, and :math:`c'` is discarded if a smaller edge exists at some position, because
       the same subgraph is reached from its minimum code in another branch.
    6. *Recursion and termination.* Every frequent canonical extension is reported and extended recursively, using only
       its own graph ids. A branch ends when no extension is frequent, or when the code has maxNumberOfEdges edges,
       so that the reported subgraphs have at most maxNumberOfEdges edges; maxNumberOfEdges = 1, for instance,
       yields only single vertices and single edges.

    *Invariant.* Every code visited by the search is the minimum DFS code of its subgraph and is contained in at least
    minSup graphs, and the graph ids passed to a recursive call are exactly the graphs that contain its code; hence
    every frequent connected subgraph is reported exactly once.

    *Running example* (the database of the Examples, minSup = 0.6, that is, minSup = 2). The vertex labels 1, 2 and
    3 have the supports 3, 3 and 2 and are reported as single vertices. The label pairs (2, 3) and (1, 3) occur in one
    graph each, so that both edges with label 2 are removed, which leaves one edge per graph. The only extension of the
    empty code is the edge 1 -(1)- 2, with the graph ids {0, 1, 2}; it is frequent and canonical, and it is reported.
    Its extension is skipped in all three graphs, which have no second edge, so that the search ends with four
    frequent subgraphs, and :meth:`getNumberOfCandidates` returns 4 (three vertex labels and one edge).

    References
    ----------
    .. [1] X. Yan and J. Han, "gSpan: graph-based substructure pattern mining," in *Proc. IEEE ICDM*, 2002, pp. 721-724.
       https://doi.org/10.1109/ICDM.2002.1184038

    Examples
    --------
    >>> _ = open("graphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 1 2 2\n"
    ...     "t # 1\nv 0 1\nv 1 2\ne 0 1 1\n"
    ...     "t # 2\nv 0 1\nv 1 2\nv 2 3\ne 0 1 1\ne 0 2 2\n")
    >>> from PAMI.subgraphMining.basic.gspan import GSpan
    >>> miner = GSpan("graphs.txt", minSup=0.6)
    >>> miner.mine()
    >>> print(miner.getFrequentSubgraphs())
    t # 0 * 3
    v 0 1
    t # 1 * 3
    v 0 2
    t # 2 * 2
    v 0 3
    t # 3 * 3
    v 0 1
    v 1 2
    e 0 1 1

    Every block is one frequent subgraph: ``t # <id> * <support>``, then its vertices and edges. The minimum support
    is :math:`\lceil 0.6 \cdot 3 \rceil = 2` graphs, so the vertex 3 (in two graphs) is frequent and the edges with
    label 2 (in one graph each) are not.

    >>> [m["GIDs"] for m in miner.getSubgraphGraphMapping()]
    [[0, 1, 2], [0, 1, 2], [0, 2], [0, 1, 2]]
    >>> miner.save("frequentSubgraphs.txt")  # doctest: +SKIP

    An int minimum support is a number of graphs, and labels need not be digits:

    >>> _ = open("labelled.txt", "w").write(
    ...     "t # 0\nv 0 x\nv 1 0\ne 0 1 p\nt # 1\nv 0 x\nv 1 0\ne 0 1 p\nt # 2\nv 0 0\nv 1 0\ne 0 1 0\n")
    >>> miner = GSpan("labelled.txt", minSup=2)
    >>> miner.mine()
    >>> print(miner.getFrequentSubgraphs())
    t # 0 * 2
    v 0 x
    t # 1 * 3
    v 0 0
    t # 2 * 2
    v 0 0
    v 1 x
    e 0 1 p
    """
    eliminate_infrequent_vertices = True
    eliminate_infrequent_vertex_pairs = True
    eliminate_infrequent_edge_labels = True
    edge_count_pruning = True

    @_renamedParameters('minSupport')
    def __init__(self, iFile, minSup, outputSingleVertices=True, maxNumberOfEdges=float('inf'), outputGraphIds=False) -> None:
        """
        Initialize variables
        """
        
        self.minSup = minSup
        # the threshold as given by the user, so that every call of mine() converts the same value
        self._userMinSup = minSup
        self.frequentSubgraphs = []
        self._runtime = 0
        self.maxMem = 0
        self.graphCount = 0
        self.patternCount = 0
        self.frequentVertexLabels = []
        self.infrequentVerticesRemovedCount = 0
        self.infrequentVertexPairsRemoved = 0
        self.edgeRemovedByLabel = 0
        self.eliminatedWithMaxSize = 0
        self.emptyGraphsRemoved = 0
        self.pruneByEdgeCount = 0
        self.inPath = iFile
        self.outPath = None
        self.outputSingleVertices = outputSingleVertices
        self.maxNumberOfEdges = maxNumberOfEdges
        self.outputGraphIds = outputGraphIds
        self._memoryUSS = float()
        self._memoryRSS = float()

        self.label_mapping = {}
        self.current_label = 0
        self.edge_label_mapping = {}
        self.current_edge_label = 0


    def mine(self):

        """Mine the complete set of frequent subgraphs from the input database.

        The results replace those of any earlier call and are read with :meth:`getFrequentSubgraphs`,
        :meth:`getSubgraphGraphMapping` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        if self.maxNumberOfEdges < 0:
            return
        
        self.frequentSubgraphs = []

        self.patternCount = 0

        # Record the start time
        t1 = _ab.time.time()

        # Read graphs
        graphDb = self.readGraphs(self.inPath)

        # an int is a number of graphs, a float a proportion of the graphs (a str is read as one of them)
        self.minSup = self._convert(self._userMinSup, len(graphDb))

        # Mining
        self.gSpan(graphDb, self.outputSingleVertices)

        # Output
        # self.writeResultToFile(self.outPath)

        t2 = _ab.time.time()

        #Calculate runtime
        self._runtime = (t2 - t1)

        process = _ab._psutil.Process(_ab._os.getpid())

        self._memoryUSS = float()

        self._memoryRSS = float()

        self._memoryUSS = process.memory_full_info().uss

        self._memoryRSS = process.memory_info().rss

        self.patternCount = len(self.frequentSubgraphs)


    @staticmethod
    def _convert(value, size):
        """
        Minimum support as a number of graphs: an int is a count, a float the proportion ``ceil(value * size)``,
        and a str is read as a float if it contains a decimal point and as an int otherwise.
        """
        if isinstance(value, str):
            value = float(value) if '.' in value else int(value)
        if isinstance(value, float):
            return _ab.math.ceil(value * size)
        return value

    def _subgraphLines(self, subgraph):
        """Lines of one subgraph: its vertices and edges with the labels of the input file."""
        vertexLabel = {v: k for k, v in self.label_mapping.items()}
        edgeLabel = {v: k for k, v in self.edge_label_mapping.items()}
        lines = []
        dfsCode = subgraph.dfsCode
        if dfsCode.size == 1:
            ee = dfsCode.getEeList()[0]
            lines.append(f"v 0 {vertexLabel.get(ee.vLabel1, ee.vLabel1)}")
            if ee.edgeLabel != -1:
                lines.append(f"v 1 {vertexLabel.get(ee.vLabel2, ee.vLabel2)}")
                lines.append(f"e 0 1 {edgeLabel.get(ee.edgeLabel, ee.edgeLabel)}")
        else:
            for j, vLabel in enumerate(dfsCode.getAllVLabels()):
                lines.append(f"v {j} {vertexLabel.get(vLabel, vLabel)}")
            for ee in dfsCode.getEeList():
                lines.append(f"e {ee.v1} {ee.v2} {edgeLabel.get(ee.edgeLabel, ee.edgeLabel)}")
        return lines

    @_renamedParameters('oFile')
    def save(self, outFile):
        """Write the frequent subgraphs to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        """
        with open(outFile, 'w') as bw:
            for i, subgraph in enumerate(self.frequentSubgraphs):
                lines = [f"t # {i} * {subgraph.support}"] + self._subgraphLines(subgraph)
                if self.outputGraphIds:
                    lines.append("x " + " ".join(str(iD) for iD in subgraph.setOfGraphsIds))
                # one blank line after every subgraph
                bw.write("\n".join(lines) + "\n\n")

    def readGraphs(self, path):
        """The ``readGraphs`` function reads graph data from a file and constructs a list of graphs with vertices and edges.

        Parameters
        ----------
        path
            The ``path`` parameter in the ``readGraphs`` method is the file path to the text file containing the graph data that needs to be read and processed.

        Returns
        -------
        object
            The ``readGraphs`` method reads graph data from a file specified by the ``path`` parameter. It parses the data to create a list of graph objects and returns this list. Each graph object contains information about vertices and edges within the graph.
        """
        graphs, self.label_mapping, self.edge_label_mapping = _ab._readGraphLines(path)
        graphDatabase = []
        for gId, vertices, edges in graphs:
            vMap = {vId: _ab.Vertex(vId, vLabel) for vId, vLabel in vertices}
            for v1, v2, eLabel in edges:
                e = _ab.Edge(v1, v2, eLabel)
                vMap[v1].addEdge(e)
                vMap[v2].addEdge(e)
            if vMap:
                graphDatabase.append(_ab.Graph(gId, vMap))

        self.graphCount = len(graphDatabase)
        return graphDatabase

    def _getLabel(self, label_char):
        """Return the integer code of a vertex label, assigning the next free code to a new label."""
        if label_char not in self.label_mapping:
            self.label_mapping[label_char] = self.current_label
            self.current_label += 1
        return self.label_mapping[label_char]

    get_label = _deprecatedMethod('_getLabel', 'get_label')

    def _getEdgeLabel(self, label_char):
        """Return the integer code of an edge label, assigning the next free code to a new label."""
        if label_char not in self.edge_label_mapping:
            self.edge_label_mapping[label_char] = self.current_edge_label
            self.current_edge_label += 1
        return self.edge_label_mapping[label_char]

    get_edge_label = _deprecatedMethod('_getEdgeLabel', 'get_edge_label')

    def subgraphIsomorphisms(self, c: _ab.DFSCode, g: _ab.Graph):
        """The function ``subgraphIsomorphisms`` takes a DFS code and a graph as input, and finds all subgraph isomorphisms between the DFS code and the graph.

        Parameters
        ----------
        c
            The parameter ``c`` in the ``subgraphIsomorphisms`` function is of type ``_ab.DFSCode``, which seems to represent a Depth-First Search code.
        g
            The parameter ``g`` in the ``subgraphIsomorphisms`` function represents a graph object. The function is trying to find subgraph isomorphisms between a given DFS code ``c`` and the graph ``g``. It iterates through the vertices of the graph starting with a specific.

        Returns
        -------
        object
            The function ``subgraphIsomorphisms`` returns a list of dictionaries, where each dictionary represents a subgraph isomorphism mapping between the input DFS code ``c`` and the input graph ``g``. Each dictionary in the list maps vertex IDs from the DFS code to corresponding vertex IDs in the graph, indicating a valid subgraph isomorphism.
        """
        isoms = []    
        startLabel = c.getEeList()[0].getVLabel1()

        # Find all vertices in the graph that match the start label and initialize isomorphisms with them
        for vId in g.findAllWithLabel(startLabel):
            hMap = {0: vId}
            isoms.append(hMap)

        # For each edge in the DFS code, try to extend each partial isomorphism
        for ee in c.getEeList():
            v1, v2, v2Label, eLabel = ee.getV1(), ee.getV2(), ee.getVLabel2(), ee.getEdgeLabel() 
            updateIsoms = []
            # Try to extend each current isomorphism with the current edge
            for iso in isoms:
                mappedV1 = iso.get(v1)
                # Forward edge
                if v1 < v2:
                    mappedVertices = list(iso.values())
                    for mappedV2 in g.getAllNeighbors(mappedV1):
                        if (v2Label == mappedV2.getLabel() and
                            mappedV2.getId() not in mappedVertices and
                                eLabel == g.getEdgeLabel(mappedV1, mappedV2.getId())):

                            tempM = iso.copy()
                            tempM[v2] = mappedV2.getId()

                            updateIsoms.append(tempM)

                # Backward edge
                else:
                    mappedV2 = iso.get(v2)
                    # Check if the backward edge exists in the graph matching the DFS code edge
                    if g.isNeighboring(mappedV1, mappedV2) and eLabel == g.getEdgeLabel(mappedV1, mappedV2):
                        updateIsoms.append(iso)

            isoms = updateIsoms
        return isoms

    
    def rightMostPathExtensionsFromSingle(self, c: _ab.DFSCode, g: _ab.Graph):
        """Return the rightmost path extensions of a DFS code in one graph.

        Parameters
        ----------
        c : DFSCode
            The DFS code to extend.
        g : Graph
            The graph in which the extensions are searched.

        Returns
        -------
        dict
            The extended edges (keys) with the set of graph ids that contain each of them (values).
        """
        # Get the unique identifier for the given graph
        gid = g.getId()
        # Initialize a dictionary to store potential extensions
        extensions = {}

        # If the DFS code is empty, consider all edges of the graph for extension
        if c.isEmpty():
            for vertex in g.vertices:
                for e in vertex.getEdgeList():
                    # Determine the order of vertex labels to maintain consistency
                    v1Label = g.getVLabel(e.v1)
                    v2Label = g.getVLabel(e.v2)
                    if v1Label < v2Label:
                        ee1 = _ab.ExtendedEdge(0, 1, v1Label, v2Label, e.getEdgeLabel())
                    else:
                        ee1 = _ab.ExtendedEdge(0, 1, v2Label, v1Label, e.getEdgeLabel())

                    # Update the extensions dictionary with new or existing extended edges
                    setOfGraphIds = extensions.get(ee1, set())
                    setOfGraphIds.add(gid)
                    extensions[ee1] = setOfGraphIds
        else:
            # For non-empty DFS code, focus on extending from the rightmost path
            rightMost = c.getRightMost()
            isoms = self.subgraphIsomorphisms(c, g)

            # Iterate through all isomorphisms to find valid extensions
            for isom in isoms:
                invertedIsom = {v: k for k, v in isom.items()}
                mappedRm = isom[rightMost]
                mappedRmLabel = g.getVLabel(mappedRm)
                for x in g.getAllNeighbors(mappedRm):
                    invertedX = invertedIsom.get(x.getId())
                    if invertedX is not None and c.onRightMostPath(invertedX) and c.notPreOfRm(invertedX) and not c.containEdge(rightMost, invertedX):
                        ee = _ab.ExtendedEdge(rightMost, invertedX, mappedRmLabel, x.getLabel(), g.getEdgeLabel(mappedRm, x.getId()))
                        extensions.setdefault(ee, set()).add(gid)

                mappedVertices = set(isom.values())
                for v in c.getRightMostPath():
                    mappedV = isom[v]
                    mappedVLabel = g.getVLabel(mappedV)
                    for x in g.getAllNeighbors(mappedV):
                        if x.getId() not in mappedVertices:
                            ee = _ab.ExtendedEdge(v, rightMost + 1, mappedVLabel, x.getLabel(), g.getEdgeLabel(mappedV, x.getId()))
                            extensions.setdefault(ee, set()).add(gid)

        return extensions


    def rightMostPathExtensions(self, c: _ab.DFSCode, graphDb, graphIds):
        """The function ``rightMostPathExtensions`` generates extensions for a given DFS code by considering rightmost paths in a graph database.

        Parameters
        ----------
        c
            The parameter ``c`` in the ``rightMostPathExtensions`` method is of type ``_ab.DFSCode``. It seems to represent a Depth-First Search code used in graph algorithms. The method is responsible for generating extensions based on the rightmost path in a graph.
        graphDb
            The ``graphDb`` parameter in the ``rightMostPathExtensions`` method is a database that stores graph data. It is used to retrieve graph objects based on their IDs, which are provided in the ``graphIds`` parameter. The method then performs operations on these graph objects to generate.
        graphIds
            The ``graphIds`` parameter in the ``rightMostPathExtensions`` function represents a list of graph identifiers. These identifiers are used to retrieve specific graphs from the ``graphDb`` database in order to perform operations on them within the function. Each ID in the ``graphIds`` list corresponds to an identifier.

        Returns
        -------
        object
            The function ``rightMostPathExtensions`` returns a dictionary ``extensions`` containing extended edges as keys and sets of graph IDs as values.
        """
        extensions = {}
        if c.isEmpty():
            for iD in graphIds:
                g = graphDb[iD]
                # Skip graphs if pruning based on edge count is enabled and applicable
                if GSpan.edge_count_pruning and c.size >= g.getEdgeCount():
                    self.pruneByEdgeCount += 1
                    continue
                for v in g.vertices:
                    for e in v.getEdgeList():
                        # Organize the vertex labels to maintain consistent ordering
                        v1L = g.getVLabel(e.v1)
                        v2L = g.getVLabel(e.v2)
                        if v1L < v2L:
                            ee1 = _ab.ExtendedEdge(0, 1, v1L, v2L, e.getEdgeLabel())
                        else:
                            ee1 = _ab.ExtendedEdge(0, 1, v2L, v1L, e.getEdgeLabel())

                        # Add the new or existing extensions to the dictionary                       
                        setOfGraphIds = extensions.get(ee1, set())
                        setOfGraphIds.add(iD)
                        extensions[ee1] = setOfGraphIds
        else:
            # For non-empty DFS codes, extend based on the rightmost path of each graph
            rightMost = c.getRightMost()
            for iD in graphIds:
                g = graphDb[iD]
                if GSpan.edge_count_pruning and c.size >= g.getEdgeCount():
                    self.pruneByEdgeCount += 1
                    continue
                isoms = self.subgraphIsomorphisms(c, g)
                for isom in isoms:
                    invertedIsom = {}
                    for key, value in isom.items():
                        invertedIsom[value] = key
                    mappedRM = isom.get(rightMost)
                    mappedRMLabel = g.getVLabel(mappedRM)
                    for x in g.getAllNeighbors(mappedRM):
                        invertedX = invertedIsom.get(x.getId())
                        if invertedX is not None and c.onRightMostPath(invertedX) and \
                        c.notPreOfRm(invertedX) and not c.containEdge(rightMost, invertedX):
                            
                            ee = _ab.ExtendedEdge(rightMost, invertedX, mappedRMLabel, x.getLabel(),
                                            g.getEdgeLabel(mappedRM, x.getId()))

                            if ee not in extensions:
                                extensions[ee] = set()
                            extensions[ee].add(g.getId())

                    mappedVertices = isom.values()
                    for v in c.getRightMostPath():
                        mappedV = isom[v]
                        mappedVLabel = g.getVLabel(mappedV)
                        for x in g.getAllNeighbors(mappedV):
                            if x.getId() not in mappedVertices:
                                ee = _ab.ExtendedEdge(v, rightMost + 1, mappedVLabel, x.getLabel(),
                                                g.getEdgeLabel(mappedV, x.getId()))

                                if ee not in extensions:
                                    extensions[ee] = set()
                                extensions[ee].add(g.getId())
        return extensions



    def gspanDFS(self, c: _ab.DFSCode, graphDb, subgraphId):
        """The ``gspanDFS`` function recursively explores graph patterns using the gSpan algorithm to find frequent subgraphs in a graph database.

        Parameters
        ----------
        c : _ab.DFSCode
            In the provided code snippet, the parameter ``c`` is an instance of the ``_ab.DFSCode`` class. It is used as an input to the ``gspanDFS`` method for performing Depth-First Search (DFS) traversal in a graph mining algorithm. The ``c`` parameter represents.
        graphDb
            The ``graphDb`` parameter refers to a graph database that the algorithm is operating on.
        subgraphId
            The ``subgraphId`` parameter in the ``gspanDFS`` method refers to an ID represents a specific subgraph within the graph database ``graphDb``.

        Returns
        -------
        object
            The ``gspanDFS`` method is a recursive function that is called within itself to explore the graph structure and find frequent subgraphs. The function does not have a return value, but it modifies the ``self.frequentSubgraphs`` list by appending new frequent subgraphs found during the DFS traversal.
        """

        if c.size >= self.maxNumberOfEdges:
            return
        extensions = self.rightMostPathExtensions(c, graphDb, subgraphId)

        for extension, newGraphIds in extensions.items():
            self._recordCandidate(tuple((edge.v1, edge.v2, edge.vLabel1, edge.vLabel2, edge.edgeLabel)
                                    for edge in c.getEeList() + [extension]))
            sup = len(newGraphIds)
            
            if sup >= self.minSup:
                newC = c.copy()
                newC.add(extension)
                
                if self.isCanonical(newC):
                    subgraph = _ab.FrequentSubgraph(newC, newGraphIds, sup)
                    self.frequentSubgraphs.append(subgraph)

                    self.gspanDFS(newC, graphDb, newGraphIds)


    def isCanonical(self, c: _ab.DFSCode):
        """The function ``isCanonical`` checks if a given DFS code is canonical by comparing it with its rightmost path extensions.

        Parameters
        ----------
        c : _ab.DFSCode
            The parameter ``c`` is an instance of the ``_ab.DFSCode`` class.

        Returns
        -------
        object
            A boolean value. It returns True if the input DFSCode ``c`` is canonical, and False if it is not canonical.
        """
        canC = _ab.DFSCode()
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
    

    def gSpan(self, graphDb, outputSingleVertices):
        """The gSpan function in Python processes a graph database by precalculating vertex lists, removing infrequent vertex pairs, and performing a depth-first search algorithm.

        Parameters
        ----------
        graphDb
            The ``graphDb`` parameter refers to a graph database that the algorithm is operating on.
        outputSingleVertices
            The ``outputFrequentVertices`` parameter is a boolean flag that determines whether single vertices should be output or not.
        """
        if outputSingleVertices or GSpan.eliminate_infrequent_vertices:
            self.findAllOnlyOneVertex(graphDb, outputSingleVertices)

        for g in graphDb:
            g.precalculateVertexList()

        if GSpan.eliminate_infrequent_vertex_pairs or GSpan.eliminate_infrequent_edge_labels:
            self.removeInfrequentVertexPairs(graphDb)

        graphIds = set()
        for i, g in enumerate(graphDb):
            if g.vertices is not None and len(g.vertices) != 0:
                if self.infrequentVerticesRemovedCount > 0:
                    g.precalculateVertexList()

                graphIds.add(i)
                g.precalculateVertexNeighbors()
                g.precalculateLabelsToVertices()
            else:
                self.emptyGraphsRemoved += 1

        if len(self.frequentVertexLabels) != 0:
            self.gspanDFS(_ab.DFSCode(), graphDb, graphIds)


    class Pair:
        def __init__(self, x, y):
            if x < y:
                self.x = x
                self.y = y
            else:
                self.x = y
                self.y = x

        def __eq__(self, other):
            if isinstance(other, GSpan.Pair):
                return self.x == other.x and self.y == other.y
            return False

        def __hash__(self):
            return self.x + 100 * self.y


    def findAllOnlyOneVertex(self, graphDb, outputFrequentVertices):
        """The function ``findAllOnlyOneVertex`` iterates through a graph database to find frequent vertices based on a minimum support threshold, storing the results and optionally removing infrequent vertices.

        Parameters
        ----------
        graphDb
            The ``graphDb`` parameter refers to a graph database that the algorithm is operating on.
        outputFrequentVertices
            The ``outputFrequentVertices`` parameter is a boolean flag that determines whether single vertices should be included in the output or not.
        """
        self.frequentVertexLabels = []
        labelM = {} 
        for g in graphDb:
            for v in g.getNonPrecalculatedAllVertices():
                if v.getEdgeList():
                    vLabel = v.getLabel()
                    labelM.setdefault(vLabel, set()).add(g.getId())
        # Check each label for frequency against the minimum support threshold
        for label, tempSupG in labelM.items():                
            self._recordCandidate(((0, 0, label, label, -1),))
            sup = len(tempSupG)
            if sup >= self.minSup:
                self.frequentVertexLabels.append(label)
                if outputFrequentVertices:
                    tempD = _ab.DFSCode()
                    tempD.add(_ab.ExtendedEdge(0, 0, label, label, -1))
                    self.frequentSubgraphs.append(_ab.FrequentSubgraph(tempD, tempSupG, sup))
            elif GSpan.eliminate_infrequent_vertices:
                for graphId in tempSupG:
                    g = graphDb[graphId]
                    g.removeInfrequentLabel(label)
                    self.infrequentVerticesRemovedCount += 1


    def removeInfrequentVertexPairs(self, graphDb):
        """The function ``removeInfrequentVertexPairs`` processes a graph database by removing infrequent vertex pairs and edge labels based on specified support thresholds.

        Parameters
        ----------
        graphDb
            The ``graphDb`` parameter refers to a graph database that the algorithm is operating on.
        """
        alreadySeenPair = None
        matrix = None
        mapEdgeLabelToSupport = None
        alreadySeenEdgeLabel = None


        if GSpan.eliminate_infrequent_edge_labels:
            matrix = _ab.SparseTriangularMatrix()
            alreadySeenPair = set() # To avoid double counting pairs in the same graph

        if GSpan.eliminate_infrequent_edge_labels:
            mapEdgeLabelToSupport = {}
            alreadySeenEdgeLabel = set() # To avoid double counting edge labels in the same graph

        for g in graphDb:
            vertices = g.getAllVertices()

            # Check each vertex and its edges for infrequent pairs and labels
            for v1 in vertices:
                labelV1 = v1.getLabel()

                for edge in v1.getEdgeList():
                    v2 = edge.another(v1.getId())
                    labelV2 = g.getVLabel(v2)

                    # Track vertex label pairs for infrequency analysis
                    if GSpan.eliminate_infrequent_edge_labels:
                        pair = self.Pair(labelV1, labelV2)
                        if pair not in alreadySeenPair:
                            matrix.incrementCount(labelV1, labelV2)
                            alreadySeenPair.add(pair)

                    # Track edge labels for infrequency analysis
                    if GSpan.eliminate_infrequent_edge_labels:
                        edgeLabel = edge.getEdgeLabel()
                        if edgeLabel not in alreadySeenEdgeLabel:
                            alreadySeenEdgeLabel.add(edgeLabel)
                            edgeSupport = mapEdgeLabelToSupport.get(edgeLabel, 0)
                            mapEdgeLabelToSupport[edgeLabel] = edgeSupport + 1

            if GSpan.eliminate_infrequent_vertex_pairs:
                alreadySeenPair.clear()
            if GSpan.eliminate_infrequent_edge_labels:
                alreadySeenEdgeLabel.clear()

        if GSpan.eliminate_infrequent_vertex_pairs:
            matrix.removeInfrequentEntriesFromMatrix(self.minSup)

        if GSpan.eliminate_infrequent_vertex_pairs or GSpan.eliminate_infrequent_edge_labels:
            for g in graphDb:
                vertices = g.getAllVertices()

                for v1 in vertices:
                    iterEdges = iter(v1.getEdgeList())
                    for edge in iterEdges:
                        v2 = edge.another(v1.getId())
                        labelV2 = g.getVLabel(v2)
                        count = matrix.getSupportForItems(v1.getLabel(), labelV2)

                        # Remove edges based on infrequency criteria
                        if GSpan.eliminate_infrequent_vertex_pairs and count < self.minSup:
                            v1.removeEdge(edge)
                            self.infrequentVertexPairsRemoved += 1

                        elif GSpan.eliminate_infrequent_edge_labels and \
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
        return self._runtime
    
    def getFrequentSubgraphs(self):
        """Return the frequent subgraphs found by the last call of :meth:`mine` as text.

        Returns
        -------
        str
            One block per subgraph, ``t # <id> * <support>`` followed by ``v <vertex> <label>`` and
            ``e <vertex> <vertex> <label>`` lines, with the labels of the input file.
        """
        blocks = []
        for i, subgraph in enumerate(self.frequentSubgraphs):
            blocks.append('\n'.join([f"t # {i} * {subgraph.support}"] + self._subgraphLines(subgraph)))
        return '\n'.join(blocks)

    def getPatterns(self):
        """Return the frequent subgraphs found by the last call of :meth:`mine`, as the other miners of PAMI do.

        Returns
        -------
        dict
            One entry per subgraph, in the order of :meth:`getFrequentSubgraphs`: the key is the tuple of its
            ``v <vertex> <label>`` and ``e <vertex> <vertex> <label>`` lines, with the labels of the input file, and
            the value its support (int).
        """
        return {tuple(self._subgraphLines(subgraph)): subgraph.support for subgraph in self.frequentSubgraphs}

    def getSubgraphGraphMapping(self):
        """
        Return a list of mappings from subgraphs to the graph IDs they belong to in the format <FID, Clabel, GIDs[]>.
        """
        mappings = []
        for i, subgraph in enumerate(self.frequentSubgraphs):
            mapping = {
                "FID": i,
                "Clabel": str(subgraph.dfsCode),
                "GIDs": list(subgraph.setOfGraphsIds)
            }
            mappings.append(mapping)
        return mappings

    def saveSubgraphsByGraphId(self, oFile):
        """
        Save subgraphs by graph ID as a flat transaction, such that each row represents the graph ID and each row can contain multiple subgraph IDs.
        """
        graphToSubgraphs = {}
        
        for i, subgraph in enumerate(self.frequentSubgraphs):
            for graphId in subgraph.setOfGraphsIds:
                if graphId not in graphToSubgraphs:
                    graphToSubgraphs[graphId] = []
                graphToSubgraphs[graphId].append(i)

        graphToSubgraphs = {k: graphToSubgraphs[k] for k in sorted(graphToSubgraphs)}

        with open(oFile, 'w') as f:
            for _, subgraphIds in graphToSubgraphs.items():
                f.write(f"{' '.join(map(str, subgraphIds))}\n")


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) == 4:
        _ap = GSpan(_sys.argv[1], _sys.argv[3])
        _ap.mine()
        print("Total number of Frequent Subgraphs:", len(_ap.frequentSubgraphs))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python gspan.py inputFile outputFile minSup")
        _sys.exit(1)
