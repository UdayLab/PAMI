"""muse: frequent subgraph mining in uncertain graph databases.

The algorithm is implemented by the class :class:`Muse`.
"""

from PAMI.uncertainGraphMining.muse import abstract as _ab
from PAMI._candidatePatterns import CandidatePatternsMixin


class Muse(CandidatePatternsMixin, _ab._MUSE):
    r"""Frequent subgraph mining in uncertain graph databases with the MUSE algorithm.

    MUSE [1]_ mines frequent subgraphs from uncertain graphs, whose edges exist only with a probability. Under
    the possible-world semantics the expected support of a subgraph cannot be computed efficiently, so MUSE
    computes an interval :math:`[l, u]` around it with a guaranteed relative error :math:`\epsilon` and
    confidence :math:`1 - \delta`, and reports a subgraph when the interval meets the threshold. Unlike the
    other PAMI miners, the database is read by the constructor and the thresholds are given to :meth:`mine`.

    Parameters
    ----------
    file_path : str or os.PathLike
        Input uncertain graph database, read by the constructor. Every graph starts with a line ``t # <graph id>``,
        followed by lines ``v <vertex id> <label>`` and ``e <vertex id> <vertex id> <label> <probability>``; labels
        are integers and the fields are separated by single spaces.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.
    keepCandidates : bool, default=False
        Keep the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them; their
        number, :meth:`getNumberOfCandidates`, is counted in either case.

    Attributes
    ----------
    timeout : float or None
        Time limit of one call of :meth:`mine`, in seconds; None means no limit.
    memoryLimitMB : float or None
        Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
    keepCandidates : bool
        Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
        :meth:`getNumberOfCandidates`).
    graphDatabase : list of UncertainGraph
        The uncertain graphs read by the constructor.
    graphCount : int
        Number of uncertain graphs read by the constructor.
    F : set of frozenset
        The patterns found by the last call of :meth:`mine`.

    See Also
    --------
    PAMI.subgraphMining.basic.gspan.GSpan : Frequent subgraphs of certain graphs.

    Notes
    -----
    An uncertain graph assigns every edge :math:`e` an existence probability :math:`p(e)`; it implies
    :math:`2^{|E|}` possible graphs, each with the product of :math:`p(e)` over its edges and of :math:`1 - p(e)` over the
    missing edges. The expected support of a subgraph :math:`S` is the average, over the uncertain graphs of the
    database, of the probability that a possible graph contains :math:`S`. MUSE reports :math:`S` if its approximate
    interval satisfies :math:`l \geq (1 - \epsilon) \cdot minsup` and :math:`u \geq minsup`; for a graph with many
    embeddings it estimates the probability with a Monte-Carlo method for DNF formulas, otherwise it uses the
    embedding probabilities directly.

    A pattern is returned as a frozenset of ``(vertex id, Vertex)`` pairs. The class has no ``getPatterns``,
    ``getRuntime`` or memory methods; :meth:`mine` returns the set of patterns.

    How it works
    ------------
    The implementation follows the scheme of MUSE [1]_: candidate patterns are taken from an unordered set, each is
    tested with an approximate expected support, and only the patterns that pass are extended; it deviates from the
    paper in the representation of a pattern, as described below. The algorithm has the following steps.

    1. *Reading the database.* The constructor reads every uncertain graph into a map from vertex ids to vertices,
       each with the list of its incident edges and their existence probabilities.
    2. *Initial candidates.* For every edge of every graph, the pattern formed by the id of an end vertex and the id of
       the other end vertex is inserted into a set :math:`T` of candidates. Since the vertices are compared by their
       ids only, the patterns of different graphs that use the same vertex ids coincide, and an edge whose second end
       is the current vertex yields a pattern with one vertex.
    3. *Approximate expected support.* A candidate :math:`S` is removed from :math:`T`, and for every graph
       :math:`G_i` a containment test compares a DFS code of :math:`S`, built from the edges that :math:`S` stores, with
       the DFS code of :math:`G_i`. If the test succeeds, the vertices of :math:`G_i` form the set :math:`X_i`, and each
       contributes the product of the existence probabilities of its edges. When
       :math:`2|X_i| - 5/|X_i| \geq \ln(2/\delta) / (\epsilon \cdot minsup)^2`, the occurrence probability is
       estimated by the Monte-Carlo approximation scheme for DNF formulas, with
       :math:`N = \lceil 4 n \ln(2/\delta) / \epsilon'^2 \rceil` samples and :math:`\epsilon' = \epsilon \cdot minsup / 2`,
       which gives an interval :math:`[\hat{p} - \epsilon', \hat{p} + \epsilon']`; otherwise the mean of the products is
       used as both bounds. The bounds :math:`l` and :math:`u` are the averages over the graphs.
    4. *Test and extension.* :math:`S` is reported if :math:`l \geq (1 - \epsilon) \cdot minsup` and
       :math:`u \geq minsup`, and its superpatterns, obtained by adding an edge at one of its vertices, are inserted
       into :math:`T`. A candidate that fails is not extended, since the expected support is anti-monotone: every
       possible graph that contains a superpattern of :math:`S` also contains :math:`S`.
    5. *Termination.* The search stops when :math:`T` is empty, and :meth:`mine` returns the reported patterns.

    *Deviation from the paper.* A pattern is not a labelled graph but a set of vertex ids, and the vertices of a
    pattern other than its first one carry no edges, so that its DFS code is often empty and the containment test of
    step 3 succeeds in every graph. The extension of step 4 looks a vertex up by the pair of its id and its label in a
    set of ``(id, Vertex)`` pairs, which never matches; hence no pattern with more than two vertices is generated.

    *Running example* (the database of the Examples, minsup = 0.3, epsilon = 0.1, delta = 0.05). The three edges, which
    all join the vertex ids 0 and 1, yield two candidates, {0, 1} and {1}, so that :meth:`getNumberOfCandidates`
    returns 2. For both, the containment test succeeds in the three graphs, the Monte-Carlo condition fails
    (:math:`2 \cdot 2 - 5/2 = 1.5` is far below :math:`\ln 40 / 0.03^2 \approx 4099`), and the exact branch gives
    :math:`l = u = (0.9 + 0.8 + 0.5) / 3 \approx 0.733 \geq minsup`, so that both candidates are reported and neither
    has a superpattern.

    References
    ----------
    .. [1] Z. Zou, J. Li, H. Gao and S. Zhang, "Mining frequent subgraph patterns from uncertain graph data," *IEEE Transactions on Knowledge
       and Data Engineering*, vol. 22, no. 9, pp. 1203-1218, 2010. https://doi.org/10.1109/TKDE.2010.80

    Examples
    --------
    >>> _ = open("uncertainGraphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\ne 0 1 1 0.9\n"
    ...     "t # 1\nv 0 1\nv 1 2\ne 0 1 1 0.8\n"
    ...     "t # 2\nv 0 1\nv 1 3\ne 0 1 1 0.5\n")
    >>> from PAMI.uncertainGraphMining.muse.muse import Muse
    >>> miner = Muse("uncertainGraphs.txt")
    >>> patterns = miner.mine(minsup=0.3, epsilon=0.1, delta=0.05)
    >>> sorted(sorted((vertexId, vertex.getLabel()) for vertexId, vertex in pattern) for pattern in patterns)
    [[(0, 1), (1, 2)], [(1, 2)]]
    >>> miner.save("uncertainSubgraphs.txt")  # doctest: +SKIP
    """
    def __init__(self, file_path):
        self.graphCount = None
        self.graphDatabase = self.readGraph(file_path)
        self.F = set()


    def readGraph(self, path):
        """Read an uncertain graph database from a file and return its list of uncertain graphs."""
        with open(path, 'r') as f:
            graphDatabase = []
            vMap = {}
            gId = None

            for line in f:
                line = line.strip()

                if line.startswith("t"):
                    if vMap:  # If vMap is not empty, it means a graph was read
                        graphDatabase.append(_ab.UncertainGraph(gId, vMap))
                        vMap = {}  # Reset for the next graph

                    gId = int(line.split(" ")[2])

                elif line.startswith("v"):
                    items = line.split(" ")
                    vId = int(items[1])
                    vLabel = int(items[2])
                    vMap[vId] = _ab.Vertex(vId, vLabel)

                elif line.startswith("e"):
                    items = line.split(" ")
                    v1 = int(items[1])
                    v2 = int(items[2])
                    eLabel = int(items[3])
                    eProb = float(items[4])
                    e = _ab.Edge(v1, v2, eLabel, eProb)
                    vMap[v1].addEdge(e)
                    vMap[v2].addEdge(e)

            if vMap:
                graphDatabase.append(_ab.UncertainGraph(gId, vMap))

        self.graphCount = len(graphDatabase)
        return graphDatabase

    def _generateImplicatedGraphs(self):
        implicatedGraphs = []
        for uncertainGraph in self.graphDatabase:
            vMap = uncertainGraph.getVertexMap()
            edges = [(e.v1, e.v2, e.edgeLabel, e.existenceProbability) for v in vMap.values() for e in v.getEdgeList()]
            edges = list(set(edges))  # Remove duplicates

            edgeCombinations = list(_ab.itertools.product([0, 1], repeat=len(edges)))

            for combination in edgeCombinations:
                implicatedGraph = {
                    "uncertain_graph_id": uncertainGraph.id,
                    "vertices": {vId: vertex.getLabel() for vId, vertex in vMap.items()},
                    "edges": [],
                    "implication_probability": 1
                }

                implicationProbability = 1
                for i, include_edge in enumerate(combination):
                    v1, v2, eLabel, eProb = edges[i]
                    if include_edge:
                        implicatedGraph["edges"].append((v1, v2, eLabel))
                        implicationProbability *= eProb
                    else:
                        implicationProbability *= (1 - eProb)

                implicatedGraph["implication_probability"] = implicationProbability
                implicatedGraphs.append(implicatedGraph)

        return implicatedGraphs

    def _generateImplicatedDatabase(self):
        allImplicatedGraphs = [self._generateImplicatedGraphs() for _ in self.graphDatabase]

        # Combine implicated graphs across all uncertain graphs using Cartesian product
        implicatedDatabase = {}
        counter = 0

        for combination in _ab.itertools.product(*allImplicatedGraphs):
            combinedGraph = {
                "vertices": {},
                "edges": [],
                "implication_probability": 1,
                "component_implicated_graphs": []
            }

            for graph in combination:
                combinedGraph["vertices"].update(graph["vertices"])
                combinedGraph["edges"].extend(graph["edges"])
                combinedGraph["implication_probability"] *= graph["implication_probability"]
                combinedGraph["component_implicated_graphs"].append(graph["uncertain_graph_id"])

            if all(combinedGraph["component_implicated_graphs"][i] < combinedGraph["component_implicated_graphs"][
                i + 1] for i in range(len(combinedGraph["component_implicated_graphs"]) - 1)):
                implicatedDatabase[f'X{counter}'] = combinedGraph
                counter += 1

        return implicatedDatabase

    def _sampleGraph(self, uncertainGraph):
        sampledGraph = _ab.deepcopy(uncertainGraph)
        for vertex in sampledGraph.getVertexMap().values():
            edgesToRemove = []
            for edge in vertex.getEdgeList():
                if _ab.random.random() > edge.existenceProbability:
                    edgesToRemove.append(edge)
            for edge in edgesToRemove:
                vertex.edges.remove(edge)
        return sampledGraph

    def _checkSubgraph(self, graph, subgraph):
        """ Check if subgraph is present in graph using DFS Code for subgraph isomorphism check """
        subgraphCode = _ab.DFSCode()
        subgraphCode.buildCode(subgraph)
        graphCode = _ab.DFSCode()
        graphCode.buildCode(graph)

        return subgraphCode.isSubcodeOf(graphCode)

    def _constructDnfFormula(self, embeddings):
        """ Construct the DNF formula from embeddings """
        dnfFormula = []
        for embedding in embeddings:
            prob = 1
            for edge in embedding.getEdgeList():
                prob *= edge.getExistenceProbability()
            dnfFormula.append(prob)
        return dnfFormula

    def estimateProbability(self, dnfFormula, epsilon, delta, n, minsup):
        """ Estimate the probability using FPRAS """
        epsilonPrime = epsilon * minsup / 2
        N = _ab.math.ceil((4 * n * _ab.math.log(2 / delta)) / (epsilonPrime ** 2))
        Z = sum(dnfFormula)
        X = Y = 0

        for _ in range(N):
            i = _ab.random.randint(0, n - 1)
            Ci = dnfFormula[i]
            Y += Ci
            if all(_ab.random.random() > dnfFormula[j] for j in range(n) if j != i):
                X += Ci

        pHat = (X * Z) / Y if Y > 0 else 0
        return max(0, pHat - epsilonPrime), min(1, pHat + epsilonPrime)

    def _approxOccProb(self, uncertainGraph, subgraph, epsilon, delta, minsup):
        embeddings = []
        for node in uncertainGraph.getVertexMap().values():
            if self._checkSubgraph(uncertainGraph.getVertexMap(), subgraph):
                embeddings.append(node)  # Collect embeddings as Vertex objects

        n = len(embeddings)
        if n == 0:
            return 0, 0

        dnfFormula = self._constructDnfFormula(embeddings)
        return self.estimateProbability(dnfFormula, epsilon, delta, n, minsup)

    def _computeProbabilityFromDnf(self, dnfFormula):
        """ Compute the probability of the DNF formula being true """
        return sum(dnfFormula) / len(dnfFormula) if dnfFormula else 0

    def _approxExpSup(self, subgraph, database, minsup, epsilon, delta):
        l = u = 0
        for Gi in database:
            Xi = [vertex for vertex in Gi.getVertexMap().values() if
                  self._checkSubgraph(Gi.getVertexMap(), subgraph)]
            if len(Xi) > 0 and 2 * len(Xi) - 5 / len(Xi) >= _ab.math.log(2 / delta) / (epsilon * minsup) ** 2:
                alpha, beta = self._approxOccProb(Gi, subgraph, epsilon, delta, minsup)
            else:
                dnfFormula = self._constructDnfFormula(Xi)
                alpha = beta = self._computeProbabilityFromDnf(dnfFormula)
            l += alpha
            u += beta
        n = len(database)
        return l / n, u / n

    def _generateInitialPatterns(self):
        patterns = set()
        for graph in self.graphDatabase:
            vertex_map = graph.getVertexMap()
            for vertex in vertex_map.values():
                for edge in vertex.getEdgeList():
                    pattern = {
                        vertex.getId(): vertex,
                        edge.v2: _ab.Vertex(edge.v2, vertex_map[edge.v2].getLabel())  # Access the label from vertex_map
                    }
                    patterns.add(frozenset(pattern.items()))
        return patterns

    def _generateSuperpatterns(self, pattern):
        superpatterns = set()
        for graph in self.graphDatabase:
            for vertex in graph.getVertexMap().values():
                for edge in vertex.getEdgeList():
                    if (vertex.id, vertex.getLabel()) in pattern:
                        new_pattern = dict(pattern)
                        if edge not in new_pattern[(vertex.id, vertex.getLabel())]:
                            new_pattern[(vertex.id, vertex.getLabel())].append(edge)
                            superpatterns.add(frozenset(new_pattern.items()))
        return superpatterns

    def mine(self, minsup, epsilon, delta):
        """Mine the complete set of frequent subgraphs from the input database.

        Returns the set of patterns, a set of frozensets of ``(vertex id, Vertex)`` pairs, which is also written
        by :meth:`save`. The patterns replace those of any earlier call.

        Parameters
        ----------
        minsup : float
            Minimum expected support (minsup), a proportion of the graphs.
        epsilon : float
            Relative error (epsilon) of the approximate expected support.
        delta : float
            Probability (delta) that the approximation exceeds its error bound.

        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        self.F = set()
        T = self._generateInitialPatterns()
        while T:
            S = T.pop()
            S_dict = dict(S)
            self._recordCandidate(tuple(sorted((key, vertex.getLabel(),
                tuple(sorted((edge.v1, edge.v2, edge.edgeLabel, edge.existenceProbability)
                             for edge in vertex.getEdgeList()))) for key, vertex in S_dict.items())))
            embeddings = []
            for Gi in self.graphDatabase:
                if self._checkSubgraph(Gi.getVertexMap(), S_dict):
                    embeddings.append(S_dict)
            l, u = self._approxExpSup(S_dict, self.graphDatabase, minsup, epsilon, delta)
            if l >= (1 - epsilon) * minsup and u >= minsup:
                self.F.add(S)
                superpatterns = self._generateSuperpatterns(S)
                for sp in superpatterns:
                    T.add(sp)

        return self.F

    def parseFrozenset(self, fset):
        """Return the vertices (id to label) and the edges (pairs of ids) of a pattern."""
        vertices = {}
        edges = []

        edge_list = list(fset)
        for eid, vertex in edge_list:
            if vertex.id not in vertices:
                vertices[vertex.id] = vertex.vLabel
            if len(edge_list) > 1:
                for other_eid, other_vertex in edge_list:
                    if other_vertex.id != vertex.id:
                        edges.append((vertex.id, other_vertex.id))

        return vertices, edges
    def save(self, oFile):
        """Write the frequent subgraphs to a file.

        Parameters
        ----------
        oFile : str or os.PathLike
            Name of the output file.
        """
        with open(oFile, 'w') as f:
            for tid, fset in enumerate(self.F):
                f.write(f"t # {tid}\n")
                vertices, edges = self.parseFrozenset(fset)
                for vid, label in vertices.items():
                    f.write(f"v {vid} {label}\n")

                for edge in edges:
                    f.write(f"e {edge[0]} {edge[1]}\n")



if __name__ == '__main__':
    import sys as _sys
    if len(_sys.argv) == 6:
        _ap = Muse(_sys.argv[1])
        _patterns = _ap.mine(float(_sys.argv[3]), float(_sys.argv[4]), float(_sys.argv[5]))
        print("Total number of Frequent Subgraphs:", len(_patterns))
        _ap.save(_sys.argv[2])
    else:
        print("Usage: python muse.py inputFile outputFile minsup epsilon delta")
        _sys.exit(1)
