"""muse: frequent subgraph mining in uncertain graph databases.

The algorithm is implemented by the class :class:`Muse`.
"""

import math as _math
import time as _time
import warnings as _warnings

import numpy as _np
import psutil as _psutil

from PAMI.uncertainGraphMining.muse import abstract as _ab
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI.subgraphMining.basic.gspan import GSpan as _GSpan
from PAMI.subgraphMining.basic.dfsCode import DFSCode as _DFSCode
from PAMI.subgraphMining.basic.extendedEdge import ExtendedEdge as _ExtendedEdge
from PAMI.subgraphMining.basic.graph import Graph as _Graph
from PAMI.subgraphMining.basic.vertex import Vertex as _Vertex
from PAMI.subgraphMining.basic.edge import Edge as _Edge
from PAMI._parameterNames import renamedParameters as _renamedParameters

# gSpan's minimum-DFS-code test (isCanonical) depends only on its argument, so one instance without mining state
# serves every Muse object
_CANONICAL = _GSpan.__new__(_GSpan)

_MODES = ('auto', 'exact', 'approximate')

# rounding allowance of the threshold tests: an expected support that equals minsup in exact arithmetic may be
# computed a few units in the last place below it (0.3 / 3 < 0.1 in floating point)
_TOLERANCE = 1e-12

# the Karp-Luby samples are drawn in batches of at most this many truth values
_BATCH_CELLS = 1 << 22


def _minimalClauses(clauses):
    """Drop every clause that contains another clause (absorption: C or (C and D) = C)."""
    ordered = sorted(set(clauses), key=len)
    kept = []
    for clause in ordered:
        if not any(other <= clause for other in kept):
            kept.append(clause)
    return frozenset(kept)


def _components(clauses):
    """Split a set of clauses into groups that share no variable."""
    groups = []
    for clause in clauses:
        merged = [clause]
        variables = set(clause)
        rest = []
        for group, groupVariables in groups:
            if groupVariables & variables:
                merged.extend(group)
                variables |= groupVariables
            else:
                rest.append((group, groupVariables))
        groups = rest + [(merged, variables)]
    return [frozenset(group) for group, _ in groups]


def dnfProbability(clauses, probabilities):
    """Return the exact probability that a monotone DNF formula is satisfied.

    Parameters
    ----------
    clauses : iterable of iterable of int
        The clauses; every clause is the set of the variables (edge indices) that must be true.
    probabilities : sequence of float
        Probability of every variable being true; the variables are independent.

    Returns
    -------
    float
        The probability of the disjunction of the clauses, 0 if there is no clause.
    """
    certain = {x for clause in clauses for x in clause if probabilities[x] >= 1.0}
    reduced = []
    for clause in clauses:
        clause = frozenset(clause) - certain
        if not clause:
            return 1.0
        reduced.append(clause)
    memo = {}

    def solve(cls):
        if not cls:
            return 0.0
        if len(cls) == 1:
            value = 1.0
            for x in next(iter(cls)):
                value *= probabilities[x]
            return value
        if cls in memo:
            return memo[cls]
        parts = _components(cls)
        if len(parts) > 1:
            # Pr(F1 or ... or Fk) = 1 - prod(1 - Pr(Fi)) for formulas without common variables
            missing = 1.0
            for part in parts:
                missing *= 1.0 - solve(part)
            value = 1.0 - missing
        else:
            counts = {}
            for clause in cls:
                for x in clause:
                    counts[x] = counts.get(x, 0) + 1
            pivot = min(counts, key=lambda x: (-counts[x], x))
            # Shannon expansion: Pr(F) = p(x) Pr(F | x true) + (1 - p(x)) Pr(F | x false)
            ifFalse = frozenset(clause for clause in cls if pivot not in clause)
            ifTrue = []
            satisfied = False
            for clause in cls:
                rest = clause - {pivot}
                if not rest:
                    satisfied = True
                    break
                ifTrue.append(rest)
            whenTrue = 1.0 if satisfied else solve(_minimalClauses(ifTrue))
            p = probabilities[pivot]
            value = p * whenTrue + (1.0 - p) * solve(ifFalse)
        memo[cls] = value
        return value

    return solve(_minimalClauses(reduced))


def karpLubyEstimate(clauses, probabilities, samples, rng):
    """Estimate the probability of a monotone DNF formula with the Karp-Luby-Madras estimator.

    A clause :math:`C_i` is drawn with probability :math:`Pr(C_i) / Z`, :math:`Z = \\sum_j Pr(C_j)`, and a truth
    assignment is drawn from the distribution of the variables conditioned on :math:`C_i`; the trial succeeds if
    no clause before :math:`C_i` is satisfied. The estimate is :math:`Z` times the fraction of successful trials.

    Parameters
    ----------
    clauses : list of frozenset of int
        The clauses of the formula.
    probabilities : sequence of float
        Probability of every variable being true.
    samples : int
        Number of trials, N.
    rng : numpy.random.Generator
        The random number generator.

    Returns
    -------
    float
        The estimate of the probability of the formula.
    """
    variables = sorted({x for clause in clauses for x in clause})
    position = {x: k for k, x in enumerate(variables)}
    n, m = len(clauses), len(variables)
    incidence = _np.zeros((n, m), dtype=bool)
    for i, clause in enumerate(clauses):
        incidence[i, [position[x] for x in clause]] = True
    q = _np.array([probabilities[x] for x in variables], dtype=float)
    clauseProbability = _np.array([_math.prod(probabilities[x] for x in clause) for clause in clauses])
    z = float(clauseProbability.sum())
    weights = clauseProbability / z
    lengths = incidence.sum(axis=1).astype(_np.float32)
    # a float32 product (BLAS) counts the true variables of every clause exactly, since m < 2^24
    clauseMatrix = incidence.T.astype(_np.float32)
    batch = max(1, _BATCH_CELLS // max(m, n))
    successes = 0
    remaining = samples
    while remaining > 0:
        size = min(batch, remaining)
        remaining -= size
        chosen = rng.choice(n, size=size, p=weights)
        world = (rng.random((size, m)) < q) | incidence[chosen]
        # clause j is satisfied by a sample if all its variables are true
        satisfied = (world.astype(_np.float32) @ clauseMatrix) == lengths
        successes += int(_np.count_nonzero(_np.argmax(satisfied, axis=1) == chosen))
    return z * successes / samples


class Muse(CandidatePatternsMixin, _ab._MUSE):
    r"""Frequent subgraph mining in uncertain graph databases with the MUSE algorithm.

    MUSE (Mining Uncertain Subgraph pattErns) [1]_ mines frequent subgraph patterns from a database of uncertain
    graphs, whose edges exist only with a probability. Under the possible-world semantics a pattern is frequent if its
    expected support reaches a user-specified threshold minSup; since computing the expected support is #P-complete,
    MUSE encloses it in an interval of width at most epsilon * minSup, built from exact or Monte-Carlo probabilities of
    DNF formulas over the embeddings of the pattern, and reports a pattern when the interval passes the test of the
    paper. Every pattern with expected support at least minSup is reported, none below (1 - epsilon) minSup is, and the
    decision between the two is arbitrary. Unlike the other PAMI miners, the database is read by the constructor and
    the thresholds are given to :meth:`mine`.

    Parameters
    ----------
    iFile : str or os.PathLike
        Input uncertain graph database, read by the constructor. Every graph starts with a line ``t # <graph id>``,
        followed by lines ``v <vertex id> <label>`` and ``e <vertex id> <vertex id> <label> <probability>``; ids and
        labels are integers, the fields are separated by white space, and the edges are undirected. Every ``t`` line
        counts as one graph, even without vertices; an edge of probability 0 is dropped, and self-loops, parallel
        edges, undeclared vertices and probabilities outside [0, 1] raise ValueError.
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
    graphDatabase : list of UncertainGraph
        The uncertain graphs read by the constructor.
    graphCount : int
        Number of uncertain graphs read by the constructor, :math:`|D|`.
    F : set of tuple
        The patterns found by the last call of :meth:`mine` (see Notes for the format).
    minSup, epsilon, delta, mode, seed
        The arguments of the last call of :meth:`mine`.
    exactComputations, approximateComputations : int
        Number of occurrence probabilities :math:`P(S \sqsubseteq G)` computed exactly and by the Monte-Carlo
        estimator in the last call of :meth:`mine` (one per pattern and graph that contains an embedding).

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("Muse", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing local file (a str or os.PathLike), in the format described under
         Parameters; a URL or a pandas DataFrame is not accepted; every edge carries an existential probability in
         [0, 1], and an edge of probability 0 is dropped.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``file_path`` (use ``iFile``), ``minsup`` of mine() (use ``minSup``) and
       ``oFile`` of save() (use ``outFile``). They are still accepted, with a DeprecationWarning, and will be
       removed in a future version.

       .. rubric:: Arguments of mine()

       ``minSup``, ``epsilon``, ``delta``, ``mode`` and ``seed`` are arguments of ``mine()``, not of the
       constructor, which therefore does not examine them; ``check`` examines them only when they are passed as
       ``mine={...}``, as in ``PAMI.constraints.check("Muse", mine={"minSup": ...})``. Each bullet states whether
       the argument is required or gives its default, as the signature of ``mine()`` does.

       - ``minSup`` (required): a number in [0, 1] (the minimum expected support, a proportion of the graphs).
       - ``epsilon`` (default 0.1): a number in [0, 1] (the relative error tolerance).
       - ``delta`` (default 0.1): a number in [0, 1] (the probability that a Monte-Carlo interval misses the
         occurrence probability).
       - ``mode`` (default 'auto'): one of 'auto', 'exact' or 'approximate'.
       - ``seed`` (default None): None or an int of at least 0; None draws a new seed in every call.

    See Also
    --------
    PAMI.subgraphMining.basic.gspan.GSpan : Frequent subgraphs of exact graphs, whose DFS codes MUSE uses.

    Notes
    -----
    *Model* [1]_. An uncertain graph :math:`G = ((V, E), \Sigma, L, P)` is an undirected graph whose vertices and
    edges carry labels :math:`L` and whose edges carry existence probabilities :math:`P : E \to (0, 1]`; the edges are
    independent. It implicates the :math:`2^{|E|}` exact graphs :math:`I` with the vertices :math:`V` and edges
    :math:`E(I) \subseteq E`, with :math:`P(G \Rightarrow I) = \prod_{e \in E(I)} P(e) \prod_{e \in E \setminus E(I)}
    (1 - P(e))`. A subgraph pattern :math:`S` is a connected labelled graph with at least one edge; it occurs in an
    exact graph :math:`I` if there is a label-preserving subgraph isomorphism from :math:`S` to :math:`I`, whose image
    is an embedding. The occurrence probability of :math:`S` in :math:`G` is :math:`P(S \sqsubseteq G) = \sum_{I :
    S \text{ occurs in } I} P(G \Rightarrow I)`, and the expected support of :math:`S` in a database :math:`D` (the
    expected value of its support over the implicated graph databases) is

    .. math:: esup(S) = \frac{1}{|D|} \sum_{G \in D} P(S \sqsubseteq G).

    *DNF formula.* If :math:`S_1, \ldots, S_n` are the embeddings of :math:`S` in the exact graph :math:`(V, E)` of
    :math:`G`, then :math:`S` occurs in an implicated graph if and only if all edges of some :math:`S_i` exist, so that
    :math:`P(S \sqsubseteq G) = Pr(F)` for the monotone DNF formula :math:`F = C_1 \lor \cdots \lor C_n`, in which
    :math:`C_i` is the conjunction of the edges of :math:`S_i`, each true with probability :math:`P(e)`.

    *Approximate set.* With minSup in [0, 1] and a relative error tolerance :math:`\epsilon \in [0, 1]`, every pattern
    with :math:`esup(S) \geq minSup` is reported and no pattern with :math:`esup(S) < (1 - \epsilon) minSup`; the
    decision is arbitrary in between. The intervals of the Monte-Carlo estimator hold with probability
    :math:`1 - \delta` each, so that these guarantees hold with that confidence; in the exact computation they are
    certain, and ``mode='exact'`` returns exactly the patterns with :math:`esup(S) \geq minSup` (up to a rounding
    allowance of :math:`10^{-12}`).

    *Output.* A pattern is the tuple of the edges of its minimum DFS code, each a tuple ``(i, j, label of i,
    label of j, edge label)`` of DFS indices and labels, in the order of PAMI's gSpan, which compares the labels of an
    edge as (label of i, label of j, edge label). :meth:`mine` returns the set of patterns; :meth:`getPatterns` maps
    them to the estimated expected supports (exact where computed exactly), :meth:`getSupportIntervals` to the
    intervals :math:`[l, u]`, and :meth:`getFrequentSubgraphs` and :meth:`save` write one block ``t # <id> *
    <expected support>`` with its ``v`` and ``e`` lines per pattern.

    How it works
    ------------
    MUSE traverses the search tree of the DFS codes depth-first with a stack, approximates the expected support of
    every pattern it pops and extends only the patterns it reports. The description and the algorithm numbers follow
    the CIKM 2009 version of [1]_, whose text was available; the journal version was not accessible for checking. The
    algorithm (Algorithm 3) has the following steps.

    1. *Reading the database.* The constructor reads the uncertain graphs; :meth:`mine` converts each into an exact
       graph of PAMI's gSpan with the index and the probability of every edge.
    2. *One-edge patterns.* Every edge yields the one-edge pattern of its labels, ``(0, 1, a, b, edge label)`` with
       :math:`a \leq b`, and these patterns are pushed on the stack.
    3. *Embeddings.* For a popped pattern :math:`S` the subgraph isomorphisms of :math:`S` in every graph are obtained
       incrementally from those of its parent, by mapping the one new edge (Appendix A of [1]_). The distinct edge
       sets of the isomorphisms are the embeddings, that is, the clauses of the DNF formula of each graph.
    4. *Occurrence probabilities* (Algorithms 1 and 2). For every graph :math:`G_i` with :math:`n` embeddings, the
       Monte-Carlo estimator is used if :math:`2^{n - 5} / n \geq \ln(2 / \delta) / (\epsilon \cdot minSup)^2`, the
       point at which its cost is lower than that of the exact computation, and otherwise :math:`P(S \sqsubseteq G_i)`
       is computed exactly, giving :math:`\alpha = \beta`. The estimator is the Karp-Luby FPRAS with
       :math:`\epsilon' = \epsilon \cdot minSup / 2` and :math:`N = \lceil 4 n \ln(2 / \delta) / \epsilon'^2 \rceil`
       samples, which returns :math:`[\hat{p} - \epsilon', \hat{p} + \epsilon']` (clipped to [0, 1]). The interval of
       :math:`esup(S)` is :math:`[l, u]` with :math:`l = \sum_i \alpha_i / |D|` and :math:`u = \sum_i \beta_i / |D|`,
       of width at most :math:`\epsilon \cdot minSup`.
    5. *Test.* :math:`S` is reported if :math:`u \geq minSup` and :math:`l \geq (1 - \epsilon) minSup` (condition 1 of
       the paper). Because the width of :math:`[l, u]` is at most :math:`\epsilon \cdot minSup`, a pattern that fails
       has :math:`u < minSup` (condition 2), so that :math:`esup(S) < minSup` and no further refinement is needed.
    6. *Extension and pruning.* The rightmost path extensions of a reported pattern are collected from its
       isomorphisms, as in gSpan, and a superpattern is pushed only if its code is its minimum DFS code (gSpan's
       canonical test), that is, if :math:`S` is its parent in the search tree. A pattern that is not reported is not
       extended: by the apriori property :math:`esup(S') \leq esup(S)` for every superpattern :math:`S'` of
       :math:`S`, since every implicated graph that contains :math:`S'` contains :math:`S`.
    7. *Termination.* The search ends when the stack is empty.

    *Invariant.* Every code on the stack is the minimum DFS code of a pattern that occurs in some exact graph of the
    database, and its parent was reported; hence every pattern is examined at most once, every pattern whose
    ancestors are all reported is examined, and :meth:`getNumberOfCandidates` counts the examined patterns (each
    once, when its expected support is computed). Non-minimal codes are discarded before their expected support is
    computed and are not counted.

    *Exact computation.* The paper evaluates :math:`Pr(F)` by inclusion-exclusion over the :math:`2^n - 1`
    conjunctions of clauses, after splitting :math:`F` into subformulas without common variables, for which
    :math:`Pr(F) = 1 - \prod_k (1 - Pr(F_k))`. The implementation computes the same probability with this split and
    a Shannon expansion :math:`Pr(F) = P(x) Pr(F|_{x = 1}) + (1 - P(x)) Pr(F|_{x = 0})` on the most frequent edge,
    with memoisation and absorption of clauses; the value is identical, needs no :math:`2^n` terms and has no
    cancellation error.

    *Deviation in the estimator.* The pseudocode of Algorithm 1 in the CIKM version of [1]_ draws the clause
    uniformly and weights every sample with its probability (and its line 10 reads "for all :math:`1 \leq j \leq
    i`", for which no sample could succeed). The implementation uses the estimator of Karp and Luby [2]_, which the
    paper cites as its FPRAS; its guarantee :math:`Pr(|\hat{p} - Pr(F)| \leq \epsilon' Pr(F)) \geq 1 - \delta`
    for the same :math:`N` follows from the zero-one estimator theorem of [3]_, since the success probability of a
    sample is :math:`Pr(F) / Z \geq 1 / n`. A clause is drawn with probability :math:`Pr(C_i) / Z`, :math:`Z =
    \sum_j Pr(C_j)`, the other edges are drawn from their probabilities, and :math:`\hat{p} = Z X / N`, where
    :math:`X` counts the samples in which no clause before :math:`C_i` holds.
    ``mode='approximate'`` uses the estimator for every graph and ``mode='exact'`` never; ``seed`` makes it
    reproducible.

    *Running example* (the database of the Examples, minSup = 0.25, epsilon = 0.1, delta = 0.1; vertex labels 1 and
    2, all edge labels 0). Graph 0 has the vertices 1, 2, 2, 1 and the edges 0-1 (0.5), 1-2 (0.5) and 0-3 (1.0);
    graph 1 has the vertices 1, 2, 2 and the edges 0-1 (0.8) and 0-2 (0.6). Every graph has at most two embeddings,
    and :math:`2^{2 - 5} / 2 = 0.0625` is far below :math:`\ln 20 / 0.025^2 \approx 4793`, so that all probabilities
    are computed exactly (``exactComputations`` is 8). The one-edge patterns are 1-1, 1-2 and 2-2. The pattern 1-2
    has one embedding in graph 0 (0.5) and two in graph 1, :math:`F = x_{01} \lor x_{02}` with
    :math:`Pr(F) = 1 - 0.2 \cdot 0.4 = 0.92`, so that :math:`esup = (0.5 + 0.92) / 2 = 0.71`; 1-1 has
    :math:`esup = (1.0 + 0) / 2 = 0.5` and 2-2 has :math:`0.5 / 2 = 0.25`, and all three are reported. The canonical
    extensions are the path 2-1-1 (0.5 / 2 = 0.25, reported), its extension 2-2-1-1 (0.125), and the patterns
    2-1-2 (:math:`0.8 \cdot 0.6 / 2 = 0.24`) and 1-2-2 (0.125) of 1-2, which fail; 2-1-2 lies in
    [(1 - epsilon) minSup, minSup) = [0.225, 0.25), where the decision is free, and is rejected because its
    probability is exact. Four patterns are reported, and :meth:`getNumberOfCandidates` returns 7.

    References
    ----------
    .. [1] Z. Zou, J. Li, H. Gao and S. Zhang, "Mining frequent subgraph patterns from uncertain graph data," *IEEE
       Transactions on Knowledge and Data Engineering*, vol. 22, no. 9, pp. 1203-1218, 2010.
       https://doi.org/10.1109/TKDE.2010.80. The algorithm first appeared as "Frequent subgraph pattern mining on
       uncertain graph data," in *Proc. ACM CIKM*, 2009, pp. 583-592, https://doi.org/10.1145/1645953.1646028.
    .. [2] R. M. Karp and M. Luby, "Monte-Carlo algorithms for enumeration and reliability problems," in *Proc. 24th
       IEEE Symposium on Foundations of Computer Science (FOCS)*, 1983, pp. 56-64. https://doi.org/10.1109/SFCS.1983.35
    .. [3] R. M. Karp, M. Luby and N. Madras, "Monte-Carlo approximation algorithms for enumeration problems,"
       *Journal of Algorithms*, vol. 10, no. 3, pp. 429-448, 1989. https://doi.org/10.1016/0196-6774(89)90038-2

    Examples
    --------
    >>> _ = open("uncertainGraphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
    ...     "t # 1\nv 0 1\nv 1 2\nv 2 2\ne 0 1 0 0.8\ne 0 2 0 0.6\n")
    >>> from PAMI.uncertainGraphMining.muse.muse import Muse
    >>> miner = Muse("uncertainGraphs.txt")
    >>> patterns = miner.mine(minSup=0.25, epsilon=0.1, delta=0.1, seed=0)
    >>> for pattern, esup in sorted(miner.getPatterns().items()):
    ...     print(pattern, round(esup, 6))
    ((0, 1, 1, 1, 0),) 0.5
    ((0, 1, 1, 1, 0), (1, 2, 1, 2, 0)) 0.25
    ((0, 1, 1, 2, 0),) 0.71
    ((0, 1, 2, 2, 0),) 0.25
    >>> miner.getNumberOfCandidates()
    7

    Every pattern is its minimum DFS code: ``((0, 1, 1, 1, 0), (1, 2, 1, 2, 0))`` is the path 1-1-2 with edge
    labels 0. The text form numbers the patterns in the order in which they were found:

    >>> print(miner.getFrequentSubgraphs().split("t # 2")[0])
    t # 0 * 0.5
    v 0 1
    v 1 1
    e 0 1 0
    t # 1 * 0.25
    v 0 1
    v 1 1
    v 2 2
    e 0 1 0
    e 1 2 0
    <BLANKLINE>
    >>> miner.save("uncertainSubgraphs.txt")  # doctest: +SKIP
    """

    @_renamedParameters('file_path')
    def __init__(self, iFile):
        self.graphCount = 0
        self.graphDatabase = self.readGraph(iFile)
        self.F = set()
        self._patterns = {}
        self._runtime = 0.0
        self._memoryUSS = 0.0
        self._memoryRSS = 0.0
        self.minsup = self.epsilon = self.delta = None
        self.mode = 'auto'
        self.seed = None
        self.exactComputations = 0
        self.approximateComputations = 0

    def readGraph(self, path):
        """Read an uncertain graph database from a file and return its list of uncertain graphs.

        Every line ``t # <id>`` starts a graph, which counts in the database even if it has no vertex; an edge with
        probability 0 exists in no possible world and is dropped.

        Raises
        ------
        ValueError
            If an edge joins a vertex to itself, repeats a pair of vertices, uses an undeclared vertex, or has a
            probability outside [0, 1].
        """
        graphDatabase = []
        vMap = None
        gId = None
        pairs = set()
        with open(path, 'r') as f:
            for number, line in enumerate(f, 1):
                items = line.split()
                if not items:
                    continue
                if items[0] == 't':
                    if vMap is not None:
                        graphDatabase.append(_ab.UncertainGraph(gId, vMap))
                    vMap = {}
                    pairs = set()
                    gId = int(items[2]) if len(items) > 2 else len(graphDatabase)
                elif items[0] == 'v':
                    if vMap is None:
                        raise ValueError(f"line {number}: vertex before the first 't' line")
                    vId = int(items[1])
                    vMap[vId] = _ab.Vertex(vId, int(items[2]))
                elif items[0] == 'e':
                    if vMap is None:
                        raise ValueError(f"line {number}: edge before the first 't' line")
                    v1, v2, eLabel, eProb = int(items[1]), int(items[2]), int(items[3]), float(items[4])
                    if v1 not in vMap or v2 not in vMap:
                        raise ValueError(f"line {number}: edge between undeclared vertices")
                    if v1 == v2:
                        raise ValueError(f"line {number}: self-loops are not supported")
                    if (min(v1, v2), max(v1, v2)) in pairs:
                        raise ValueError(f"line {number}: parallel edges are not supported")
                    if not 0.0 <= eProb <= 1.0:
                        raise ValueError(f"line {number}: existence probability {eProb} outside [0, 1]")
                    pairs.add((min(v1, v2), max(v1, v2)))
                    if eProb == 0.0:
                        continue
                    e = _ab.Edge(v1, v2, eLabel, eProb)
                    vMap[v1].addEdge(e)
                    vMap[v2].addEdge(e)
        if vMap is not None:
            graphDatabase.append(_ab.UncertainGraph(gId, vMap))
        self.graphCount = len(graphDatabase)
        return graphDatabase

    def _skeletons(self):
        """Return, for every uncertain graph, its exact graph (gSpan's Graph), edge indices and probabilities."""
        result = []
        for gid, uncertain in enumerate(self.graphDatabase):
            vMap = {vId: _Vertex(vId, vertex.getLabel()) for vId, vertex in uncertain.getVertexMap().items()}
            index, probabilities = {}, []
            for vertex in uncertain.getVertexMap().values():
                for e in vertex.getEdgeList():
                    key = (min(e.v1, e.v2), max(e.v1, e.v2))
                    if key in index:
                        continue
                    index[key] = len(probabilities)
                    probabilities.append(e.existenceProbability)
                    edge = _Edge(e.v1, e.v2, e.edgeLabel)
                    vMap[e.v1].addEdge(edge)
                    vMap[e.v2].addEdge(edge)
            result.append((_Graph(gid, vMap), index, probabilities))
        return result

    @staticmethod
    def _extendIsomorphisms(isoms, ee, g):
        """Extend the subgraph isomorphisms of a DFS code to the code with one more edge ee (Appendix A of [1])."""
        v1, v2, v2Label, eLabel = ee.getV1(), ee.getV2(), ee.getVLabel2(), ee.getEdgeLabel()
        extended = []
        for iso in isoms:
            m1 = iso[v1]
            if v1 < v2:
                mapped = set(iso.values())
                for x in g.getAllNeighbors(m1):
                    xId = x.getId()
                    if x.getLabel() == v2Label and xId not in mapped and g.getEdgeLabel(m1, xId) == eLabel:
                        new = dict(iso)
                        new[v2] = xId
                        extended.append(new)
            else:
                m2 = iso[v2]
                if g.isNeighboring(m1, m2) and g.getEdgeLabel(m1, m2) == eLabel:
                    extended.append(iso)
        return extended

    @staticmethod
    def _rightMostExtensions(c, isomsByGraph, graphs):
        """Collect the rightmost path extensions of a DFS code from its isomorphisms (as gSpan does)."""
        extensions = {}
        rightMost = c.getRightMost()
        for gid, isoms in isomsByGraph.items():
            g = graphs[gid][0]
            for iso in isoms:
                inverse = {gv: cv for cv, gv in iso.items()}
                mappedRm = iso[rightMost]
                rmLabel = g.getVLabel(mappedRm)
                for x in g.getAllNeighbors(mappedRm):
                    cx = inverse.get(x.getId())
                    if cx is not None and c.onRightMostPath(cx) and c.notPreOfRm(cx) and \
                            not c.containEdge(rightMost, cx):
                        ee = _ExtendedEdge(rightMost, cx, rmLabel, x.getLabel(), g.getEdgeLabel(mappedRm, x.getId()))
                        extensions[ee] = None
                mapped = set(iso.values())
                for v in c.getRightMostPath():
                    mv = iso[v]
                    vLabel = g.getVLabel(mv)
                    for x in g.getAllNeighbors(mv):
                        if x.getId() not in mapped:
                            ee = _ExtendedEdge(v, rightMost + 1, vLabel, x.getLabel(), g.getEdgeLabel(mv, x.getId()))
                            extensions[ee] = None
        return list(extensions)

    @staticmethod
    def _key(c):
        return tuple((ee.v1, ee.v2, ee.vLabel1, ee.vLabel2, ee.edgeLabel) for ee in c.getEeList())

    def _occurrenceProbability(self, clauses, probabilities, rng):
        """Return (lower, upper, estimate) of the probability that some embedding survives (Algorithm 2, lines 3-7)."""
        n = len(clauses)
        if n == 0:
            return 0.0, 0.0, 0.0
        width = self.epsilon * self.minsup
        approximate = False
        if self.mode != 'exact' and width > 0 and self.delta > 0:
            if self.mode == 'approximate':
                approximate = True
            else:
                # 2^(n - 5) / n >= ln(2 / delta) / (epsilon minsup)^2, compared in logarithms to avoid overflow
                bound = _math.log(_math.log(2.0 / self.delta) / width ** 2)
                approximate = (n - 5) * _math.log(2.0) - _math.log(n) >= bound
        if approximate:
            self.approximateComputations += 1
            half = width / 2.0
            samples = _math.ceil(4.0 * n * _math.log(2.0 / self.delta) / half ** 2)
            estimate = karpLubyEstimate(clauses, probabilities, samples, rng)
            return max(0.0, estimate - half), min(1.0, estimate + half), estimate
        self.exactComputations += 1
        value = dnfProbability(clauses, probabilities)
        return value, value, value

    def _expectedSupport(self, c, isomsByGraph, graphs, rng):
        """Return the interval [l, u] and the estimate of the expected support of a DFS code (Algorithm 2)."""
        lower = upper = estimate = 0.0
        eeList = c.getEeList()
        for gid in sorted(isomsByGraph):
            g, index, probabilities = graphs[gid]
            clauses = set()
            for iso in isomsByGraph[gid]:
                clauses.add(frozenset(index[(min(iso[ee.v1], iso[ee.v2]), max(iso[ee.v1], iso[ee.v2]))]
                                      for ee in eeList))
            alpha, beta, gamma = self._occurrenceProbability(sorted(clauses, key=sorted), probabilities, rng)
            lower += alpha
            upper += beta
            estimate += gamma
        n = self.graphCount
        return lower / n, upper / n, estimate / n

    @_renamedParameters('minsup')
    def mine(self, minSup, epsilon=0.1, delta=0.1, mode='auto', seed=None):
        """Mine the approximate set of frequent subgraph patterns from the input database.

        Returns the set of patterns found, each the tuple of the edges of its minimum DFS code; it replaces the
        patterns of any earlier call (see the class docstring for the format).

        Parameters
        ----------
        minSup : float
            Minimum expected support (minSup), a proportion in [0, 1].
        epsilon : float, default=0.1
            Relative error tolerance (epsilon) in [0, 1]: a pattern whose expected support is below
            (1 - epsilon) minSup is not reported.
        delta : float, default=0.1
            Probability (delta) in [0, 1] that one Monte-Carlo interval misses the probability it approximates.
        mode : {'auto', 'exact', 'approximate'}, default='auto'
            'auto' chooses, for every pattern and graph, the exact or the Monte-Carlo computation of the occurrence
            probability by the cost rule of the paper; 'exact' always computes it exactly; 'approximate' always
            uses the Monte-Carlo estimator (when epsilon, minSup and delta are positive).
        seed : int or None, default=None
            Seed of the random number generator of the Monte-Carlo estimator; an int makes the result reproducible.

        Raises
        ------
        ValueError
            If a threshold is outside [0, 1] or mode is unknown.
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        for name, value in (('minsup', minSup), ('epsilon', epsilon), ('delta', delta)):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        start = _time.time()
        self._resetCandidatePatterns()
        self.minsup, self.epsilon, self.delta = float(minSup), float(epsilon), float(delta)
        self.mode, self.seed = mode, seed
        self.exactComputations = self.approximateComputations = 0
        self.F = set()
        self._patterns = {}
        if self.graphCount == 0:
            self._runtime = _time.time() - start
            self._recordMemory()
            return self.F
        rng = _np.random.default_rng(seed)
        graphs = self._skeletons()

        # Step 1: the one-edge patterns, with their isomorphisms in every graph
        initial = {}
        for gid, (g, _, _) in enumerate(graphs):
            for vertex in g.vertices:
                for e in vertex.getEdgeList():
                    l1, l2 = g.getVLabel(e.v1), g.getVLabel(e.v2)
                    initial.setdefault(_ExtendedEdge(0, 1, min(l1, l2), max(l1, l2), e.getEdgeLabel()), set()).add(gid)
        stack = []
        for ee in sorted(initial, key=lambda x: (x.vLabel1, x.vLabel2, x.edgeLabel), reverse=True):
            c = _DFSCode()
            c.add(ee)
            seeds = {gid: [{0: v} for v in graphs[gid][0].findAllWithLabel(ee.vLabel1)] for gid in sorted(initial[ee])}
            stack.append((c, ee, seeds))

        minimum = (1.0 - self.epsilon) * self.minsup - _TOLERANCE
        threshold = self.minsup - _TOLERANCE
        while stack:
            # Step 2: pop a pattern, find its embeddings and approximate its expected support
            c, ee, parentIsoms = stack.pop()
            isoms = {}
            for gid, parent in parentIsoms.items():
                found = self._extendIsomorphisms(parent, ee, graphs[gid][0])
                if found:
                    isoms[gid] = found
            key = self._key(c)
            self._recordCandidate(key)
            lower, upper, estimate = self._expectedSupport(c, isoms, graphs, rng)
            # Step 3: condition 1 of the paper; otherwise the subtree of c is pruned
            if not (upper >= threshold and lower >= minimum):
                continue
            self.F.add(key)
            self._patterns[key] = (estimate, lower, upper)
            children = []
            for child in self._rightMostExtensions(c, isoms, graphs):
                newC = _DFSCode()
                for old in c.getEeList():
                    newC.add(old)
                newC.add(child)
                # Parent(S') = S if and only if the code of S' is its minimum DFS code
                if _CANONICAL.isCanonical(newC):
                    children.append((newC, child))
            children.sort(key=lambda item: self._key(item[0]), reverse=True)
            for newC, child in children:
                stack.append((newC, child, isoms))
        self._runtime = _time.time() - start
        self._recordMemory()
        return self.F

    def getPatterns(self):
        """Return the patterns of the last call of :meth:`mine` with their estimated expected supports.

        Returns
        -------
        dict
            Maps every pattern (the tuple of the edges of its minimum DFS code) to its estimated expected support.
        """
        return {key: value[0] for key, value in self._patterns.items()}

    def getSupportIntervals(self):
        """Return the patterns of the last call of :meth:`mine` with their expected-support intervals.

        Returns
        -------
        dict
            Maps every pattern to the pair (l, u) that encloses its expected support (l = u when computed exactly).
        """
        return {key: (value[1], value[2]) for key, value in self._patterns.items()}

    def getFrequentSubgraphs(self):
        """Return the patterns of the last call of :meth:`mine` as text, one block per pattern.

        Returns
        -------
        str
            Blocks ``t # <id> * <expected support>`` followed by the ``v <vertex> <label>`` and
            ``e <vertex> <vertex> <label>`` lines of the pattern, in the order in which they were found.
        """
        lines = []
        for number, (key, value) in enumerate(self._patterns.items()):
            lines.append(f"t # {number} * {value[0]!r}")
            vertices, edges = self._parse(key)
            lines.extend(f"v {v} {label}" for v, label in sorted(vertices.items()))
            lines.extend(f"e {v1} {v2} {label}" for v1, v2, label in edges)
        return "\n".join(lines)

    @staticmethod
    def _parse(key):
        vertices, edges = {}, []
        for v1, v2, l1, l2, eLabel in key:
            vertices.setdefault(v1, l1)
            vertices.setdefault(v2, l2)
            edges.append((v1, v2, eLabel))
        return vertices, edges

    def parseFrozenset(self, fset):
        """Return the vertices (DFS index to label) and the edges (index, index, label) of a pattern.

        .. deprecated::
            Patterns are no longer frozensets; use :meth:`getFrequentSubgraphs` or read the DFS-code tuple.
        """
        _warnings.warn("parseFrozenset is deprecated: patterns are DFS-code tuples", DeprecationWarning, stacklevel=2)
        return self._parse(fset)

    def getRuntime(self):
        """Return the wall-clock time of the last call of :meth:`mine`, in seconds."""
        return self._runtime

    def _recordMemory(self):
        """Store the memory of the process, for :meth:`getMemoryUSS` and :meth:`getMemoryRSS`."""
        process = _psutil.Process()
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

    @_renamedParameters('oFile')
    def save(self, outFile):
        """Write the frequent subgraphs to a file, in the format of :meth:`getFrequentSubgraphs`.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        """
        text = self.getFrequentSubgraphs()
        with open(outFile, 'w') as f:
            f.write(text + "\n" if text else "")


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
