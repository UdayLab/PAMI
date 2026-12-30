"""FPPFPMiner: fuzzy partial periodic-frequent pattern mining in fuzzy temporal databases.

The algorithm is implemented by the class :class:`FPPFPMiner`.
"""

__copyright__ = """
 Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import sys
import time

from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.abstract import _fuzzyPartialPeriodicFrequentPatterns


class FPPFPMiner(_fuzzyPartialPeriodicFrequentPatterns):
    r"""Fuzzy partial periodic-frequent pattern mining with the FPPFP-Miner algorithm.

    FPPFP-Miner [1]_ discovers the complete set of fuzzy partial periodic-frequent patterns (FPPFPs) of a fuzzy temporal
    database: the patterns of representative fuzzy terms whose fuzzy support reaches minSup and whose number of
    inter-arrival times not exceeding maxIAT (the periodic-support) reaches minPS. Unlike the two-phase baseline
    :class:`FPPFPTwoPhase`, it applies the periodic-support during the search, so that a pattern that is frequent but
    not partially periodic is never extended.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input fuzzy temporal database, whose membership degrees are given: the name or URL of a file, or a data
        frame. Each line of a file is ``ts<sep>term<sep>term...:degree<sep>degree...``, for example
        ``1<tab>a.UH<tab>b.UH:0.5<tab>0.25``; a term is ``item.term``, and the part after the last ``.`` is the
        linguistic term. The lines need not be sorted, but two lines with the same timestamp raise ValueError. Terms
        with degree 0 are ignored. A data frame with the
        columns ``TS``, ``Transactions`` (lists of terms) and ``fuzzyValues`` (lists of degrees) is converted to
        these lines.
    minSup : int, float or str
        Minimum fuzzy support (minSup). An int, or a str without ``.``, is a sum of membership degrees; a float, or
        a str with ``.``, is a proportion of the number of transactions.
    maxPer : int, float or str
        Maximum inter-arrival time (maxPer, formerly maxIAT), in the unit of the timestamps. An int, or a str without
        ``.``, is used as it is; a float, or a str with ``.``, is a proportion of the largest timestamp.
    minPS : int, float or str
        Minimum periodic-support (minPS). An int, or a str without ``.``, is a number of inter-arrival times; a
        float, or a str with ``.``, is a proportion of the number of transactions minus one.
    sep : str, default='\t'
        Separator of the values in a line.
    termOrder : list of str or None, default=None
        The linguistic terms from the lowest to the highest, for example ``['G', 'M', 'UH4SG', 'UH', 'VUH', 'H']``;
        it breaks the remaining ties when the representative term of an item is selected (the higher term wins).
        Terms that are not listed rank below the listed ones, in alphabetical order; None orders all terms
        alphabetically.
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

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FPPFPMiner", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the
         timestamps should not decrease from one line to the next.
       - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
         largest timestamp); a str is read as a number.
       - ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``termOrder``: a list of linguistic terms from the lowest to the highest.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

       Deprecated parameter names: ``maxIAT`` (use ``maxPer``). They are still accepted, with a DeprecationWarning,
       and will be removed in a future version.

    See Also
    --------
    FPPFPTwoPhase : Fuzzy frequent patterns first, periodic-support afterwards.
    FPFPMiner : Fuzzy periodic-frequent patterns (maximum period).

    Notes
    -----
    A fuzzy temporal database is a sequence of transactions :math:`(ts, T)`, at most one per timestamp, in which every
    fuzzy term :math:`R` (written ``item.term``) has a degree :math:`\mu_R(ts) \in (0, 1]`. A pattern :math:`P` is a set
    of fuzzy terms; it occurs at :math:`ts` if all its terms have a positive degree there, its degree is the minimum of
    these degrees, and its fuzzy support :math:`sup(P)` is the sum of its degrees over the set :math:`TS^P` of
    timestamps at which it occurs. The inter-arrival times of :math:`P` are the differences of consecutive timestamps of
    :math:`TS^P` (the intervals from the start and to the end of the database are not inter-arrival times); an
    inter-arrival time is periodic if it does not exceed maxIAT, and the periodic-support :math:`PS(P)` is the number of
    periodic inter-arrival times. :math:`P` is a fuzzy partial periodic-frequent pattern (FPPFP) if

    .. math:: sup(P) \geq minSup \quad \text{and} \quad PS(P) \geq minPS.

    Every item is represented by one fuzzy term, its representative term: the term with the largest fuzzy support, ties
    being broken by the larger periodic-support and then by the higher linguistic term (``termOrder``); only patterns of
    representative terms are mined. Both measures are anti-monotone, and a fuzzy support that equals minSup by its
    decimal values reaches it, whatever the rounding of the computed sum.

    The processing order is the ascending order of fuzzy support of the retained terms (ties by periodic-support,
    then by name). The fuzzy list :math:`FL(P)` of a pattern :math:`P` holds one entry :math:`(ts, ifv, rfv)` per
    timestamp of :math:`TS^P`: the internal fuzzy value :math:`ifv` is the degree of :math:`P` at :math:`ts`, and the
    resting fuzzy value :math:`rfv` is the largest degree at :math:`ts` of a retained term that follows the last term
    of :math:`P` in the processing order (0 if there is none). Hence :math:`sup(P) = \sum ifv`, and
    :math:`\sum rfv` bounds the fuzzy support of every extension of :math:`P`.

    The algorithm was proposed by P. Veena, V. Kattumuri, Y. Watanobe and D. Saxena [1]_; this implementation follows
    Algorithms 1 and 2 of the article and Chapter 4 of the dissertation of P. Veena.

    *Output.* :meth:`getPatterns` maps each pattern (str, the fuzzy terms of the pattern joined by a tab) to the list
    ``[fuzzy support, periodic-support]`` of the pattern. :meth:`getPatternsAsDataFrame` returns the columns
    ``Patterns`` (the fuzzy terms of the pattern joined by a space), ``Support`` and ``PeriodicSupport``.

    How it works
    ------------
    FPPFP-Miner searches the enumeration tree of the representative terms depth-first with fuzzy lists, and applies
    the fuzzy support, the periodic-support and the resting fuzzy values to prune it. The algorithm has the
    following steps.

    1. *First scan.* The transactions are sorted by timestamp (two transactions with the same timestamp raise
       :class:`ValueError`), and one scan computes, for every fuzzy term, its fuzzy support and its
       periodic-support, the latter incremented whenever the term recurs within maxIAT of its previous occurrence.
       Every fuzzy term is a candidate.
    2. *Representative terms.* For every item, the term with the largest fuzzy support is selected, ties being
       broken by the larger periodic-support and then by the higher linguistic term (``termOrder``); the selection
       is stored in the private attribute ``_representativeTerms``.
    3. *Retained terms.* The representative terms with :math:`sup \geq minSup` and :math:`PS \geq minPS` are
       retained; they are the FPPFPs of length one. No pattern that contains another term can be an FPPFP, since
       both measures are anti-monotone.
    4. *Fuzzy lists.* The retained terms are sorted in the processing order, every transaction is restricted to
       them, and a second pass over the transactions builds the fuzzy list of every retained term as three parallel
       numpy arrays (timestamps, internal and resting fuzzy values).
    5. *Depth-first search.* For a prefix :math:`P` and every later term :math:`x`, the candidate
       :math:`Q = P \cup \{x\}` receives the fuzzy list obtained by joining :math:`FL(P)` and :math:`FL(\{x\})` on
       their timestamps, located by binary search; the internal value of an entry is the minimum of the two, and its
       resting value is that of :math:`x`. Three strategies of the article are applied: :math:`Q` is output if
       :math:`sup(Q) \geq minSup` and :math:`PS(Q) \geq minPS` (Strategy 1); the extensions of :math:`Q` are not
       explored if :math:`sup(Q) < minSup` or :math:`PS(Q) < minPS` (Strategy 3); and they are not explored if
       :math:`\sum rfv < minSup` (Strategy 2). Strategy 3 is safe since both measures are anti-monotone: for
       :math:`Q \subseteq Q'`, :math:`TS^{Q'} \subseteq TS^Q` and every periodic inter-arrival time of :math:`Q'` spans
       at least one periodic inter-arrival time of :math:`Q`, so :math:`PS(Q') \leq PS(Q)`. Strategy 2 is safe since
       the degree of an extension at :math:`ts` is at most the degree of its last term, which is at most the resting
       fuzzy value of :math:`Q` at :math:`ts`.
    6. *Termination.* The search ends when no prefix can be extended, and :meth:`getPatterns` maps every FPPFP to its
       fuzzy support and periodic-support. Fuzzy supports within the rounding error of minSup are
       compared with it exactly.

    *Invariant.* Every pattern of the search is a sequence of retained terms in the processing order, and its fuzzy
    list holds exactly the timestamps at which it occurs, so every pattern is generated at most once.

    *Running example* (the database of the Examples, minSup = 1, maxIAT = 1, minPS = 2). The first scan gives a.L 2.6,
    a.M 1.4, b.M 2.2, b.H 1.8, c.L 3.8 and c.M 1.2, so the representative terms are a.L, b.M and c.L, with the
    periodic-supports 2, 2 and 3; all three are retained, in the processing order b.M, a.L, c.L. The fuzzy list of
    b.M has the timestamps 1, 2, 5 and 6, the internal values 0.6, 0.2, 0.4 and 1.0, and the resting sum 3.4, so it is
    extended. The candidate (b.M, a.L) occurs at 1, 2 and 6 with fuzzy support 0.6 + 0.2 + 0.4 = 1.2, but its
    inter-arrival times are 1 and 4, so its periodic-support is 1 and it is neither output nor extended
    (Strategy 3). The candidates (b.M, c.L), with support 2.0, and (a.L, c.L), with support 2.2, both have
    periodic-support 2 and are output, which gives five FPPFPs.

    References
    ----------
    .. [1] P. Veena, V. Kattumuri, Y. Watanobe and D. Saxena, "Efficient discovery of fuzzy partial periodic frequent
       patterns within quantitative temporal databases," *IEEE Transactions on Fuzzy Systems*, vol. 33, no. 8, pp.
       2818-2828, 2025. https://doi.org/10.1109/TFUZZ.2025.3574149

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({
    ...     "TS": [1, 2, 3, 5, 6],
    ...     "Transactions": [["a.L", "a.M", "b.M", "b.H", "c.L"],
    ...                      ["a.L", "a.M", "b.M", "b.H", "c.L", "c.M"],
    ...                      ["a.L", "a.M", "c.L", "c.M"],
    ...                      ["b.M", "b.H", "c.L"],
    ...                      ["a.L", "a.M", "b.M", "c.L", "c.M"]],
    ...     "fuzzyValues": [[0.8, 0.2, 0.6, 0.4, 1.0],
    ...                     [0.6, 0.4, 0.2, 0.8, 0.4, 0.6],
    ...                     [0.8, 0.2, 0.6, 0.4],
    ...                     [0.4, 0.6, 1.0],
    ...                     [0.4, 0.6, 1.0, 0.8, 0.2]]})
    >>> from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner import FPPFPMiner
    >>> miner = FPPFPMiner(db, minSup=1, maxIAT=1, minPS=2)
    >>> miner.mine()
    >>> for pattern, (support, periodicSupport) in sorted(miner.getPatterns().items()):
    ...     print(pattern.split("\t"), round(support, 2), periodicSupport)
    ['a.L'] 2.6 2
    ['a.L', 'c.L'] 2.2 2
    ['b.M'] 2.2 2
    ['b.M', 'c.L'] 2.0 2
    ['c.L'] 3.8 3
    >>> miner._representativeTerms
    {'a': 'a.L', 'b': 'b.M', 'c': 'c.L'}


    From a terminal, the program reads ``inputFile``, mines it and writes the patterns to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner inputFile outputFile minSup maxIAT minPS [sep]
    """

    def mine(self):
        """Mine the complete set of fuzzy partial periodic-frequent patterns from the input database.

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
        self._startTime = time.time()
        self._finalPatterns = {}
        terms, lists = self._prepare(retainPS=True)
        sys.setrecursionlimit(max(sys.getrecursionlimit(), len(terms) + 100))
        self._search((), None, list(zip(terms, lists)))
        self._finish()

    def _search(self, prefix, prefixList, tail):
        """
        Algorithm 2 (FPPFP-Miner) of the article: extend the prefix P with each term x of tail, in order.

        :param prefix: tuple of the terms of P (empty at the root)
        :param prefixList: FL(P), or None if P is empty
        :param tail: list of (x, FL({x})) for the retained terms x that follow the last term of P
        """
        threshold = self._threshold
        minPS, maxIAT = self._minPS, self._maxIAT
        final = self._finalPatterns
        for k, (term, termList) in enumerate(tail):
            pattern = prefix + (term,)
            if prefixList is not None:          # a single term was counted already by the first scan (_prepare)
                self._recordCandidate(pattern)
            fl = termList if prefixList is None else prefixList.join(termList)     # FL(Q) by Construct
            support, reached = threshold.reaches(fl.support(), lambda: fl.ifv)
            if not reached:                                                      # Strategy 3 (support)
                continue
            periodicSupport = fl.periodicSupport(maxIAT)
            if periodicSupport < minPS:                                          # Strategy 3 (periodic-support)
                continue
            final['\t'.join(pattern)] = [support, periodicSupport]               # Strategy 1
            if k + 1 < len(tail) and fl.restingSum() >= threshold.lower:         # Strategy 2
                self._search(pattern, fl, tail[k + 1:])


if __name__ == "__main__":
    if len(sys.argv) in (6, 7):
        _ap = FPPFPMiner(sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5], *(sys.argv[6:7]))
        _ap.mine()
        _ap.save(sys.argv[2])
        _ap.printResults()
    else:
        print("Usage: python -m PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner "
              "inputFile outputFile minSup maxIAT minPS [sep]")
        sys.exit(1)
