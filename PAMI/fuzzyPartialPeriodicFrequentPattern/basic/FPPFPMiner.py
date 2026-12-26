"""FPPFPMiner: fuzzy partial periodic-frequent pattern mining in fuzzy temporal databases.

The algorithm is implemented by the class :class:`FPPFPMiner`.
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

import sys
import time

from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.abstract import (
    EPSILON, _fuzzyPartialPeriodicFrequentPatterns)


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
        with degree 0 are ignored, and a term written twice in a line keeps its larger degree. A data frame with the
        columns ``TS``, ``Transactions`` (lists of terms) and ``fuzzyValues`` (lists of degrees) is converted to
        these lines.
    minSup : int, float or str
        Minimum fuzzy support (minSup). An int, or a str without ``.``, is a sum of membership degrees; a float, or
        a str with ``.``, is a proportion of the number of transactions.
    maxIAT : int, float or str
        Maximum inter-arrival time (maxIAT), always a duration in the unit of the timestamps.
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
    representative terms are mined. Both measures are anti-monotone, and fuzzy supports are compared with minSup with a
    tolerance of :math:`10^{-9}`.

    The algorithm (i) scans the database once, computes the fuzzy support and the periodic-support of every fuzzy term,
    selects the representative term of every item, and retains the representative terms with sup >= minSup and PS >=
    minPS, which are the FPPFPs of length one; (ii) sorts the retained terms in ascending order of support and builds
    their fuzzy lists, whose entries <ts, ifv, rfv> hold the degree of the term at ts and its resting fuzzy value, the
    largest degree of a later retained term in the same transaction; and (iii) searches the enumeration tree
    depth-first. The fuzzy list of an extension P u {x} is the join of FL(P) and FL({x}) on timestamps, and three
    strategies are applied: P is output if sup(P) >= minSup and PS(P) >= minPS (Strategy 1); the extensions of P are not
    explored if the sum of its resting fuzzy values is below minSup, since this sum bounds the fuzzy support of every
    extension (Strategy 2); and they are not explored if sup(P) < minSup or PS(P) < minPS, since both measures are
    anti-monotone (Strategy 3). The fuzzy lists are numpy arrays, and the join locates the common timestamps by binary
    search.

    The algorithm was proposed by P. Veena and R. Uday Kiran; this implementation follows Algorithms 1 and 2 of the
    article and Chapter 4 of the dissertation of P. Veena.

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
    >>> miner.representativeTerms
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
        minSup = self._minSup - EPSILON
        minPS, maxIAT = self._minPS, self._maxIAT
        final = self._finalPatterns
        for k, (term, termList) in enumerate(tail):
            pattern = prefix + (term,)
            if prefixList is not None:          # a single term was counted already by the first scan (_prepare)
                self._recordCandidate(pattern)
            fl = termList if prefixList is None else prefixList.join(termList)     # FL(Q) by Construct
            support = fl.support()
            if support < minSup:                                                 # Strategy 3 (support)
                continue
            periodicSupport = fl.periodicSupport(maxIAT)
            if periodicSupport < minPS:                                          # Strategy 3 (periodic-support)
                continue
            final['\t'.join(pattern)] = [support, periodicSupport]               # Strategy 1
            if k + 1 < len(tail) and fl.restingSum() >= minSup:                  # Strategy 2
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
