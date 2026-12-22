# FPPFPTwoPhase is the two-phase baseline for mining fuzzy partial periodic-frequent patterns (FPPFPs), against
# which FPPFP-Miner is evaluated in Chapter 4 of the dissertation of P. Veena and in the article
# "Efficient Discovery of Fuzzy Partial Periodic-Frequent Patterns Within Quantitative Temporal Databases"
# (IEEE Transactions on Fuzzy Systems, 2025).
#
# Phase 1 mines all fuzzy frequent patterns of the representative terms in the manner of FFI-Miner (J. C.-W. Lin,
# T. Li, P. Fournier-Viger, and T.-P. Hong, "A fast algorithm for mining fuzzy frequent itemsets", Journal of
# Intelligent & Fuzzy Systems, 29(6):2373-2379, 2015): a depth-first search over fuzzy lists that prunes on fuzzy support and on the sum of the resting
# fuzzy values, but ignores periodicity. It keeps the timestamp list of every fuzzy frequent pattern.
# Phase 2 computes the periodic-support of every fuzzy frequent pattern from its timestamp list and outputs the
# patterns with PS >= minPS.
#
# The representative terms are selected exactly as in FPPFP-Miner, so both algorithms return the same patterns;
# the baseline differs only in that it neither discards terms with PS < minPS nor prunes the search on
# periodic-support, and therefore evaluates every fuzzy frequent pattern.
#
# **Importing this algorithm into a python program**
#
#           from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPTwoPhase import FPPFPTwoPhase
#
#           obj = FPPFPTwoPhase('fuzzyTemporal.txt', minSup=2, maxIAT=2, minPS=3)
#
#           obj.mine()
#
#           patterns = obj.getPatterns()          # pattern -> [fuzzy support, periodic-support]
#
#           print(obj.getNumberOfFuzzyFrequentPatterns())
#
# **Running it from a terminal**
#
#           python3 FPPFPTwoPhase.py <inputFile> <outputFile> <minSup> <maxIAT> <minPS> [<sep>]
#
# **Input format**: see abstract.py (ts<sep>term<sep>...:degree<sep>...).
#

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

import numpy as np

from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.abstract import (
    EPSILON, _fuzzyPartialPeriodicFrequentPatterns)


class FPPFPTwoPhase(_fuzzyPartialPeriodicFrequentPatterns):
    """
    :Description:  Two-phase baseline for fuzzy partial periodic-frequent patterns: mine all fuzzy frequent
                   patterns of the representative terms (phase 1), then keep those whose periodic-support reaches
                   minPS (phase 2).

    :param iFile: name or URL of the input file, or a pandas DataFrame, in the fuzzy temporal format of PAMI
    :type iFile: str or pandas.DataFrame
    :param minSup: minimum fuzzy support (an int is a sum of degrees, a float a fraction of the transactions)
    :type minSup: int or float or str
    :param maxIAT: maximum inter-arrival time, in the unit of the timestamps
    :type maxIAT: int or float or str
    :param minPS: minimum periodic-support (an int is a count, a float a fraction of the transactions minus one)
    :type minPS: int or float or str
    :param sep: separator of the values in a line. The default is tab.
    :type sep: str
    :param termOrder: linguistic terms from the lowest to the highest (see FPPFPMiner)
    :type termOrder: list of str or None

    :Methods:

        mine()
            Run both phases.
        getPatterns()
            pattern (terms joined by tab) -> [fuzzy support, periodic-support]
        getNumberOfFuzzyFrequentPatterns()
            number of fuzzy frequent patterns found in phase 1
        getPatternsAsDataFrame(), save(oFile), getMemoryUSS(), getMemoryRSS(), getRuntime()
            as in FPPFPMiner

    **Sample run of the importing code:**
    ---------------------------------------
    .. code-block:: python

            from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPTwoPhase import FPPFPTwoPhase

            obj = FPPFPTwoPhase('sampleFuzzyTemporal.txt', minSup=2, maxIAT=2, minPS=3)

            obj.mine()

            print("Total number of FPPFPs:", len(obj.getPatterns()))
    """

    def mine(self):
        """
        Run phase 1 (fuzzy frequent patterns) and phase 2 (periodic-support); the result replaces that of an
        earlier call.
        """
        self._resetCandidatePatterns()
        self._startTime = time.time()
        self._finalPatterns = {}
        terms, lists = self._prepare(retainPS=False)
        sys.setrecursionlimit(max(sys.getrecursionlimit(), len(terms) + 100))
        frequent = []                                  # phase 1: (pattern, support, timestamps)
        self._frequent((), None, list(zip(terms, lists)), frequent)
        self._numberOfFuzzyFrequentPatterns = len(frequent)
        maxIAT, minPS = self._maxIAT, self._minPS     # phase 2
        for pattern, support, ts in frequent:
            periodicSupport = int(np.count_nonzero(np.diff(ts) <= maxIAT)) if len(ts) > 1 else 0
            if periodicSupport >= minPS:
                self._finalPatterns['\t'.join(pattern)] = [support, periodicSupport]
        self._finish()

    def _frequent(self, prefix, prefixList, tail, out):
        """
        Phase 1: depth-first search for the fuzzy frequent patterns with the prefix P.

        :param prefix: tuple of the terms of P (empty at the root)
        :param prefixList: FL(P), or None if P is empty
        :param tail: list of (x, FL({x})) for the retained terms x that follow the last term of P
        :param out: list to which (pattern, fuzzy support, timestamps) is appended for every fuzzy frequent pattern
        """
        minSup = self._minSup - EPSILON
        for k, (term, termList) in enumerate(tail):
            pattern = prefix + (term,)
            self._recordCandidate(pattern)
            fl = termList if prefixList is None else prefixList.join(termList)
            support = fl.support()
            if support < minSup:
                continue
            out.append((pattern, support, fl.ts))
            if k + 1 < len(tail) and fl.restingSum() >= minSup:
                self._frequent(pattern, fl, tail[k + 1:], out)

    def getNumberOfFuzzyFrequentPatterns(self):
        """:return: the number of fuzzy frequent patterns evaluated in phase 2 of the last call of mine()"""
        return getattr(self, '_numberOfFuzzyFrequentPatterns', 0)


if __name__ == "__main__":
    if len(sys.argv) in (6, 7):
        _ap = FPPFPTwoPhase(sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5], *(sys.argv[6:7]))
        _ap.mine()
        _ap.save(sys.argv[2])
        _ap.printResults()
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
