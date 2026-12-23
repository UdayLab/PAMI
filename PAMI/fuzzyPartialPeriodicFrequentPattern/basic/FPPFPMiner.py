# FPPFP-Miner discovers the complete set of fuzzy partial periodic-frequent patterns (FPPFPs) in a fuzzy temporal
# database: the patterns of representative fuzzy terms whose fuzzy support is at least minSup and whose number of
# inter-arrival times not exceeding maxIAT (the periodic-support) is at least minPS.
#
# Reference: P. Veena, R. Uday Kiran, et al., "Efficient Discovery of Fuzzy Partial Periodic-Frequent Patterns
# Within Quantitative Temporal Databases", IEEE Transactions on Fuzzy Systems, 2025 (Algorithms 1 and 2); see also
# Chapter 4 of the dissertation of P. Veena (University of Aizu). The model is summarised in abstract.py.
#
# The algorithm
#   1. scans the database once, computes the fuzzy support and the periodic-support of every fuzzy term, selects
#      the representative term of every item, and retains the representative terms with sup >= minSup and
#      PS >= minPS (they are the FPPFPs of length one);
#   2. sorts the retained terms in support-ascending order and builds their fuzzy lists, whose entries
#      <ts, ifv, rfv> hold the degree of the term at ts and its resting fuzzy value, the largest degree of a later
#      retained term in the same transaction;
#   3. searches the enumeration tree of the retained terms depth-first. The fuzzy list of an extension P u {x} is
#      the join of FL(P) and FL({x}) on timestamps. Three strategies are applied:
#        Strategy 1: P is output if sup(P) >= minSup and PS(P) >= minPS;
#        Strategy 2: the extensions of P are not explored if the sum of its resting fuzzy values is below minSup,
#                    since this sum bounds the fuzzy support of every extension;
#        Strategy 3: the extensions of P are not explored if sup(P) < minSup or PS(P) < minPS, since both
#                    measures are anti-monotone.
#
# Fuzzy supports are compared with minSup with a tolerance of 1e-9 (see abstract.EPSILON).
#
# **Importing this algorithm into a python program**
#
#           from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner import FPPFPMiner
#
#           obj = FPPFPMiner('fuzzyTemporal.txt', minSup=2, maxIAT=2, minPS=3, sep='\t',
#                            termOrder=['G', 'M', 'UH4SG', 'UH', 'VUH', 'H'])
#
#           obj.mine()
#
#           patterns = obj.getPatterns()          # pattern -> [fuzzy support, periodic-support]
#
#           obj.save('output.txt')
#
#           print(obj.getRuntime(), obj.getMemoryRSS())
#
# **Running it from a terminal**
#
#           python3 FPPFPMiner.py <inputFile> <outputFile> <minSup> <maxIAT> <minPS> [<sep>]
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

from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.abstract import (
    EPSILON, _fuzzyPartialPeriodicFrequentPatterns)


class FPPFPMiner(_fuzzyPartialPeriodicFrequentPatterns):
    """
    :Description:  FPPFP-Miner discovers the fuzzy partial periodic-frequent patterns of a fuzzy temporal database
                   with a depth-first search over fuzzy lists that prunes on the resting fuzzy values (Strategy 2)
                   and on fuzzy support and periodic-support (Strategy 3).

    :Reference:   P. Veena, R. Uday Kiran, et al., "Efficient Discovery of Fuzzy Partial Periodic-Frequent Patterns
                  Within Quantitative Temporal Databases", IEEE Transactions on Fuzzy Systems, 2025.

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
    :param termOrder: linguistic terms from the lowest to the highest, used to break ties when the representative
                      term of an item is selected. The default orders the terms alphabetically.
    :type termOrder: list of str or None

    :Methods:

        mine()
            Mine the FPPFPs.
        getPatterns()
            pattern (terms joined by tab) -> [fuzzy support, periodic-support]
        getPatternsAsDataFrame()
            the patterns as a DataFrame
        save(oFile, fileFormat='csv')
            write the patterns, one per line, as terms:support:periodic-support
        getMemoryUSS(), getMemoryRSS(), getRuntime()
            memory in bytes after mining and runtime in seconds
        getCandidatePatterns()
            the patterns generated during the last search, including those that were not output

    **Executing the code on terminal:**
    ----------------------------------------
        Format:
                  (.venv) $ python3 FPPFPMiner.py <inputFile> <outputFile> <minSup> <maxIAT> <minPS> <sep>

        Example:
                  (.venv) $ python3 FPPFPMiner.py sampleFuzzyTemporal.txt patterns.txt 2 2 3

    **Sample run of the importing code:**
    ---------------------------------------
    .. code-block:: python

            from PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner import FPPFPMiner

            obj = FPPFPMiner('sampleFuzzyTemporal.txt', minSup=2, maxIAT=2, minPS=3)

            obj.mine()

            print("Total number of FPPFPs:", len(obj.getPatterns()))

            obj.save('patterns.txt')

    **Credits:**
    --------------
        The algorithm was proposed by P. Veena and R. Uday Kiran; this implementation follows Algorithms 1 and 2 of the
        article and Chapter 4 of the dissertation of P. Veena.
    """

    def mine(self):
        """
        Mine the complete set of FPPFPs; the result replaces that of an earlier call.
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
        print("Error! The number of input parameters do not match the total number of parameters provided")
