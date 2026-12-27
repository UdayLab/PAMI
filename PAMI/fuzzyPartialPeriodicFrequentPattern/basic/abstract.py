# Shared machinery of the miners of fuzzy partial periodic-frequent patterns (FPPFPs).
#
# The model is that of P. Veena et al., "Efficient Discovery of Fuzzy Partial Periodic-Frequent Patterns Within
# Quantitative Temporal Databases", IEEE Transactions on Fuzzy Systems, 2025, as defined in Chapter 4 of the
# dissertation of P. Veena (University of Aizu). The definitions are summarised here, because the miners of this
# package implement them literally:
#
#   * A fuzzy temporal database is a sequence of transactions (ts, {R: fv}), where ts is a timestamp and every
#     fuzzy term R = "item.term" (for example "a.UH") has a membership degree fv in (0, 1]. Every timestamp has at
#     most one transaction.
#   * A fuzzy pattern P is a set of fuzzy terms. It occurs at ts if all its terms have a positive degree at ts; its
#     degree at ts is the minimum of these degrees (minimum t-norm), and its fuzzy support sup(P) is the sum of its
#     degrees over the timestamps TS^P at which it occurs.
#   * The inter-arrival times of P are the differences between consecutive timestamps of TS^P (the intervals from
#     the start and to the end of the database are not inter-arrival times). An inter-arrival time is periodic if
#     it does not exceed maxIAT, and the periodic-support PS(P) is the number of periodic inter-arrival times.
#   * P is an FPPFP if sup(P) >= minSup and PS(P) >= minPS.
#   * Every item is represented by one fuzzy term, its representative term: the term of the item with the largest
#     fuzzy support; ties are broken by the larger periodic-support and then by the higher linguistic term. Only
#     patterns of representative terms are mined.
#
# Both sup and PS are anti-monotone: a superset of P occurs at a subset of TS^P, with a degree that is not larger,
# and every periodic inter-arrival time of a subset of TS^P can be mapped to a distinct periodic inter-arrival time
# of TS^P that starts at the same timestamp.
#
# **Input format** (the fuzzy temporal format of PAMI)
#
#           ts<sep>term<sep>term...:degree<sep>degree...
#
#           for example   1	a.UH	a.VUH	b.UH:0.5	0.5	0.25
#
# A term is written as item.term; the part after the last '.' is the linguistic term, so item names may contain
# dots. Lines need not be sorted by timestamp, but two lines must not have the same timestamp. Terms with degree 0
# may be written; they are ignored. If a term is written more than once in a line (for example, a station that is
# listed twice), it keeps the largest of its degrees, that is, the fuzzy union of its occurrences, so that every
# term has one degree per transaction as the model requires.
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

import os
import sys
import time
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
import psutil
import validators

from PAMI import _databaseIO as _dbIO
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI._parameterNames import deprecatedAttributes as _deprecatedAttributes, renamedParameters as _renamedParameters
from PAMI.fuzzyFrequentPattern.basic import abstract as _fuzzy


class _FuzzyList:
    """
    Fuzzy list FL(P) of a pattern P (Section "Fuzzy Lists" of the model).

    It has one entry per timestamp at which P occurs, ordered by timestamp, and is stored as three parallel numpy
    arrays, which keeps the memory per entry at 24 bytes and lets the join and the sums run in compiled code.

    :Attributes:

        ts : numpy.ndarray of int64 or float64
            timestamps at which P occurs, in increasing order
        ifv : numpy.ndarray of float64
            internal fuzzy values: the degree of P at each timestamp (minimum of the degrees of its terms)
        rfv : numpy.ndarray of float64
            resting fuzzy values: at each timestamp, the largest degree of a retained term that follows the last
            term of P in the processing order (0 if there is none). The sum of the resting fuzzy values bounds the
            fuzzy support of every extension of P.
    """

    __slots__ = ('ts', 'ifv', 'rfv')

    def __init__(self, ts, ifv, rfv):
        self.ts = ts
        self.ifv = ifv
        self.rfv = rfv

    def support(self):
        """Fuzzy support of the pattern: the sum of its internal fuzzy values."""
        return float(self.ifv.sum())

    def restingSum(self):
        """Sum of the resting fuzzy values: an upper bound of the fuzzy support of every extension."""
        return float(self.rfv.sum())

    def periodicSupport(self, maxIAT):
        """Number of inter-arrival times (differences of consecutive timestamps) that do not exceed maxPer."""
        if len(self.ts) < 2:
            return 0
        return int(np.count_nonzero(np.diff(self.ts) <= maxIAT))

    def join(self, other):
        """
        Fuzzy list of P u {x}, given self = FL(P) and other = FL({x}), where x follows the last term of P.

        The lists are joined on their timestamps; the degree of the result is the minimum of the two degrees and its
        resting fuzzy value is that of x, the appended term (Algorithm "Construct"). Both timestamp arrays are sorted
        and contain distinct values, so the common timestamps are found by binary search of the shorter list in the
        longer one, in O(min * log(max)) time.
        """
        a, b = self.ts, other.ts
        if len(a) == 0 or len(b) == 0:
            return _FuzzyList(a[:0], self.ifv[:0], self.rfv[:0])
        if len(a) <= len(b):
            pos = np.searchsorted(b, a)
            np.minimum(pos, len(b) - 1, out=pos)
            mask = b[pos] == a
            ia, ib = np.flatnonzero(mask), pos[mask]
        else:
            pos = np.searchsorted(a, b)
            np.minimum(pos, len(a) - 1, out=pos)
            mask = a[pos] == b
            ia, ib = pos[mask], np.flatnonzero(mask)
        return _FuzzyList(a[ia], np.minimum(self.ifv[ia], other.ifv[ib]), other.rfv[ib])


@_deprecatedAttributes(representativeTerms='_representativeTerms')
class _fuzzyPartialPeriodicFrequentPatterns(CandidatePatternsMixin, ABC):
    """
    :Description:  Base class of the miners of fuzzy partial periodic-frequent patterns. It reads a fuzzy temporal
                   database, selects the representative term of every item, and builds the fuzzy lists of the
                   retained terms; the subclasses implement the search.

    :param iFile: name or URL of the input file, or a pandas DataFrame, in the fuzzy temporal format of PAMI
    :type iFile: str or pandas.DataFrame
    :param minSup: minimum fuzzy support. An int, or a str without '.', is a sum of membership degrees; a float, or a
                   str with '.', is a fraction of the number of transactions.
    :type minSup: int or float or str
    :param maxPer: maximum inter-arrival time, in the unit of the timestamps (always an absolute duration)
    :type maxPer: int or float or str
    :param minPS: minimum periodic-support. An int, or a str without '.', is a number of inter-arrival times; a
                  float, or a str with '.', is a fraction of (number of transactions - 1).
    :type minPS: int or float or str
    :param sep: separator of the values in a line. The default is tab.
    :type sep: str
    :param termOrder: the linguistic terms from the lowest to the highest, for example
                      ['G', 'M', 'UH4SG', 'UH', 'VUH', 'H']. It breaks the remaining ties when the representative
                      term of an item is selected (the higher term wins). Terms that are not listed rank below the
                      listed ones, in alphabetical order. The default None orders all terms alphabetically.
    :type termOrder: list of str or None

    :Attributes:

        finalPatterns : dict
            the FPPFPs found by the last call of mine(): pattern (terms joined by tab) -> [fuzzy support,
            periodic-support]
        representativeTerms : dict
            item -> its representative term, for every item of the database
        startTime, endTime : float
            start and end of the last call of mine()
        memoryUSS, memoryRSS : float
            USS and RSS memory of the process after mining, in bytes
    """

    @_renamedParameters('maxIAT')
    def __init__(self, iFile, minSup, maxPer, minPS, sep='\t', termOrder=None):
        self._iFile = iFile
        self._minSupInput = minSup
        self._maxIATInput = maxPer
        self._minPSInput = minPS
        self._sep = sep
        self._termOrder = list(termOrder) if termOrder is not None else None
        self._finalPatterns = {}
        self._representativeTerms = {}
        self._startTime = 0.0
        self._endTime = 0.0
        self._memoryUSS = 0.0
        self._memoryRSS = 0.0

    # ------------------------------------------------------------------ input

    @staticmethod
    def _number(text):
        value = float(text)
        return int(value) if value.is_integer() and '.' not in text and 'e' not in text.lower() else value

    def _readLines(self, lines):
        """Parse the lines of a fuzzy temporal database into a list of (ts, terms, degrees)."""
        sep = self._sep
        rows = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if ':' not in line:
                raise ValueError("a line of a fuzzy temporal database must contain ':' between terms and degrees: %r"
                                 % line[:80])
            left, right = line.rsplit(':', 1)
            fields = [x.strip() for x in left.split(sep) if x.strip()]
            degrees = [float(x) for x in right.split(sep) if x.strip()]
            if len(fields) - 1 != len(degrees):
                raise ValueError("the numbers of terms and degrees differ in the line with timestamp %s" % fields[0])
            merged = {}
            for term, degree in zip(fields[1:], degrees):        # a repeated term keeps its largest degree
                if degree > merged.get(term, 0.0):
                    merged[term] = degree
            rows.append((self._number(fields[0]), list(merged), list(merged.values())))
        return rows

    def _readDatabase(self):
        source = self._iFile
        if isinstance(source, str) and validators.url(source):
            with _dbIO.openUrl(source, self._sep) as response:
                return self._readLines(line.decode('utf-8') for line in response)
        # the columns of a DataFrame are looked up by name, as the other fuzzy miners look them up
        source = _dbIO.sectionColumns(source, type(self).__name__, 'fuzzy temporal',
                                      (_dbIO.TIMESTAMP, _dbIO.TRANSACTIONS, 'fuzzyValues'))
        with _dbIO.openDatabase(source, self._sep) as stream:
            return self._readLines(stream)

    @staticmethod
    def _convert(value, total):
        """An int (or a str without '.') is used as it is; a float (or a str with '.') is a fraction of total."""
        if isinstance(value, str):
            value = float(value) if '.' in value else int(value)
        if isinstance(value, float):
            return value * total
        return value

    # ------------------------------------------------------- term selection

    def _termRank(self, term):
        """Rank of a linguistic term; a larger rank is a higher term."""
        if self._termOrder is not None and term in self._termOrder:
            return (1, self._termOrder.index(term), '')
        return (0, 0, term)

    @staticmethod
    def _split(fuzzyTerm):
        """'item.term' -> ('item', 'term'); a term without '.' is its own item."""
        if '.' in fuzzyTerm:
            item, term = fuzzyTerm.rsplit('.', 1)
            return item, term
        return fuzzyTerm, ''

    def _prepare(self, retainPS):
        """
        Read the database and build the fuzzy lists of the retained representative terms (first scan and
        construction of the fuzzy lists of Algorithm FPPFP-Miner).

        Steps:
          1. Sort the transactions by timestamp; reject two transactions with the same timestamp.
          2. In one scan, compute for every fuzzy term its fuzzy support and its periodic-support; the latter is
             incremented whenever the term occurs again within maxPer of its last occurrence.
          3. Select the representative term of every item (largest support, then larger periodic-support, then
             higher linguistic term).
          4. Retain the representative terms with sup >= minSup and, if retainPS, PS >= minPS. No pattern that
             contains another term can be an FPPFP, by the anti-monotonicity of sup and PS.
          5. Sort the retained terms in support-ascending order (ties: periodic-support ascending, then term name),
             restrict every transaction to them, and compute the internal and resting fuzzy values.

        :return: the retained terms in processing order, and their fuzzy lists
        """
        rows = self._readDatabase()
        rows.sort(key=lambda r: r[0])
        for k in range(1, len(rows)):
            if rows[k][0] == rows[k - 1][0]:
                raise ValueError("two transactions have the timestamp %s; the model allows at most one transaction "
                                 "per timestamp" % rows[k][0])
        n = len(rows)
        self._dbSize = n
        self._minSup = self._convert(self._minSupInput, n)
        maxIAT = self._maxIATInput                       # a duration in the unit of the timestamps, never a fraction
        self._maxIAT = self._number(maxIAT) if isinstance(maxIAT, str) else maxIAT
        self._minPS = self._convert(self._minPSInput, max(n - 1, 0))
        maxIAT = self._maxIAT

        # step 2: support, periodic-support and last timestamp of every fuzzy term
        sup, ps, last = {}, {}, {}
        for ts, terms, degrees in rows:
            for term, degree in zip(terms, degrees):
                if degree <= 0:
                    continue
                if term in sup:
                    sup[term] += degree
                    if ts - last[term] <= maxIAT:
                        ps[term] += 1
                else:
                    sup[term] = degree
                    ps[term] = 0
                last[term] = ts

        # step 3: representative term of every item
        # (the terms are ranked by the larger periodic-support and the higher term first, which breaks the ties of
        # the supports, and supports within their rounding errors are compared exactly)
        exactSums = _fuzzy._exactLabelSums([row[1] for row in rows], [row[2] for row in rows])
        order = sorted(sup, key=lambda term: (ps[term], self._termRank(self._split(term)[1])), reverse=True)
        best = _fuzzy._rankedRegions({term: sup[term] for term in order}, 1, n, exactSums,
                                     lambda term: self._split(term)[0])
        items = dict.fromkeys(self._split(term)[0] for term in sup)
        self._representativeTerms = {item: best[item][0] for item in items}

        # step 4: retained terms
        minPS = self._minPS
        self._threshold = _fuzzy._ExactMinSup(self._minSupInput, self._minSup, n)
        frequent = self._threshold.frequentLabels({term: sup[term] for term in self._representativeTerms.values()},
                                                  exactSums)
        retained = [term for term in frequent if not retainPS or ps[term] >= minPS]
        self._recordCandidates([(term,) for term in sup])

        # step 5: support-ascending order and fuzzy lists of the retained terms
        retained.sort(key=lambda t: (sup[t], ps[t], t))
        position = {term: k for k, term in enumerate(retained)}
        tsLists = [[] for _ in retained]
        ifvLists = [[] for _ in retained]
        rfvLists = [[] for _ in retained]
        for ts, terms, degrees in rows:
            entries = sorted((position[t], d) for t, d in zip(terms, degrees) if d > 0 and t in position)
            resting = 0.0
            for k, degree in reversed(entries):          # resting value = max degree of the later terms
                tsLists[k].append(ts)
                ifvLists[k].append(degree)
                rfvLists[k].append(resting)
                if degree > resting:
                    resting = degree
        tsType = np.int64 if all(isinstance(r[0], int) for r in rows) else np.float64
        lists = [_FuzzyList(np.asarray(t, dtype=tsType), np.asarray(i, dtype=np.float64),
                            np.asarray(r, dtype=np.float64))
                 for t, i, r in zip(tsLists, ifvLists, rfvLists)]
        return retained, lists

    # ------------------------------------------------------------------ API

    @abstractmethod
    def mine(self):
        """Mine the complete set of FPPFPs."""

    def startMine(self):
        """Same as mine(); kept for compatibility with older PAMI code."""
        self.mine()

    def _finish(self):
        self._endTime = time.time()
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def getPatterns(self):
        """
        :return: the FPPFPs: pattern (terms joined by tab) -> [fuzzy support, periodic-support]
        :rtype: dict
        """
        return self._finalPatterns

    def getPatternsAsDataFrame(self):
        """
        :return: the FPPFPs as a DataFrame with the columns Patterns, Support and PeriodicSupport
        :rtype: pandas.DataFrame
        """
        data = [[pattern.replace('\t', ' '), values[0], values[1]] for pattern, values in self._finalPatterns.items()]
        return pd.DataFrame(data, columns=['Patterns', 'Support', 'PeriodicSupport'])

    def save(self, outFile, fileFormat="csv"):
        """
        Write each pattern as terms:fuzzy support:periodic-support.

        :param outFile: name of the output file
        :type outFile: str
        :param fileFormat: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default is csv.
        :type fileFormat: str
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        with open(outFile, 'w') as f:
            for pattern, (support, periodicSupport) in self._finalPatterns.items():
                f.write('%s:%s:%s\n' % (pattern, support, periodicSupport))

    def getMemoryUSS(self):
        """:return: USS memory of the process after mining, in bytes"""
        return self._memoryUSS

    def getMemoryRSS(self):
        """:return: RSS memory of the process after mining, in bytes"""
        return self._memoryRSS

    def getRuntime(self):
        """:return: runtime of the last call of mine(), in seconds"""
        return self._endTime - self._startTime

    def printResults(self):
        """Print the number of patterns, the memory and the runtime."""
        print("Total number of Fuzzy Partial Periodic-Frequent Patterns:", len(self._finalPatterns))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())
