# GPPF_DFS mines partial periodic-frequent patterns in temporal databases in which
# several transactions may share the same timestamp.
#
# It extends PAMI's PPF_DFS (partialPeriodicFrequentPattern/basic/PPF_DFS.py).
# Differences from PPF_DFS:
#   1. Shared timestamps. Each input line is a separate transaction with its own
#      transaction identifier (tid). Patterns are joined on tids, and timestamps are
#      used only to compute periods. PPF_DFS stored timestamps in Python sets,
#      which merged transactions with equal timestamps and gave wrong supports and
#      periods.
#   2. minSup given as a proportion is relative to the number of transactions.
#      PPF_DFS multiplied it by the largest timestamp.
#   3. Candidate pruning. An extension is explored only if it is a candidate:
#      sup >= minSup and |IP| / (minSup + 1) >= minPR (probable maximum
#      periodic-ratio). PPF_DFS pruned on support only. The output is the same,
#      but the search is smaller.
#   4. Candidate items are processed in descending order of support, and one
#      extension is materialized at a time.
#
# **Importing this algorithm into a python program**
#
#           from PAMI.partialPeriodicFrequentPattern.basic.GPPF_DFS import GPPF_DFS
#
#           obj = GPPF_DFS('sampleTDB.txt', minSup=4, maxPer=3, minPR=0.75, sep='\t')
#
#           obj.mine()
#
#           patterns = obj.getPatterns()
#
#           obj.save('output.txt')
#
# **Input format**
#
#           One transaction per line: timestamp<sep>item<sep>item...
#           Several lines may carry the same timestamp. Lines need not be sorted.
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
from abc import ABC

import numpy as np
import pandas as pd
import psutil
import validators

from PAMI.partialPeriodicFrequentPattern.basic.abstract import partialPeriodicPatterns
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


class GPPF_DFS(CandidatePatternsMixin, partialPeriodicPatterns, ABC):
    """
    :**Description**:   GPPF-DFS mines the complete set of partial periodic-frequent patterns in a
                        temporal database, including databases in which several transactions share
                        a timestamp.

    :**References**:    P. Veena, V. Kattumuri, Y. Watanobe, R. U. Kiran, S. Nakamura, P. Likhitha, and K. Zettsu,
                        "A Novel Depth-First Search Algorithm for Partial Periodic-Frequent Pattern Mining in
                        Temporal Databases," IEEE Access, vol. 13, pp. 109840-109853, 2025.

    :**parameters**:    - **iFile** (*str or pd.DataFrame*) -- *Input file, URL, or DataFrame with columns 'TS' and 'Transactions'.*
                        - **minSup** (*int, float or str*) -- *Minimum support. An int is a count; a float in (0, 1] is a proportion of the number of transactions.*
                        - **maxPer** (*int, float or str*) -- *Maximum period. An int is in timestamp units; a float in (0, 1] is a proportion of the largest timestamp.*
                        - **minPR** (*float or str*) -- *Minimum periodic-ratio, between 0 and 1.*
                        - **sep** (*str*) -- *Item separator. The default is a tab.*

    :**Methods**:       - **mine()** -- *Runs the mining process.*
                        - **getPatterns()** -- *Returns {pattern: [support, periodic-ratio]}.*
                        - **save(oFile)** -- *Writes the patterns to a file.*
                        - **getPatternsAsDataFrame()**, **getMemoryUSS()**, **getMemoryRSS()**, **getRuntime()**, **printResults()**
    """

    _partialPeriodicPatterns__iFile = ' '
    _partialPeriodicPatterns__oFile = ' '
    _partialPeriodicPatterns__sep = str()
    _partialPeriodicPatterns__minSup = str()
    _partialPeriodicPatterns__maxPer = str()
    _partialPeriodicPatterns__minPR = str()
    _partialPeriodicPatterns__finalPatterns = {}
    _partialPeriodicPatterns__memoryUSS = float()
    _partialPeriodicPatterns__memoryRSS = float()
    _partialPeriodicPatterns__startTime = float()
    _partialPeriodicPatterns__endTime = float()
    __runTime = float()
    oFile = None

    # ------------------------------------------------------------------ input

    @staticmethod
    def _parseTimestamp(value):
        """Return the timestamp as an int if possible, otherwise as a float."""
        try:
            return int(value)
        except ValueError:
            return float(value)

    def _creatingItemSets(self) -> None:
        """
        Read the database into self._Database as a list of [timestamp, item, item, ...].
        Each line is one transaction; several lines may have the same timestamp.
        """
        self._Database = []
        source = self._partialPeriodicPatterns__iFile
        sep = self._partialPeriodicPatterns__sep
        if isinstance(source, str) and validators.url(source):
            with _dbIO.openUrl(source, sep) as response:
                self._readLines(line.decode("utf-8") for line in response)
        else:
            with _dbIO.openDatabase(source, sep) as stream:
                self._readLines(stream)

    def _readLines(self, lines):
        for line in lines:
            fields = [field.strip() for field in line.split(self._partialPeriodicPatterns__sep)]
            row = [field for field in fields if field]
            if row:
                self._Database.append(row)

    @staticmethod
    def _convert(value, total):
        """Convert a count (int) or a proportion (float, or str with '.') of total to a number."""
        if isinstance(value, str):
            value = float(value) if '.' in value else int(value)
        if isinstance(value, float):
            value = total * value
        return value

    # ------------------------------------------------------------- measures

    def _interestingPeriods(self, tids):
        """
        Number of interesting periods |IP| of a pattern, given its tid list (sorted numpy array).
        Periods include the first period from ts_initial = 0 and the last period to ts_final.
        Two occurrences with the same timestamp give a period of 0 (Lemma 3.3).
        """
        ts = self._tsArr[tids]
        maxPer = self._maxPeriod
        if len(ts) == 0:
            return 1 if self._tsFinal <= maxPer else 0
        count = int(np.count_nonzero(np.diff(ts, prepend=0) <= maxPer))
        if self._tsFinal - ts[-1] <= maxPer:
            count += 1
        return count

    @staticmethod
    def _intersect(a, b):
        """Intersection of two sorted arrays of distinct tids: binary search of the shorter in the longer."""
        if len(a) > len(b):
            a, b = b, a
        if len(a) == 0:
            return a
        idx = np.searchsorted(b, a)
        np.minimum(idx, len(b) - 1, out=idx)
        return a[b[idx] == a]

    def _search(self, prefix, members):
        """
        Depth-first search over equivalence classes (thesis, Algorithm 3.2).
        :param prefix: tuple of items of the prefix A
        :param members: the class M_A, a list of (item i, TID^{A u {i}}) for the candidates A u {i},
                        in the order of the candidate items
        """
        minSup = self._minSupport
        minPR = self._partialPeriodicPatterns__minPR
        bound = minSup + 1
        final = self._partialPeriodicPatterns__finalPatterns
        intersect = self._intersect
        for k in range(len(members)):
            item, tidsB = members[k]
            patternB = prefix + (item,)
            classB = []
            for m in range(k + 1, len(members)):
                other, tidsJ = members[m]
                pattern = patternB + (other,)
                self._recordCandidate(pattern)
                tids = intersect(tidsB, tidsJ)                    # TID^C = TID^B n TID^J (Lemma 3.4)
                sup = len(tids)
                if sup < minSup:
                    continue
                ip = self._interestingPeriods(tids)
                if ip / bound < minPR:                            # not a candidate (Corollary 3.1)
                    continue
                classB.append((other, tids))
                ratio = ip / (sup + 1)
                if ratio >= minPR:
                    final[pattern] = [sup, ratio]
            if classB:
                self._search(patternB, classB)

    def startMine(self):
        self.mine()

    def mine(self):
        """Mine all partial periodic-frequent patterns."""
        self._resetCandidatePatterns()
        self._partialPeriodicPatterns__startTime = time.time()
        self._creatingItemSets()
        self._partialPeriodicPatterns__finalPatterns = {}

        # Transactions in timestamp order; tids are assigned in this order (stable for equal timestamps).
        rows = [(self._parseTimestamp(line[0]), line[1:]) for line in self._Database]
        rows.sort(key=lambda row: row[0])
        self._tsOf = [ts for ts, _ in rows]
        n = len(rows)
        self._tsFinal = self._tsOf[-1] if n else 0

        # convert from the user's inputs, so that a second mine() gives the same result; a float threshold is a
        # fraction of the number of transactions (rows), for minSup and maxPer alike
        if not hasattr(self, '_minSupInput'):
            self._minSupInput = self._partialPeriodicPatterns__minSup
            self._maxPerInput = self._partialPeriodicPatterns__maxPer
            self._minPRInput = self._partialPeriodicPatterns__minPR
        self._minSupport = self._convert(self._minSupInput, n)
        self._maxPeriod = self._convert(self._maxPerInput, n)
        self._partialPeriodicPatterns__minPR = float(self._minPRInput)
        minSup = self._minSupport
        minPR = self._partialPeriodicPatterns__minPR

        # GPPF-list: item -> increasing tid list (thesis, Algorithm 3.1).
        self._tsArr = np.asarray(self._tsOf)
        tidList = {}
        for tid, (_, items) in enumerate(rows):
            for item in set(items):                       # an item counts once per transaction
                tidList.setdefault(item, []).append(tid)
        self._recordCandidates([(item,) for item in tidList])
        dtype = np.int32 if n < 2**31 else np.int64
        members = []
        for item, tids in tidList.items():
            if len(tids) < minSup:
                continue
            tids = np.asarray(tids, dtype=dtype)
            ip = self._interestingPeriods(tids)
            if ip / (minSup + 1) < minPR:
                continue
            members.append((item, tids))
            ratio = ip / (len(tids) + 1)
            if ratio >= minPR:
                self._partialPeriodicPatterns__finalPatterns[(item,)] = [len(tids), ratio]
        del tidList
        members.sort(key=lambda m: (-len(m[1]), m[0]))   # descending support, ties by item name
        sys.setrecursionlimit(max(sys.getrecursionlimit(), len(members) + 100))
        self._search((), members)
        self._partialPeriodicPatterns__finalPatterns = {
            "\t".join(k): v for k, v in self._partialPeriodicPatterns__finalPatterns.items()}

        self._partialPeriodicPatterns__endTime = time.time()
        self.__runTime = self._partialPeriodicPatterns__endTime - self._partialPeriodicPatterns__startTime
        process = psutil.Process(os.getpid())
        self._partialPeriodicPatterns__memoryUSS = process.memory_full_info().uss
        self._partialPeriodicPatterns__memoryRSS = process.memory_info().rss

    # ---------------------------------------------------------------- output

    def getMemoryUSS(self):
        """:return: USS memory consumed by the mining process"""
        return self._partialPeriodicPatterns__memoryUSS

    def getMemoryRSS(self):
        """:return: RSS memory consumed by the mining process"""
        return self._partialPeriodicPatterns__memoryRSS

    def getRuntime(self):
        """:return: runtime of the mining process in seconds"""
        return self.__runTime

    def getPatternsAsDataFrame(self):
        """:return: the patterns as a DataFrame with columns Patterns, Support, Periodic Ratio"""
        data = [[a, b[0], b[1]] for a, b in self._partialPeriodicPatterns__finalPatterns.items()]
        return pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodic Ratio'])

    def save(self, outFile, fileFormat="csv"):
        """
        Write each pattern as pattern:support:periodic-ratio.

        :param outFile: name of the output file
        :type outFile: str
        :param fileFormat: format of the output file: csv, tsv, txt, parquet, feather, json, jsonl or xlsx. The default is csv.
        :type fileFormat: str
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self.oFile = outFile
        with open(self.oFile, 'w') as f:
            for x, y in self._partialPeriodicPatterns__finalPatterns.items():
                f.write(x + ":" + str(y[0]) + ":" + str(y[1]) + "\n")

    def getPatterns(self):
        """:return: {pattern: [support, periodic-ratio]}"""
        return self._partialPeriodicPatterns__finalPatterns

    def printResults(self):
        print("Total number of Partial Periodic Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in s:", self.getRuntime())


if __name__ == '__main__':
    if len(sys.argv) in (6, 7):
        if len(sys.argv) == 7:
            ap = GPPF_DFS(sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
        else:
            ap = GPPF_DFS(sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5])
        ap.mine()
        print("Total number of Partial Periodic Frequent Patterns:", len(ap.getPatterns()))
        ap.save(sys.argv[2])
        print("Total Memory in USS:", ap.getMemoryUSS())
        print("Total Memory in RSS", ap.getMemoryRSS())
        print("Total ExecutionTime in s:", ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
