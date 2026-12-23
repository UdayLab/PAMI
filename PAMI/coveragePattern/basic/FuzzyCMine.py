"""CPU coverage-pattern mining over fuzzy transactions."""

from fractions import Fraction
from time import perf_counter

import pandas as pd
import psutil

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI.coveragePattern.basic.abstract import _coveragePatterns
from PAMI import _databaseIO as _dbIO


def _degree(value):
    degree = Fraction(str(value))
    if not 0 <= degree <= 1:
        raise ValueError("Memberships and thresholds must be in [0, 1]")
    return degree


class FuzzyCMine(CandidatePatternsMixin, _coveragePatterns):
    """Mine a local items:memberships file or a Transactions/fuzzyValues DataFrame.

    Fields on each side of the colon use sep (tab by default). Every row,
    including an empty transaction, counts in the database size. Memberships
    and the three thresholds are proportions. Items are ordered by descending
    total membership, breaking ties by first positive appearance in input order.

    getPatterns() maps ordered tuples to their unnormalized fuzzy coverage
    (the sum of transaction-wise maximum memberships), analogous to CMine counts.
    """

    def _rows(self):
        if isinstance(self._iFile, pd.DataFrame):
            # a cell holds a list, or a string of labels or memberships joined by sep, as the other miners read it
            for labels, values in self._iFile[['Transactions', 'fuzzyValues']].itertuples(
                index=False, name=None
            ):
                if isinstance(labels, str):
                    labels = [label for label in labels.split(self._sep) if label]
                if isinstance(values, str):
                    values = [value for value in values.split(self._sep) if value]
                yield labels, values
            return
        with _dbIO.openDatabase(self._iFile, self._sep) as source:
            for line in source:
                row = line.rstrip('\r\n')
                if row in ('', ':'):
                    yield [], []
                    continue
                labels, values = row.split(':')
                yield labels.split(self._sep), values.rstrip().split(self._sep)

    def mine(self):
        start = perf_counter()
        min_rf, min_cs, max_or = map(_degree, (self._minRF, self._minCS, self._maxOR))
        columns = {}
        size = 0
        for size, (labels, values) in enumerate(self._rows(), start=1):
            if len(labels) != len(values) or len(set(labels)) != len(labels):
                raise ValueError(f"Row {size} requires one membership per distinct label")
            for label, value in zip(labels, values):
                if not isinstance(label, str) or not label:
                    raise ValueError(f"Invalid item label on row {size}")
                membership = _degree(value)
                if membership:
                    columns.setdefault(label, {})[size] = membership

        totals = {item: sum(column.values()) for item, column in columns.items()}
        items = sorted((i for i in columns if totals[i] >= min_rf * size),
                       key=totals.get, reverse=True)
        min_mass = min_cs * size
        patterns = {}
        self._resetCandidatePatterns()

        def extend(prefix, covered, start_index):
            for index in range(start_index, len(items)):
                item = items[index]
                candidate = prefix + (item,)
                self._recordCandidate(candidate)
                column = columns[item]
                overlap = sum(min(covered.get(tid, 0), value)
                              for tid, value in column.items())
                if overlap > max_or * totals[item]:
                    continue
                union = covered.copy()
                for tid, value in column.items():
                    union[tid] = max(union.get(tid, 0), value)
                mass = sum(union.values())
                if mass >= min_mass:
                    patterns[candidate] = float(mass)
                extend(candidate, union, index + 1)

        extend((), {}, 0)
        self._finalPatterns = patterns
        self._endTime = perf_counter()
        self._startTime = start
        memory = psutil.Process().memory_full_info()
        self._memoryRSS, self._memoryUSS = memory.rss, memory.uss

    startMine = mine

    def getPatterns(self):
        return self._finalPatterns

    def getPatternsAsDataFrame(self):
        return pd.DataFrame(self._finalPatterns.items(), columns=['Patterns', 'Coverage'])

    def save(self, oFile, fileFormat="csv"):
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), oFile, fileFormat)
            return
        with open(oFile, 'w', encoding='utf-8') as output:
            for pattern, coverage in self._finalPatterns.items():
                output.write(f"{self._sep.join(pattern)}:{coverage}\n")

    def getRuntime(self):
        return self._endTime - self._startTime

    def getMemoryRSS(self):
        return self._memoryRSS

    def getMemoryUSS(self):
        return self._memoryUSS

    def printResults(self):
        print(f"Coverage patterns: {len(self._finalPatterns)}")
        print(f"Runtime (seconds): {self.getRuntime()}")
