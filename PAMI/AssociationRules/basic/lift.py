"""lift: association rules filtered by lift.

The algorithm is implemented by the class :class:`lift`.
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
     Copyright (C)  2021 Rage Uday Kiran
     
"""

from PAMI.AssociationRules.basic import abstract as _ab
from deprecated import deprecated
# increase reucursion depth
import os
import sys
sys.setrecursionlimit(10**4)
from itertools import combinations
from itertools import combinations
import os, time, psutil, pandas as pd, validators, urllib.request as urlopen


from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO


def _reaches(value, threshold):
    """Whether a measure reaches its threshold, up to floating-point rounding.

    The measures are ratios or differences of supports, so that a rule whose measure equals the threshold in exact
    arithmetic may evaluate to a value just below it (e.g. 0.7999999999999999 for 0.8); a tolerance of 1e-12, relative
    to the threshold, keeps such a rule, while it is far smaller than the difference between two distinct values
    of a measure computed from supports.
    """
    return value >= threshold - 1e-12 * max(1.0, abs(threshold))


def _subsetSupport(patterns, subset):
    """Return the support of ``subset``, which must be one of the input patterns."""
    try:
        return patterns[subset]
    except KeyError:
        raise KeyError("The pattern %r, a subset of an input pattern, is not in the input; the input must hold every "
                       "subset of its patterns, e.g. the complete set of frequent patterns, not only the closed, "
                       "maximal or top-k ones" % (subset,)) from None


def _readSupport(value):
    """Return a support read from a file or a data frame: an int if it is written as an integer, else a float."""
    if isinstance(value, str):
        value = value.strip()
        return float(value) if any(c in value for c in '.eE') else int(value)
    if float(value).is_integer() and not isinstance(value, float):
        return int(value)
    return float(value)


def _toProportions(fp, dbLen, countLines):
    """Divide the supports by the number of transactions if they are counts, i.e., if any exceeds 1 or all are ints."""
    if not fp or not (any(v > 1 for v in fp.values()) or all(isinstance(v, int) for v in fp.values())):
        return {k: float(v) for k, v in fp.items()}
    denom = dbLen or countLines()
    if not denom:
        raise ValueError("The supports of the input are counts: give dbLen (or dbFile), the number of transactions "
                         "of the database, to convert them into proportions")
    return {k: v / denom for k, v in fp.items()}


class lift(CandidatePatternsMixin):
    r"""Association rule mining with the lift measure.

    The class derives the association rules whose lift reaches a user-specified minimum lift (minLift) from a set of
    frequent patterns. The lift, introduced as *interest* by Brin et al. [1]_, is the ratio of the observed support of a
    rule to the support expected if the antecedent and the consequent were independent; a lift above 1 indicates a
    positive correlation. Unlike confidence, it is symmetric in the antecedent and the consequent and needs supports
    expressed as proportions.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Frequent patterns with their supports: the name or URL of a file, or a data frame. Each line of a file is
        ``item1<sep>item2...:support``, as written by the ``save`` method of the frequent-pattern miners in text
        format; a data frame has a column whose name contains ``pattern`` (items joined by ``sep``) and one whose
        name contains ``support``, as returned by ``getPatternsAsDataFrame``. Every subset of a pattern must be in
        the input, which holds when the input is the complete set of frequent patterns.
    minLift : float
        Minimum lift (minLift), a number greater than 0, without an upper bound; 1 means independence.
    sep : str, default='\t'
        Separator of the items of a pattern in the input, and of the items of a rule in the output.
    dbLen : int or None, default=None
        Number of transactions of the database from which the patterns were mined. It converts supports that are
        counts into proportions.
    dbFile : str or None, default=None
        Name or URL of that database, used only if ``dbLen`` is None: its number of non-empty lines is the number of
        transactions.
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

    Validity constraints
    --------------------
    .. important::

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("lift", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
       value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
       PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minLift``: a number in (0, inf).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``dbLen``: None or an int of at least 1 (transactions; None counts the lines of dbFile).
       - ``dbFile``: a file name or URL, used only when dbLen is None.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    confidence : Rules filtered by confidence.
    leverage : Rules filtered by leverage.

    Notes
    -----
    Let :math:`TDB` be a transactional database of :math:`n` transactions and let :math:`sup(X)` be the support of a
    pattern :math:`X`. An association rule :math:`A \Rightarrow C` relates two disjoint non-empty patterns, the
    antecedent :math:`A` and the consequent :math:`C`, whose union :math:`A \cup C` is frequent. With supports expressed as proportions, the lift of the rule is

    .. math::

       lift(A \Rightarrow C) = \frac{sup(A \cup C)}{sup(A) \cdot sup(C)},

    and the rule is reported if :math:`lift(A \Rightarrow C) \geq minLift`.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    The class reads the frequent patterns with their supports, converts the supports into proportions, and tests
    every rule that can be formed by splitting a pattern into an antecedent and a consequent, without reading the
    transactional database. The algorithm has the following steps.

    1. *Reading the patterns.* The patterns of the input are stored in a dictionary from the pattern, a tuple of
       items sorted by name, to its support.
    2. *Conversion into proportions.* If a support exceeds 1, or every support is written as an integer, the
       supports are taken as counts and divided by ``dbLen``; if ``dbLen`` is None, by the number of non-empty lines
       of ``dbFile``; and if both are None, :meth:`mine` raises :class:`ValueError`, since the number of
       transactions is unknown. The supports stored with the rules are therefore proportions.
    3. *Enumerating the rules.* For every pattern :math:`X` of two or more items, every non-empty proper subset
       :math:`A \subset X` is taken as the antecedent and :math:`C = X \setminus A` as the consequent, which gives
       :math:`2^{|X|} - 2` candidate rules per pattern; each is a candidate.
    4. *Lift test.* The supports of :math:`A` and :math:`C` are looked up in the dictionary; they are present since
       every subset of a frequent pattern is frequent, provided the input is the complete set of frequent patterns
       (otherwise :class:`KeyError` is raised). The rule is kept if
       :math:`sup(X) / (sup(A) \cdot sup(C)) \geq minLift`.
    5. *Termination.* After the last pattern, the kept rules are returned by :meth:`getAssociationRules`.

    Since lift is symmetric in the antecedent and the consequent, :math:`A \Rightarrow C` and
    :math:`C \Rightarrow A` have the same value, and both are tested. Lift is not anti-monotone in the
    size of the rule, so no rule is pruned: :meth:`getNumberOfCandidates` equals
    :math:`\sum_{|X| \geq 2} (2^{|X|} - 2)`.

    *Running example* (the frequent patterns of the Examples, mined at minSup = 2, ``dbLen`` = 5, minLift = 0.8).
    The supports are counts, so they are divided by 5: bread 1.0, milk 0.8, butter 0.6, (bread, milk) 0.8,
    (bread, butter) 0.6, (butter, milk) 0.4 and (bread, butter, milk) 0.4. The three 2-patterns and the 3-pattern
    give 12 candidate rules. Every rule with bread alone on one side has lift 1, since :math:`sup(\{bread\}) = 1`,
    and every other rule has lift :math:`0.4 / (0.6 \cdot 0.8) \approx 0.833`; all 12 rules reach minLift = 0.8.

    References
    ----------
    .. [1] S. Brin, R. Motwani, J. D. Ullman and S. Tsur, "Dynamic itemset counting and implication rules for market basket
       data," in *Proc. ACM SIGMOD*, 1997, pp. 255-264. https://doi.org/10.1145/253260.253325

    Examples
    --------
    The rules are derived from the frequent patterns of the running example of the frequent-pattern miners, mined
    with minSup = 2 and written to a file; ``dbLen`` gives the number of transactions:

    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    >>> fp = FPGrowth(db, minSup=2)
    >>> fp.mine()
    Frequent patterns were generated successfully using frequentPatternGrowth algorithm
    >>> fp.save("frequentPatterns.txt")
    >>> from PAMI.AssociationRules.basic.lift import lift
    >>> miner = lift("frequentPatterns.txt", minLift=0.8, dbLen=5)
    >>> miner.mine()
    Association rules successfully generated
    >>> for antecedent, consequent, support, value in sorted(miner.getAssociationRules()):
    ...     print(antecedent, "->", consequent, support, round(value, 3))
    ('bread',) -> ('butter',) 0.6 1.0
    ('bread',) -> ('butter', 'milk') 0.4 1.0
    ('bread',) -> ('milk',) 0.8 1.0
    ('bread', 'butter') -> ('milk',) 0.4 0.833
    ('bread', 'milk') -> ('butter',) 0.4 0.833
    ('butter',) -> ('bread',) 0.6 1.0
    ('butter',) -> ('bread', 'milk') 0.4 0.833
    ('butter',) -> ('milk',) 0.4 0.833
    ('butter', 'milk') -> ('bread',) 0.4 1.0
    ('milk',) -> ('bread',) 0.8 1.0
    ('milk',) -> ('bread', 'butter') 0.4 0.833
    ('milk',) -> ('butter',) 0.4 0.833

    Since bread occurs in every transaction, every rule with bread alone on one side has lift 1, whereas butter and
    milk are slightly negatively correlated (0.4 / (0.6 * 0.8) = 0.833).

    From a terminal, the program reads the patterns from ``inputFile`` and writes the rules to ``outputFile``; the
    optional ``sep`` is the separator of the items, and the optional ``dbLen`` the number of transactions (required if
    the supports are counts):

    .. code-block:: console

       $ python -m PAMI.AssociationRules.basic.lift inputFile outputFile minLift [sep [dbLen]]
    """

    # _minLift = float()
    # _startTime = float()
    # _endTime = float()
    # _iFile = " "
    # _oFile = " "
    # _Sep = " "
    # _memoryUSS = float()
    # _memoryRSS = float()
    # _associationRules = {}

    def __init__(self,
                 iFile,                 # frequent patterns (DataFrame | file | URL)
                 minLift: float,
                 sep: str = "\t",
                 dbLen: int | None = None,
                 dbFile: str | None = None):
        """
        Parameters
        ----------
        iFile   : frequent-pattern source (DataFrame, path, or URL).
        minLift : float   – minimum lift threshold.
        sep     : str     – item delimiter in text files (default '\\t').
        dbLen   : int     – #transactions **if you know it already**.
        dbFile  : str     – path/URL of the original DB; used only when
                            supports are absolute counts and dbLen is None.
        """
        self._iFile  = iFile
        self._minLift = minLift
        self._sep     = sep
        self._dbLen   = dbLen
        self._dbFile  = dbFile

        # internal
        self._frequentPatterns  = {}   # {pattern(tuple): support(float)}
        self._associationRules  = []   # [(ante, cons, supXY, lift)]

        self._startTime = self._endTime = 0.0
        self._memoryUSS = self._memoryRSS = 0.0

    def _count_db_lines(self) -> int:
        if not self._dbFile:  # caller didn't supply
            return 0
        fh = (_dbIO.openUrl(self._dbFile, self._sep)
              if validators.url(self._dbFile)
              else _dbIO.openDatabase(self._dbFile, self._sep))
        with fh:
            return sum(1 for ln in fh if ln.strip())

    def _readPatterns(self):
        fp = {}  # scratch

        # ▲ DataFrame ----------------------------------------------------
        if isinstance(self._iFile, pd.DataFrame):
            pat_col = next((c for c in self._iFile.columns if 'pattern' in str(c).lower()), None)
            sup_col = next((c for c in self._iFile.columns if 'support' in str(c).lower()), None)
            if pat_col is None or sup_col is None:
                missing = [text for text, column in (('Patterns', pat_col), ('Support', sup_col)) if column is None]
                raise ValueError(_dbIO.missingColumnsMessage(
                    'lift', 'frequent-pattern', list(self._iFile.columns), missing, ['Patterns', 'Support'],
                    note=' (any names that contain pattern and support)'))
            for pat, sup in zip(self._iFile[pat_col], self._iFile[sup_col]):
                fp[tuple(sorted(str(pat).split(self._sep)))] = _readSupport(sup)

        # ▲ File / URL ---------------------------------------------------
        else:
            fh = (_dbIO.openUrl(self._iFile, self._sep)
                  if validators.url(self._iFile)
                  else _dbIO.openDatabase(self._iFile, self._sep))
            with fh:
                for line in fh:
                    if not line.strip():
                        continue
                    line = line.decode() if not isinstance(line, str) else line
                    items, sup = [s.strip() for s in line.strip().split(':', 1)]
                    pat = tuple(sorted(it for it in items.split(self._sep) if it))
                    fp[pat] = _readSupport(sup)

        # the supports become proportions; counts are divided by the number of transactions
        self._frequentPatterns = _toProportions(fp, self._dbLen, self._count_db_lines)



    def mine(self):
        """Derive the association rules whose lift reaches the threshold from the input patterns.

        The rules replace those of any earlier call and are read with :meth:`getAssociationRules`,
        :meth:`getAssociationRulesAsDataFrame` or :meth:`save`.

        Raises
        ------
        KeyError
            If a subset of an input pattern is not in the input (e.g. if the input holds only the closed, maximal or
            top-k patterns).
        ValueError
            If the supports are counts and neither ``dbLen`` nor ``dbFile`` is given.
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        self._startTime = time.time()
        self._readPatterns()
        self._associationRules = []

        for itemset, sup_xy in self._frequentPatterns.items():
            if len(itemset) < 2:
                continue
            for r in range(1, len(itemset)):
                for ante in combinations(itemset, r):
                    ante = tuple(sorted(ante))
                    cons = tuple(sorted(set(itemset) - set(ante)))
                    self._recordCandidate((ante, cons))
                    pa   = _subsetSupport(self._frequentPatterns, ante)
                    pb   = _subsetSupport(self._frequentPatterns, cons)
                    lift_val = sup_xy / (pa * pb)          # ← correct formula
                    if _reaches(lift_val, self._minLift):
                        self._associationRules.append((ante, cons, sup_xy, lift_val))

        self._endTime   = time.time()
        proc            = psutil.Process(os.getpid())
        self._memoryUSS = proc.memory_full_info().uss
        self._memoryRSS = proc.memory_info().rss
        print("Association rules successfully generated")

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

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """

        return self._endTime - self._startTime

    def getAssociationRulesAsDataFrame(self):
        """Return the association rules as a data frame, one row per rule.

        Returns
        -------
        pandas.DataFrame
            Columns ``Antecedent`` and ``Consequent`` (the items joined by ``sep``), ``Support`` (the support of their
            union) and ``Lift`` (float).
        """
        rows = [{"Antecedent": self._sep.join(a),
                 "Consequent": self._sep.join(c),
                 "Support":    s,
                 "Lift":       l}
                for a, c, s, l in self._associationRules]
        return pd.DataFrame(rows)

    def save(self, outFile: str, fileFormat: str = "csv"):
        """Write the association rules to a file.

        A text file starts with a header line and holds one rule per line, ``antecedent -> consequent : support :
        lift``, with the items joined by ``sep``; the other formats hold the data frame of
        :meth:`getAssociationRulesAsDataFrame`.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``,
            ``'jsonl'`` or ``'xlsx'``; csv, tsv and txt are written as text.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveTable(self.getAssociationRulesAsDataFrame(), outFile, fileFormat)
            return
        with open(outFile, 'w', encoding='utf-8') as f:
            f.write(f"Antecedent{self._sep}Consequent{self._sep}Support{self._sep}Lift\n")
            for a, c, s, l in self._associationRules:
                f.write(f"{self._sep.join(a)} -> {self._sep.join(c)} : {s} : {l}\n")


    def getAssociationRules(self):
        """Return the association rules found by :meth:`mine`.

        Returns
        -------
        list of tuple
            One tuple ``(antecedent, consequent, support, lift)`` per rule: the antecedent and the consequent
            are sorted tuples of str, ``support`` is the support of their union and ``lift`` (float) the
            lift of the rule.
        """
        return self._associationRules

    def getPatterns(self):
        """Return the association rules found by :meth:`mine` as a dictionary, as the other miners of PAMI do.

        Returns
        -------
        dict
            One entry per rule of :meth:`getAssociationRules`: the key is the pair ``(antecedent, consequent)`` of
            sorted tuples of str and the value the pair ``(support, lift)``, the support of their union and the
            lift (float) of the rule.
        """
        return {(antecedent, consequent): (support, value)
                for antecedent, consequent, support, value in self._associationRules}

    def printResults(self):
        """Print the number of association rules, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of Association Rules:", len(self.getAssociationRules()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


if __name__ == "__main__":
    _ap = str()
    if 4 <= len(_ab._sys.argv) <= 6:
        if len(_ab._sys.argv) == 6:
            _ap = lift(_ab._sys.argv[1], float(_ab._sys.argv[3]), _ab._sys.argv[4], int(_ab._sys.argv[5]))
        if len(_ab._sys.argv) == 5:
            _ap = lift(_ab._sys.argv[1], float(_ab._sys.argv[3]), _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = lift(_ab._sys.argv[1], float(_ab._sys.argv[3]),sep='\t')
        _ap.mine()
        print("Total number of Association Rules:", len(_ap.getAssociationRules()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.AssociationRules.basic.lift inputFile outputFile minLift [sep [dbLen]]")
        _ab._sys.exit(1)
