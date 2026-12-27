"""confidence: association rules filtered by confidence.

The algorithm is implemented by the class :class:`confidence`.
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

import sys

from deprecated import deprecated

from PAMI.AssociationRules.basic import abstract as _ab

sys.setrecursionlimit(10**4)
from itertools import combinations
import time, psutil, os, validators, pandas as pd, urllib.request as urlopen   # whatever you aliased as _ab.*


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


class confidence(CandidatePatternsMixin):
    r"""Association rule mining with the confidence measure.

    The class derives the association rules whose confidence reaches a user-specified minimum confidence (minConf) from a
    set of frequent patterns, as in the second step of the association-rule framework of Agrawal et al. [1]_. The
    confidence of a rule :math:`A \Rightarrow C` is the proportion of the transactions containing :math:`A` that also
    contain :math:`C`; unlike lift and leverage, it does not depend on the support of the consequent, so it needs neither
    the number of transactions nor proportions.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Frequent patterns with their supports: the name or URL of a file, or a data frame. Each line of a file is
        ``item1<sep>item2...:support``, as written by the ``save`` method of the frequent-pattern miners in text
        format; a data frame has a column whose name contains ``pattern`` (items joined by ``sep``) and one whose
        name contains ``support``, as returned by ``getPatternsAsDataFrame``. Every subset of a pattern must be in
        the input, which holds when the input is the complete set of frequent patterns.
    minConf : float
        Minimum confidence (minConf), a proportion in (0, 1].
    sep : str, default='\t'
        Separator of the items of a pattern in the input, and of the items of a rule in the output.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("confidence", ...)``, which
       raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
       ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
       (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``period``, ``k`` or
       ``periodicSupport``, and any other value outside these constraints can make the result empty or wrong
       without an error. PAMI.agent and PAMI.assistant check them before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``minConf``: a number in (0, 1].
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

    See Also
    --------
    lift : Rules filtered by lift.
    leverage : Rules filtered by leverage.
    PAMI.frequentPattern.basic.FPGrowth.FPGrowth : Produces the frequent patterns that the class reads.

    Notes
    -----
    Let :math:`TDB` be a transactional database of :math:`n` transactions and let :math:`sup(X)` be the support of a
    pattern :math:`X`. An association rule :math:`A \Rightarrow C` relates two disjoint non-empty patterns, the
    antecedent :math:`A` and the consequent :math:`C`, whose union :math:`A \cup C` is frequent. The confidence of the rule is

    .. math::

       conf(A \Rightarrow C) = \frac{sup(A \cup C)}{sup(A)},

    and the rule is reported if :math:`conf(A \Rightarrow C) \geq minConf`.

    The program was written by P. Likhitha under the supervision of Professor Rage Uday Kiran.

    How it works
    ------------
    The class reads the frequent patterns with their supports and tests every rule that can be formed by splitting
    a pattern into an antecedent and a consequent, without reading the transactional database. The algorithm has
    the following steps.

    1. *Reading the patterns.* The patterns of the input are stored in a dictionary from the pattern, a tuple of
       items sorted by name, to its support, which is used as read, so that counts and proportions give the same
       rules.
    2. *Enumerating the rules.* For every pattern :math:`X` of two or more items, every non-empty proper subset
       :math:`A \subset X` is taken as the antecedent and :math:`C = X \setminus A` as the consequent, which gives
       :math:`2^{|X|} - 2` candidate rules per pattern; each is a candidate.
    3. *Confidence test.* The support of :math:`A` is looked up in the dictionary; it is present since every subset
       of a frequent pattern is frequent, provided the input is the complete set of frequent patterns (otherwise
       :class:`KeyError` is raised). The rule is kept if :math:`sup(X) / sup(A) \geq minConf`.
    4. *Termination.* After the last pattern, the kept rules are returned by :meth:`getAssociationRules`.

    The rule-generation step of Agrawal and Srikant [2]_ prunes the consequents, since moving items from the
    antecedent to the consequent of a rule with the same :math:`X` cannot increase its confidence
    (:math:`A' \subset A` implies :math:`sup(A') \geq sup(A)`). This implementation does not apply that pruning: it
    tests every split of every pattern, so that :meth:`getNumberOfCandidates` equals
    :math:`\sum_{|X| \geq 2} (2^{|X|} - 2)`.

    *Running example* (the frequent patterns of the Examples, mined at minSup = 2, minConf = 0.7). The input holds
    bread 5, milk 4, butter 3, (bread, milk) 4, (bread, butter) 3, (butter, milk) 2 and (bread, butter, milk) 2.
    The three 2-patterns give six candidate rules and the 3-pattern gives six, so 12 candidates are tested. Among
    them, bread → milk has confidence 4/5 = 0.8 and milk → bread, butter → bread and (butter, milk) → bread have
    confidence 1, whereas, e.g., bread → butter (3/5 = 0.6) and butter → milk (2/3) are rejected; four rules are
    found.

    References
    ----------
    .. [1] R. Agrawal, T. Imieliński and A. Swami, "Mining association rules between sets of items in large databases,"
       in *Proc. ACM SIGMOD*, 1993, pp. 207-216. https://doi.org/10.1145/170035.170072
    .. [2] R. Agrawal and R. Srikant, "Fast algorithms for mining association rules," in *Proc. International
       Conference on Very Large Data Bases (VLDB)*, 1994, pp. 487-499. http://www.vldb.org/conf/1994/P487.PDF

    Examples
    --------
    The rules are derived from the frequent patterns of the running example of the frequent-pattern miners, mined
    with minSup = 2 and written to a file:

    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    >>> fp = FPGrowth(db, minSup=2)
    >>> fp.mine()
    Frequent patterns were generated successfully using frequentPatternGrowth algorithm
    >>> fp.save("frequentPatterns.txt")
    >>> from PAMI.AssociationRules.basic.confidence import confidence
    >>> miner = confidence("frequentPatterns.txt", minConf=0.7)
    >>> miner.mine()
    Association rules successfully generated
    >>> for antecedent, consequent, support, conf in sorted(miner.getAssociationRules()):
    ...     print(antecedent, "->", consequent, support, conf)
    ('bread',) -> ('milk',) 4 0.8
    ('butter',) -> ('bread',) 3 1.0
    ('butter', 'milk') -> ('bread',) 2 1.0
    ('milk',) -> ('bread',) 4 1.0
    >>> miner.getAssociationRulesAsDataFrame().columns.tolist()
    ['Antecedent', 'Consequent', 'Support', 'Confidence']

    From a terminal, the program reads the patterns from ``inputFile`` and writes the rules to ``outputFile``; the
    optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.AssociationRules.basic.confidence inputFile outputFile minConf [sep]
    """

    _minConf = float()
    _startTime = float()
    _endTime = float()
    _iFile = " "
    _oFile = " "
    _Sep = " "
    _memoryUSS = float()
    _memoryRSS = float()

    def __init__(self, iFile, minConf, sep="\t"):
        """
        :param iFile: input file name or path
        :type iFile: str
        :param minConf: minimum confidence
        :type minConf: float
        :param sep: Delimiter of input file
        :type sep: str
        """
        self._iFile = iFile
        self._minConf = minConf
        self._frequentPatterns = {}
        self._associationRules = []
        self._sep = sep

    def _readPatterns(self):
        """
        Populate self._frequentPatterns from a dataframe, URL or local text file.
        Accepted line-format in files:  item1<sep>item2 ... : support
        """
        fp = {}  # local scratch

        # ▸ dataframe input -----------------------------------------------------
        if isinstance(self._iFile, pd.DataFrame):
            pat_col = next((c for c in self._iFile.columns if 'pattern' in str(c).lower()), None)
            sup_col = next((c for c in self._iFile.columns if 'support' in str(c).lower()), None)
            if pat_col is None or sup_col is None:
                missing = [text for text, column in (('Patterns', pat_col), ('Support', sup_col)) if column is None]
                raise ValueError(_dbIO.missingColumnsMessage(
                    'confidence', 'frequent-pattern', list(self._iFile.columns), missing, ['Patterns', 'Support'],
                    note=' (any names that contain pattern and support)'))
            for pat, sup in zip(self._iFile[pat_col], self._iFile[sup_col]):
                pat = tuple(sorted(str(pat).split(self._sep)))
                fp[pat] = _readSupport(sup)

        # ▸ URL / local file input ---------------------------------------------
        else:
            fh = _dbIO.openUrl(self._iFile, self._sep) if validators.url(self._iFile) \
                else _dbIO.openDatabase(self._iFile, self._sep)
            with fh:
                for line in fh:
                    if not line.strip():
                        continue
                    line = line.decode() if not isinstance(line, str) else line
                    items, sup = line.strip().split(':')
                    pat = tuple(sorted(x.strip() for x in items.split(self._sep) if x))
                    fp[pat] = _readSupport(sup)

        self._frequentPatterns = fp

    def mine(self):
        """Derive the association rules whose confidence reaches the threshold from the input patterns.

        The rules replace those of any earlier call and are read with :meth:`getAssociationRules`,
        :meth:`getAssociationRulesAsDataFrame` or :meth:`save`.

        Raises
        ------
        KeyError
            If a subset of an input pattern is not in the input (e.g. if the input holds only the closed, maximal or
            top-k patterns).
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        self._startTime = time.time()
        self._readPatterns()
        self._associationRules = []

        for itemset, sup in self._frequentPatterns.items():
            k = len(itemset)
            if k < 2:           # singleton → no rule possible
                continue

            # all non-empty proper subsets are candidate antecedents
            for r in range(1, k):
                for antecedent in combinations(itemset, r):
                    antecedent = tuple(sorted(antecedent))
                    consequent = tuple(sorted(set(itemset) - set(antecedent)))
                    self._recordCandidate((antecedent, consequent))

                    conf = sup / _subsetSupport(self._frequentPatterns, antecedent)
                    if _reaches(conf, self._minConf):
                        self._associationRules.append(
                            (antecedent, consequent, sup, conf)
                        )

        # bookkeeping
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
            union) and ``Confidence`` (float).
        """
        rows = [
            {
                "Antecedent": self._sep.join(ante),
                "Consequent": self._sep.join(cons),
                "Support":    sup,
                "Confidence": conf,
            }
            for ante, cons, sup, conf in self._associationRules
        ]
        return pd.DataFrame(rows)

    def save(self, outFile:str, fileFormat: str = "csv"):
        """Write the association rules to a file.

        A text file starts with a header line and holds one rule per line, ``antecedent -> consequent : support :
        confidence``, with the items joined by ``sep``; the other formats hold the data frame of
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
            f.write("Antecedent -> Consequent : Support : Confidence\n")
            for ante, cons, sup, conf in self._associationRules:
                lhs = self._sep.join(ante)
                rhs = self._sep.join(cons)
                f.write(f"{lhs} -> {rhs} : {sup} : {conf:.6f}\n")

    def getAssociationRules(self):
        """Return the association rules found by :meth:`mine`.

        Returns
        -------
        list of tuple
            One tuple ``(antecedent, consequent, support, confidence)`` per rule: the antecedent and the consequent
            are sorted tuples of str, ``support`` is the support of their union and ``confidence`` (float) the
            confidence of the rule.
        """
        return self._associationRules

    def getPatterns(self):
        """Return the association rules found by :meth:`mine` as a dictionary, as the other miners of PAMI do.

        Returns
        -------
        dict
            One entry per rule of :meth:`getAssociationRules`: the key is the pair ``(antecedent, consequent)`` of
            sorted tuples of str and the value the pair ``(support, confidence)``, the support of their union and the
            confidence (float) of the rule.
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
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = confidence(_ab._sys.argv[1], float(_ab._sys.argv[3]), _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = confidence(_ab._sys.argv[1], float(_ab._sys.argv[3]))
        _ap.mine()
        print("Total number of Association Rules:", len(_ap.getAssociationRules()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.AssociationRules.basic.confidence inputFile outputFile minConf [sep]")
        _ab._sys.exit(1)
