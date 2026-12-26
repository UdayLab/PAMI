"""FAE: top-k frequent pattern mining in transactional databases.

The algorithm is implemented by the class :class:`FAE`.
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

import inspect as _inspect
from collections import Counter as _Counter, deque as _deque
from itertools import chain as _chain
from heapq import heappop as _heappop, heappush as _heappush
from typing import Dict, List, Sequence, Tuple

from PAMI.frequentPattern import _tidsets
from PAMI.frequentPattern._miner import EncodedDatabase, FrequentPatternMiner, Pattern, TextSaveMixin


class _ItemDatabase(EncodedDatabase):
    """The encoded database of FAE: every item has a code, and the candidate items have a tid-list.

    Unlike :class:`~PAMI.frequentPattern._miner.EncodedDatabase`, no item is removed from ``names`` and
    ``supports``, and items of equal support keep the order of their first occurrence in the database, the order
    in which FAE has always visited them. Since FAE searches the vertical layout of the database, the transactions
    are not stored (``transactions`` is empty); instead ``tidLists`` holds the transactions of each candidate item.

    Attributes
    ----------
    top : int
        Number of candidate items, the items of code below ``top``: the ``k`` most frequent items, or all the items
        if there are fewer. No other item can occur in a top-k pattern.
    tidLists : list of list of int
        ``tidLists[i]`` lists, in increasing order, the indices of the transactions that contain candidate item ``i``.
    """

    __slots__ = ('top', 'tidLists')

    def __init__(self, database: Sequence[Sequence[str]], k) -> None:      # noqa: D107 (no super().__init__)
        # one pass in C; a Counter keeps the order of first occurrence
        counts: Dict[str, int] = _Counter(_chain.from_iterable(database))
        # sorted() keeps the order of first occurrence among items of equal support
        names = sorted(counts, key=counts.__getitem__, reverse=True)
        top = 0
        while top < len(names) and top < k:      # the items taken while fewer than k are held
            top += 1
        get = {item: i for i, item in enumerate(names[:top])}.get
        self.names: List[str] = names
        self.supports: List[int] = [counts[item] for item in names]
        self.numberOfTransactions: int = len(database)
        self.top = top
        self.allItems: List[str] = list(counts)
        tidLists: List[List[int]] = [[] for _ in range(top)]
        for tid, transaction in enumerate(database):
            for c in map(get, transaction):
                if c is not None:
                    tidLists[c].append(tid)
        self.tidLists = tidLists
        self.transactions: List[Tuple[int, ...]] = []


class FAE(TextSaveMixin, FrequentPatternMiner):
    r"""Top-k frequent pattern mining with the FAE algorithm.

    FAE (Filtering And Extending) [1]_ discovers the *k* patterns with the highest support in a transactional
    database, so that the user specifies the number of patterns instead of a minimum support that is hard to
    choose. It searches the patterns depth first over tid-sets and raises the support threshold of the search to the
    support of the *k*-th best pattern found so far, so that the threshold rises as better patterns are found and
    prunes ever more of the search space.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name or URL of a file, or a data frame with a column ``Transactions``
        whose values are lists of items (or strings of items separated by ``sep``). A text file holds one
        transaction per line, its items separated by ``sep``. The format of a file (csv, tsv, txt, parquet, feather,
        json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
    k : int, float or str
        Number of patterns to find (k). An int is used as it is. A float, or a str with a decimal point, is
        multiplied by the number of transactions, as a proportional minSup would be; any other str is read as an
        int.
    sep : str, default='\t'
        Separator of the items in a line of a text file. The items of a pattern in :meth:`getPatterns` are always
        separated by a tab, and by a space in :meth:`getPatternsAsDataFrame`.
    verbose : bool, default=True
        Print a message when mining ends; False mines silently.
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
    verbose : bool
        Whether :meth:`mine` prints a message when it ends.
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

       Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FAE", ...)``, which raises
       :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named ``min...``
       or ``max...`` that is 0, negative, not a number or a ratio above 1 (:class:`PAMI.InvalidThresholdError`);
       every other threshold, such as ``period``, ``k`` or ``periodicSupport``, and any other value outside these
       constraints can make the result empty or wrong without an error. PAMI.agent and PAMI.assistant check them
       before every run.

       - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
         Parameters.
       - ``k``: an int of at least 1 (the number of patterns to find).
       - ``sep``: a non-empty str that does not occur inside an item.
       - ``verbose``: True or False.
       - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).
       - ``timeout``: None (no limit) or a number greater than 0 (seconds).
       - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).

    See Also
    --------
    FPGrowth : All patterns above a user-specified minSup.
    CHARM : Closed frequent patterns.

    Notes
    -----
    Let :math:`I` be a set of items and let a transactional database :math:`TDB` be a list of transactions, each a
    subset of :math:`I`. The support of a pattern :math:`X \subseteq I`, :math:`sup(X)`, is the number of transactions
    that contain :math:`X`, and :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`.

    The top-*k* frequent patterns are the *k* patterns of the largest support. Since every subset of a
    frequent pattern is frequent (the downward-closure property), a pattern with an infrequent subset is never
    extended. Here minSup is not given by the user: it is the support of the *k*-th best pattern found so far.

    The tid-set of a pattern :math:`X`, :math:`t(X)`, is the set of the indices of the transactions that contain
    :math:`X`, so that :math:`sup(X) = |t(X)|`. The candidate items are the *k* most frequent items, or all the
    items if the database has fewer. A candidate is a pattern whose support the algorithm computes and compares
    with the current threshold: every item of the database and every extension that is tested.
    :meth:`getNumberOfCandidates` counts the candidates, and :meth:`getCandidatePatterns` returns them when
    ``keepCandidates`` is set.

    .. figure:: /images/transactionalDatabaseExample.png
       :width: 560px
       :alt: The five transactions of the running example and their frequent patterns at minSup = 3

       The running example of the frequent-pattern miners: five transactions and the frequent patterns at minSup = 3.

    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor
    Rage Uday Kiran.

    How it works
    ------------
    FAE filters the items that cannot occur in a top-*k* pattern and then extends the remaining ones depth first
    over tid-sets, with a threshold that rises to the support of the *k*-th best pattern held. The algorithm has the
    following steps.

    1. *Support of the items and filtering.* One scan of the database counts the support of every item. The items
       are encoded as integers in decreasing order of support (items of equal support in the order of their first
       occurrence), and only the *k* most frequent are kept as candidate items, since an item outside them has a
       smaller support than *k* single items and therefore cannot occur in a top-*k* pattern. The tid-lists of the
       candidate items are built in one pass over the database and stored as Python sets or integer bitsets.
    2. *Initial result.* The candidate items are the first patterns held, and the threshold starts at the support
       of the *k*-th of them, or at 1 if the database has fewer than *k* items.
    3. *Depth-first extension.* Each candidate item is extended with the later items whose tid-set intersection
       reaches the threshold, and each extension is extended in turn with the later members of its class. An
       extension below the threshold is not searched, which is safe since
       :math:`sup(X \cup \{y\}) \leq sup(X)`: no superset of it can have a support above the threshold.
    4. *Update of the result.* When a pattern has been searched, it replaces one of the held patterns of the
       smallest support only if its support is strictly larger, so that among patterns of equal support the ones
       found first are kept. The held patterns are grouped by support, each group a queue in the order in which its
       patterns were found, and the distinct supports are kept in a heap; a replacement therefore removes the oldest
       pattern of the smallest support and finds the new threshold in logarithmic time. The support of a pattern
       is computed once, when its tid-set is formed.
    5. *Termination.* The search ends when every candidate item has been extended. The *k* held patterns are
       returned in decreasing order of support, the items of a pattern in decreasing order of support.

    *Invariant.* Once *k* patterns are held, exactly *k* patterns are held, the threshold is the smallest of their
    supports, and no pattern that is not held and has been found has a larger support than the threshold. Since the
    support of an extension never exceeds that of its prefix, an extension whose support is below the threshold
    cannot enter the result and is not searched.

    *Running example* (the database of the Examples, k = 3). The supports are bread 5, milk 4, butter 3 and jam 1, so
    the candidate items are bread, milk and butter, which are held first, and the threshold is 3. Bread is extended
    with milk (support 4) and butter (support 3); the extension (bread, milk, butter) has support 2 and is not
    searched. The pattern (bread, milk) then replaces butter, which raises the threshold to 4, so that
    (bread, butter), of support 3, is not saved, and (milk, butter), of support 2, is not searched. The candidates
    are the four items, (bread, milk), (bread, butter), (bread, milk, butter) and (milk, butter), so
    :meth:`getNumberOfCandidates` returns 8, and the top three patterns are bread, milk and (bread, milk).

    References
    ----------
    .. [1] Z.-H. Deng and G.-D. Fang, "Mining top-rank-k frequent patterns," in *Proc. International Conference on
       Machine Learning and Cybernetics (ICMLC)*, 2007, pp. 851-856. https://doi.org/10.1109/ICMLC.2007.4370261

    Examples
    --------
    >>> import pandas as pd
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> from PAMI.frequentPattern.topk.FAE import FAE
    >>> miner = FAE(db, k=3)
    >>> miner.mine()
     TopK frequent patterns were successfully generated using FAE algorithm.
    >>> sorted(miner.getPatterns().items())
    [('bread', 5), ('bread\tmilk', 4), ('milk', 4)]

    The patterns ``butter`` and ``bread butter``, of support 3, are not among the top three.

    The patterns can also be written to a file, or returned as a data frame with the columns ``Patterns``
    and ``Support``:

    >>> miner.save("patterns.txt")  # doctest: +SKIP
    >>> miner.getPatternsAsDataFrame().shape
    (3, 2)

    From a terminal, the program reads ``inputFile``, mines it with ``k`` and writes the
    top-k frequent patterns to ``outputFile``; the optional ``sep`` is the separator of the items:

    .. code-block:: console

       $ python -m PAMI.frequentPattern.topk.FAE inputFile outputFile k [sep]
    """

    _name = 'FAE'
    _message = ' TopK frequent patterns were successfully generated using FAE algorithm.'
    _keyStyle = 'tab'
    _frameSep = ' '
    _resultsTitle = 'Top K Frequent  Patterns'

    def __init__(self, iFile, k, sep: str = '\t', *, verbose: bool = True, **limits) -> None:
        # limits: timeout, memoryLimitMB and keepCandidates, handled by the base class
        super().__init__(iFile, k, sep, verbose=verbose, **limits)
        self._k = k
        self._kInput = k

    def _convertThreshold(self, value, numberOfTransactions: int):
        """Convert the user-specified k: a float, or a str with a decimal point, is a proportion of the transactions.

        Only a value of type exactly int, float or str is converted, as FAE has always done.
        """
        if type(value) is float:
            value = numberOfTransactions * value
        elif type(value) is str:
            value = numberOfTransactions * float(value) if '.' in value else int(value)
        self._k = value
        return value

    def _encode(self, transactions: List[List[str]], k) -> _ItemDatabase:
        """Encode all the items; the transactions keep only the ``k`` most frequent ones."""
        return _ItemDatabase(transactions, k)

    def _search(self, database: _ItemDatabase, k) -> List[Tuple[Pattern, int]]:
        candidate = self._candidate
        top = database.top
        supports = database.supports
        groups: Dict[int, _deque] = {}               # support -> the patterns held, in the order they were found
        heap: List[int] = []                         # the supports of the groups (and some stale ones)
        for code in range(top):                      # the candidate items are the first patterns held
            support = supports[code]
            if support not in groups:
                groups[support] = _deque()
                _heappush(heap, support)
            groups[support].append((code,))
        held = top
        # the threshold: the support of the k-th item, or 1 while fewer than k patterns are held
        minimum = supports[top - 1] if top and held >= k else 1

        def save(pattern: Pattern, support: int) -> None:
            nonlocal held, minimum
            if held >= k:
                if support <= minimum:
                    return
                group = groups[minimum]                  # the oldest pattern of the smallest support leaves
                group.popleft()
                held -= 1
                if not group:
                    del groups[minimum]
            group = groups.get(support)
            if group is None:
                groups[support] = group = _deque()
                _heappush(heap, support)
            group.append(pattern)
            held += 1
            if held >= k:
                while heap[0] not in groups:
                    _heappop(heap)
                minimum = heap[0]

        # the tid-sets of the candidate items, as sets or as bitsets (see PAMI.frequentPattern._tidsets)
        numberOfTransactions = database.numberOfTransactions
        bitsets = _tidsets.preferBitsets(supports[:top], numberOfTransactions)
        tidSets, size = _tidsets.vertical(dict(enumerate(database.tidLists)), numberOfTransactions, bitsets)
        database.tidLists = None

        def generate(prefix: Pattern, items: List[int], tids: list, sups: List[int]) -> None:
            """Search the extensions of ``prefix`` by each of ``items``, whose tid-sets and supports are given."""
            count = len(items)
            if count == 1:
                save(prefix + (items[0],), sups[0])
                return
            for i in range(count):
                item = items[i]
                tidSet = tids[i]
                pattern = prefix + (item,)
                nextItems: List[int] = []
                nextTids: list = []
                nextSups: List[int] = []
                for j in range(i + 1, count):
                    other = items[j]
                    candidate(pattern + (other,))
                    joined = tidSet & tids[j]
                    support = size(joined)
                    if support >= minimum:
                        nextItems.append(other)
                        nextTids.append(joined)
                        nextSups.append(support)
                generate(pattern, nextItems, nextTids, nextSups)
                save(pattern, sups[i])

        for i in range(top):
            tidSet = tidSets[i]
            items: List[int] = []
            tids: list = []
            sups: List[int] = []
            for j in range(i + 1, top):
                candidate((i, j))
                joined = tidSet & tidSets[j]
                support = size(joined)
                if support >= minimum:
                    items.append(j)
                    tids.append(joined)
                    sups.append(support)
            if items:
                generate((i,), items, tids, sups)
        # the patterns in decreasing support, those of equal support in the order they were found
        return [(tuple(sorted(pattern)), support)
                for support in sorted(groups, reverse=True) for pattern in groups[support]]


def _showLimits(init):
    """Show in the signature the keyword arguments that ``**limits`` passes on to the base class."""
    signature = _inspect.signature(init)
    parameters = [p for p in signature.parameters.values() if p.kind is not p.VAR_KEYWORD]
    names = {p.name for p in parameters}
    parameters += [p for p in _inspect.signature(FrequentPatternMiner.__init__).parameters.values()
                   if p.kind is p.KEYWORD_ONLY and p.name not in names]
    init.__signature__ = signature.replace(parameters=parameters)


_showLimits(FAE.__init__)


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) in (4, 5):
        _ap = FAE(_sys.argv[1], _sys.argv[3], *_sys.argv[4:5])
        _ap.mine()
        print("Top K Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(_sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print("Usage: python -m PAMI.frequentPattern.topk.FAE inputFile outputFile k [sep]")
        _sys.exit(1)
