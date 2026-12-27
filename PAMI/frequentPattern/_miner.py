"""Shared base class of the frequent-pattern miners.

Every miner of :mod:`PAMI.frequentPattern` derives from :class:`FrequentPatternMiner`, which implements the public
interface once: reading the database, converting the minimum support, timing and memory measurement, and the
output methods :meth:`~FrequentPatternMiner.getPatterns`, :meth:`~FrequentPatternMiner.getPatternsAsDataFrame`,
:meth:`~FrequentPatternMiner.save` and :meth:`~FrequentPatternMiner.printResults`. A miner implements only its
search, in :meth:`~FrequentPatternMiner._search`, on a database whose items are encoded as integers.

The class attributes ``_message``, ``_keyStyle``, ``_frameSep`` and ``_resultsTitle``, and :class:`TextSaveMixin`, reproduce the
output of each miner exactly as it was before the miners shared this class, so that existing programs keep working.
"""

import os as _os
import time as _time
from collections import Counter as _Counter
from itertools import chain as _chain
from typing import Optional, Dict, Iterable, List, Sequence, Tuple, Union

import pandas as _pd
import psutil as _psutil
from deprecated import deprecated as _deprecated

from PAMI import _databaseIO as _dbIO
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI.frequentPattern.basic import abstract as _abstract
from PAMI._parameterNames import deprecatedAttributes as _deprecatedAttributes, renamedParameters as _renamedParameters

Pattern = Tuple[int, ...]            # a pattern of encoded items


def convertMinSup(value: Union[int, float, str], numberOfTransactions: int) -> Union[int, float]:
    """Convert a user-specified minimum support into a number of transactions.

    Parameters
    ----------
    value : int, float or str
        An int is a number of transactions, and a float is a proportion of ``numberOfTransactions``. A str is read
        as a float if it contains a decimal point and as an int otherwise.
    numberOfTransactions : int
        Number of transactions of the database.

    Returns
    -------
    int or float
        The minimum support, as a number of transactions.
    """
    if isinstance(value, str):
        value = float(value) if '.' in value else int(value)
    if isinstance(value, float):
        return numberOfTransactions * value
    return value


class EncodedDatabase:
    """A transactional database whose frequent items are encoded as integers.

    Item ``0`` is the most frequent item, item ``1`` the next one, and so on; items of equal support are ordered by
    name, so that the encoding does not depend on the order of the transactions. Infrequent items are removed,
    every transaction holds each of its items once, and its items are sorted in increasing code, that is, in
    decreasing support.

    Attributes
    ----------
    names : list of str
        ``names[i]`` is the name of item ``i``.
    supports : list of int
        ``supports[i]`` is the support of item ``i``, the number of transactions that contain it.
    transactions : list of tuple of int
        The encoded transactions that hold at least one frequent item.
    numberOfTransactions : int
        Number of transactions of the original database, including those without a frequent item.
    allItems : list of str
        Every item of the original database, frequent or not, in order of first occurrence.
    """

    __slots__ = ('names', 'supports', 'transactions', 'numberOfTransactions', 'allItems')

    def __init__(self, database: Sequence[Sequence[str]], minSup: float) -> None:
        # the items of a transaction are distinct (see FrequentPatternMiner._readDatabase), so one pass in C counts
        # the support of every item
        counts = _Counter(_chain.from_iterable(database))
        self.allItems: List[str] = list(counts)
        frequent = sorted((item for item, count in counts.items() if count >= minSup), key=lambda x: (-counts[x], x))
        code = {item: i for i, item in enumerate(frequent)}
        self.names: List[str] = frequent
        self.supports: List[int] = [counts[item] for item in frequent]
        self.numberOfTransactions: int = len(database)
        get = code.get
        transactions = []
        for transaction in database:
            encoded = sorted({c for c in map(get, transaction) if c is not None})
            if encoded:
                transactions.append(tuple(encoded))
        self.transactions: List[Tuple[int, ...]] = transactions

    def decode(self, pattern: Iterable[int]) -> Tuple[str, ...]:
        """Return the item names of an encoded pattern."""
        names = self.names
        return tuple(names[i] for i in pattern)


class _CandidateDecoder:
    """Decode encoded candidates into the candidate store as they are kept, so that no encoded copy is held.

    Decoded candidates are tuples of str, immutable already, so they are stored without copying.
    """

    __slots__ = ('names', 'store')

    def __init__(self, names: List[str], store: dict) -> None:
        self.names, self.store = names, store

    def append(self, pattern: Pattern) -> None:
        names = self.names
        self.store.setdefault(tuple([names[i] for i in pattern]), None)

    def extend(self, patterns: Iterable[Pattern]) -> None:
        names, store = self.names, self.store
        for pattern in patterns:
            store.setdefault(tuple([names[i] for i in pattern]), None)


@_deprecatedAttributes(verbose='_verbose')
class FrequentPatternMiner(CandidatePatternsMixin, _abstract._frequentPatterns):
    """Base class of the frequent-pattern miners: the public interface shared by all of them.

    A miner sets the class attributes below and implements :meth:`_search`.

    Parameters
    ----------
    iFile : str, os.PathLike or pandas.DataFrame
        Input transactional database: the name of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx,
        detected from its extension; any other extension is read as text), a URL, or a data frame with a column
        ``Transactions`` of lists of items or of strings of items separated by ``sep``.
    minSup : int, float or str
        Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is a proportion of the
        number of transactions. A str is read as a float if it contains a decimal point and as an int otherwise.
    sep : str, default='\\t'
        Separator of the items in a line of a text file.
    verbose : bool, default=True
        Print a message when mining ends. Set it to False to mine silently.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.
    """

    #: name of the algorithm in messages
    _name = ''
    #: message printed when mining ends
    _message = 'Frequent patterns were generated successfully using {name} algorithm'
    #: keys of getPatterns(): 'tuple' (a tuple of items), 'tab' (items joined by tabs) or 'tab+' (each item
    #: followed by a tab)
    _keyStyle = 'tuple'
    #: separator of the items in the column Patterns of getPatternsAsDataFrame(); None means ``sep``
    _frameSep = None
    #: first line of printResults()
    _resultsTitle = 'Total number of Frequent Patterns'

    def __init__(self, iFile, minSup, sep: str = '\t', *, verbose: bool = True) -> None:
        super().__init__(iFile, minSup, sep)
        self._verbose = verbose
        self._minSupInput = minSup
        self._finalPatterns: Dict = {}
        self._database = None

    # ------------------------------------------------------------------------------------------------------- mining
    def _readDatabase(self) -> List[List[str]]:
        """Read the input database as a list of transactions, each a list of distinct items.

        :func:`PAMI._databaseIO.readTransactionalDatabase` keeps every item of a transaction once already.
        """
        return _dbIO.readTransactionalDatabase(self._iFile, self._sep, type(self).__name__)

    def _convertThreshold(self, value, numberOfTransactions: int):
        """Convert the user-specified threshold; by default a minimum support (see :func:`convertMinSup`)."""
        return convertMinSup(value, numberOfTransactions)

    def _encode(self, transactions: List[List[str]], threshold) -> EncodedDatabase:
        """Encode the database, keeping the items whose support reaches ``threshold``."""
        return EncodedDatabase(transactions, threshold)

    def _candidate(self, pattern: Pattern) -> None:
        """Count an encoded candidate whose support is tested; keep it if ``keepCandidates`` is set.

        Kept candidates are decoded at once, so that only the decoded copy is held, and are returned by
        :meth:`getCandidatePatterns`.
        """
        self._candidatePatterns.count += 1
        if self._keepEncoded is not None:
            self._keepEncoded.append(pattern)

    def _search(self, database: EncodedDatabase, minSup: float) -> Iterable[Tuple[Pattern, int]]:
        """Return the patterns of an encoded database, as pairs (encoded items, support).

        Parameters
        ----------
        database : EncodedDatabase
            The database, with only its frequent items.
        minSup : int or float
            Minimum support, as a number of transactions.
        """
        raise NotImplementedError

    def mine(self) -> None:
        """Mine the patterns of the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.

        Raises
        ------
        ValueError
            If no input database was given.
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        self._resetCandidatePatterns()
        self._startTime = _time.time()
        if self._iFile is None:
            raise ValueError("Please enter the file path or file name:")
        self._keepEncoded: Optional[_CandidateDecoder] = None
        transactions = self._readDatabase()
        self._minSup = self._convertThreshold(self._minSupInput, len(transactions))
        database = self._encode(transactions, self._minSup)
        del transactions
        # the support of every item of the database, frequent or not, was counted: each is a candidate of size one
        if self._candidatePatterns.patterns is None:
            self._candidatePatterns.count += len(database.allItems)
        else:
            self._recordCandidates((item,) for item in database.allItems)
            self._keepEncoded = _CandidateDecoder(database.names, self._candidatePatterns.patterns)
        found = self._search(database, self._minSup)
        names = database.names
        self._keepEncoded = None
        style = self._keyStyle
        if style == 'tuple':
            self._finalPatterns = {tuple(names[i] for i in p): s for p, s in found}
        elif style == 'tab':
            self._finalPatterns = {'\t'.join(names[i] for i in p): s for p, s in found}
        else:
            self._finalPatterns = {''.join(names[i] + '\t' for i in p): s for p, s in found}
        self._endTime = _time.time()
        process = _psutil.Process(_os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        if self._verbose:
            print(self._message.format(name=self._name))

    @_deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Mine the patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        self.mine()

    # ------------------------------------------------------------------------------------------------------- output
    @staticmethod
    def _items(key) -> List[str]:
        if isinstance(key, tuple):
            return [str(item) for item in key]
        return [item for item in key.split('\t') if item]

    def getPatterns(self) -> Dict:
        """Return the patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern to its support.
        """
        return self._finalPatterns

    def getPatternsAsDataFrame(self) -> _pd.DataFrame:
        """Return the patterns as a data frame with the columns ``Patterns`` (the items of a pattern) and ``Support``.
        """
        sep = self._sep if self._frameSep is None else self._frameSep
        return _pd.DataFrame([[sep.join(self._items(k)), v] for k, v in self._finalPatterns.items()],
                             columns=['Patterns', 'Support'])

    @_renamedParameters('seperator')
    def save(self, outFile, sep: str = '\t', fileFormat: str = 'csv') -> None:
        """Write the patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        sep : str, default='\t'
            Separator of the items of a pattern in a csv, tsv or txt file.
        fileFormat : str, default='csv'
            ``'csv'``, ``'tsv'`` or ``'txt'`` write one line per pattern, the items followed by ``:support``;
            ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` and ``'xlsx'`` write a table of the patterns.
        """
        self._oFile = outFile
        _dbIO.savePatterns(self._finalPatterns, outFile, fileFormat, sep)

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) memory of the process after the last mining run, in bytes."""
        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) memory of the process after the last mining run, in bytes."""
        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the runtime of the last mining run, in seconds."""
        return self._endTime - self._startTime

    def printResults(self) -> None:
        """Print the number of patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print(self._resultsTitle + ":", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


class TextSaveMixin:
    """The save() of the closed, maximal and top-k miners: ``save(outFile, fileFormat='csv')``.

    A text file holds one line per pattern: the items separated by tabs, then ``:support`` and a space.
    """

    def save(self, outFile, fileFormat: str = 'csv') -> None:
        """Write the patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            ``'csv'``, ``'tsv'`` or ``'txt'`` write one line per pattern, the items separated by tabs and followed
            by ``:support``; ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` and ``'xlsx'`` write the data
            frame of :meth:`getPatternsAsDataFrame`.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        with open(outFile, 'w') as writer:
            for key, support in self._finalPatterns.items():
                writer.write('\t'.join(self._items(key)) + ':' + str(support) + ' \n')


def runFromCommandLine(cls, module: str, threshold: str = 'minSup') -> None:
    """Run a miner from the terminal: ``python -m <module> inputFile outputFile <threshold> [sep]``.

    The patterns are written to ``outputFile``; the number of patterns, the memory and the runtime are printed.
    """
    import sys
    if len(sys.argv) in (4, 5):
        miner = cls(sys.argv[1], sys.argv[3], *sys.argv[4:5])
        miner.mine()
        print(miner._resultsTitle + ":", len(miner.getPatterns()))
        miner.save(sys.argv[2])
        print("Total Memory in USS:", miner.getMemoryUSS())
        print("Total Memory in RSS", miner.getMemoryRSS())
        print("Total ExecutionTime in seconds:", miner.getRuntime())
    else:
        print("Error! The number of input parameters do not match the total number of parameters provided")
        print(f"Usage: python -m {module} inputFile outputFile {threshold} [sep]")
        sys.exit(1)
