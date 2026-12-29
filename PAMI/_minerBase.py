"""The base classes of the pattern miners: the part of the public interface that all algorithms share.

Every algorithm derives, through the abstract base class of its family or directly, from :class:`PatternMiner`, which
implements the entry point ``startMine()`` (deprecated), the access to the patterns, the runtime and the memory of the
last run, and the report ``printResults()``. An algorithm whose patterns form a table, with one row per pattern and one
column per measure, derives from :class:`TabularPatternMiner`, which adds ``getPatternsAsDataFrame()`` and ``save()``.

The class attributes of the two classes describe the output of an algorithm, namely the first words of the report, the
names of the columns and the form in which the items of a pattern are written, so that an algorithm overrides a method
only where its output differs in structure. An algorithm implements :meth:`PatternMiner.mine`, which assigns

- ``_finalPatterns``: the dict that maps each pattern to its measure, or to a list or tuple of its measures;
- ``_startTime`` and ``_endTime``: the results of :func:`time.time` at the start and at the end of the run, in seconds;
- ``_memoryUSS`` and ``_memoryRSS``: the memory of the process at the end of the run, in bytes.

These attributes are assigned in the constructor as well, so that every method can be called before mining.
"""
from abc import ABC as _ABC, abstractmethod as _abstractmethod
from types import MappingProxyType as _MappingProxyType

import pandas as _pd

from PAMI import _databaseIO as _dbIO
from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI._parameterNames import renamedParameters as _renamedParameters, warnDeprecated as _warnDeprecated

#: The forms in which a pattern (a key of ``getPatterns()``) is written, by the name used in ``_frameStyle`` and
#: ``_textStyle``. A str holds the items joined by a separator, usually a tab; the ``Joined`` styles expect a tuple or
#: list of items.
PATTERN_STYLES = _MappingProxyType({
    'key': lambda pattern: pattern,
    'stripped': lambda pattern: pattern.strip(),
    'withoutTrailingSpace': lambda pattern: pattern.rstrip(' '),
    'spaced': lambda pattern: pattern.replace('\t', ' '),
    'spacedStripped': lambda pattern: pattern.replace('\t', ' ').strip(),
    'tabbed': lambda pattern: pattern.replace(' ', '\t'),
    'spaceJoined': lambda pattern: ' '.join(map(str, pattern)),
    'spaceJoinedStripped': lambda pattern: ' '.join(map(str, pattern)).strip(),
    'tabJoined': lambda pattern: '\t'.join(map(str, pattern)),
    'tabJoinedStripped': lambda pattern: '\t'.join(map(str, pattern)).strip(),
})


class PatternMiner(CandidatePatternsMixin, _ABC):
    """Base class of every pattern miner.

    A subclass implements :meth:`mine`. The limits of the run and the candidates are provided by the mixins
    :class:`PAMI._miningTimeout.MiningTimeoutMixin` and :class:`PAMI._candidatePatterns.CandidatePatternsMixin`.
    """

    #: first words of printResults(), which the number of patterns follows
    _resultsTitle = 'Total number of Patterns'
    #: words that precede the runtime in printResults()
    _runtimeTitle = 'Total ExecutionTime in seconds'

    @_abstractmethod
    def mine(self):
        """Mine the patterns of the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`.

        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """

    def startMine(self):
        """Mine the patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        _warnDeprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
        self.mine()

    def getPatterns(self):
        """Return the patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern to its measure or measures; the description of the class gives the types of both.
            The dict is empty before mining.
        """
        return self._finalPatterns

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

    def printResults(self):
        """Print the number of patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print(self._resultsTitle + ':', len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print(self._runtimeTitle + ':', self.getRuntime())


class TabularPatternMiner(PatternMiner):
    """Base class of the miners whose patterns form a table: one row per pattern and one column per measure."""

    #: names of the columns of getPatternsAsDataFrame(): the pattern, then its measures in the order of getPatterns()
    _frameColumns = ('Patterns', 'Support')
    #: form of a pattern in getPatternsAsDataFrame(), a key of PATTERN_STYLES
    _frameStyle = 'key'
    #: form of a pattern in a text file written by save(), a key of PATTERN_STYLES
    _textStyle = 'key'
    #: end of a line in a text file written by save()
    _lineEnd = ' \n'

    def _patternRows(self, style):
        """Yield every pattern, written in the form ``style``, and the list of its measures."""
        write, number = PATTERN_STYLES[style], len(self._frameColumns) - 1
        for pattern, value in self.getPatterns().items():
            yield write(pattern), [value] if number == 1 else [value[i] for i in range(number)]

    def getPatternsAsDataFrame(self):
        """Return the patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            The column ``Patterns`` holds the items of the pattern, and one column per measure follows; the
            description of the class names the columns.
        """
        return _pd.DataFrame([[pattern, *measures] for pattern, measures in self._patternRows(self._frameStyle)],
                             columns=list(self._frameColumns))

    def _itemFrame(self):
        """getPatternsAsDataFrame() with every pattern as the list of its items, read from the keys of getPatterns(),
        since the items of a pattern joined by a space cannot be told apart if an item holds a space."""
        frame, keys = self.getPatternsAsDataFrame(), list(self.getPatterns())
        tab = self._frameStyle.startswith('spaced') or any(isinstance(k, str) and '\t' in k for k in keys)
        if keys and len(keys) == len(frame) and all(isinstance(k, tuple) or (tab and isinstance(k, str)) for k in keys):
            items = [[str(i) for i in k] if isinstance(k, tuple) else [i for i in k.split('\t') if i] for k in keys]
            frame[frame.columns[0]] = _pd.Series(items, index=frame.index, dtype=object)
        return frame

    @_renamedParameters('oFile')
    def save(self, outFile, fileFormat='csv'):
        """Write the patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            ``'csv'``, ``'tsv'`` and ``'txt'`` write one line per pattern, the items followed by ``:`` and each
            measure; ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` and ``'xlsx'`` write the data frame of
            :meth:`getPatternsAsDataFrame`.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self._itemFrame(), outFile, fileFormat)
            return
        self._oFile = outFile
        with open(outFile, 'w', encoding='utf-8') as writer:
            for pattern, measures in self._patternRows(self._textStyle):
                writer.write(':'.join([pattern, *map(str, measures)]) + self._lineEnd)
