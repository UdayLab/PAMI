"""The number of candidates a miner tests, and the candidates themselves when the user asks to keep them."""


import inspect as _inspect
import warnings as _warnings
from functools import wraps as _wraps

from PAMI._miningTimeout import MiningTimeoutMixin
from PAMI._parameterNames import deprecatedAttributes as _deprecatedAttributes


_atoms = frozenset((str, int, float, bool, bytes, type(None)))


def _freeze(pattern):
    """Detach a candidate from mutable search buffers without losing item order."""
    kind = type(pattern)
    if kind is tuple or kind is frozenset:
        # the usual case: a tuple or a frozenset of plain items is immutable already, so it is kept as it is
        for item in pattern:
            if type(item) not in _atoms:
                break
        else:
            return pattern
    if isinstance(pattern, dict):
        return frozenset((_freeze(key), _freeze(value)) for key, value in pattern.items())
    if isinstance(pattern, (list, tuple)):
        return tuple(_freeze(item) for item in pattern)
    if isinstance(pattern, (set, frozenset)):
        return frozenset(_freeze(item) for item in pattern)
    return pattern


class _CandidateStore:
    """The candidates of one mining run: how many were tested, and, if kept, which (in insertion order).

    A miner that hands its store to a helper object (``helper._candidatePatterns = self._candidatePatterns``)
    shares both the count and the candidates with it.
    """

    __slots__ = ('count', 'patterns')

    def __init__(self, keep):
        self.count = 0
        self.patterns = {} if keep else None

    def __len__(self):
        return self.count if self.patterns is None else len(self.patterns)

    def __iter__(self):
        return iter(self.patterns or ())


KEEP_CANDIDATES_DEFAULT = False


@_deprecatedAttributes(keepCandidates='_keepCandidates')
class CandidatePatternsMixin(MiningTimeoutMixin):
    """Count the candidates tested in the most recent mining run, and keep them on request.

    A candidate is a pattern whose support, or other interestingness measure, a miner computes and compares with
    a user-specified threshold. :meth:`getNumberOfCandidates` returns how many were tested; the candidates
    themselves are kept only when the miner is constructed with ``keepCandidates=True``, since keeping them costs
    memory, and are then returned by :meth:`getCandidatePatterns`.
    """

    _keepCandidates = KEEP_CANDIDATES_DEFAULT

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # a miner defines its entry point or its own constructor; a constructor that is inherited is wrapped already
        if not any(name in cls.__dict__ for name in ('__init__', 'mine', 'Mine', 'startMine', 'run')):
            return
        if getattr(getattr(cls, 'mine', None), '__isabstractmethod__', False):
            return                                        # an abstract base class (see MiningTimeoutMixin)
        original = cls.__init__
        if original is object.__init__ or getattr(original, '_acceptsKeepCandidates', False):
            return
        try:
            signature = _inspect.signature(original)
        except (TypeError, ValueError):
            return
        if 'keepCandidates' in signature.parameters:
            return

        @_wraps(original)
        def init(self, *args, keepCandidates=None, **kwargs):
            original(self, *args, **kwargs)
            if keepCandidates is not None:
                self._keepCandidates = bool(keepCandidates)

        parameters = list(signature.parameters.values())
        position = next((i for i, p in enumerate(parameters) if p.kind == p.VAR_KEYWORD), len(parameters))
        parameters.insert(position, _inspect.Parameter('keepCandidates', _inspect.Parameter.KEYWORD_ONLY,
                                                       default=None))
        init.__signature__ = signature.replace(parameters=parameters)
        init._acceptsKeepCandidates = True
        cls.__init__ = init

    def _keepsCandidates(self):
        """Whether the candidates are kept: as the constructor was told, or else by the class attribute
        ``keepCandidates`` that a user has set on an algorithm or defined in a subclass."""
        if '_keepCandidates' not in self.__dict__:
            for cls in type(self).__mro__:
                value = cls.__dict__.get('keepCandidates')
                if value is not None and not isinstance(value, property):
                    return bool(value)
        return self._keepCandidates

    def _resetCandidatePatterns(self):
        self._candidatePatterns = _CandidateStore(self._keepsCandidates())

    def _candidateStore(self):
        store = self.__dict__.get('_candidatePatterns')
        if type(store) is not _CandidateStore:
            # a store assigned as a plain dict (older code and tests) is replaced by a counting one
            old = store
            self._resetCandidatePatterns()
            store = self._candidatePatterns
            if old and store.patterns is not None:
                store.patterns.update(dict.fromkeys(old))
                store.count = len(store.patterns)
        return store

    def _recordCandidate(self, pattern):
        store = self._candidateStore()
        store.count += 1
        if store.patterns is not None:
            store.patterns.setdefault(_freeze(pattern), None)

    def _recordCandidates(self, patterns):
        store = self._candidateStore()
        if store.patterns is None:
            store.count += sum(1 for _ in patterns)
            return
        for pattern in patterns:
            store.count += 1
            store.patterns.setdefault(_freeze(pattern), None)

    def _countCandidates(self, number):
        """Add ``number`` candidates that were tested without being recorded one by one."""
        self._candidateStore().count += number

    def getNumberOfCandidates(self):
        """Return the number of candidates tested in the latest mining run.

        A candidate is counted each time the miner computes its support (or other measure) and compares it with
        the threshold, whether the candidate is then accepted or rejected. Apriori-style miners count the
        candidates they generate; pattern-growth miners count the patterns whose support they compute in their
        projected or conditional databases. The count is 0 before mining.

        :return: number of candidates tested
        :rtype: int
        """
        store = self.__dict__.get('_candidatePatterns')
        if store is None:
            return 0
        return store.count if type(store) is _CandidateStore else len(store)

    def getCandidatePatterns(self):
        """Return the distinct candidates tested in the latest mining run, including rejected candidates.

        The candidates are kept only when the miner was constructed with ``keepCandidates=True``; otherwise a
        warning is issued and the list is empty (use :meth:`getNumberOfCandidates` for their number). The list is a
        snapshot of the latest run, in the order the candidates were first tested; candidates use immutable
        representations (tuples for itemsets and nested sequences). It is empty before mining.

        :return: candidate patterns from the latest mining run
        :rtype: list
        """
        store = self.__dict__.get('_candidatePatterns')
        if store is None:
            return []
        if type(store) is not _CandidateStore:
            return list(store)
        if store.patterns is None:
            if store.count:
                _warnings.warn(f'{type(self).__name__} counted {store.count} candidates but did not keep them; '
                               'construct it with keepCandidates=True to keep them.', stacklevel=2)
            return []
        return list(store.patterns)
