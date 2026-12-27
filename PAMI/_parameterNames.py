"""Canonical names of the parameters of the PAMI algorithms, and the deprecated names that are still accepted.

Every algorithm names a concept with the same parameter, written in camel case: ``iFile`` is the input database,
``minSup`` the minimum support, ``maxPer`` the maximum periodicity, ``minPS`` the minimum periodic support, ``sep``
the separator of the items, ``outFile`` the output file of ``save()``, and so on (:data:`CONCEPTS` lists them all).
Some algorithms used other names for these concepts (``inputFile``, ``minsup``, ``period``, ``periodicSupport``,
...). Those names have been replaced by the canonical ones, and each is still accepted as a deprecated alias: a call
that uses it works as before but emits one :class:`DeprecationWarning` that names the old and the new parameter,
and a call that gives both raises :class:`TypeError`. The positions of the parameters are unchanged, so that a call
that passes the values by position is not affected.

:data:`ALIASES` maps each deprecated name to its canonical name. The fuzzy miners called the number of fuzzy regions
kept per item ``k``, which every other algorithm uses for the number of patterns of a top-k miner; since ``k`` has
two meanings, it is not in :data:`ALIASES`, and the fuzzy miners map it to ``numRegions`` explicitly (see
:func:`renamedParameters`).

Examples
--------
>>> import warnings
>>> from PAMI._parameterNames import renamedParameters
>>> class Miner:
...     @renamedParameters('period')
...     def __init__(self, iFile, minPS, maxPer):
...         self.maxPer = maxPer
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter('always')
...     Miner('db.txt', 2, period=3).maxPer
3
>>> print(caught[0].message)
Miner: the parameter 'period' is deprecated and will be removed in a future version; use 'maxPer' instead.
"""

import functools
import inspect
import os
import sys
import warnings

__all__ = ['ALIASES', 'CLASS_SPECIFIC_ALIASES', 'CONCEPTS', 'DATABASE_PARAMETERS', 'FILE_PARAMETERS',
           'canonicalName', 'classAliases', 'constructorParameters', 'deprecatedAttributes', 'deprecatedMethod',
           'parameterAliases', 'renamedParameters', 'warnDeprecated', 'withAliases']

#: The deprecated name of a parameter -> its canonical name, for the names that have one meaning in every algorithm.
ALIASES = {
    # the input database
    'inputFile': 'iFile', 'filePath': 'iFile', 'iFile1': 'iFile', 'datapath': 'iFile', 'file_path': 'iFile',
    # the minimum support
    'minsup': 'minSup', 'minSupport': 'minSup',
    # the minimum periodic support
    'periodicSupport': 'minPS',
    # the maximum periodicity (the largest inter-arrival time of a periodic occurrence)
    'period': 'maxPer', 'maxPeriod': 'maxPer', 'regularity': 'maxPer', 'maxIAT': 'maxPer',
    # the maximum lability of a stable periodic-frequent pattern
    'maxLA': 'maxLa',
    # the largest length of a pattern
    'maxlen': 'maxLength', 'maxlength': 'maxLength',
    # the weight file
    '_wFile': 'wFile',
    # the minimum weighted support
    'WS': 'minWS',
    # the number of Spark workers
    'numWorker': 'numWorkers',
    # the fast reader of PGeoBitGrowth
    'fastio': 'fastIO',
    # the output file
    'oFile': 'outFile', 'outputFile': 'outFile',
    # the separator of the items
    'seperator': 'sep',
}

#: The deprecated names whose canonical name depends on the algorithm: ``k`` of a fuzzy miner is the number of fuzzy
#: regions kept per item (``numRegions``), whereas ``k`` of a top-k miner is the number of patterns and keeps its name.
#: Only TUFP, whose number of patterns is called ``minSup``, takes ``k`` as another name of it.
CLASS_SPECIFIC_ALIASES = {'k': 'numRegions'}

#: The concepts and their parameters: (concept, canonical name, deprecated names, meaning). The user guide and the
#: documentation of :mod:`PAMI.constraints` are generated from this table.
CONCEPTS = (
    ('input database', 'iFile', ('inputFile', 'filePath', 'iFile1', 'datapath', 'file_path'),
     'the input database: a file name, a URL or a pandas DataFrame'),
    ('neighbourhood file', 'nFile', (), 'the file that lists the neighbours of every item'),
    ('weight file', 'wFile', ('_wFile',), 'the file that holds the weight of every item'),
    ('item separator', 'sep', ('seperator',), 'the separator of the items of a line, and in save() of the items of a '
                                              'pattern (a tab by default)'),
    ('sequence separator', 'sepSeq', (), 'the separator of the itemsets of a sequence'),
    ('output file', 'outFile', ('oFile', 'outputFile'), 'the file that save() writes, and that HUPMS and SHUGrowth '
                                                        'write while they mine'),
    ('minimum support', 'minSup', ('minsup', 'minSupport'), 'the minimum support (a count or a proportion)'),
    ('minimum periodic support', 'minPS', ('periodicSupport',), 'the minimum periodic support'),
    ('maximum periodicity', 'maxPer', ('period', 'maxPeriod', 'regularity', 'maxIAT'),
     'the largest inter-arrival time of a periodic occurrence'),
    ('maximum lability', 'maxLa', ('maxLA',), 'the maximum lability of a stable periodic-frequent pattern'),
    ('minimum utility', 'minUtil', (), 'the minimum utility of a high utility pattern'),
    ('minimum weighted support', 'minWS', ('WS',), 'the minimum weighted support'),
    ('maximum length', 'maxLength', ('maxlen', 'maxlength'), 'the largest length of a pattern'),
    ('number of patterns', 'k', (), 'the number of patterns that a top-k miner finds'),
    ('number of fuzzy regions', 'numRegions', ('k',), 'the number of fuzzy regions kept per item of a fuzzy miner'),
    ('number of Spark workers', 'numWorkers', ('numWorker',), 'the number of Spark executors'),
    ('number of threads', 'threads', (), 'the number of threads of a multi-threaded miner'),
    ('fast reader', 'fastIO', ('fastio',), 'whether PGeoBitGrowth reads the files with its fast reader'),
)

#: The canonical names of the parameters that name a file (the input database and the auxiliary files).
FILE_PARAMETERS = ('iFile', 'nFile', 'wFile', 'MIS')

#: The names of the parameter that takes the input database: the canonical one followed by its deprecated aliases.
DATABASE_PARAMETERS = ('iFile',) + tuple(old for old, new in ALIASES.items() if new == 'iFile')

_HERE = os.path.dirname(os.path.abspath(__file__))
# the frames of these files are skipped, so that a warning points at the line of the user's code
_WRAPPERS = tuple(os.path.join(_HERE, name) for name in ('_parameterNames.py', '_miningTimeout.py',
                                                          '_thresholds.py', '_candidatePatterns.py', '_minerBase.py'))


def canonicalName(name, algorithm=None):
    """Return the canonical name of the parameter ``name``, which is ``name`` itself if it is not deprecated.

    Parameters
    ----------
    name : str
        The name of a parameter, canonical or deprecated.
    algorithm : type or None, default=None
        The class of the algorithm. A name whose canonical name depends on the algorithm (``k``) is mapped only
        where the class declares it as an alias; without a class, only :data:`ALIASES` is used.

    Returns
    -------
    str
        The canonical name.

    Examples
    --------
    >>> from PAMI._parameterNames import canonicalName
    >>> canonicalName('period'), canonicalName('minSup'), canonicalName('k')
    ('maxPer', 'minSup', 'k')
    """
    if algorithm is not None:
        for aliases in classAliases(algorithm).values():
            if name in aliases:
                return aliases[name]
    return ALIASES.get(name, name)


def parameterAliases(function):
    """Return {deprecated name: canonical name} of a function decorated with :func:`renamedParameters` ({} if none).

    Parameters
    ----------
    function : collections.abc.Callable
        A function or method, possibly wrapped by the limits of :class:`PAMI._miningTimeout.MiningTimeoutMixin`.

    Returns
    -------
    dict
        The aliases, a new dict.
    """
    return dict(getattr(function, '_parameterAliases', None) or {})


def classAliases(algorithm):
    """Return the deprecated parameter names of an algorithm, by method: {method name: {old name: canonical name}}.

    Only the constructor (``__init__``), ``mine()`` and ``save()`` are examined, and a method without deprecated
    names is omitted.

    Parameters
    ----------
    algorithm : type
        The class of the algorithm.

    Returns
    -------
    dict
        The aliases of each method.

    Examples
    --------
    >>> from PAMI._parameterNames import classAliases
    >>> from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
    >>> classAliases(PPPGrowth)['__init__']
    {'period': 'maxPer'}
    """
    found = {}
    for method in ('__init__', 'mine', 'save'):
        aliases = parameterAliases(getattr(algorithm, method, None))
        if aliases:
            found[method] = aliases
    return found


def _stackLevel(skip=0):
    """The stack level, for :func:`warnings.warn` called by the caller of this function, of the first frame outside
    the wrappers of PAMI, after ``skip`` further frames (such as a constructor that warns about its own argument)."""
    frame, level = sys._getframe(2 + skip), 2 + skip
    while frame is not None and os.path.abspath(frame.f_code.co_filename) in _WRAPPERS:
        frame, level = frame.f_back, level + 1
    return level


def warnDeprecated(message):
    """Emit a :class:`DeprecationWarning` that points at the user's code calling the function that calls this one.

    Parameters
    ----------
    message : str
        The message, which should name the deprecated feature and its replacement.
    """
    warnings.warn(message, DeprecationWarning, stacklevel=_stackLevel(skip=1))


def deprecatedMethod(newName, oldName):
    """Return a method ``oldName`` that calls the method ``newName`` of its object with one DeprecationWarning.

    It is assigned in the class body, as ``get_numberOfPatterns = deprecatedMethod('getNumberOfPatterns',
    'get_numberOfPatterns')``, so that code that calls a method by its former, not camel-case, name keeps working.

    Parameters
    ----------
    newName : str
        The name of the method that replaces it.
    oldName : str
        The deprecated name.

    Returns
    -------
    collections.abc.Callable
        The method.
    """

    def method(self, *args, **kwargs):
        warnings.warn(f"{type(self).__name__}.{oldName}() is deprecated and will be removed in a future version; use "
                      f"{newName}() instead.", DeprecationWarning, stacklevel=_stackLevel())
        return getattr(self, newName)(*args, **kwargs)

    caller = sys._getframe(1)                                       # the body of the class that assigns the alias
    method.__name__ = oldName
    method.__qualname__ = f"{caller.f_code.co_name}.{oldName}"
    method.__module__ = caller.f_globals.get('__name__', method.__module__)
    target = f"``{newName}``" if newName.startswith('_') else f":meth:`{newName}`"
    method.__doc__ = f"Deprecated alias of {target}, kept so that existing code keeps working."
    method._deprecatedAliasOf = newName
    return method


#: (private attribute, public method that returns the same information), for the messages of the deprecated attributes
_PUBLIC_METHODS = (
    ('_patterns', 'getPatterns'), ('_finalPatterns', 'getPatterns'), ('_frequentPatterns', 'getPatterns'),
    ('_frequentSubgraphs', 'getPatterns'), ('_kSubgraphs', 'getKSubgraphs'), ('_runtime', 'getRuntime'),
    ('_runTime', 'getRuntime'), ('_memoryUSS', 'getMemoryUSS'), ('_memoryRSS', 'getMemoryRSS'),
)


def _deprecatedAttribute(oldName, newName):
    """The read-only property ``oldName`` of :func:`deprecatedAttributes`, which reads ``newName``."""

    def attribute(self):
        value = getattr(self, newName)
        cls = type(self)
        method = dict(_PUBLIC_METHODS).get(newName)
        parameter = canonicalName(oldName.removesuffix('Input'), cls)
        if method is not None and callable(getattr(cls, method, None)):
            advice = f"use {method}() instead."
        elif parameter in inspect.signature(cls).parameters:
            advice = f"use getParameters()[{parameter!r}] instead, the value given to the constructor."
        else:
            advice = "it is an internal variable of the algorithm and has no public replacement."
        warnings.warn(f"{cls.__name__}.{oldName} is deprecated and will be removed in a future version; {advice}",
                      DeprecationWarning, stacklevel=2)
        return value

    attribute.__name__ = oldName
    # ':meta private:' keeps the deprecated names out of the API reference
    attribute.__doc__ = "Deprecated read-only alias of an internal variable.\n\n:meta private:"
    return property(attribute)


def deprecatedAttributes(**names):
    """Decorate a class whose public instance attributes have become private, so that the old names can still be read.

    Each old name becomes a read-only property that returns the private attribute and emits one
    :class:`DeprecationWarning`, which names the old attribute and the public method that replaces it, if there is
    one; assigning to it raises :class:`AttributeError`. The pairs are recorded in the immutable class attribute
    ``_deprecatedAttributes``, and subclasses inherit the properties.

    Parameters
    ----------
    **names : str
        The old, public name of each attribute and its private name, as ``oFile='_oFile'``.

    Returns
    -------
    collections.abc.Callable
        The decorator, which returns the class itself.

    Raises
    ------
    ValueError
        If the class still defines one of the old names.

    Examples
    --------
    >>> import warnings
    >>> from PAMI._parameterNames import deprecatedAttributes
    >>> @deprecatedAttributes(count='_count')
    ... class Miner:
    ...     def __init__(self):
    ...         self._count = 3
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter('always')
    ...     Miner().count
    3
    >>> len(caught)
    1
    """

    def decorate(cls):
        for old, new in names.items():
            if old in cls.__dict__:
                raise ValueError(f"{cls.__name__} still defines {old!r}")
            setattr(cls, old, _deprecatedAttribute(old, new))
        cls._deprecatedAttributes = tuple(names.items())
        return cls

    return decorate


def constructorParameters(algorithm, args, kwargs):
    """Return {canonical parameter name: value} of a constructor called with ``args`` and ``kwargs``.

    A parameter that was not given has its default value, and one given by a deprecated name is listed under its
    canonical name. The values are not copied.

    Parameters
    ----------
    algorithm : type
        The class whose constructor was called.
    args : tuple
        The positional arguments, without the instance.
    kwargs : dict
        The keyword arguments.

    Returns
    -------
    dict
        The parameters, a new dict in the order of the signature.
    """
    initializers = []
    for cls in algorithm.__mro__:
        if cls.__init__ is not object.__init__ and cls.__init__ not in initializers:
            initializers.append(cls.__init__)
    return _boundParameters(initializers, args, kwargs)


def _boundParameters(initializers, args, kwargs):
    """The parameters of the first constructor; arguments that it only collects, in ``*args`` or ``**kwargs``, get
    their names from the next constructor, that of the base class, if they fit it."""
    aliases = parameterAliases(initializers[0])
    signature = inspect.signature(initializers[0])
    bound = signature.bind(None, *args, **{aliases.get(name, name): value for name, value in kwargs.items()})
    bound.apply_defaults()
    values, further, furtherKeywords, collects = {}, (), {}, False
    for position, (name, value) in enumerate(bound.arguments.items()):
        kind = signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            furtherKeywords, collects = value, True
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            further, collects = value, True
        elif position:                                                      # the first parameter is the instance
            values[name] = value
    if collects:
        try:
            inherited = _boundParameters(initializers[1:], further, furtherKeywords)
        except (IndexError, TypeError):
            inherited = furtherKeywords
        values = {**inherited, **values}
    return values


def _owner(function, args):
    """The name of the callable for the messages: the class for a constructor, Class.method for a method."""
    if args and function.__name__ in ('__init__', 'mine', 'save', 'startMine', 'Mine') \
            and not isinstance(args[0], (str, bytes, int, float)):
        cls = type(args[0])
        return cls.__name__ if function.__name__ == '__init__' else f"{cls.__name__}.{function.__name__}()"
    return f"{function.__qualname__}()"


def withAliases(function, aliases):
    """Wrap ``function`` so that it also accepts the deprecated keyword names in ``aliases``.

    A keyword argument given by a deprecated name is passed on under its canonical name, with one
    :class:`DeprecationWarning` that names both; giving a deprecated name together with its canonical name raises
    :class:`TypeError`. The wrapper has the signature of ``function``, which holds only the canonical names, and
    records the aliases as its attribute ``_parameterAliases``.

    Parameters
    ----------
    function : collections.abc.Callable
        The function, whose parameters have the canonical names.
    aliases : dict
        {deprecated name: canonical name}.

    Returns
    -------
    collections.abc.Callable
        The wrapper, or ``function`` itself if ``aliases`` is empty.

    Raises
    ------
    ValueError
        If a canonical name is not a parameter of ``function``, or a deprecated name is one.
    """
    if not aliases:
        return function
    signature = inspect.signature(function)
    for old, new in aliases.items():
        if new not in signature.parameters:
            raise ValueError(f"{function.__qualname__} has no parameter {new!r}, the new name of {old!r}")
        if old in signature.parameters:
            raise ValueError(f"{function.__qualname__} still has the deprecated parameter {old!r}")
    aliases = dict(aliases)

    @functools.wraps(function)
    def renamed(*args, **kwargs):
        for old in [name for name in kwargs if name in aliases]:
            new = aliases[old]
            owner = _owner(function, args)
            if new in kwargs:
                raise TypeError(f"{owner} got the parameter {new!r} and its deprecated name {old!r}; give only "
                                f"{new!r}")
            warnings.warn(f"{owner}: the parameter {old!r} is deprecated and will be removed in a future version; "
                          f"use {new!r} instead.", DeprecationWarning, stacklevel=_stackLevel())
            kwargs[new] = kwargs.pop(old)
        return function(*args, **kwargs)

    renamed.__signature__ = signature
    renamed._parameterAliases = aliases
    renamed._aliasedFunction = function
    return renamed


def renamedParameters(*names, **mapping):
    """Decorate a function whose parameters have been renamed, so that it still accepts the old names.

    Parameters
    ----------
    *names : str
        Deprecated names whose canonical name is given by :data:`ALIASES`.
    **mapping : str
        Deprecated names whose canonical name depends on the algorithm, as ``k='numRegions'``.

    Returns
    -------
    collections.abc.Callable
        The decorator, which applies :func:`withAliases`.

    Raises
    ------
    KeyError
        If a name in ``names`` is not in :data:`ALIASES`.
    """
    aliases = {name: ALIASES[name] for name in names}
    aliases.update(mapping)

    def decorate(function):
        return withAliases(function, aliases)

    return decorate


def aliasesOutermost(function, wrap):
    """Apply ``wrap`` to the function underneath the aliases of ``function``, and the aliases on top of the result.

    The constructor wrappers that bind the arguments to the signature (the check of the thresholds) must see the
    canonical names, so that a value given by a deprecated name is checked like any other; they are therefore
    applied below the aliases.
    """
    aliases = getattr(function, '_parameterAliases', None)
    inner = getattr(function, '_aliasedFunction', None)
    if not aliases or inner is None:
        return wrap(function)
    return withAliases(wrap(inner), aliases)
