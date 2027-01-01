"""Validation of the user-specified thresholds of the mining algorithms.

Every parameter of an algorithm whose name starts with ``min`` or ``max`` (minSup, maxPer, minPS, minPR, minUtil,
minWS, minLength, ...) is a threshold that must be greater than 0, and a threshold that is a ratio (minAllConf,
minPR, minConf, ...) must in addition be at most 1. A violation raises :class:`InvalidThresholdError` when the
algorithm is constructed, before any data is read. The minimum leverage ``minLev`` is exempt, since a leverage lies
in [-0.25, 0.25] and 0 means independence, and ``None`` is accepted only for a threshold that has a default value,
whereas ``None`` for a required threshold raises the error.
"""

import functools
import inspect
import math
import re
from fractions import Fraction

from PAMI import _databaseIO as _dbIO
from PAMI.constraints import InvalidParameterError


class InvalidThresholdError(InvalidParameterError):
    """A user-specified threshold is 0, negative, not a number, or a ratio above 1.

    It is a subclass of :class:`PAMI.constraints.InvalidParameterError` and so of :class:`ValueError`, so that code
    catching either also catches it. The constructor checks only these conditions; :func:`PAMI.constraints.check`
    checks the complete validity constraints of an algorithm (for example, that a float minSup is at most 1).

    Attributes
    ----------
    algorithm : str or None
        The algorithm.
    problems : list of str
        The message, as a list of one problem.
    """

    def __init__(self, message, algorithm=None):
        ValueError.__init__(self, message)
        self.algorithm = algorithm
        self.problems = [message]

    def __reduce__(self):
        return type(self), (self.problems[0], self.algorithm)


# thresholds that are ratios in (0, 1] in every algorithm that takes them
_RATIOS = frozenset({'minAllConf', 'minPR', 'minConf', 'minRS', 'maxOR', 'minGTC', 'minGTPC'})
# parameters named min... or max... that may be 0 or negative
_EXEMPT = frozenset({'minLev'})            # leverage lies in [-0.25, 0.25]; 0 means independence
_NAME = re.compile(r'^(min|max)[A-Za-z]')
# sizes of a window over a stream, which are checked as thresholds are
_SIZES = frozenset({'windowSize', 'paneSize'})
# parameters that are no share of anything
_COUNTED = frozenset({'minUtil', 'minWS', 'minWeight', 'windowSize', 'paneSize'})


def isThreshold(name):
    """Return True if the parameter ``name`` is a threshold that must be greater than 0."""
    return name in _SIZES or bool(_NAME.match(name)) and name not in _EXEMPT


def checkThreshold(name, value, algorithm='The algorithm'):
    """Raise :class:`InvalidThresholdError` unless ``value`` is a valid value of the threshold ``name``.

    ``None`` is accepted, so that a threshold that an algorithm leaves optional can stay unset; the constructor
    wrapper :func:`checkingThresholds` rejects ``None`` for a threshold without a default value before it calls
    this function.

    Parameters
    ----------
    name : str
        Name of the threshold, e.g. ``'minSup'``.
    value : int, float, str or None
        The value given by the user: an int, a float, or a str holding a number or a percentage (``'40%'``). A str
        is read as the algorithms read it, as a float if it contains a decimal point and as an int otherwise.
    algorithm : str, default='The algorithm'
        Name of the algorithm, used in the message.

    Raises
    ------
    InvalidThresholdError
        If the value is not a number, is 0 or negative, or is a ratio outside (0, 1].

    Examples
    --------
    >>> from PAMI._thresholds import checkThreshold
    >>> checkThreshold('minSup', 0.4, 'FPGrowth')
    >>> try:
    ...     checkThreshold('minSup', '1e-1', 'FPGrowth')
    ... except ValueError as error:
    ...     print(error)
    FPGrowth: minSup must be an int or a number with a decimal point, but '1e-1' was given.
    """
    if value is None:
        return
    if isinstance(value, bool):
        raise InvalidThresholdError(f"{algorithm}: {name} must be a number, but {value!r} was given.", algorithm)
    if isinstance(value, str) and value.strip().endswith('%') and name in _COUNTED:
        raise InvalidThresholdError(f"{algorithm}: {name} cannot be a percentage, but {value!r} was given.", algorithm)
    try:
        text = value.strip() if isinstance(value, str) else None
        if text is not None and text.endswith('%'):                     # a percentage, as GThreePGrowth accepts
            number = float(text[:-1]) / 100
        elif text is not None:
            # read as the algorithms read it: a float if it has a decimal point (or is inf), otherwise an int, so that
            # "1e-1", which their int() cannot read, is rejected here rather than inside mine()
            number = float(text) if '.' in text or text.lower().lstrip('+') in ('inf', 'infinity') else int(text)
        else:
            number = float(value)
    except (TypeError, ValueError):
        expected = "an int or a number with a decimal point" if isinstance(value, str) else "a number"
        raise InvalidThresholdError(f"{algorithm}: {name} must be {expected}, but {value!r} was given.",
                                    algorithm) from None
    if math.isnan(number):
        raise InvalidThresholdError(f"{algorithm}: {name} must be a number, but {value!r} was given.", algorithm)
    if name in _RATIOS:
        if not 0 < number <= 1:
            raise InvalidThresholdError(
                f"{algorithm}: {name} is a ratio and must lie in the range (0, 1], that is, be greater than 0 and at "
                f"most 1, but {value!r} was given.", algorithm)
    elif number <= 0:
        raise InvalidThresholdError(
            f"{algorithm}: {name} must be greater than 0, but {value!r} was given.{_hint(algorithm, name)}",
            algorithm)


def _hint(algorithm, name):
    """The advice that follows the message on a threshold that is not greater than 0, which depends on the rule of
    the parameter (:func:`PAMI.constraints.rule`): a proportion is never advised to be a count. The rule is looked up
    by the class name, which need not be in the registry (a subclass, or a class of a ``*_old`` module)."""
    from PAMI.constraints import _rule

    current = _rule(algorithm, name)
    if current.kind == "proportion":
        return " Use a number in (0, 1]."
    if current.kind in ("positiveInt", "optionalPositiveInt", "positiveIntOrInf", "free"):
        return " Use an int of at least 1."
    if current.kind == "range" and current._interval() != "(0, inf)":
        return f" Use a number in {current._interval()}."
    if current.kind in ("positive", "range"):
        return ""
    return (f" Use a value of at least 1, or, where {algorithm} reads {name} as a proportion, a decimal number "
            f"between 0 and 1.")


def _plain(value):
    """A NumPy number as the Python int or float it stands for, since the algorithms test ``type(value) is int`` or
    ``isinstance(value, float)`` and would otherwise read ``numpy.float64(0.4)`` as a count; other values unchanged."""
    if type(value).__module__ == "numpy" and hasattr(value, "item"):
        # via str for floats, so that numpy.float32(0.4) becomes 0.4 and not 0.4000000059604645
        plain = float(str(value)) if "float" in type(value).__name__ else value.item()
        if isinstance(plain, (int, float)) and not isinstance(plain, bool):
            return plain
    return value


def _percentage(algorithm, name, value):
    """A str such as ``'40%'`` as the proportion 0.4, which every algorithm reads, unless the parameter is itself in
    percent, such as minUR, and a str such as ``'20'`` for minUtil as the number; other values unchanged."""
    if isinstance(value, str) and value.strip().endswith("%"):
        from PAMI.constraints import _rule
        if _rule(algorithm, name).kind in ("countOrFraction", "duration", "proportion"):
            return number(value)
    elif isinstance(value, str):
        from PAMI.constraints import _rule
        kind = _rule(algorithm, name).kind
        if kind == "positive" or kind.endswith("Int"):
            return float(value) if not value.strip().lstrip("+").isdigit() else int(value)        # no algorithm reads these as a proportion
    return value


def _checkInput(algorithm, value):
    """Raise a TypeError for an input that is neither the name of a file nor a data frame, such as a list of
    transactions; most algorithms would find no pattern in it and not say why."""
    if isinstance(value, (list, tuple, set, frozenset, dict)):
        from PAMI.constraints import _rule
        if _rule(algorithm, "iFile").kind in ("file", "fileOrUrl", "localFile"):
            raise TypeError(f"{algorithm}: iFile must be a file name, a URL or a pandas DataFrame, such as "
                            f"pd.DataFrame({{'Transactions': [...]}}), but a {type(value).__name__} was given.")


def checkingThresholds(init, names=None):
    """Wrap the constructor ``init`` of an algorithm so that it checks the thresholds it is given.

    Only the outermost constructor of an object checks, so that a subclass may pass internal values to the
    constructor of its base class. If the arguments do not fit the signature, the original constructor is called
    unchecked and raises its own TypeError. A NumPy number given as a threshold is passed on as the Python int or
    float it stands for, a path as a str, and a data frame whose items are not all str as a copy in which they are
    (:func:`PAMI._databaseIO.plainInput`).

    Parameters
    ----------
    init : collections.abc.Callable
        The constructor to wrap; a constructor that is already wrapped is returned unchanged.
    names : list of str or None, default=None
        The parameters to check; None checks every parameter whose name starts with ``min`` or ``max``, except
        ``minLev``, and also such a name passed through ``**kwargs``.

    Returns
    -------
    collections.abc.Callable
        The wrapped constructor, which raises :class:`InvalidThresholdError` for an invalid threshold and for
        ``None`` given to a threshold without a default value.
    """
    if getattr(init, '_checksThresholds', False):
        return init
    if getattr(init, '_parameterAliases', None):
        # a constructor that accepts deprecated parameter names (PAMI._parameterNames): the check is applied below
        # the aliases, so that it binds the canonical names and also checks a value given by a deprecated name
        from PAMI._parameterNames import aliasesOutermost
        return aliasesOutermost(init, lambda inner: checkingThresholds(inner, names))
    signature = inspect.signature(init)
    explicit = names is not None
    if not explicit:
        names = [p.name for p in signature.parameters.values() if isThreshold(p.name)]
    # a threshold without a default value must be given: None is accepted only where the algorithm offers it
    required = {p.name for p in signature.parameters.values() if p.default is inspect.Parameter.empty}
    keywords = not explicit and any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())

    @functools.wraps(init)
    def checked(self, *args, **kwargs):
        if not self.__dict__.get('_thresholdsChecked', False):
            object.__setattr__(self, '_thresholdsChecked', True)
            self.__dict__.setdefault('_constructorArguments', (args, kwargs))                # for getParameters()
            try:
                bound = signature.bind(self, *args, **kwargs)
            except TypeError:
                bound = None
            if bound is not None:
                algorithm = type(self).__name__
                _checkInput(algorithm, bound.arguments.get("iFile"))
                for name in names:
                    if name in bound.arguments:
                        if bound.arguments[name] is None and name in required:
                            raise InvalidThresholdError(f"{algorithm}: {name} is required, but None was given.",
                                                        algorithm)
                        checkThreshold(name, bound.arguments[name], algorithm)
                        plain = _percentage(algorithm, name, _plain(bound.arguments[name]))
                        if plain is not bound.arguments[name]:
                            bound.arguments[name] = plain
                            args, kwargs = bound.args[1:], bound.kwargs
                if keywords:
                    for name, value in kwargs.items():
                        if name not in signature.parameters and isThreshold(name):
                            checkThreshold(name, value, algorithm)
            # a path becomes a str and the items of a data frame become str, as they are read from a file
            args = tuple(map(_dbIO.plainInput, args))
            kwargs = {name: _dbIO.plainInput(value) for name, value in kwargs.items()}
            if bound is not None:                                    # for the check of the database by mine()
                given = signature.bind(self, *args, **kwargs)
                given.apply_defaults()
                self.__dict__['_databaseInput'] = given.arguments.get('iFile')
                self.__dict__['_databaseSep'] = given.arguments.get('sep', '\t')
        init(self, *args, **kwargs)

    checked._checksThresholds = True
    return checked


def number(value):
    """The number that a ratio given as a str stands for, such as 0.5 for '0.5' and for '50%'; other values unchanged."""
    if isinstance(value, str):
        text = value.strip()
        return float(text[:-1]) / 100 if text.endswith('%') else float(text)
    return value


def proportion(value, size):
    """The product of a threshold given as a proportion and the size it refers to, such as a number of transactions.

    The threshold means the decimal number that the user has written. In floating point, ``0.07 * 100`` is
    7.000000000000001, so that a pattern with the support 7 would be lost. If the exact product is a whole number,
    it is therefore returned without a rounding error, as a float; otherwise the result is ``value * size``.

    Examples
    --------
    >>> from PAMI._thresholds import proportion
    >>> 0.07 * 100, proportion(0.07, 100), proportion(0.5, 5)
    (7.000000000000001, 7.0, 2.5)
    """
    product = value * size
    if isinstance(value, float) and math.isfinite(product):
        exact = Fraction(repr(value)) * Fraction(size)
        if exact.denominator == 1:
            return float(exact.numerator)
        # a proportion computed as i / size, such as 15 / 29, stands for the support i
        nearest = round(product)
        if nearest and value == nearest / size:
            return float(nearest)
    return product


def argumentNumber(text):
    """The number of a command-line argument, such as minUtil: an int, or a float if it is not a whole number."""
    try:
        return int(text)
    except ValueError:
        return float(text)


def exactProportion(value, size):
    """The product of a proportion, a float or a str holding one, and the size it refers to, as a Fraction.

    As in :func:`proportion`, a proportion computed as ``i / size``, such as 7 / 30, stands for the support i, although
    its float is slightly larger than 7 / 30.
    """
    nearest = round(float(value) * size)
    if nearest and float(value) == nearest / size:
        return Fraction(nearest)
    return Fraction(value.strip() if isinstance(value, str) else repr(float(value))) * size


def commonUnit(*values):
    """The smallest unit u for which every threshold times u is a whole number, and these whole numbers.

    Durations that are added up along a pattern, such as the lability, are computed in 1/u of a time unit, so that no
    rounding error of a proportional threshold can exceed the limit, as 5 * (1 - 0.8) = 1.0000000000000002 exceeds 1.
    """
    exact = [Fraction(value).limit_denominator(10 ** 9) if isinstance(value, float) and math.isfinite(value) else value
             for value in values]
    unit = math.lcm(*(value.denominator for value in exact if isinstance(value, (int, Fraction))))
    return (unit, *(int(value * unit) if isinstance(value, (int, Fraction)) else value for value in exact))
