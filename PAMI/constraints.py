"""Validity constraints of the parameters of every PAMI algorithm, and a function that checks them before a run.

Every algorithm takes an input database and thresholds whose valid values follow from the definitions of its
patterns: a minimum support is a count of at least 1 or a proportion in (0, 1], a fuzzy membership lies in [0, 1], a
maximum periodicity is a positive duration in the unit of the timestamps, and so on. The constructor rejects only a
parameter named ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1, such as
``minAllConf=1.5``, with :class:`PAMI.InvalidThresholdError`, a subclass of :class:`InvalidParameterError`. Every
other threshold, such as ``k`` or ``numRegions``, and any other value outside the ranges below can make the result
empty or wrong without an error: FPGrowth accepts ``minSup=1.5`` and finds no pattern, and PFPGrowth reads
``maxPer=1.5`` as 1.5 times the largest timestamp. Check the values with
:func:`check` before calling ``mine()``, as PAMI.agent and PAMI.assistant do before every run. Every catalogued
rule is at least as strict as the constructor, so that values that pass :func:`check` are not rejected by it; the
exception is the parameters of kind ``free``, such as the tuning options ``maxRetries`` and ``maxSubSplits`` of the
Spark miners, which :func:`check` does not examine.

The thresholds of a few algorithms, such as ``minSup`` of Muse, are arguments of ``mine()`` rather than of the
constructor; :data:`MINE_ARGUMENTS` catalogues them, :func:`check` examines them when they are passed as
``mine={...}``, and :func:`describe` lists them after the constructor parameters, each marked as an argument of
``mine()`` with whether it is required or its default.

The rules are keyed by the canonical parameter names of ``PAMI._parameterNames`` (``iFile``, ``minSup``,
``maxPer``, ``minPS``, ...). :func:`check`, :func:`describe`, :func:`rule` and :func:`durationBase` also accept a
deprecated name that the algorithm still accepts, such as ``period`` of PPPGrowth: they use the rule of its
canonical name and say so with a :class:`DeprecationWarning`, and :func:`check` returns the arguments under their
canonical names, so that they can be passed to the constructor.

A duration given as a float is a proportion of a size of the database that differs between the algorithms: most
periodic-frequent and partial periodic miners, such as PFPGrowth, multiply it by the largest timestamp, whereas
others, such as GPFgrowth, multiply it by the number of transactions. The rule of every duration states its base,
and :func:`durationBase` returns it.

This module is the single source of the constraints: the *Validity constraints* section of every algorithm's
docstring, and the Sphinx page that lists them, are generated from it (``python tools/docs/constraints.py``).

Examples
--------
>>> from PAMI import constraints
>>> constraints.check("FPGrowth", minSup=0.2)
{'minSup': 0.2}
>>> try:
...     constraints.check("FPGrowth", minSup=0)
... except constraints.InvalidParameterError as error:
...     print(error.problems)
['minSup=0 is invalid: it must be an int of at least 1 (a count) or a float in (0, 1] (a proportion)']
>>> print(constraints.describe("FPGrowth", parameters=["minSup"]))
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
"""

import math
import os
from dataclasses import dataclass


class InvalidParameterError(ValueError):
    """A parameter of a PAMI algorithm violates its validity constraint (or the algorithm has no such parameter).

    Attributes
    ----------
    algorithm : str
        The algorithm.
    problems : list of str
        One message per invalid parameter.
    """

    def __init__(self, algorithm, problems):
        self.algorithm = algorithm
        self.problems = list(problems)
        super().__init__(f"{algorithm}: " + "; ".join(self.problems) + ".")

    def __reduce__(self):
        # so that the error survives pickling, as when it is raised in a joblib or multiprocessing worker
        return type(self), (self.algorithm, self.problems)


def _number(value):
    """The number a PAMI threshold stands for: a str is read as the algorithms read it, as a float if it contains a
    decimal point and as an int otherwise (so that ``"1e-1"``, which their ``int()`` cannot read, is rejected).

    Returns None if the value is not a number.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value if not (isinstance(value, float) and math.isnan(value)) else None
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text) if "." in text else int(text)
        except ValueError:
            return None
    try:                                              # numpy numbers
        return int(value) if float(value).is_integer() and "int" in type(value).__name__ else float(value)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class Rule:
    """The validity constraint of one parameter.

    ``kind`` is one of countOrFraction, duration, proportion, positiveInt, nonNegativeInt, optionalPositiveInt,
    optionalNonNegativeInt, positiveIntOrInf, positive, range, choice, file, fileOrUrl, localFile, separator, limit,
    flag, optionalFlag, or free (not checked). A file is the name of an existing file, a URL or a pandas DataFrame,
    whereas fileOrUrl excludes the DataFrame and localFile excludes the URL as well, for the algorithms that read
    only those. ``low`` and ``high`` bound a range; ``lowOpen`` and ``highOpen`` say whether a bound is
    excluded, and ``choices`` lists the values of a choice. ``unit`` names what a count or a
    duration counts. ``base`` applies to a duration only and names the quantity of which a float duration is a
    proportion, since the algorithms differ in it: ``"timestamp"``, the largest timestamp :math:`ts_{max}` of the
    database, or ``"transactions"``, the number :math:`|TDB|` of its transactions; :func:`durationBase` returns it.
    """

    kind: str
    unit: str = ""
    low: float = None
    high: float = None
    lowOpen: bool = False
    highOpen: bool = False
    note: str = ""
    base: str = "timestamp"
    choices: tuple = ()

    def text(self):
        """The constraint in words, as the documentation shows it."""
        unit = f" ({self.unit})" if self.unit else ""
        if self.kind == "countOrFraction":
            count = f"a count of {self.unit}" if self.unit else "a count"
            words = f"an int of at least 1 ({count}) or a float in (0, 1] (a proportion); a str is read as a number"
        elif self.kind == "duration":
            words = (f"an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of "
                     f"{self._baseWords()}{unit}); a str is read as a number")
        elif self.kind == "proportion":
            words = f"a number in {self._interval()}"
        elif self.kind == "positiveInt":
            words = f"an int of at least 1{unit}"
        elif self.kind == "nonNegativeInt":
            words = f"an int of at least 0{unit}"
        elif self.kind == "positive":
            words = f"a number greater than 0{unit}"
        elif self.kind == "range":
            words = f"a number in {self._interval()}{unit}"
        elif self.kind == "choice":
            names = [repr(choice) for choice in self.choices]
            words = f"one of {', '.join(names[:-1])} or {names[-1]}{unit}" if len(names) > 1 else f"{names[0]}{unit}"
        elif self.kind == "file":
            words = "the name of an existing file, a URL, or a pandas DataFrame, in the format described under " \
                    "Parameters"
        elif self.kind == "fileOrUrl":
            words = "the name of an existing file (a str or os.PathLike) or a URL, in the format described under " \
                    "Parameters; a pandas DataFrame is not accepted"
        elif self.kind == "localFile":
            words = "the name of an existing local file (a str or os.PathLike), in the format described under " \
                    "Parameters; a URL or a pandas DataFrame is not accepted"
        elif self.kind == "separator":
            words = "a non-empty str that does not occur inside an item"
        elif self.kind == "limit":
            words = f"None (no limit) or a number greater than 0{unit}"
        elif self.kind == "optionalPositiveInt":
            words = f"None or an int of at least 1{unit}"
        elif self.kind == "optionalNonNegativeInt":
            words = f"None or an int of at least 0{unit}"
        elif self.kind == "flag":
            words = "True or False"
        elif self.kind == "optionalFlag":
            words = f"True, False or None{unit}"
        elif self.kind == "positiveIntOrInf":
            words = f"an int of at least 1, or inf{unit}"
        else:
            words = "see Parameters"
        return words + (f"; {self.note}" if self.note else "") if self.kind != "free" or not self.note else self.note

    def _baseWords(self):
        return "the number of transactions" if self.base == "transactions" else "the largest timestamp"

    def _interval(self):
        low = "-inf" if self.low is None else f"{self.low:g}"
        high = "inf" if self.high is None else f"{self.high:g}"
        left = "(" if self.lowOpen or self.low is None else "["
        right = ")" if self.highOpen or self.high is None else "]"
        return f"{left}{low}, {high}{right}"

    def problem(self, value):
        """None if ``value`` satisfies the rule, otherwise why it does not."""
        kind = self.kind
        if kind == "free":
            return None
        if kind == "flag" or (kind == "optionalFlag" and value is not None):
            return None if isinstance(value, bool) or value in (0, 1) else "it must be True or False"
        if kind == "optionalFlag":
            return None
        if kind in ("limit", "optionalPositiveInt", "optionalNonNegativeInt") and value is None:
            return None
        if kind == "separator":
            return None if isinstance(value, str) and value != "" else "it must be a non-empty str"
        if kind == "choice":
            return None if value in self.choices else f"it must be {self.text()}"
        if kind in ("file", "fileOrUrl", "localFile"):
            if value is None:
                return "an input is required"
            if isinstance(value, (str, os.PathLike)):
                text = os.fspath(value)
                if "://" in text:
                    return None if kind != "localFile" else "a URL is not accepted: it must be the name of a local file"
                if os.path.exists(text):
                    return None
                return f"the file {text!r} does not exist"
            if kind == "file":
                return None if hasattr(value, "columns") else "it must be a file name, a URL or a pandas DataFrame"
            accepted = "a file name or a URL" if kind == "fileOrUrl" else "the name of a local file"
            if hasattr(value, "columns"):
                return f"a pandas DataFrame is not accepted: it must be {accepted}"
            return f"it must be {accepted}"
        number = _number(value)
        if number is None and isinstance(value, str):
            return "it must be an int or a number with a decimal point"
        if number is None:
            return "it is not a number"
        if kind in ("countOrFraction", "duration"):
            whole = "a count" if kind == "countOrFraction" else "a duration in the unit of the timestamps"
            part = "a proportion" if kind == "countOrFraction" else f"a proportion of {self._baseWords()}"
            valid = number >= 1 if isinstance(number, int) else 0 < number <= 1
            return None if valid else f"it must be an int of at least 1 ({whole}) or a float in (0, 1] ({part})"
        if kind in ("positiveInt", "nonNegativeInt", "optionalPositiveInt", "optionalNonNegativeInt"):
            # a float is rejected even when it is whole: the top-k miners read k=3.0 as a proportion of the database
            least = 0 if kind in ("nonNegativeInt", "optionalNonNegativeInt") else 1
            if not isinstance(number, int) or number < least:
                return f"it must be an int of at least {least}"
            return None
        if kind == "positiveIntOrInf":
            if number == math.inf:
                return None
            return None if isinstance(number, int) and number >= 1 else "it must be an int of at least 1, or inf"
        if kind in ("positive", "limit"):
            return None if number > 0 else "it must be greater than 0"
        if kind in ("proportion", "range"):
            if self.low is not None and (number < self.low or (self.lowOpen and number == self.low)):
                return f"it must be in {self._interval()}"
            if self.high is not None and (number > self.high or (self.highOpen and number == self.high)):
                return f"it must be in {self._interval()}"
            return None
        return None


_SUPPORT = Rule("countOrFraction")
_PROPORTION = Rule("proportion", low=0, high=1, lowOpen=True)    # as the constructor, which rejects 0
_FILE = Rule("file")

#: The rule of every parameter name, for every algorithm that has a parameter of that name; :data:`OVERRIDES`
#: holds the exceptions. A float duration is a proportion of the largest timestamp unless an override says otherwise.
RULES = {
    "iFile": _FILE, "nFile": _FILE, "wFile": _FILE, "MIS": _FILE,
    "sep": Rule("separator"),
    "timeout": Rule("limit", unit="seconds"), "memoryLimitMB": Rule("limit", unit="MB"),
    "verbose": Rule("flag"), "keepCandidates": Rule("optionalFlag", unit="None, the default, takes the default of the class"),
    "minSup": _SUPPORT, "minPS": _SUPPORT, "itemSup": _SUPPORT, "expSup": _SUPPORT, "expWSup": _SUPPORT,
    "minRF": _SUPPORT, "minCS": _SUPPORT,
    "maxPer": Rule("duration"), "maxSoPer": Rule("duration"), "minDur": Rule("duration"), "maxLa": Rule("duration"),
    "minAllConf": _PROPORTION, "minRS": _PROPORTION, "minPR": _PROPORTION, "maxOR": _PROPORTION,
    "relativePS": _PROPORTION, "minConf": _PROPORTION,
    "k": Rule("positiveInt", unit="the number of patterns to find"),
    "numRegions": Rule("nonNegativeInt", unit="fuzzy regions kept per item; 0 keeps every region"),
    "minLength": Rule("positiveInt", unit="items"),
    "faultTolerance": Rule("nonNegativeInt", unit="items that a transaction may miss"),
    "minUtil": Rule("positive", unit="a utility"), "minWeight": Rule("positive"), "minWS": Rule("positive"),
    "minRec": Rule("range", low=1, unit="periodic-intervals; it is not a proportion"),
    "X": Rule("range", low=0),
    "minUR": Rule("range", low=0, high=100, lowOpen=True, unit="percent"),
    "minLev": Rule("range", low=-0.25, high=0.25),
    "minLift": Rule("range", low=0, lowOpen=True),
    "maxPerAllConf": Rule("range", low=1),
    "threads": Rule("optionalPositiveInt", unit="threads; None reads the environment variable GFP_THREADS"),
    "fastIO": Rule("flag"), "outputSingleVertices": Rule("flag"), "outputGraphIds": Rule("flag"),
    "maxLength": Rule("positiveIntOrInf", unit="itemsets; inf, the default, sets no limit"),
    "maxGap": Rule("positiveIntOrInf", unit="itemsets; with 1 the itemsets of a pattern match consecutive itemsets; inf, "
                                          "the default, sets no limit"),
    "maxNumberOfEdges": Rule("positiveIntOrInf", unit="edges; inf, the default, sets no limit"),
    "sepSeq": Rule("separator"),
    "dbLen": Rule("optionalPositiveInt", unit="transactions; None counts the lines of dbFile"),
    "dbFile": Rule("free", note="a file name or URL, used only when dbLen is None"),
    "termOrder": Rule("free", note="a list of linguistic terms from the lowest to the highest"),
    "numWorkers": Rule("positiveInt", unit="workers"),
    "numGroups": Rule("optionalPositiveInt", unit="item groups; None means numWorkers"),
    "batchSize": Rule("positiveInt", unit="candidate patterns per kernel launch"),
    "minGTC": _PROPORTION, "minGTPC": _PROPORTION,
    "outFile": Rule("free", note="the output file, written by save()"),
    "windowSize": Rule("positiveInt", unit="panes per window"),
    "paneSize": Rule("positiveInt", unit="transactions per pane"),
    "ratio": Rule("proportion", low=0, high=1, lowOpen=True, note="a fraction, unlike the percentage minUR of RHUIM"),
}

_BY_TRANSACTIONS = Rule("duration", base="transactions")

#: The rule of a parameter of one algorithm, by (algorithm name, parameter name), where the algorithm reads the
#: parameter differently from the others: the algorithms that multiply a float duration by the number of
#: transactions instead of the largest timestamp, and a few others.
OVERRIDES = {
    # a float duration is a proportion of the number of transactions |TDB| (measured with timestamps 2, 4, ..., 20)
    **{(algorithm, parameter): _BY_TRANSACTIONS for algorithm, parameters in {
        "FGPFPMiner": ("maxPer",), "cuFGPFPMiner": ("maxPer",), "FPFPMiner": ("maxPer",),
        "cuFPFPMiner": ("maxPer",), "GPFPMiner": ("maxPer",), "STEclat": ("maxPer",),
        "LPPGrowth": ("maxPer", "maxSoPer", "minDur"), "LPPMBreadth": ("maxPer", "maxSoPer", "minDur"),
        "LPPMDepth": ("maxPer", "maxSoPer", "minDur"), "GPFgrowth": ("maxPer",), "GPPF_DFS": ("maxPer",),
        "PPF_DFS": ("maxPer",), "partialPeriodicFrequentPattern.cuGPPMiner": ("maxPer",),
        "PPGrowth": ("maxPer",), "EPCPGrowth": ("maxPer",),
        "RPGrowth": ("maxPer",), "SPPEclat": ("maxPer", "maxLa"), "SPPGrowth": ("maxPer", "maxLa"),
        "TSPIN": ("maxPer", "maxLa"), "WFRIMiner": ("maxPer",)}.items() for parameter in parameters},
    # an absolute duration: a float is a number of time units, not a proportion
    ("FPPFPMiner", "maxPer"): Rule("positive", unit="a duration in the unit of the timestamps; a float is not a "
                                                    "proportion"),
    ("FPPFPTwoPhase", "maxPer"): Rule("positive", unit="a duration in the unit of the timestamps; a float is not a "
                                                       "proportion"),
    ("cuFGPFPMiner", "numRegions"): Rule("optionalNonNegativeInt", unit="fuzzy regions kept per item; None or 0, the "
                                                                        "default, keeps every region"),
    ("GTCP", "minSup"): Rule("countOrFraction", unit="graphs"), ("GTCP", "iFile"): Rule("localFile"),
    ("spatialPrefixSpan", "maxGap"): Rule("positiveIntOrInf", unit="itemsets; 1 admits no extension by a new itemset; "
                                                                   "inf, the default, sets no limit"),
    # TUFP names the number of patterns to keep minSup
    ("TUFP", "minSup"): Rule("positiveInt", unit="the number k of patterns to keep; no proportion is accepted"),
    # PositionMining counts start positions and has its own default length
    ("PositionMining", "minSup"): Rule("positiveInt", unit="start positions; no proportion is accepted"),
    ("PositionMining", "maxLength"): Rule("positiveInt", unit="items"),
    # the minimum weighted support of WFRIMiner is a count or a proportion, that of SWFPGrowth a positive number
    ("WFRIMiner", "minWS"): _SUPPORT,
    ("FuzzyCMine", "minRF"): Rule("proportion", low=0, high=1, lowOpen=True,
                                  note="the sum of the memberships of an item is compared with minRF times the "
                                       "transactions"),
    ("FuzzyCMine", "minCS"): _PROPORTION,
    ("FuzzyCMine", "maxOR"): _PROPORTION,
    # the graph miners open the file by its name, whereas PositionMining reads a table from a file or a URL
    ("Muse", "iFile"): Rule("localFile"), ("GSpan", "iFile"): Rule("localFile"),
    ("TKG", "iFile"): Rule("localFile"), ("PositionMining", "iFile"): Rule("fileOrUrl"),
    # Spark reads the file itself
    ("parallelPFPGrowth", "iFile"): Rule("fileOrUrl"), ("parallel3PGrowth", "iFile"): Rule("fileOrUrl"),
}

#: The rules of the arguments of ``mine()``, by class name, for the algorithms whose ``mine()`` takes arguments other
#: than the limits ``timeout`` and ``memoryLimitMB`` that every ``mine()`` accepts. The constructor does not take
#: them, and :func:`check` examines them when they are passed as ``mine={...}``. The ranges are those that ``mine()``
#: itself enforces.
MINE_ARGUMENTS = {
    "Muse": {
        "minSup": Rule("range", low=0, high=1, unit="the minimum expected support, a proportion of the graphs"),
        "epsilon": Rule("range", low=0, high=1, unit="the relative error tolerance"),
        "delta": Rule("range", low=0, high=1, unit="the probability that a Monte-Carlo interval misses the occurrence probability"),
        "mode": Rule("choice", choices=("auto", "exact", "approximate")),
        "seed": Rule("optionalNonNegativeInt", note="None draws a new seed in every call"),
    },
    "Apriori": {"memorySaver": Rule("flag", note="kept for compatibility; it has no effect")},
    **{name: {"memorySaver": Rule("flag", note="True keeps fewer intermediate vectors or tid-sets; both settings give "
                                               "the same patterns")}
       for name in ("Aprioribitset", "ECLAT", "ECLATbitset")},
}

# words of the description of the input database in the algorithm's docstring -> invariant of its lines
_INPUT = (
    (("membership", "fuzzy"), "every item carries a membership in [0, 1]"),
    (("probabilit", "uncertain"), "every item carries an existential probability in [0, 1], and an item of "
                                  "probability 0 does not occur"),
    (("utilit",), "every line is ``items:transactionUtility:utilities``, with one non-negative utility per item"),
    (("timestamp",), "every line starts with an int timestamp, and the timestamps should not decrease from one line "
                     "to the next"),
)


# the algorithms that number the rows of a DataFrame without a timestamp column 1, 2, ...
_TIMESTAMPS_OPTIONAL = ("UPFPGrowth", "UPFPGrowthPlus")
_OPTIONAL_TIMESTAMPS = "a DataFrame may omit the timestamp column, whose rows are then numbered 1, 2, 3 and so on"

# the invariant of a database of uncertain graphs, whose edges, not items, carry the probabilities
_UNCERTAIN_EDGES = ("every edge carries an existential probability in [0, 1], and an edge of probability 0 is "
                    "dropped")


def _inputInvariants(description):
    text = description.lower()
    if "edge" in text:
        return [_UNCERTAIN_EDGES] if "probabilit" in text else []
    return [invariant for words, invariant in _INPUT if any(word in text for word in words)]


def _parameterDescription(source, name, parameter):
    """The description of a parameter in the Parameters section of class ``name`` of a source file."""
    import ast
    import re

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            doc = ast.get_docstring(node) or ""
            match = re.search(rf"^{re.escape(parameter)}\s*:.*\n((?:[ \t]+.*\n?)*)", doc, re.M)
            return " ".join(match.group(1).split()) if match else ""
    return ""


_ALIASES = {}        # class name -> {method: {deprecated name: canonical name}}, filled by _algorithm


def _algorithm(algorithm):
    """(name, family, database kind, [parameter names], module source) of an algorithm given by class, name or id.

    The deprecated parameter names of the algorithm are recorded in ``_ALIASES`` under its name, for
    :func:`_canonical`."""
    import inspect

    from PAMI._families import FAMILIES

    if inspect.isclass(algorithm):
        from PAMI._parameterNames import classAliases

        parts = algorithm.__module__.split(".")
        family = parts[1] if len(parts) > 1 else ""
        names = [p for p in inspect.signature(algorithm.__init__).parameters if p != "self"]
        source = inspect.getsource(inspect.getmodule(algorithm))
        _ALIASES[algorithm.__name__] = classAliases(algorithm)
        return algorithm.__name__, family, FAMILIES.get(family, ("", ""))[1], names, source
    from PAMI.agent._registry import registry

    entries = registry()
    entry = entries.get(algorithm)
    if entry is None and str(algorithm).startswith("PAMI.") and str(algorithm).count(".") >= 3:
        import importlib                                # a class path the registry does not list (e.g. *_old)
        module, name = str(algorithm).rsplit(".", 1)
        try:
            return _algorithm(getattr(importlib.import_module(module), name))
        except (ImportError, AttributeError):
            raise InvalidParameterError(str(algorithm), ["PAMI has no algorithm of that name"]) from None
    if entry is None:
        matches = sorted((e for e in entries.values() if e["name"].lower() == str(algorithm).lower()),
                         key=lambda e: (e["variant"] != "basic", e["id"]))
        if not matches:
            raise InvalidParameterError(str(algorithm), ["PAMI has no algorithm of that name"])
        if len({e["family"] for e in matches}) > 1:          # e.g. cuGPPMiner of two families
            raise InvalidParameterError(str(algorithm), ["the name is ambiguous; give one of the class paths "
                                                         + ", ".join(e["id"] for e in matches)])
        entry = matches[0]                                    # several variants of one family: the basic one
    import PAMI

    path = os.path.join(os.path.dirname(os.path.dirname(PAMI.__file__)), *entry["id"].split(".")[:-1]) + ".py"
    with open(path, encoding="utf-8", errors="replace") as file:
        source = file.read()
    _ALIASES[entry["name"]] = entry.get("aliases", {})
    return entry["name"], entry["family"], entry["database"], [p["name"] for p in entry["parameters"]], source


def _canonical(name, parameter, method="__init__", stacklevel=3):
    """The canonical name of ``parameter`` of the constructor (or of ``method``) of the algorithm of class name
    ``name``, resolved by :func:`_algorithm` before; a deprecated name gives a DeprecationWarning that names both."""
    new = _ALIASES.get(name, {}).get(method, {}).get(parameter)
    if new is None:
        return parameter
    import warnings

    where = "" if method == "__init__" else f" of {method}()"
    warnings.warn(f"{name}: the parameter {parameter!r}{where} is deprecated; the constraints of its new name "
                  f"{new!r} are used.", DeprecationWarning, stacklevel=stacklevel)
    return new


def _rule(name, parameter, family=None):
    """The rule of a parameter of the algorithm of class name ``name``, the key of :data:`OVERRIDES`; an algorithm whose
    name occurs in two families has the key ``family.name``."""
    return (OVERRIDES.get((f"{family}.{name}", parameter)) or OVERRIDES.get((name, parameter)) or
            RULES.get(parameter) or Rule("free"))


def rule(algorithm, parameter):
    """The rule of a parameter of an algorithm.

    Parameters
    ----------
    algorithm : type or str
        The algorithm's class, its name (``"GPFgrowth"``) or its full class path, resolved as in :func:`check`.
    parameter : str
        The name of the parameter.

    Returns
    -------
    Rule
        The rule of :data:`OVERRIDES` for this algorithm and parameter if there is one, otherwise the rule of
        :data:`RULES` for the parameter name, and ``Rule("free")`` if neither catalogues it.

    Raises
    ------
    InvalidParameterError
        If PAMI has no algorithm of that name or the name is ambiguous, as in :func:`check`.

    Examples
    --------
    >>> from PAMI import constraints
    >>> from PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth import GPFgrowth
    >>> constraints.rule(GPFgrowth, "maxPer").base, constraints.rule("PFPGrowth", "maxPer").base
    ('transactions', 'timestamp')

    A deprecated name that the algorithm still accepts gives the rule of its canonical name, with a
    DeprecationWarning:

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     constraints.rule("PPPGrowth", "period") == constraints.rule("PPPGrowth", "maxPer")
    True
    """
    name, family = _algorithm(algorithm)[:2]
    return _rule(name, _canonical(name, parameter), family)


def durationBase(algorithm, name):
    r"""The quantity of which an algorithm reads a float value of a duration parameter as a proportion.

    A duration (``maxPer``, ``maxSoPer``, ``maxLa``, ...) given as an int is used in the unit of the timestamps,
    whereas a float :math:`f \in (0, 1]` is multiplied by a size of the database, which is not the same for every
    algorithm: PFPGrowth, for example, multiplies it by the largest timestamp :math:`ts_{max}`, whereas GPFgrowth
    multiplies it by the number of transactions :math:`|TDB|`. The two differ whenever the timestamps are not the
    line numbers.

    Parameters
    ----------
    algorithm : type or str
        The algorithm's class, its name (``"PFPGrowth"``) or its full class path.
    name : str
        The name of the parameter.

    Returns
    -------
    str or None
        ``"timestamp"`` if a float is a proportion of the largest timestamp, ``"transactions"`` if it is a
        proportion of the number of transactions, and None if the algorithm has no parameter ``name`` or that
        parameter is not a duration.

    Raises
    ------
    InvalidParameterError
        If PAMI has no algorithm of that name or the name is ambiguous, as in :func:`check`.

    Examples
    --------
    >>> from PAMI import constraints
    >>> constraints.durationBase("PFPGrowth", "maxPer"), constraints.durationBase("GPFgrowth", "maxPer")
    ('timestamp', 'transactions')
    >>> print(constraints.durationBase("FPGrowth", "minSup"), constraints.durationBase("FPGrowth", "maxPer"))
    None None
    """
    algorithm, family, _, parameters, _ = _algorithm(algorithm)
    name = _canonical(algorithm, name)
    if name not in parameters:
        return None
    current = _rule(algorithm, name, family)
    return current.base if current.kind == "duration" else None


def constraints(algorithm):
    """[{"parameter", "kind", "constraint"}] for every constructor parameter of an algorithm.

    Parameters
    ----------
    algorithm : type or str
        The algorithm's class, its name (``"FPGrowth"``) or its full class path.
    """
    name, family, database, parameters, source = _algorithm(algorithm)
    found = []
    for parameter in parameters:
        current = _rule(name, parameter, family)
        text = current.text()
        if parameter == "iFile":
            text += "".join(f"; {invariant}" for invariant in
                            _inputInvariants(_parameterDescription(source, name, parameter)))
            if name in _TIMESTAMPS_OPTIONAL:
                text += f"; {_OPTIONAL_TIMESTAMPS}"
        if parameter == "nFile":
            text += "; every line is ``item<sep>neighbour<sep>...``"
        found.append({"parameter": parameter, "kind": current.kind, "constraint": text})
    return found


def _mineDefaults(source, name):
    """{argument: default} of the ``mine()`` of class ``name`` of a source file, the default being the text of its
    value as the source writes it, or None for a required argument."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name == "mine":
                    positional = method.args.posonlyargs + method.args.args
                    defaults = [None] * (len(positional) - len(method.args.defaults)) + method.args.defaults
                    pairs = list(zip(positional, defaults)) + list(zip(method.args.kwonlyargs,
                                                                       method.args.kw_defaults))
                    return {arg.arg: None if default is None else ast.unparse(default) for arg, default in pairs}
    return {}


def mineArguments(algorithm):
    """[{"parameter", "kind", "constraint", "default"}] for every catalogued argument of ``mine()`` of an algorithm.

    Parameters
    ----------
    algorithm : type or str
        The algorithm's class, its name (``"Muse"``) or its full class path, resolved as in :func:`check`.

    Returns
    -------
    list of dict
        One entry per argument of :data:`MINE_ARGUMENTS`, empty for an algorithm whose ``mine()`` takes only the
        limits ``timeout`` and ``memoryLimitMB``. ``default`` is the default value as the signature of ``mine()``
        writes it, such as ``'0.1'``, or None for a required argument.

    Examples
    --------
    >>> from PAMI import constraints
    >>> [item["parameter"] for item in constraints.mineArguments("Muse")]
    ['minSup', 'epsilon', 'delta', 'mode', 'seed']
    >>> [(item["parameter"], item["default"]) for item in constraints.mineArguments("Muse")][:3]
    [('minSup', None), ('epsilon', '0.1'), ('delta', '0.1')]
    >>> constraints.mineArguments("FPGrowth")
    []
    """
    name, _, _, _, source = _algorithm(algorithm)
    defaults = _mineDefaults(source, name)
    return [{"parameter": parameter, "kind": current.kind, "constraint": current.text(),
             "default": defaults.get(parameter)}
            for parameter, current in MINE_ARGUMENTS.get(name, {}).items()]


def _mineArgumentText(item):
    """The bullet of an argument of ``mine()``: its name, whether it is required or its default, and its rule."""
    state = "required" if item["default"] is None else f"default {item['default']}"
    return f"- ``{item['parameter']}`` (argument of mine(), {state}): {item['constraint']}."


def _shown(value):
    """The value as a message shows it: a DataFrame by its type and shape rather than by its rows."""
    if hasattr(value, "columns") and hasattr(value, "shape"):
        rows, columns = value.shape[0], value.shape[1]
        return (f"<{type(value).__name__} of {rows} row{'' if rows == 1 else 's'} and {columns} "
                f"column{'' if columns == 1 else 's'}>")
    return repr(value)


def check(algorithm, *, mine=None, **arguments):
    """Check the arguments of an algorithm against its validity constraints and return them.

    Parameters
    ----------
    algorithm : type or str
        The algorithm's class, its name (``"FPGrowth"``) or its full class path.
    mine : dict or None, default=None
        The arguments of ``mine()``, by name, for an algorithm whose thresholds are arguments of ``mine()`` rather
        than of the constructor, such as Muse; they are checked against :data:`MINE_ARGUMENTS`, and a required
        argument of ``mine()`` that the dict lacks, such as ``minSup`` of Muse, is reported. With None, the
        default, the arguments of ``mine()`` are not checked at all, so that ``check("Muse")`` checks only the
        constructor arguments, as it did before ``mine=`` was introduced.
    **arguments
        The arguments, by the names of the constructor's parameters. A deprecated name that the algorithm still
        accepts, such as ``period`` of PPPGrowth (see ``PAMI._parameterNames``), is checked under its canonical
        name (``maxPer``), with a DeprecationWarning; so is a deprecated argument of ``mine()`` in ``mine``.

    Returns
    -------
    dict
        The constructor arguments, unchanged apart from a deprecated name, which is replaced by its canonical name.

    Raises
    ------
    InvalidParameterError
        If an argument violates its constraint, or the constructor or ``mine()`` has no parameter of that name; the
        message lists every problem.

    Examples
    --------
    >>> from PAMI import constraints
    >>> constraints.check("Muse", mine={"minSup": 0.5, "mode": "exact"})
    {}
    >>> try:
    ...     constraints.check("Muse", minSup=0.5)
    ... except constraints.InvalidParameterError as error:
    ...     print(error.problems[0])
    it has no parameter 'minSup' (its parameters are iFile, timeout, memoryLimitMB, keepCandidates); minSup is an argument of mine(): pass it as mine={'minSup': ...}
    >>> try:
    ...     constraints.check("Muse", mine={"mode": "exact"})
    ... except constraints.InvalidParameterError as error:
    ...     print(error.problems[0])
    the required argument 'minSup' of mine() is missing: pass it as mine={'minSup': ...}

    A deprecated name is checked, and returned, under its canonical name:

    >>> import warnings
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     constraints.check("PPPGrowth", minPS=2, period=3)
    {'minPS': 2, 'maxPer': 3}
    """
    name, family, _, parameters, source = _algorithm(algorithm)
    ofMine = MINE_ARGUMENTS.get(name, {})
    problems = []
    renamed = {}
    for parameter, value in arguments.items():
        new = _canonical(name, parameter)
        if new != parameter and new in arguments:
            problems.append(f"{parameter!r} is the deprecated name of {new!r}; give only {new!r}")
            continue
        renamed[new] = value
    arguments = renamed
    if mine is not None:
        canonical = {}
        for parameter, value in mine.items():
            canonical[_canonical(name, parameter, "mine")] = value
        mine = canonical
    if mine is not None:
        # the required arguments of mine(), those without a default, are checked when mine= is given
        defaults = _mineDefaults(source, name)
        for parameter in ofMine:
            if parameter in defaults and defaults[parameter] is None and parameter not in mine:
                problems.append(f"the required argument {parameter!r} of mine() is missing: pass it as "
                                f"mine={{{parameter!r}: ...}}")
    for parameter, value in arguments.items():
        if parameter not in parameters:
            problem = f"it has no parameter {parameter!r} (its parameters are {', '.join(parameters)})"
            if parameter in ofMine:
                problem += f"; {parameter} is an argument of mine(): pass it as mine={{{parameter!r}: ...}}"
            problems.append(problem)
            continue
        reason = _rule(name, parameter, family).problem(value)
        if reason:
            problems.append(f"{parameter}={_shown(value)} is invalid: {reason}")
    for parameter, value in (mine or {}).items():
        if parameter not in ofMine:
            known = f" (its catalogued arguments are {', '.join(ofMine)})" if ofMine else ""
            problems.append(f"mine() has no catalogued argument {parameter!r}{known}")
            continue
        reason = ofMine[parameter].problem(value)
        if reason:
            problems.append(f"mine({parameter}={value!r}) is invalid: {reason}")
    if problems:
        raise InvalidParameterError(name, problems)
    return dict(arguments)


def describe(algorithm, parameters=None, mine=True):
    """The constraints of an algorithm as an RST bullet list (all parameters, or only those named).

    The parameters without a catalogued rule, such as the tuning options of the Spark miners, are named together in
    a last bullet, since their valid values are given only under Parameters and are not checked. The arguments of
    ``mine()`` of :data:`MINE_ARGUMENTS`, such as the thresholds of Muse, follow, each marked "(argument of mine()"
    with whether it is required or its default, unless ``mine`` is False.

    Examples
    --------
    >>> from PAMI import constraints
    >>> print(constraints.describe("Muse", parameters=["minSup", "epsilon"]))
    - ``minSup`` (argument of mine(), required): a number in [0, 1] (the minimum expected support, a proportion of the graphs).
    - ``epsilon`` (argument of mine(), default 0.1): a number in [0, 1] (the relative error tolerance).

    A deprecated name in ``parameters`` selects its canonical name, with a DeprecationWarning.
    """
    lines, unchecked = [], []
    if parameters is not None:
        name = _algorithm(algorithm)[0]
        canonical = []
        for parameter in parameters:
            canonical.append(_canonical(name, _canonical(name, parameter), "mine"))
        parameters = canonical
    for item in constraints(algorithm):
        if parameters is not None and item["parameter"] not in parameters:
            continue
        if item["kind"] == "free" and item["constraint"] == "see Parameters":
            unchecked.append(item["parameter"])
        else:
            lines.append(f"- ``{item['parameter']}``: {item['constraint']}.")
    if unchecked:
        lines.append("- " + ", ".join(f"``{name}``" for name in unchecked)
                     + ": see Parameters; these values are not checked.")
    if mine:
        lines += [_mineArgumentText(item) for item in mineArguments(algorithm)
                  if parameters is None or item["parameter"] in parameters]
    return "\n".join(lines)


def deprecatedNames(algorithm):
    """The sentence that lists the deprecated parameter names that an algorithm still accepts, or "" if none.

    Parameters
    ----------
    algorithm : type or str
        The algorithm's class, its name or its full class path, resolved as in :func:`check`.

    Returns
    -------
    str
        For example, for PPPGrowth, the sentence "Deprecated parameter names: ``period`` (use ``maxPer``) and ...".

    Examples
    --------
    >>> from PAMI import constraints
    >>> print(constraints.deprecatedNames("PPPGrowth").split(". ")[0])
    Deprecated parameter names: ``period`` (use ``maxPer``) and ``oFile`` of save() (use ``outFile``)
    >>> constraints.deprecatedNames("GenMax")
    ''
    """
    name = _algorithm(algorithm)[0]
    names = []
    for method, aliases in _ALIASES.get(name, {}).items():
        where = "" if method == "__init__" else f" of {method}()"
        names += [f"``{old}``{where} (use ``{new}``)" for old, new in aliases.items()]
    if not names:
        return ""
    listed = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    return (f"Deprecated parameter names: {listed}. They are still accepted, with a DeprecationWarning, and will be "
            "removed in a future version.")


def _shortest(algorithm, name):
    """The name of the algorithm if ``check`` resolves it unambiguously, otherwise its full class path."""
    try:
        _algorithm(name)
        return name
    except InvalidParameterError:
        return algorithm if isinstance(algorithm, str) else f"{algorithm.__module__}.{algorithm.__name__}"


# the algorithms for which a value outside the constraints does not end mine(), with the values that do so
_RUNS_UNTIL_TIMEOUT = {
    # savePattern takes subgraphs from the queue while it holds more than k, which never ends for a negative k
    "TKG": ", or, as a negative ``k`` does, make ``mine()`` run until its timeout",
}


def docstringSection(algorithm):
    """The *Validity constraints* section of an algorithm's docstring, without indentation."""
    name = _shortest(algorithm, _algorithm(algorithm)[0])
    import textwrap

    intro = textwrap.fill(
        f"Check these constraints before calling ``mine()``, with ``PAMI.constraints.check(\"{name}\", ...)``, "
        "which raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter "
        "named ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1 "
        "(:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any "
        "other value outside these constraints can make the result empty or wrong "
        f"without an error{_RUNS_UNTIL_TIMEOUT.get(name.rsplit('.', 1)[-1], '')}. PAMI.agent and PAMI.assistant "
        "check them before every run.", width=108, break_long_words=False, break_on_hyphens=False)
    section = ("Validity constraints\n"
               "--------------------\n"
               ".. important::\n\n"
               + "\n".join("   " + line for line in intro.splitlines()) + "\n\n"
               + "\n".join("   " + line for line in describe(algorithm, mine=False).splitlines()) + "\n")
    deprecated = deprecatedNames(algorithm)
    if deprecated:
        section += ("\n" + "\n".join("   " + line for line in textwrap.wrap(
            deprecated, width=108, break_long_words=False, break_on_hyphens=False)) + "\n")
    ofMine = mineArguments(algorithm)
    if ofMine:
        names = [f"``{item['parameter']}``" for item in ofMine]
        listed = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
        verb = "are arguments" if len(names) > 1 else "is an argument"
        first = ofMine[0]["parameter"]
        several = len(names) > 1
        note = textwrap.fill(
            f"{listed} {verb} of ``mine()``, not of the constructor, which therefore does not examine "
            f"{'them' if several else 'it'}; ``check`` examines {'them' if several else 'it'} only when "
            f"{'they are' if several else 'it is'} passed as ``mine={{...}}``, as in "
            f"``PAMI.constraints.check(\"{name}\", mine={{\"{first}\": ...}})``. "
            f"{'Each bullet' if several else 'The bullet'} states whether the argument is required or gives its "
            "default, as the signature of ``mine()`` does.",
            width=108, break_long_words=False, break_on_hyphens=False)
        section += ("\n   .. rubric:: Arguments of mine()\n\n"
                    + "\n".join("   " + line for line in note.splitlines()) + "\n\n"
                    + "\n".join("   " + _mineArgumentText(item).replace("(argument of mine(), ", "(")
                                 for item in ofMine) + "\n")
    return section
