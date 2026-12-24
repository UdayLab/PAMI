"""Standard docstrings of the methods that every PAMI miner shares.

Every miner exposes the same estimator-like interface (``mine``, ``getPatterns``, ``getPatternsAsDataFrame``, ``save``,
``getMemoryUSS``, ``getMemoryRSS``, ``getRuntime``, ``printResults``). Their docstrings are generated here from one
description of the pattern family, so that the interface reads identically across the library, as the shared methods of
scikit-learn estimators do. The parameters of each method are taken from its signature in the source file, and a
parameter without a known description raises an error instead of being documented by guesswork.

A family is described by a :class:`Family`:

* ``patterns`` -- plural noun phrase of the output, e.g. ``"frequent patterns"``;
* ``measures`` -- the measures stored with each pattern, as ``(column name, type, description)``; the first entry is
  the measure stored in ``getPatterns`` when ``value`` is not given;
* ``value`` -- optional description of the value type of ``getPatterns`` when it is not the first measure;
* ``key`` -- description of the key type of ``getPatterns``.
"""
import ast
from dataclasses import dataclass, field


@dataclass
class Family:
    patterns: str
    measures: list
    key: str = "tuple of str"
    keyText: str = "the items of the pattern"
    value: str = ""
    valueType: str = ""
    extraParams: dict = field(default_factory=dict)


RAISES = """
Raises
------
TimeoutError
    If mining runs longer than ``timeout`` seconds.
MemoryError
    If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
"""

SAVE_PARAMS = {
    "oFile": ("str or os.PathLike", "Name of the output file."),
    "outFile": ("str or os.PathLike", "Name of the output file."),
    "seperator": ("str, default='\\t'", "Separator of the items of a pattern in a csv, tsv or txt file."),
    "fileFormat": ("str, default='csv'", "Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, "
                   "``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``."),
}

MINE_PARAMS = {
    "memorySaver": ("bool, default=True", "If True, the candidates of each level are joined within groups that share a "
                    "prefix and only the item and prefix tid-sets are kept, which reduces memory at the cost of "
                    "recomputing intersections. If False, the tid-set of every pattern of the previous level is kept."),
}


def _params(fn, table, extra):
    names = [a.arg for a in fn.args.args[1:]] + [a.arg for a in fn.args.kwonlyargs]
    if not names:
        return ""
    out = ["", "Parameters", "----------"]
    for n in names:
        if n in extra:
            t, d = extra[n]
        elif n in table:
            t, d = table[n]
        else:
            raise KeyError(f"no description for parameter {n!r} of {fn.name}")
        out += [f"{n} : {t}", f"    {d}"]
    return "\n".join(out)


def methodDocs(path, className, fam: Family):
    """Return ``{"Class.method": docstring}`` for the standard methods that ``className`` defines in ``path``."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == className)
    fns = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    m0 = fam.measures[0]
    valueType = fam.valueType or m0[1]
    value = fam.value or f"the {m0[0].lower()} of the pattern"
    cols = ", ".join(f"``{c}``" for c, _, _ in fam.measures)
    colRows = "\n".join(f"    * ``{c}`` ({t}) -- {d}" for c, t, d in fam.measures)
    docs = {}
    if "mine" in fns:
        docs["mine"] = f"""Mine the complete set of {fam.patterns} from the input database.

The results replace those of any earlier call and are read with :meth:`getPatterns`,
:meth:`getPatternsAsDataFrame` or :meth:`save`.
{_params(fns['mine'], MINE_PARAMS, fam.extraParams)}
{RAISES}"""
    if "startMine" in fns:
        docs["startMine"] = f"""Mine the complete set of {fam.patterns}.

.. deprecated:: 2024.1
    Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
"""
    if "getPatterns" in fns:
        docs["getPatterns"] = f"""Return the {fam.patterns} found by the last call of :meth:`mine`.

Returns
-------
dict
    Maps each pattern ({fam.key}, {fam.keyText}) to {value} ({valueType}).
"""
    if "getPatternsAsDataFrame" in fns:
        docs["getPatternsAsDataFrame"] = f"""Return the {fam.patterns} as a data frame, one row per pattern.

Returns
-------
pandas.DataFrame
    Columns ``Patterns`` (the items of the pattern joined by ``sep``) and {cols}:

{colRows}
"""
    for name in ("save",):
        if name in fns:
            docs[name] = f"""Write the {fam.patterns} to a file.
{_params(fns[name], SAVE_PARAMS, fam.extraParams)}
"""
    if "getMemoryUSS" in fns:
        docs["getMemoryUSS"] = """Return the unique set size (USS) memory of the process after the last mining run.

Returns
-------
float
    Memory in bytes that is private to the process.
"""
    if "getMemoryRSS" in fns:
        docs["getMemoryRSS"] = """Return the resident set size (RSS) memory of the process after the last mining run.

Returns
-------
float
    Resident memory in bytes, including shared libraries.
"""
    if "getRuntime" in fns:
        docs["getRuntime"] = """Return the wall-clock time of the last mining run.

Returns
-------
float
    Runtime in seconds.
"""
    if "printResults" in fns:
        docs["printResults"] = f"""Print the number of {fam.patterns}, the memory (USS and RSS) and the runtime of the last mining run."""
    return {f"{className}.{k}": v for k, v in docs.items()}


# Descriptions of constructor parameters shared by many miners. ``{db}`` is replaced by the kind of database, e.g.
# "transactional database"; ``{unit}`` by the unit counted by support, e.g. "transactions".
CLASS_PARAMS = {
    "iFile": ("str, os.PathLike or pandas.DataFrame",
              "Input {db}: the name or URL of a file, or a data frame. The format of a file (csv, tsv, txt, parquet, "
              "feather, json, jsonl or xlsx) is detected from its extension; any other extension is read as text."),
    "minSup": ("int, float or str",
               "Minimum support (minSup). An int is a number of {unit}, and a float in (0, 1) is a proportion of the "
               "number of {unit}. A str is read as a float if it contains a decimal point and as an int otherwise."),
    "sep": ("str, default='\\t'",
            "Separator of the items in a line of a text file, and of the items of a pattern in the output."),
    "timeout": ("float or None, default=2700",
                "Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the "
                "environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default."),
    "memoryLimitMB": ("float or None, default=None",
                      "Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the "
                      "limit."),
}


def paramSection(names, fmt, extra=None):
    """Render a numpydoc ``Parameters`` section for ``names`` from :data:`CLASS_PARAMS` and ``extra``."""
    import textwrap
    extra = extra or {}
    out = ["Parameters", "----------"]
    for n in names:
        t, d = extra[n] if n in extra else CLASS_PARAMS[n]
        out.append(f"{n} : {t}")
        out += textwrap.wrap(d.format(**fmt), 112, initial_indent="    ", subsequent_indent="    ")
    return "\n".join(out)
