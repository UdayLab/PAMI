"""The functions that the model of PAMI.assistant calls, so that names, statistics and measures come from PAMI.

Each tool takes JSON-compatible arguments and returns a JSON-compatible result. An algorithm is run in a separate
Python process with a time limit, so that a long or failing run cannot stop the assistant; its error message is
returned as the result, which is how the assistant shows the errors that PAMI raises for invalid parameters.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PAMI import constraints
from PAMI._families import DATABASES, FAMILIES
from PAMI.assistant._environment import samePAMI
from PAMI.assistant._knowledge import index

RUN_TIMEOUT = 60
_MAX_PATTERNS = 25

# kind of database -> statistics class of PAMI.extras.dbStats
_STATISTICS = {
    "transactional": "TransactionalDatabase",
    "temporal": "TemporalDatabase",
    "utility": "UtilityDatabase",
    "uncertain": "UncertainTransactionalDatabase",
    "fuzzy": "FuzzyDatabase",
    "sequence": "SequentialDatabase",
    "geo": "TransactionalDatabase",
}


def algorithms(database=None):
    """The public algorithm classes of PAMI, as {short name: list of full paths}, optionally of one kind of database."""
    families = {name for name, (_, kind, _) in FAMILIES.items() if database is None or kind == database}
    found = {}
    for item in index().items:
        parts = item.source.split(".")
        if len(parts) >= 4 and parts[0] == "PAMI" and parts[1] in families and item.section == "Summary":
            found.setdefault(parts[-1], []).append(item.source)
    return {name: sorted(paths, key=lambda path: (".basic." not in path, path)) for name, paths in found.items()}


def resolve(name):
    """The full class path of an algorithm given by its short name (FPGrowth) or its full path.

    Raises
    ------
    ValueError
        If no PAMI algorithm has that name.
    """
    if name.startswith("PAMI.") and any(name in paths for paths in algorithms().values()):
        return name
    paths = algorithms().get(name.rsplit(".", 1)[-1])
    if not paths:
        lower = {key.lower(): key for key in algorithms()}
        key = lower.get(name.rsplit(".", 1)[-1].lower())
        paths = algorithms()[key] if key else None
    if not paths:
        raise ValueError(f"PAMI has no algorithm named {name!r}.")
    return paths[0]


def searchDocumentation(query, algorithm=None, k=6):
    passages = index().search(query, k=k, source=algorithm.rsplit(".", 1)[-1] if algorithm else None)
    return [{"source": p.source, "section": p.section, "text": p.text[:1500]} for p in passages]


def describeAlgorithm(name):
    path = resolve(name)
    sections = [p for p in index().items if p.source == path]
    try:
        rules = constraints.constraints(path)
        # the thresholds of a few algorithms, such as minsup of Muse, are arguments of mine()
        rules += [dict(item, argumentOf="mine()") for item in constraints.mineArguments(path)]
    except constraints.InvalidParameterError as error:
        rules = [{"error": str(error)}]
    return {"class": path, "constraints": rules, "checkWith": f'PAMI.constraints.check("{path}", ...)',
            "sections": {p.section: p.text[:2500] for p in sections}}


def listAlgorithms(database=None):
    if database is not None and database not in DATABASES:
        raise ValueError(f"database must be one of {', '.join(DATABASES)}, not {database!r}.")
    families = {}
    for name, (title, kind, definition) in FAMILIES.items():
        if database is None or kind == database:
            members = sorted({path.rsplit(".", 1)[-1] for paths in algorithms(kind).values() for path in paths
                              if path.split(".")[1] == name})
            families[name] = {"title": title, "database": kind, "definition": definition, "algorithms": members}
    return families


def _runPython(code, timeout):
    process = subprocess.run([sys.executable, "-c", code], env=samePAMI(), capture_output=True, text=True,
                             timeout=timeout)
    lines = process.stdout.strip().splitlines()
    if process.returncode == 0 and lines:
        return json.loads(lines[-1])
    error = (process.stderr.strip().splitlines() or ["no output"])[-1]
    return {"error": error}


def _databaseFile(database, folder):
    """A path for database, which is a path or the text of a small database (lines of tab-separated items)."""
    try:
        if "\n" not in database and Path(database).expanduser().is_file():
            return str(Path(database).expanduser())
    except OSError:                                        # before Python 3.14, a text that is too long for a name
        pass
    path = Path(folder) / "database.txt"
    path.write_text(database if database.endswith("\n") else database + "\n", encoding="utf-8")
    return str(path)


def databaseStatistics(database, kind="transactional", sep="\t", timeout=RUN_TIMEOUT):
    if kind not in _STATISTICS:
        raise ValueError(f"kind must be one of {', '.join(_STATISTICS)}, not {kind!r}.")
    with tempfile.TemporaryDirectory() as folder:
        path = _databaseFile(database, folder)
        code = f"""
import contextlib, io, json, inspect
from PAMI.extras.dbStats.{_STATISTICS[kind]} import {_STATISTICS[kind]} as Stats
stats = Stats({path!r}, sep={sep!r})
with contextlib.redirect_stdout(io.StringIO()):
    stats.run()
result = {{}}
for name, method in inspect.getmembers(stats, inspect.ismethod):
    if name.startswith("get") and not [p for p in inspect.signature(method).parameters.values()
                                       if p.default is p.empty]:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                value = method()
        except Exception:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            result[name[3:]] = round(float(value), 6) if isinstance(value, float) else value
print(json.dumps(result))
"""
        try:
            return _runPython(code, timeout)
        except subprocess.TimeoutExpired:
            return {"error": f"the statistics took longer than {timeout} seconds"}


def runAlgorithm(algorithm, database, parameters=None, timeout=RUN_TIMEOUT):
    path = resolve(algorithm)
    module, cls = path.rsplit(".", 1)
    parameters = dict(parameters or {})
    # a deprecated parameter name (PAMI._parameterNames), such as period of PPPGrowth, is replaced by its canonical
    # name (maxPer), as PAMI.agent does
    from PAMI.agent._execute import canonicalParameters
    from PAMI.agent._registry import registry
    entry = registry().get(path)
    if entry is not None:
        parameters = canonicalParameters(entry, parameters)
    # the arguments of mine() (MINE_ARGUMENTS), such as minSup of Muse, are passed to mine(), the others to the
    # constructor; a name of both is a constructor parameter
    try:
        ofConstructor = {item["parameter"] for item in constraints.constraints(path)}
        ofMine = {item["parameter"] for item in constraints.mineArguments(path)} - ofConstructor
    except constraints.InvalidParameterError:
        ofMine = set()
    mineArguments = {name: value for name, value in parameters.items() if name in ofMine}
    constructorArguments = {name: value for name, value in parameters.items() if name not in ofMine}
    try:                                    # the same check that users are advised to make before mine()
        # mine= is always given, so that a required argument of mine(), such as minSup of Muse, is reported
        constraints.check(path, mine=mineArguments, **constructorArguments)
    except constraints.InvalidParameterError as error:
        # the caller gives the arguments of mine() among the parameters, not as mine={...}
        message = re.sub(r"pass it as mine=\{'(\w+)': \.\.\.\}", r"give \1 among the parameters", str(error))
        return {"algorithm": path, "parameters": parameters, "error": f"InvalidParameterError: {message}",
                "constraints": constraints.describe(path, parameters=list(parameters))}
    with tempfile.TemporaryDirectory() as folder:
        inputFile = _databaseFile(database, folder)
        code = f"""
import contextlib, io, json, time
from {module} import {cls} as Miner
arguments = json.loads({json.dumps(json.dumps(constructorArguments))})
mineArguments = json.loads({json.dumps(json.dumps(mineArguments))})
try:
    with contextlib.redirect_stdout(io.StringIO()):
        miner = Miner({inputFile!r}, **arguments)
        started = time.time()
        miner.mine(**mineArguments)
    patterns = miner.getPatterns()
    items = list(patterns.items()) if isinstance(patterns, dict) else list(patterns)
    def show(value):
        return value if isinstance(value, (int, float, str)) else str(value)
    result = {{"algorithm": {path!r}, "parameters": dict(arguments, **mineArguments),
               "numberOfPatterns": len(items),
               "patterns": [[show(k), show(v)] for k, v in items[:{_MAX_PATTERNS}]],
               "seconds": round(time.time() - started, 4)}}
    for getter in ("getNumberOfCandidates", "getMemoryRSS"):
        if hasattr(miner, getter):
            try:
                result[getter[3:]] = getattr(miner, getter)()
            except Exception:
                pass
except Exception as error:
    result = {{"algorithm": {path!r}, "parameters": dict(arguments, **mineArguments),
               "error": type(error).__name__ + ": " + str(error)}}
print(json.dumps(result, default=str))
"""
        try:
            return _runPython(code, timeout)
        except subprocess.TimeoutExpired:
            return {"algorithm": path, "error": f"the run took longer than {timeout} seconds"}


def usage(algorithm):
    """The terminal help of an algorithm: what ``python -m <module>`` prints without arguments."""
    module = resolve(algorithm).rsplit(".", 1)[0]
    try:
        process = subprocess.run([sys.executable, "-m", module], env=samePAMI(), capture_output=True, text=True,
                                 timeout=60)
    except subprocess.TimeoutExpired:
        return {"module": module, "error": "no answer within 60 seconds"}
    return {"module": module, "exitCode": process.returncode,
            "output": (process.stdout + process.stderr).strip()[-2500:]}


TOOLS = {
    "search_documentation": (searchDocumentation, "Search the documentation of PAMI (the docstrings of every "
                             "algorithm and the definitions of the pattern families and the kinds of database).", {
                                 "query": {"type": "string", "description": "Question or keywords."},
                                 "algorithm": {"type": "string", "description": "Optional class name to search in."},
                             }, ["query"]),
    "describe_algorithm": (describeAlgorithm, "All sections of the documentation of one algorithm: summary, "
                           "parameters, validity constraints, attributes, how it works, notes, references and "
                           "examples. Its 'constraints' are the valid values of every parameter: state them before "
                           "giving code that runs the algorithm.", {
                               "name": {"type": "string", "description": "Class name, such as FPGrowth."},
                           }, ["name"]),
    "list_algorithms": (listAlgorithms, "The pattern families and their algorithms, optionally for one kind of "
                        "database: " + ", ".join(DATABASES) + ".", {
                            "database": {"type": "string", "enum": list(DATABASES)},
                        }, []),
    "database_statistics": (databaseStatistics, "Statistics of a database (size, numbers of items, transaction "
                            "lengths, density, ...), computed by PAMI.extras.dbStats.", {
                                "database": {"type": "string", "description": "A file path, or the text of a small "
                                             "database with one transaction per line and tab-separated items."},
                                "kind": {"type": "string", "enum": list(_STATISTICS)},
                            }, ["database"]),
    "run_algorithm": (runAlgorithm, "Run a PAMI algorithm on a database and return its patterns, or the error it "
                      "raises for the given parameters; the parameters are first checked against the validity "
                      "constraints, and an invalid one returns InvalidParameterError with the constraint. Use it to "
                      "compute examples instead of computing by hand.", {
                          "algorithm": {"type": "string", "description": "Class name, such as FPGrowth."},
                          "database": {"type": "string", "description": "A file path, or the text of a small "
                                       "database in the input format of the algorithm."},
                          "parameters": {"type": "object", "description": "Keyword arguments after the input file, "
                                         "such as {\"minSup\": 2}; the arguments of mine() that "
                                         "describe_algorithm lists (argumentOf: mine()), such as minSup of Muse, "
                                         "are given here as well and are passed to mine()."},
                      }, ["algorithm", "database"]),
    "terminal_usage": (usage, "The terminal help of an algorithm: what python -m <module> prints.", {
                           "algorithm": {"type": "string", "description": "Class name, such as FPGrowth."},
                       }, ["algorithm"]),
}


def schemas():
    """The tools in the function-calling format of the OpenAI chat API."""
    return [{"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}
        for name, (_, description, properties, required) in TOOLS.items()]


def call(name, arguments):
    """Run the tool name with arguments (a dict or a JSON string) and return its result, or an error dict."""
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}; the tools are {', '.join(TOOLS)}"}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError as error:
            return {"error": f"the arguments are not JSON: {error}"}
    try:
        return TOOLS[name][0](**arguments)
    except (TypeError, ValueError, AttributeError, OSError) as error:
        return {"error": str(error)}
