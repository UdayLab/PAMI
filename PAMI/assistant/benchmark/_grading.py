"""Grading of the answers to the benchmark of PAMI.assistant by running the checks of each task.

The Python code of an answer is run in a new temporary folder that holds only the input files of the benchmark, in
a separate process with a time limit. The code was written by the model under evaluation: run the benchmark only with
models you trust to that extent, as for any generated code.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PAMI.assistant._environment import samePAMI
from PAMI.assistant.benchmark._questions import FIXTURES

RUN_TIMEOUT = 120
_BLOCK = re.compile(r"```([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.S)


def pythonCode(answer):
    """The Python code of an answer: its ```python blocks (or unlabelled blocks that look like Python), joined.

    Notebook lines (``!pip ...``, ``%magic``) and ``pip install`` lines are removed.
    """
    blocks = []
    for language, body in _BLOCK.findall(answer):
        language = language.lower()
        if language in ("python", "py", "python3") or (not language and re.search(r"^\s*(import|from)\s", body,
                                                                                    re.M)):
            blocks.append(body)
    lines = [line for line in "\n".join(blocks).splitlines()
             if not re.match(r"\s*([!%]|pip3?\s+install)", line)]
    return "\n".join(lines).strip()


def commands(answer):
    """The lines of an answer that look like terminal commands, inside or outside code blocks."""
    found = []
    for line in answer.splitlines():
        line = line.strip().strip("`").lstrip("$ ").strip()
        if re.match(r"(python3?|py)\s", line):
            found.append(line)
    return found


def _utilityLines(answer):
    pattern = re.compile(r"^\s*([^:\n]+):\s*(\d+(?:\.\d+)?)\s*:\s*([\d.\s]+?)\s*$", re.M)
    for items, total, utilities in pattern.findall(answer):
        names, values = items.split(), utilities.split()
        if names and len(names) == len(values):
            yield float(total), [float(value) for value in values]


def _nonEmpty(path, **_):
    return path.stat().st_size > 0, "the file is empty"


def _lines(path, count, **_):
    found = sum(1 for line in path.read_text(errors="replace").splitlines() if line.strip())
    return found == count, f"{found} lines instead of {count}"


def _transactions(path, count, low, high, minLength, maxLength, idColumn=None, **_):
    rows = [line.split("\t") for line in path.read_text(errors="replace").splitlines() if line.strip()]
    if len(rows) != count:
        return False, f"{len(rows)} transactions instead of {count}"
    ids = []
    for number, row in enumerate(rows, 1):
        try:
            values = [int(value) for value in row if value.strip()]
        except ValueError:
            return False, f"line {number} has a value that is not an integer"
        if idColumn is not None:
            if not values or not idColumn[0] <= values[0] <= idColumn[1]:
                return False, f"line {number} has no transaction ID in {idColumn[0]}..{idColumn[1]}"
            ids.append(values[0])
            values = values[1:]
        if not minLength <= len(values) <= maxLength:
            return False, f"line {number} has {len(values)} items"
        if len(set(values)) != len(values):
            return False, f"line {number} repeats an item"
        if values and not low <= min(values) <= max(values) <= high:
            return False, f"line {number} has an item outside {low}..{high}"
    if idColumn is not None and len(set(ids)) != len(ids):
        return False, "the transaction IDs are not unique"
    return True, ""


def _multipleTimeSeries(path, interval, **_):
    import io
    import pandas as pd
    from PAMI.extras.convert.denseDF2DB import denseDF2DB
    frame = pd.read_csv(io.StringIO(FIXTURES["pollution.csv"]), index_col="TS")
    with tempfile.TemporaryDirectory() as folder:
        reference = Path(folder) / "reference.txt"
        denseDF2DB(frame).convert2MultipleTimeSeries(str(reference), ">=", 35, interval)
        expected = reference.read_text().split()
    return path.read_text(errors="replace").split() == expected, "differs from PAMI's conversion"


def _frequentPatterns(path, database, minSup, **_):
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / database
        source.write_text(FIXTURES[database])
        miner = FPGrowth(str(source), minSup)
        miner.mine()
        expected = len(miner.getPatterns())
    found = sum(1 for line in path.read_text(errors="replace").splitlines() if line.strip())
    return found == expected, f"{found} patterns instead of {expected}"


FILE_TESTS = {"nonEmpty": _nonEmpty, "lines": _lines, "transactions": _transactions,
              "multipleTimeSeries": _multipleTimeSeries, "frequentPatterns": _frequentPatterns}


def _run(code, folder, timeout):
    if not code:
        return False, "the answer has no Python code"
    script = Path(folder) / "answer.py"
    script.write_text(code)
    try:
        process = subprocess.run([sys.executable, str(script)], cwd=folder, env=samePAMI(), capture_output=True,
                                 text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"the code ran longer than {timeout} seconds"
    if process.returncode != 0:
        return False, (process.stderr.strip().splitlines() or ["exit code %d" % process.returncode])[-1][:300]
    return True, ""


def grade(task, answer, timeout=RUN_TIMEOUT):
    """Grade an answer by the checks of its task.

    Parameters
    ----------
    task : dict
        A task of :data:`PAMI.assistant.benchmark._questions.TASKS`.
    answer : str
        The answer of the model.
    timeout : float, default=120
        Seconds the code of the answer may run.

    Returns
    -------
    dict
        ``score`` (0 to 5, five times the fraction of the checks passed) and ``checks``, a list of
        ``{'check': ..., 'passed': ..., 'reason': ...}``.
    """
    code = pythonCode(answer)
    results = []
    with tempfile.TemporaryDirectory() as folder:
        for name, content in FIXTURES.items():
            (Path(folder) / name).write_text(content)
        ran = None
        for check in task["checks"]:
            kind, arguments = check[0], check[1:]
            passed, reason = False, ""
            if kind == "mentions":
                passed = any(re.search(pattern, answer, re.I) for pattern in arguments)
                reason = "" if passed else f"does not mention {arguments[0]}"
            elif kind == "utilityFormat":
                passed = any(abs(total - sum(values)) < 1e-6 for total, values in _utilityLines(answer))
                reason = "" if passed else "no utility transaction items:total:utilities whose total is their sum"
            elif kind == "imports":
                module = arguments[0]
                imports = [line for line in code.splitlines()
                           if re.match(r"\s*(from|import)\s", line) and module in line]
                if not imports:
                    reason = f"the code does not import {module}"
                else:
                    passed, reason = _run("\n".join(line.strip() for line in imports), folder, timeout)
            elif kind == "runs":
                if ran is None:
                    ran = _run(code, folder, timeout)
                passed, reason = ran
            elif kind == "file":
                name, test, options = arguments
                if ran is None:
                    ran = _run(code, folder, timeout)
                path = Path(folder) / name
                if not path.is_file():
                    reason = f"{name} was not written" + (f" ({ran[1]})" if not ran[0] else "")
                else:
                    try:
                        passed, reason = FILE_TESTS[test](path, **options)
                    except Exception as error:                # a malformed file
                        passed, reason = False, f"{type(error).__name__}: {error}"[:300]
                    reason = "" if passed else reason
            elif kind == "command":
                passed = any(re.search(arguments[0], line) for line in commands(answer))
                reason = "" if passed else "no matching terminal command"
            results.append({"check": " ".join(map(str, check))[:120], "passed": bool(passed), "reason": reason})
    score = 5 * sum(result["passed"] for result in results) / len(results)
    return {"score": round(score, 2), "checks": results}
