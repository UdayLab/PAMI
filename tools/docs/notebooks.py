#!/usr/bin/env python3
"""Write one Jupyter notebook for every algorithm, data generator and tool of PAMI, and the menus that open them.

    python tools/docs/notebooks.py              # write the notebooks, run them, and write the menus
    python tools/docs/notebooks.py --check      # exit with status 1 if a text or a program is out of date
    python tools/docs/notebooks.py FPGrowth     # only the notebooks whose name contains a word, and the menus

A notebook is made from the docstring of its class: the summary, the parameters with their valid values, the steps of the
algorithm, the references, and the example, which the tests of PAMI run too. The outputs in a notebook are those of a real run
on the computer that wrote it. A notebook that cannot run there, because it needs a GPU, has no outputs and says so; the
expected result of the docstring is then shown as text. An output that differs between two runs is left out.

The menus are ``notebooks/README.md`` and ``docs/code/notebooks.md``; ``README.md`` links to the first, and holds a menu of its own only if it
has the two comments ``notebooks:start`` and ``notebooks:end``. Edit the docstrings and the texts below, never the notebooks.
"""
import ast
import contextlib
import doctest
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import videos as _videos  # noqa: E402
from families import DATABASES, FAMILIES, VARIANTS, algorithms, modules  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "notebooks"
API = "https://pami-1.readthedocs.io/en/latest/api"
SITE = "https://udaylab.github.io/PAMI"
GITHUB = "https://github.com/UdayLab/PAMI/blob/main"
RAW = "https://raw.githubusercontent.com/UdayLab/PAMI/main"
COLAB = "https://colab.research.google.com/github/UdayLab/PAMI/blob/main"
BADGE = "https://colab.research.google.com/assets/colab-badge.svg"

# folder of PAMI/extras: (title, what one does with it)
TOOLS = {
    "syntheticDataGenerator": ("Synthetic data generators", "Make databases of any size, to try an algorithm or to measure it."),
    "generateDatabase": ("More data generators", "Make databases with chosen lengths, empty times or grid points."),
    "convert": ("Converters", "Turn data frames and files into the databases that the algorithms read."),
    "fuzzyTransformation": ("Fuzzy data", "Turn quantities into degrees such as low, medium and high."),
    "dbStats": ("Statistics of a database", "Look at the data before you choose a threshold."),
    "stats": ("More statistics", "Statistics of graphs, sequences, symbols and utilities."),
    "neighbours": ("Neighbours of places", "Find which places lie near one another."),
    "calculateMISValues": ("Minimum supports for every item", "Give rare items a lower threshold."),
    "graph": ("Plots and tables", "Draw patterns and the results of experiments, also for LaTeX."),
    "visualize": ("Pictures of graphs", "Draw the graphs that were mined."),
    "imageProcessing": ("Images", "Turn the objects found in images into databases."),
}
# what a notebook needs besides PAMI: imported package -> (what to install, a note)
GPU = ("It needs an NVIDIA GPU. In Google Colab, choose *Runtime > Change runtime type* and a GPU before you run it. If the "
       "installation fails, take the package for the CUDA version that `!nvidia-smi` shows.")
NEEDS = {
    "cudf": ("'pami[rapids]' cupy-cuda12x", GPU),
    "cupy": ("pami cupy-cuda12x", GPU),
    "pycuda": ("pami pycuda", GPU),
    "pyspark": ("'pami[spark]'", "It runs on [Apache Spark](https://spark.apache.org/), which needs Java 17 or later."),
    "numba": ("'pami[fast]'", ""),
    "folium": ("'pami[maps]'", ""),
    "geopy": ("'pami[maps]'", ""),
    "pyarrow": ("'pami[formats]'", ""),
    "openpyxl": ("'pami[formats]'", ""),
}
# the notebooks of classes whose names differ from another one only in the case of a letter, or not at all
NAMES = {"PAMI.extras.dbStats.seqentialDatabase": "sequentialDatabaseSPMF",
         "PAMI.extras.generateDatabase.generateSpatioTemporalDatabase": "generateSpatioTemporalDatabase"}
Entry = namedtuple("Entry", "name cls module path summary doc needs family variant")


# ---------------------------------------------------------------------------------------------------------------------
# what there is
# ---------------------------------------------------------------------------------------------------------------------
def _classes(path):
    return [node for node in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(node, ast.ClassDef)]


def _imported(path):
    """The names that a module imports, with those of the modules of PAMI that it uses."""
    names, waiting, seen = [], [path], set()
    while waiting:
        file = waiting.pop(0)
        if file in seen or not file.is_file():
            continue
        seen.add(file)
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                found = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
            else:
                continue
            names += found
            # only the neighbours of a module, such as its base class: the modules at the top of PAMI need nothing
            waiting += [ROOT / (name.replace(".", "/") + ".py") for name in found if name.startswith("PAMI.") and name.count(".") > 1]
    return {name.split(".")[0] for name in names}


def _needs(path):
    """The first optional package of NEEDS that a module needs."""
    imported = _imported(path)
    if "extras" in path.parts and re.search(r"\b(?:to|read)_parquet\(", path.read_text(encoding="utf-8")):
        imported.add("pyarrow")                              # pandas needs it for these files
    return next((name for name in NEEDS if name in imported), None)


def _entry(path, node, folder, name, family, variant):
    doc = ast.get_docstring(node)
    module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
    return Entry(name, node.name, module, folder / f"{name}.ipynb", markdown(doc.split("\n\n")[0]).replace("\n", " "), doc,
                 _needs(path), family, variant)


def algorithmEntries():
    """An entry for every algorithm, in the order of the families."""
    result = []
    for family in FAMILIES:
        base = ROOT / "PAMI" / family
        found = [(path, name) for path in modules(base, recursive=True) for name in algorithms(path)]
        used = set()
        for path, cls in found:
            parts = path.relative_to(base).parts
            variant = parts[0] if len(parts) > 1 else ""
            folder = OUT / "algorithms" / family / variant
            name = cls if (variant, cls.lower()) not in used else path.stem
            used.add((variant, name.lower()))
            result.append(_entry(path, next(c for c in _classes(path) if c.name == cls), folder, name, family, variant))
    return result


def toolEntries():
    """An entry for every documented class of PAMI.extras in the folders of TOOLS."""
    result = []
    for folder in TOOLS:
        for path in sorted((ROOT / "PAMI/extras" / folder).glob("*.py"), key=lambda path: path.name.lower()):
            for node in _classes(path):
                if path.name.startswith("_") or node.name.startswith("_") or ">>>" not in (ast.get_docstring(node) or ""):
                    continue
                name = NAMES.get(".".join(path.relative_to(ROOT).with_suffix("").parts), node.name)
                result.append(_entry(path, node, OUT / "tools" / folder, name, None, folder))
    return result


# ---------------------------------------------------------------------------------------------------------------------
# from the docstring to Markdown
# ---------------------------------------------------------------------------------------------------------------------
def _directive(found):
    kind, argument, body = found["kind"], found["argument"].strip(), found["body"] or ""
    lines = [line for line in body.split("\n") if not re.match(r"\s*:[\w-]+:", line)]
    indent = min((len(line) - len(line.lstrip()) for line in lines if line.strip()), default=0)
    text = "\n".join(line[indent:] for line in lines).strip("\n")
    space = found["space"]
    if kind == "math":
        done = "$$\n" + "\n".join(filter(None, [argument, text])) + "\n$$"
    elif kind == "code-block":
        done = f"```{'shell' if argument == 'console' else argument}\n{text}\n```"
    elif kind == "rubric":
        done = f"**{argument}**"
    elif kind == "list-table":
        rows = [re.split(r"\n\s*- ", "\n" + row)[1:] for row in re.split(r"(?:^|\n)\* ", "\n" + re.sub(r"^\* - ", "* \n  - ", text, flags=re.M))[1:]]
        rows = [[" ".join(cell.split()) for cell in row] for row in rows]
        done = "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])] + ["| " + " | ".join(row) + " |" for row in rows[1:]])
    else:                                                    # a figure of the Sphinx documentation
        return ""
    return "\n".join(space + line if line else line for line in done.split("\n")) + "\n\n"


def markdown(text):
    """A part of a docstring (reStructuredText) as Markdown."""
    text = re.sub(r"^(?P<space> *)\.\. (?P<kind>[\w-]+)::(?P<argument>.*)\n(?P<body>(?:(?P=space) +\S.*\n|\s*\n(?=(?P=space) +\S))*)\n*",
                  _directive, text + "\n", flags=re.M)
    text = re.sub(r"((?:^ *={2,}(?: +={2,})+ *\n)(?:.*\S.*\n)+)", r"```text\n\1```\n", text, flags=re.M)
    kept = []

    def keep(value):                                         # what the later rules must not change
        kept.append(value)
        return f"\0{len(kept) - 1}\0"

    text = re.sub(r"```.*?```", lambda m: keep(m[0]), text, flags=re.S)
    text = re.sub(r":math:`([^`]+)`", lambda m: keep("$" + " ".join(m[1].split()).strip() + "$"), text)
    text = re.sub(r"``(.+?)``", lambda m: keep("`" + " ".join(m[1].split()) + "`"), text, flags=re.S)
    text = re.sub(r"`([^`<]+?)\s*<(https?://[^>]+)>`__?", r"[\1](\2)", text)
    text = re.sub(r":[\w:]+:`([^`<]+?)\s*<[^>]+>`", r"\1", text)
    text = re.sub(r":[\w:]+:`~?([^`]+)`", lambda m: "`" + (m[1].rsplit(".", 1)[-1] if m[0].find("`~") > 0 else m[1]) + "`", text)
    text = re.sub(r"\[(\d+)\]_", r"[\1]", text)
    text = re.sub(r"^\.\. \[(\d+)\] ", r"\n[\1] ", text, flags=re.M)
    while "\0" in text:
        text = re.sub(r"\0(\d+)\0", lambda m: kept[int(m[1])], text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def section(doc, title):
    """The text of a section of a docstring, or an empty text."""
    found = re.search(rf"^{title}\n-+\n(.*?)(?=^[A-Z][\w ]+\n-{{4,}}\n|\Z)", doc, re.S | re.M)
    return found.group(1).strip("\n") if found else ""


def introduction(doc):
    """The paragraphs between the summary and the first section."""
    return markdown(re.split(r"^[A-Z][\w ]+\n-{4,}\n", doc, maxsplit=1, flags=re.M)[0].partition("\n\n")[2])


def _cell(text):
    text = " ".join(markdown(text).split())
    return re.sub(r"\$[^$]+\$", lambda m: m[0].replace("|", r"\vert "), text).replace("|", r"\|") if "$" in text else text.replace("|", r"\|")


def parameters(doc):
    """The parameters as a table, with their valid values."""
    valid = dict(re.findall(r"^ *- ``(\w+)``: (.*?)(?=^ *- ``|\n\s*\n|\Z)", section(doc, "Validity constraints"), re.S | re.M))
    rows = re.findall(r"^(\w[\w, ]*) : (.*(?:\n(?!    ).*\S.*)*?)\n((?:(?: {4}.*)?\n)*(?: {4}.*)?)", section(doc, "Parameters") + "\n", re.M)
    if not rows:
        return ""
    lines = ["| Parameter | Type | Meaning |" + (" Valid values |" if valid else ""), "|---|---|---|" + ("---|" if valid else "")]
    for name, kind, meaning in rows:
        lines.append(f"| `{name}` | {_cell(kind)} | {_cell(meaning)} |" + (f" {_cell(valid.get(name, ''))} |" if valid else ""))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------
# the cells
# ---------------------------------------------------------------------------------------------------------------------
def example(doc, runs):
    """The cells of the example: ("markdown", text) and ("code", program); without a run, the expected result as text."""
    cells, program = [], []

    def flush():
        if program:
            cells.append(("code", "\n".join(program)))
            program.clear()

    for part in doctest.DocTestParser().parse(section(doc, "Examples")):
        if isinstance(part, str):
            text = markdown(part)
            if text:
                flush()
                cells.append(("markdown", text))
            continue
        source = re.sub(r" *# doctest: .*", "", part.source).rstrip("\n")
        if runs:                                             # a reader wants to see the table, not its size
            source = re.sub(r"((?:getPatternsAsDataFrame|getTransactions)\(\))\.shape$", r"\1", source)
        program.append(source)
        if part.want or "save(" in part.source:
            flush()
            if part.want and not runs:
                wanted = part.want.replace("<BLANKLINE>", "").rstrip("\n")
                cells.append(("markdown", f"Expected result:\n\n```text\n{wanted}\n```"))
    flush()
    return cells


def _call(entry):
    """The first call of the class in its example: (its text, the keyword or position and the value of the threshold)."""
    for part in doctest.DocTestParser().get_examples(entry.doc):
        for node in ast.walk(ast.parse(part.source)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry.cls:
                for keyword in node.keywords:
                    value = keyword.value
                    if isinstance(value, ast.Constant) and type(value.value) in (int, float) and re.match(r"(min|max|k$|exp)", keyword.arg):
                        return node, keyword
                return node, None
    return None, None


# algorithms without the section "Try other thresholds": their patterns are not counted by len(getPatterns()), or the
# threshold is given to mine(), or their number does not change with it in the small example
NO_SWEEP = {"HUPMS", "SHUGrowth", "Muse", "MaxPFGrowth", "VBFTMine"}


def sweep(entry):
    """A cell that runs the algorithm with other values of its first threshold, or None."""
    node, keyword = _call(entry)
    if keyword is None or entry.name in NO_SWEEP or entry.needs == "pyspark":        # Spark starts again for every run
        return None
    value = keyword.value.value
    if keyword.arg == "k":
        values = [1, 2, 3, 5, 8]
    elif isinstance(value, int):
        values = list(range(max(1, value - 2), max(1, value - 2) + 5)) if value <= 6 else [round(value * f) for f in (.5, .75, 1, 1.25, 1.5)]
    else:
        values = [round(value * f, 4) for f in (.5, .75, 1, 1.25, 1.5) if value > 1 or value * f <= 1]
    keyword.value = ast.Name(keyword.arg)
    call = ast.unparse(node)
    return keyword.arg, (f"counts = {{}}\nfor {keyword.arg} in {values}:\n    trial = {call}\n    with contextlib.redirect_stdout(io.StringIO()):\n"
                         f"        trial.mine()\n    counts[{keyword.arg}] = len(trial.getPatterns())\n"
                         f"print(pd.Series(counts, name=\"patterns\").rename_axis(\"{keyword.arg}\"))")


def siblings(entry, entries):
    """Links to the other notebooks of the family."""
    others = [other for other in entries if other.family == entry.family and other.variant == entry.variant and other.path != entry.path] \
        if entry.family is None else [other for other in entries if other.family == entry.family and other.path != entry.path]
    return " · ".join(f"[{other.name}]({COLAB}/{other.path.relative_to(ROOT).as_posix()})" for other in others)


def cells(entry, entries):
    """The cells (kind, source) of the notebook of an entry."""
    relative = entry.path.relative_to(ROOT).as_posix()
    install, note = NEEDS.get(entry.needs, ("pami", ""))
    runs = entry.needs not in ("cudf", "cupy", "pycuda")
    source = f"{GITHUB}/{entry.module.replace('.', '/')}.py"
    film = _videos.byAlgorithm().get(f"{entry.module}.{entry.cls}")
    links = [f"[Documentation]({API}/generated/{entry.module}" + (f".{entry.cls}" if entry.family else "") + ".html)",
             *([f"[Video]({_videos.address(film)}.mp4)"] if film else []), f"[Source code]({source})", f"[All notebooks]({GITHUB}/notebooks/README.md)", f"[PAMI]({SITE}/)"]
    head = (f'<a href="{COLAB}/{relative}" target="_parent"><img src="{BADGE}" alt="Open In Colab"/></a>\n\n# {entry.name}\n\n'
            f"**{entry.summary}**\n\n{introduction(entry.doc)}\n\n{' · '.join(links)}")
    result = [("markdown", head)]
    if entry.family:
        title, kind, definition = FAMILIES[entry.family]
        result.append(("markdown", f"## What it finds\n\n{markdown(definition)}\n\n![An example of {title[0].lower() + title[1:]}]"
                                   f"({RAW}/finalSphinxDocs/images/patterns/{entry.family}.jpg)"))
    result += [("markdown", "## Install PAMI" + (f"\n\n{note}" if note else "")
                + ("" if runs else "\n\n*This notebook was written on a computer without a GPU, so its programs were not run there. "
                                   "The expected results are those of the documentation.*")),
               ("code", f"%pip install -q {install}"), ("markdown", "## Example"), *example(entry.doc, runs)]
    trial = sweep(entry) if entry.family else None
    if trial:
        result += [("markdown", f"## Try other thresholds\n\nHow many patterns are found depends on `{trial[0]}`. Change the values and run "
                                "the cell again."),
                   ("code", "import contextlib\nimport io\n\nimport pandas as pd\n\n" + trial[1]),
                   ("code", f"pd.Series(counts).plot(marker=\"o\", xlabel=\"{trial[0]}\", ylabel=\"number of patterns\", title=\"{entry.name}\");")]
    if entry.family:
        result += [("markdown", "## Measure the run\n\nThese numbers depend on your computer."),
                   ("code", "print(miner.getRuntime(), \"seconds\")\nprint(miner.getMemoryRSS() / 2**20, \"MiB\")")]
        kind = FAMILIES[entry.family][1]
        result.append(("markdown", "## Use your own data\n\nIn Google Colab, open the folder on the left and drop your file into it. Then give its "
                                   f"name in the place of the data above. {DATABASES[kind][1]} The [guide to databases]"
                                   f"(https://pami-1.readthedocs.io/en/latest/user_guide/databases.html) describes every format, and "
                                   f"[these datasets]({SITE}/data/datasets.html) can be loaded by name."))
    table = parameters(entry.doc)
    if table:
        result.append(("markdown", f"## Parameters\n\n{table}"))
    how = markdown(section(entry.doc, "How it works")) or ("" if entry.family else markdown(section(entry.doc, "Notes")))
    if how:
        result.append(("markdown", f"## How it works\n\n{how}"))
    references = markdown(section(entry.doc, "References"))
    if references:
        result.append(("markdown", f"## References\n\n{references}"))
    near = siblings(entry, entries)
    last = ["## Go on\n"]
    if near:
        last.append(f"- **{'Other algorithms for these patterns' if entry.family else 'More of these tools'}:** {near}")
    last += [f"- **Not sure which algorithm you need?** [PAMI Agent-AI]({SITE}/agent/index.html) chooses, runs and checks one for you.",
             f"- **Something is wrong or unclear?** [Tell us](https://github.com/UdayLab/PAMI/issues)."]
    return [*result, ("markdown", "\n".join(last))]


# ---------------------------------------------------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------------------------------------------------
RUNNER = r"""
import ast, contextlib, io, json, os, sys, tempfile, traceback, warnings
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
warnings.simplefilter("ignore")
import matplotlib.pyplot, numpy, pandas, plotly.io           # once for all notebooks, which makes them fast
plotly.io.renderers.default = ""                             # show() opens no browser

def execute(sources):
    names, outputs = {"__name__": "__main__"}, []
    for number, source in enumerate(sources):
        text = io.StringIO()
        if not source.startswith("%"):
            tree = ast.parse(source)
            last = tree.body.pop() if isinstance(tree.body[-1], ast.Expr) and not source.rstrip().endswith(";") else None
            with contextlib.redirect_stdout(text):
                exec(compile(tree, f"cell {number}", "exec"), names)
                if last is not None:
                    value = eval(compile(ast.Expression(last.value), f"cell {number}", "eval"), names)
                    if value is not None:
                        print(repr(value))
        outputs.append(text.getvalue())
    return outputs

for index, sources in enumerate(json.load(sys.stdin)):
    with tempfile.TemporaryDirectory() as folder:
        read, write = os.pipe()
        child = os.fork()                                    # a new process and a new folder for every notebook
        if child == 0:
            os.close(read)
            os.dup2(2, 1)
            os.chdir(folder)
            try:
                result = {"outputs": execute(sources)}
            except BaseException:
                result = {"error": traceback.format_exc()[-1500:]}
            with os.fdopen(write, "w") as pipe:
                json.dump(result, pipe)
            os._exit(0)
        os.close(write)
        with os.fdopen(read) as pipe:
            print("@@" + (pipe.read() or '{"error": "the process ended early"}'), flush=True)
        os.waitpid(child, 0)
"""


def run(books, timeout=600):
    """What the programs of several notebooks print: for each a list of texts, or the error as one text."""
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run([sys.executable, "-c", RUNNER], input=json.dumps(books), cwd=folder, text=True, capture_output=True,
                              timeout=timeout, env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=folder))
    results = [json.loads(line[2:]) for line in done.stdout.splitlines() if line.startswith("@@")]
    if len(results) != len(books):
        raise RuntimeError(done.stderr[-2500:])
    return [result.get("outputs", result.get("error")) for result in results]


def _java():
    """Whether the Java version that Spark needs is installed."""
    with contextlib.suppress(OSError):
        home = os.environ.get("JAVA_HOME")
        text = subprocess.run([f"{home}/bin/java" if home else "java", "-version"], capture_output=True, text=True).stderr
        return int((re.search(r'version "(\d+)', text) or [0, 0])[1]) >= 17
    return False


def runnable(entry):
    """Whether the packages of a notebook are installed here."""
    from importlib.machinery import PathFinder               # it looks on the disk: a test may have put a stand-in into sys.modules
    if entry.needs == "pyspark" and not _java():
        return False
    return entry.needs not in ("cudf", "cupy", "pycuda") and (entry.needs is None or PathFinder.find_spec(entry.needs) is not None)


def outputs(books):
    """For each notebook the outputs that are the same in two runs, with None for the others and the measurements, or an error."""
    result = []
    for sources, first, second in zip(books, run(books), run(books)):
        if isinstance(first, str) or isinstance(second, str):
            result.append(first if isinstance(first, str) else second)
        else:
            result.append([a if a == b and a and "getRuntime()" not in source else None for a, b, source in zip(first, second, sources)])
    return result


def notebook(entry, content, printed=None):
    """The text of the notebook."""
    printed, done = iter(printed or []), []
    for number, (kind, source) in enumerate(content):
        cell = {"cell_type": kind, "id": f"cell-{number}", "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            text = next(printed, None)
            cell = dict(cell, execution_count=None, outputs=[{"name": "stdout", "output_type": "stream", "text": text.splitlines(keepends=True)}]
                        if text else [])
        done.append(cell)
    metadata = {"colab": {"name": entry.path.name, "provenance": []}, "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}}
    if entry.needs in ("cudf", "cupy", "pycuda"):
        metadata.update(accelerator="GPU")
        metadata["colab"]["gpuType"] = "T4"
    return json.dumps({"cells": done, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}, indent=1, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# the menus
# ---------------------------------------------------------------------------------------------------------------------
def button(entry):
    return f"[![Open {entry.name} in Colab]({BADGE})]({COLAB}/{entry.path.relative_to(ROOT).as_posix()})"


def short(entry):
    """What the row of an algorithm adds to its variant: where it runs, if that is not an ordinary computer."""
    return "" if entry.variant in ("cuda", "pyspark") else {"cudf": " (GPU)", "cupy": " (GPU)", "pycuda": " (GPU)", "pyspark": " (Spark)"}.get(entry.needs, "")


def menu(entries, tools, fold):
    """The tables of all notebooks; with ``fold``, every kind of data is a part that can be opened."""
    lines = []

    def part(title, text, rows, heads):
        if fold:
            lines.extend(["<details>", f"<summary><b>{title}</b></summary>", "", text, ""])
        else:
            lines.extend([f"## {title}", "", text, ""])
        lines.extend([f"| {' | '.join(heads)} |", "|" + "---|" * len(heads), *rows, ""])
        if fold:
            lines.extend(["</details>", ""])

    for kind, (title, text) in DATABASES.items():
        chosen = [entry for entry in entries if FAMILIES[entry.family][1] == kind]
        rows, family = [], None
        for entry in chosen:
            label = VARIANTS.get(entry.variant, entry.variant) if entry.variant else "Complete set"
            shown = f"[{FAMILIES[entry.family][0]}]({API}/{entry.family}.html)" if entry.family != family else ""
            family = entry.family
            rows.append(f"| {shown} | [{entry.name}]({_at(entry, fold)}){short(entry)} | {label} | {button(entry)} |")
        part(f"{title}: {len(chosen)} notebooks", text, rows, ("Patterns", "Algorithm", "Variant", "Open"))
    for folder, (title, text) in TOOLS.items():
        chosen = [tool for tool in tools if tool.variant == folder]
        part(f"{title}: {len(chosen)} notebooks" if len(chosen) > 1 else title, text,
             [f"| [{tool.name}]({_at(tool, fold)}) | {tool.summary.replace('|', chr(92) + '|')} | {button(tool)} |" for tool in chosen],
             ("Tool", "What it does", "Open"))
    return "\n".join(lines).rstrip() + "\n"


def _at(entry, fold):
    """The address of a notebook: relative in the README, complete on the pages that move."""
    relative = entry.path.relative_to(ROOT).as_posix()
    return relative if fold else f"{GITHUB}/{relative}"


def pages(entries, tools):
    """{path: text} of the menus."""
    count = f"{len(entries)} algorithms and {len(tools)} data generators and tools"
    text = (f"There is a notebook for each of the {count} of PAMI. Every notebook explains one of them, runs a small example that you can check "
            "by hand, and lists the parameters. **Click a button to open a notebook in Google Colab**: you need a Google account, but "
            "no installation. A name leads to the notebook on GitHub.")
    more = ("## Longer notebooks\n\n"
            f"- [The tutorial: intermediate]({COLAB}/tutorial/notebooks/intermediate.ipynb) and [master]({COLAB}/tutorial/notebooks/master.ipynb)\n"
            f"- [PAMI Agent-AI in Python]({COLAB}/docs/agent/agent.ipynb)\n"
            f"- [Four fuzzy databases, step by step]({COLAB}/notebooks/extras/syntheticDataGenerators/fuzzyDatabases.ipynb)\n"
            f"- [Air pollution analytics]({COLAB}/notebooks/airPollutionAnalytics.ipynb), a real application\n"
            f"- [Evaluating several algorithms]({COLAB}/notebooks/evaluatingMultiplePatternMiningAlgorithms.ipynb)\n"
            "- The [folders of the families](https://github.com/UdayLab/PAMI/tree/main/notebooks) hold notebooks of earlier versions, on larger databases\n")
    whole = f"# Notebooks\n\n{text}\n\n{menu(entries, tools, False)}\n{more}"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    note = "<!-- Generated by tools/docs/notebooks.py: do not edit this page. -->\n"
    result = {OUT / "README.md": note + whole, ROOT / "docs/code/notebooks.md": note + whole}
    if "<!-- notebooks:start -->" in readme:
        before, rest = readme.split("<!-- notebooks:start -->")
        result[ROOT / "README.md"] = f"{before}<!-- notebooks:start -->\n{menu(entries, tools, True)}<!-- notebooks:end -->{rest.split('<!-- notebooks:end -->')[1]}"
    return result


def programs(text):
    """The cells of a notebook without their outputs, to compare them."""
    book = json.loads(text)
    return [(cell["cell_type"], "".join(cell["source"])) for cell in book["cells"]], book["metadata"]


def stale():
    """The files that do not agree with the docstrings, the outputs apart."""
    entries, tools = algorithmEntries(), toolEntries()
    result = [str(path.relative_to(ROOT)) for path, text in pages(entries, tools).items() if not path.exists() or path.read_text(encoding="utf-8") != text]
    for group in (entries, tools):
        for entry in group:
            text = notebook(entry, cells(entry, group))
            if not entry.path.exists() or programs(entry.path.read_text(encoding="utf-8")) != programs(text):
                result.append(str(entry.path.relative_to(ROOT)))
    expected = {entry.path for entry in [*entries, *tools]}
    return result + [str(path.relative_to(ROOT)) for folder in ("algorithms", "tools") for path in (OUT / folder).rglob("*.ipynb")
                     if path not in expected and ".ipynb_checkpoints" not in path.parts]


def main(arguments):
    if arguments == ["--check"]:
        old = stale()
        if old:
            sys.exit("Out of date, run python tools/docs/notebooks.py:\n" + "\n".join(old))
        print("All notebooks are up to date.")
        return
    entries, tools = algorithmEntries(), toolEntries()
    failed = []

    def write(part):
        contents = [cells(entry, group) for entry, group in part]
        ready = [index for index, (entry, _) in enumerate(part) if runnable(entry)]
        found = dict(zip(ready, outputs([[source for kind, source in contents[index] if kind == "code"] for index in ready])))
        for index, (entry, _) in enumerate(part):
            printed = found.get(index)
            if isinstance(printed, str):
                failed.append(f"{entry.path.relative_to(ROOT)}: {printed}")
                printed = None
            if index not in found:
                notRun.append(entry.name)
            entry.path.parent.mkdir(parents=True, exist_ok=True)
            entry.path.write_text(notebook(entry, contents[index], printed), encoding="utf-8", newline="\n")

    notRun = []
    jobs = [(entry, group) for group in (entries, tools) for entry in group if not arguments or any(word in entry.name for word in arguments)]
    workers = int(os.environ.get("WORKERS", 2))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(write, [jobs[start::workers] for start in range(workers) if jobs[start::workers]]))
    for path, text in pages(entries, tools).items():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(jobs)} notebooks written, {len(failed)} failed, not run here: {', '.join(notRun) or 'none'}", *failed, sep="\n")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
