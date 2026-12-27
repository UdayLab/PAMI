"""Run the examples of the tutorial, and keep its outputs and notebooks up to date.

The Python blocks of a page in ``tutorial/`` are run one after another in one folder that holds the practice data. A
block ````` ```text````` directly after a Python block shows its output; the outputs of ````` ```text varies````` are
not compared. The commands ``python -m PAMI...`` of the pages are run as well, except those that open a chat.

Usage: python tools/docs/tutorial.py            write the outputs into the pages, and the notebooks
       python tools/docs/tutorial.py --check    exit with 1 if a page or a notebook is out of date
"""

import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from families import DATABASES, FAMILIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TUTORIAL = ROOT / "tutorial"
PAGES = ("intermediate", "master", "expert", "exercises")
NOTEBOOKS = ("intermediate", "master")
PART = re.compile(r"```python\n(?P<code>.*?)```\n(?:\n```text\n(?P<output>.*?)```\n)?", re.S)


def _environment(folder):
    paths = [str(ROOT), os.environ.get("PYTHONPATH", "")]
    return dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)), PAMI_CACHE=str(Path(folder) / "cache"),
                MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")


@contextlib.contextmanager
def _workplace():
    with tempfile.TemporaryDirectory() as folder:
        for file in (TUTORIAL / "data").iterdir():
            shutil.copy(file, folder)
        yield folder


def outputs(codes):
    """The output of every piece of code, run in this order in one process and one folder."""
    program = ("import contextlib, io, json, sys\n"
               "codes, results, names = json.load(sys.stdin), [], {'__name__': '__main__'}\n"
               "for code in codes:\n"
               "    text = io.StringIO()\n"
               "    with contextlib.redirect_stdout(text):\n"
               "        exec(compile(code, 'tutorial', 'exec'), names)\n"
               "    results.append(text.getvalue())\n"
               "json.dump(results, open('outputs.json', 'w'))\n")
    with _workplace() as folder:
        done = subprocess.run([sys.executable, "-c", program], input=json.dumps(codes), text=True, cwd=folder,
                              capture_output=True, env=_environment(folder), timeout=300)
        if done.returncode:
            raise RuntimeError(done.stderr[-3000:])
        return json.loads((Path(folder) / "outputs.json").read_text())


def page(name):
    """The text of a page with the present outputs."""
    text = (TUTORIAL / f"{name}.md").read_text(encoding="utf-8")
    parts = list(PART.finditer(text))
    results = iter(outputs([part["code"] for part in parts]))

    def renewed(part):
        output = "\n".join(line.rstrip() for line in next(results).rstrip().split("\n"))
        if part["output"] is None:
            return part[0]
        return f"```python\n{part['code']}```\n\n```text\n{output}\n```\n"

    return PART.sub(renewed, text)


def notebook(name, text):
    """The page as a notebook: its text and its programs, after a cell that installs PAMI."""
    address = "https://github.com/UdayLab/PAMI/blob/main/tutorial/"
    raw = "https://raw.githubusercontent.com/UdayLab/PAMI/main/"
    cells = []

    def add(kind, source):
        source = source.strip("\n")
        if source:
            cell = {"cell_type": kind, "id": f"{name}-{len(cells)}", "metadata": {},
                    "source": source.splitlines(keepends=True)}
            cells.append(cell if kind == "markdown" else dict(cell, execution_count=None, outputs=[]))

    def linked(part):
        part = re.sub(r"\]\(\.\./(images/[^)]+)\)", rf"]({raw}\1)", part)
        part = re.sub(r"\]\((images/[^)]+)\)", rf"]({raw}tutorial/\1)", part)
        part = re.sub(r"\]\(\.\./([^)]+)\)", r"](https://github.com/UdayLab/PAMI/blob/main/\1)", part)
        return re.sub(r"\]\((?!https?://|#)([^)]+)\)", rf"]({address}\1)", part)

    end = 0
    for part in PART.finditer(text):
        add("markdown", linked(text[end:part.start()]))
        if end == 0:
            add("code", "%pip install -q https://github.com/UdayLab/PAMI/archive/refs/heads/main.zip\n"
                        "from pathlib import Path\nfrom urllib.request import urlretrieve\n\n"
                        "for name in (\"baskets.csv\", \"sales.csv\"):\n    if not Path(name).exists():\n"
                        f"        urlretrieve(\"{raw}tutorial/data/\" + name, name)")
        add("code", part["code"])
        end = part.end()
    add("markdown", linked(text[end:]))
    book = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(book, indent=1, ensure_ascii=False) + "\n"


def gallery():
    """The page patterns.md: one picture for every pattern type."""
    navigation = " · ".join(f"[{name}]({link}.md)" for name, link in (
        ("Tutorial", "README"), ("Setup", "setup"), ("Beginner", "beginner"), ("Intermediate", "intermediate"), ("Master", "master"),
        ("Expert", "expert"), ("Help", "help")))
    lines = ["# Which patterns can PAMI find?", "", navigation, "",
             f"PAMI finds {len(FAMILIES)} types of patterns. Every picture shows a small database, one algorithm with its thresholds, and "
             "the result; the marked rows belong to the marked pattern.", "",
             "First choose the kind of data that you have:", "",
             "![Eight kinds of data with one line of each](../finalSphinxDocs/images/databases.jpg)", ""]
    kinds = {kind: [name for name in FAMILIES if FAMILIES[name][1] == kind] for kind in DATABASES}
    lines += [f"- [{DATABASES[kind][0]}](#{DATABASES[kind][0].lower().replace(' ', '-')}): {DATABASES[kind][1]}" for kind in kinds]
    for kind, names in kinds.items():
        lines += ["", f"## {DATABASES[kind][0]}"]
        for name in names:
            title = FAMILIES[name][0]
            lines += ["", f"### {title}", "", f"![An example of {title[0].lower() + title[1:]}](../finalSphinxDocs/images/patterns/{name}.jpg)",
                      "", f"Algorithms: [`PAMI.{name}`](../PAMI/{name})"]
    return "\n".join(lines) + "\n\n**Next:** the [master tutorial](master.md) shows how to use four of them on one table.\n"


def files(names=PAGES):
    """The files of the tutorial that this program writes: {path: text}."""
    result = {TUTORIAL / "patterns.md": gallery()}
    for name in names:
        text = page(name)
        result[TUTORIAL / f"{name}.md"] = text
        if name in NOTEBOOKS:
            result[TUTORIAL / "notebooks" / f"{name}.ipynb"] = notebook(name, text)
    return result


def commands():
    """The commands of the pages that run without a conversation: [(page, arguments)]."""
    found = []
    for path in sorted(TUTORIAL.glob("*.md")):
        for block in re.findall(r"```bash\n(.*?)```", path.read_text(encoding="utf-8"), re.S):
            for line in block.splitlines():
                if line.startswith("python ") and not re.search(r"PAMI\.gui|PAMI\.assistant\.setup| pip ", line):
                    found.append((path.name, line))
    return found


def execute(line):
    """Run a command of a page; the questions of the agent are answered with yes."""
    arguments = shlex.split(line)[1:]
    if "--database" in arguments:
        arguments += ["--yes", "--accept-terms"]
    with _workplace() as folder:
        return subprocess.run([sys.executable, *arguments], cwd=folder, env=_environment(folder), text=True,
                              capture_output=True, timeout=300)


def main():
    """Write or check the files."""
    stale = []
    for path, text in files().items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            stale.append(str(path.relative_to(ROOT)))
            if "--check" not in sys.argv[1:]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
    print("out of date:" if "--check" in sys.argv[1:] else "written:", ", ".join(stale) or "nothing")
    if stale and "--check" in sys.argv[1:]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
