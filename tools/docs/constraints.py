#!/usr/bin/env python3
"""Write the *Validity constraints* section of every algorithm's docstring, and the Sphinx page that lists them all.

    python tools/docs/constraints.py           # update the docstrings and finalSphinxDocs/api/constraints.rst
    python tools/docs/constraints.py --check   # exit with status 1 if a docstring or the page is out of date

The constraints come from ``PAMI/constraints.py``, the single source that ``PAMI.constraints.check`` also uses, so
that the documentation, the checks before a run and the answers of PAMI.assistant and PAMI.agent cannot disagree.
Edit the rules there and run this program; never edit a *Validity constraints* section by hand.

In a class docstring the section is placed after Attributes and before See Also (or before the first later section
of the template), and only the lines of the section change.
"""
import argparse
import ast
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PAMI import constraints  # noqa: E402
from PAMI._families import FAMILIES  # noqa: E402
from PAMI.agent._registry import registry  # noqa: E402

HEADER = "Validity constraints"
LATER = ("See Also", "Notes", "How it works", "References", "Examples")
WIDTH = 116
PAGE = ROOT / "finalSphinxDocs" / "api" / "constraints.rst"


def _wrap(section):
    """Wrap the bullets of a section to WIDTH, continuation lines indented under the text of the bullet."""
    out = []
    for line in section.splitlines():
        stripped = line.lstrip()
        indent = line[:len(line) - len(stripped)]
        if stripped.startswith("- ") and len(line) > WIDTH:
            out += textwrap.wrap(stripped, WIDTH - len(indent), initial_indent=indent,
                                 subsequent_indent=indent + "  ", break_on_hyphens=False, break_long_words=False)
        else:
            out.append(line)
    return out


def _headerAt(lines, index, indent):
    return (index + 1 < len(lines) and lines[index].strip() and lines[index].startswith(indent)
            and re.fullmatch(r"-{3,}", lines[index + 1].strip() or "x") is not None
            and not lines[index].startswith(indent + " "))


def update(path, name, section):
    """The new source of a file whose class ``name`` gets ``section``; None if it has no such class docstring."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name), None)
    if node is None or not node.body or not isinstance(node.body[0], ast.Expr) \
            or not isinstance(node.body[0].value, ast.Constant) or not isinstance(node.body[0].value.value, str):
        return None
    lines = source.splitlines(keepends=True)
    first, last = node.body[0].lineno - 1, node.body[0].end_lineno - 1   # the docstring's lines
    body = [line.rstrip("\n") for line in lines[first:last + 1]]
    # the indentation of the docstring itself: most classes indent by 4 spaces, some by 2
    indent = re.match(r"[ \t]*", body[-1] if body[-1].strip() == '"""' else lines[first]).group(0)
    if '"""' in section or ("\\" in section and not lines[first].lstrip().startswith(("r", "R"))):
        raise ValueError(f"{path}: the section cannot be written into this docstring")

    # remove an old section
    start = next((i for i in range(len(body)) if body[i].strip() == HEADER and _headerAt(body, i, indent)), None)
    if start is not None:
        end = next((i for i in range(start + 2, len(body)) if _headerAt(body, i, indent)), len(body) - 1)
        del body[start:end]
    # insert before the first later section, or before the closing quotes
    position = next((i for i in range(len(body)) if body[i].strip() in LATER and _headerAt(body, i, indent)), None)
    block = [indent + line if line else "" for line in _wrap(section)] + [""]
    if position is None:
        position = len(body) - 1
        if body[position].strip() != '"""':
            return None                                        # a one-line docstring: nothing to extend
        block = [""] + block[:-1]
    body[position:position] = block
    return "".join(lines[:first]) + "\n".join(body) + "\n" + "".join(lines[last + 1:])


def page(entries):
    """The Sphinx page with the constraints of every algorithm, by family."""
    def lacking(parameter):
        """The algorithms that accept ``parameter``: "every algorithm", or "every algorithm except A, B and C"."""
        names = sorted({e["name"] for e in entries.values() if parameter not in [p["name"] for p in e["parameters"]]})
        if not names:
            return "every algorithm"
        listed = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
        return "every algorithm except " + listed

    text = [
        "Validity constraints of all algorithms", "======================================", "",
        ".. important::", "",
        "   The constructor rejects only a parameter named ``min...`` or ``max...`` that is 0, negative, not a number",
        "   or a ratio above 1 (``PAMI.InvalidThresholdError``). Every other threshold, such as ``k`` or ``numRegions``,",
        "   and any other value outside these constraints can make the result empty or wrong without an error;",
        "   ``minSup=1.5``, for example, makes the result of FPGrowth empty. Check the values with",
        "   ``PAMI.constraints.check`` before calling ``mine()``, as PAMI.agent and PAMI.assistant do before every run:",
        "",
        "   .. code-block:: python", "",
        "      from PAMI import constraints",
        "      constraints.check(\"FPGrowth\", minSup=0.2)      # returns {'minSup': 0.2}",
        "      constraints.check(\"FPGrowth\", minSup=1.5)      # raises PAMI.constraints.InvalidParameterError:",
        "      # FPGrowth: minSup=1.5 is invalid: it must be an int of at least 1 (a count) or a float in (0, 1] ...", "",
        "The rules are those of ``PAMI/constraints.py``; the same text is the *Validity constraints* section of the page of",
        "each algorithm. A support threshold (``minSup``, ``minPS``, ...) is read as a count when it is an int and as a",
        "proportion of the database when it is a float; a duration (``maxPer``, ``maxLa``, ...) is in the unit of the",
        "timestamps when it is an int, whereas a float is a proportion of the largest timestamp for some algorithms,",
        "such as PFPGrowth, and of the number of transactions for others, such as GPFgrowth, as the constraint of each",
        "duration below states and ``PAMI.constraints.durationBase`` returns. The parameters have the canonical names",
        "of the user guide (``iFile``, ``minSup``, ``maxPer``, ...); the deprecated names that an algorithm still",
        "accepts are listed after its constraints.", ""]
    text += textwrap.fill(
        "The lists below omit the following parameters, which most algorithms share: every algorithm accepts "
        "``keepCandidates`` (True, False or None, where None takes the default of the class); "
        f"{lacking('timeout')} accepts ``timeout`` and ``memoryLimitMB`` (None or a number greater than 0); "
        f"{lacking('sep')} accepts ``sep`` (a non-empty str that does not occur inside an item); and "
        "the algorithms whose Parameters section lists it accept the flag ``verbose``. An argument marked "
        "*(mine(), required)* or *(mine(), default <value>)* is an argument of ``mine()`` rather than of the "
        "constructor, which ``mine()`` needs or which takes that default when it is omitted, and "
        "``PAMI.constraints.check`` examines it when it is passed as ``mine={...}``, reporting a required argument "
        "that the dict lacks; without ``mine=``, ``check`` leaves the arguments of ``mine()`` unchecked.", width=116,
        break_long_words=False, break_on_hyphens=False).splitlines() + [""]
    byFamily = {}
    for entry in entries.values():
        byFamily.setdefault(entry["family"], []).append(entry)
    for family in FAMILIES:
        if family not in byFamily:
            continue
        title = FAMILIES[family][0]
        text += [title, "-" * len(title), ""]
        for entry in sorted(byFamily[family], key=lambda e: (e["variant"] != "basic", e["variant"], e["name"])):
            label = f"{entry['name']} ({entry['variant']})"
            text += [label, "~" * len(label), "", f":class:`{entry['id']}`", ""]
            shown = [item for item in constraints.constraints(entry["id"])
                     if item["parameter"] not in ("sep", "timeout", "memoryLimitMB", "verbose", "keepCandidates")]
            text += [f"- ``{item['parameter']}``: {item['constraint']}." for item in shown]
            text += [f"- ``{item['parameter']}`` *(mine(), "
                     f"{'required' if item['default'] is None else 'default ' + item['default']})*: "
                     f"{item['constraint']}." for item in constraints.mineArguments(entry["id"])]
            deprecated = constraints.deprecatedNames(entry["id"])
            text += ([""] + textwrap.wrap(deprecated, 116, break_long_words=False, break_on_hyphens=False)
                     if deprecated else []) + [""]
    return "\n".join(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only report what is out of date")
    args = parser.parse_args(argv)
    entries = registry()
    stale, skipped = [], []
    for entry in entries.values():
        path = ROOT / Path(*entry["id"].split(".")[:-1]).with_suffix(".py")
        new = update(path, entry["name"], constraints.docstringSection(entry["id"]))
        if new is None:
            skipped.append(entry["id"])
        elif new != path.read_text(encoding="utf-8"):
            stale.append(str(path.relative_to(ROOT)))
            if not args.check:
                path.write_text(new, encoding="utf-8")
    text = page(entries)
    if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != text:
        stale.append(str(PAGE.relative_to(ROOT)))
        if not args.check:
            PAGE.write_text(text, encoding="utf-8")
    for item in skipped:
        print(f"no class docstring to extend: {item}")
    verb = "out of date" if args.check else "updated"
    print(f"{len(entries) - len(skipped)} algorithms; {len(stale)} files {verb}")
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
