"""Retrieval over the documentation of PAMI, which grounds the answers of PAMI.assistant.

The index is built from the source files with :mod:`ast`, without importing the algorithms: it holds every
docstring section (summary, Parameters, Attributes, Raises, How it works, Notes, References, Examples, ...) of every
public class of the pattern families and of :mod:`PAMI.extras`, the definitions of the families and of the kinds of database,
the package itself, the datasets of :mod:`PAMI.datasets` and the guides of the documentation. Sections are ranked by BM25 on words in which camel-case thresholds
such as ``minSup`` are also split (``min``, ``sup``).
"""

import ast
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PAMI._families import DATABASES, FAMILIES

_ROOT = Path(__file__).resolve().parents[1]
_HEADER = re.compile(r"^(\S[^\n]*)\n-{3,}\s*$", re.M)
_WORD = re.compile(r"[A-Za-z][a-z]+|[A-Z](?:[A-Z](?![a-z]))*|\d+")


@dataclass(frozen=True)
class Passage:
    """One retrievable passage of the documentation.

    Attributes
    ----------
    source : str
        Where it comes from: a class path such as ``'PAMI.frequentPattern.basic.FPGrowth.FPGrowth'`` or a family.
    section : str
        The docstring section, such as ``'Parameters'``, or ``'Summary'`` for the text before the first section.
    text : str
        The text of the section.
    """

    source: str
    section: str
    text: str


def tokens(text):
    """Lower-case words of text, with camel-case words also split into their parts."""
    words = []
    for raw in re.findall(r"[A-Za-z0-9]+", text):
        lower = raw.lower()
        words.append(lower)
        parts = [part.lower() for part in _WORD.findall(raw)]
        if len(parts) > 1:
            words.extend(parts)
    return words


def _sections(docstring):
    """Split a numpydoc docstring into (section, text) pairs."""
    headers = list(_HEADER.finditer(docstring))
    pieces = [("Summary", docstring[:headers[0].start()] if headers else docstring)]
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(docstring)
        pieces.append((header.group(1).strip(), docstring[header.end():end]))
    return [(name, text.strip()) for name, text in pieces if text.strip()]


def _classPassages(path, module):
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return []
    passages = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            docstring = ast.get_docstring(node)
            source = f"{module}.{node.name}"
            if docstring:
                passages += [Passage(source, name, text) for name, text in _sections(docstring)]
            if ".extras." in module:                    # a miner has the interface that every miner has
                passages += _interface(node, module, source)
    return passages


def _signature(function):
    return ast.unparse(function.args).removeprefix("self").lstrip(", ")


def _interface(node, module, source):
    """How a helper class is imported and what its methods are, since its docstring does not list them."""
    public = [part for part in node.body if isinstance(part, ast.FunctionDef) and not part.name.startswith("_")]
    start = next((part for part in node.body if isinstance(part, ast.FunctionDef) and part.name == "__init__"), None)
    lines = [f"from {module} import {node.name}", f"{node.name}({_signature(start) if start else ''})"]
    lines += [f".{part.name}({_signature(part)})" + (
        ": " + " ".join(ast.get_docstring(part).split("\n\n")[0].split())[:160] if ast.get_docstring(part) else "")
        for part in public]
    return [Passage(source, "Methods", "\n".join(lines))]


def _package():
    """What the package says about itself: licence, version, installation and structure."""
    text = ("PAMI (PAttern MIning) is a free, open source Python library. Licence: GNU Affero General Public License v3.0 or later "
            "(AGPL-3.0-or-later). Installation: pip install pami. Optional parts: pip install 'pami[gpu]' (CUDA), 'pami[spark]' "
            "(PySpark), 'pami[all]'.")
    kinds = sorted({path.name for family in FAMILIES for path in (_ROOT / family).glob("*")
                    if path.is_dir() and not path.name.startswith(("_", "."))})
    names = ("The path of every algorithm is PAMI.<family>.<kind>.<algorithm>, such as PAMI.frequentPattern.basic.FPGrowth, and the class "
             "has the name of its module. The names of the packages are written in camelCase. The categories (kinds) of modules by the "
             "type of the patterns that they find are "
             + ", ".join(kinds) + ": basic finds all patterns, closed, maximal and topk find these patterns, cuda runs on GPUs and pyspark "
             "on Spark clusters. The families are " + ", ".join(FAMILIES) + ".")
    return [Passage("package:PAMI", "Package", text), Passage("package:PAMI", "Structure", names)]


def _guides():
    """The guides of the documentation, which tools/docs/assistant_guides.py collects."""
    path = Path(__file__).with_name("guides.json")
    return [Passage(**item) for item in json.loads(path.read_text(encoding="utf-8"))] if path.exists() else []


def _catalog():
    """The datasets that PAMI.datasets downloads."""
    from PAMI import datasets
    from PAMI._datasetCatalog import CATALOG

    return [Passage("PAMI.datasets", f"Datasets of the kind {kind}", f"PAMI.datasets.load(name, kind={kind!r}) downloads one of these "
                    f"{len(names)} {kind} databases from {datasets._BASE_URL}: " + ", ".join(names)) for kind, names in CATALOG.items()]


def _modules():
    for family in FAMILIES:
        folder = _ROOT / family
        for path in sorted(folder.rglob("*.py")) if folder.is_dir() else ():
            if not path.name.startswith("_"):
                yield path, "PAMI." + ".".join(path.relative_to(_ROOT).with_suffix("").parts)
    for path in sorted((_ROOT / "extras").rglob("*.py")):
        parts = path.relative_to(_ROOT).with_suffix("").parts
        if not any(part.startswith("_") for part in parts) and "inputOutputExamples" not in parts:
            yield path, "PAMI." + ".".join(parts)


@lru_cache(maxsize=1)
def passages():
    """All passages of the index, built once per process."""
    found = []
    for name, (title, database, definition) in FAMILIES.items():
        kind = DATABASES.get(database, (database, ""))[0]
        found.append(Passage(f"PAMI.{name}", "Family", f"{title} (PAMI.{name}), mined from {kind}. {definition}"))
    for name, (title, description) in DATABASES.items():
        found.append(Passage(f"database:{name}", "Database", f"{title}: {description}"))
    for path, module in _modules():
        found += _classPassages(path, module)
    return tuple(found + _package() + _catalog() + _guides())


# words of a question about the values a parameter may take
_CONSTRAINT_WORDS = {"valid", "invalid", "constraint", "constraints", "range", "allowed", "value", "values", "negative",
                     "zero", "threshold", "thresholds", "parameter", "parameters", "error", "raise", "raises"}


class Index:
    """BM25 ranking of the passages of the documentation.

    Parameters
    ----------
    items : sequence of Passage or None, default=None
        The passages; None uses :func:`passages`.
    split : collections.abc.Callable, default=tokens
        Splits a text into the words that are compared.
    """

    def __init__(self, items=None, k1=1.4, b=0.75, split=tokens):
        self._split = split
        self.items = tuple(passages() if items is None else items)
        self.k1, self.b = k1, b
        # the source and the section are indexed with the text, so that "FPGrowth parameters" finds that section
        self._counts = [Counter(split(f"{p.source.rsplit('.', 1)[-1]} {p.section} {p.text}")) for p in self.items]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._average = sum(self._lengths) / max(len(self._lengths), 1)
        frequency = Counter(word for counts in self._counts for word in counts)
        total = len(self.items)
        self._idf = {word: math.log(1 + (total - n + 0.5) / (n + 0.5)) for word, n in frequency.items()}
        self._names = {item.source.rsplit(".", 1)[-1].lower() for item in self.items}
        self._sectionNames = {item.section.lower() for item in self.items}

    def search(self, query, k=6, source=None):
        """The k passages that best match the query.

        Parameters
        ----------
        query : str
            The question or keywords.
        k : int, default=6
            Number of passages.
        source : str or None, default=None
            Keep only passages whose source ends with this name (a class or module name).

        Returns
        -------
        list of Passage
            The passages, best first; passages that share no word with the query are not returned.
        """
        words = set(self._split(query))
        named = words & self._names                    # classes, modules and families named in the question
        sections = {name for name in self._sectionNames if all(part in words for part in self._split(name))}
        if words & _CONSTRAINT_WORDS:                  # questions on valid values are answered by the constraints
            sections.add("validity constraints")
        scored = []
        for index, counts in enumerate(self._counts):
            item = self.items[index]
            if source and not (item.source == source or item.source.endswith("." + source)):
                continue
            score = 0.0
            for word in words & counts.keys():
                tf = counts[word]
                norm = tf + self.k1 * (1 - self.b + self.b * self._lengths[index] / self._average)
                score += self._idf[word] * tf * (self.k1 + 1) / norm
            if score <= 0:
                continue
            if named and item.source.rsplit(".", 1)[-1].lower() in named:
                score *= 3.0
            if item.section.lower() in sections:
                score *= 1.5
            if item.section == "Examples":             # code examples share many words with every question
                score *= 0.7
            if ".basic." in item.source:               # the reference version before its GPU and Spark variants
                score *= 1.1
            scored.append((score, index))
        scored.sort(reverse=True)
        return [self.items[index] for _, index in scored[:k]]


@lru_cache(maxsize=1)
def index():
    """The index of the documentation, built once per process."""
    return Index()
