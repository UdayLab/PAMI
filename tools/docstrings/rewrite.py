#!/usr/bin/env python3
"""Replace docstrings of a PAMI module in place, without touching its code.

Used by the documentation standardisation (see ``finalSphinxDocs/contributing/docstrings.rst``). A specification maps a
target to its new docstring:

* ``"module"`` -- the module docstring. A leading block of ``#`` comments (the old usage header) is replaced by it.
* ``"ClassName"`` -- the docstring of a class.
* ``"ClassName.method"`` -- the docstring of a method. The value ``None`` removes the docstring, so that the method
  inherits the documentation of the base class.

Every replacement is located through the abstract syntax tree, so that only the docstring lines change; the indentation is
taken from the definition.
"""
import ast
import textwrap
from pathlib import Path


def _quote(text, indent):
    body = textwrap.dedent(text).strip("\n")
    lines = [indent + line if line.strip() else "" for line in body.splitlines()]
    q = 'r"""' if "\\" in body else '"""'
    return f"{indent}{q}" + lines[0][len(indent):] + ("\n" + "\n".join(lines[1:]) if len(lines) > 1 else "") + \
        (f'\n{indent}"""' if len(lines) > 1 else '"""')


def rewrite(path, spec):
    path = Path(path)
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    edits = []   # (start line index, end line index exclusive, replacement text or None)

    def doc_node(node):
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) \
                and isinstance(node.body[0].value.value, str):
            return node.body[0]
        return None

    for key, text in spec.items():
        if key == "module":
            d = doc_node(tree)
            new = _quote(text, "") + "\n"
            if d is not None:
                edits.append((d.lineno - 1, d.end_lineno, new))
            else:
                end = 0
                while end < len(lines) and (lines[end].startswith("#") or not lines[end].strip()):
                    end += 1
                edits.append((0, end, new + "\n"))
            continue
        cls, _, meth = key.partition(".")
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        if meth:
            node = next(n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == meth)
        indent = " " * (node.col_offset + 4)
        d = doc_node(node)
        if text is None:
            if d is not None:
                edits.append((d.lineno - 1, d.end_lineno, ""))
            continue
        new = _quote(text, indent) + "\n"
        if d is not None:
            edits.append((d.lineno - 1, d.end_lineno, new))
        else:
            first = node.body[0].lineno - 1
            edits.append((first, first, new))
    for start, end, new in sorted(edits, key=lambda e: -e[0]):
        lines[start:end] = [new] if new else []
    out = "".join(lines)
    ast.parse(out)
    path.write_text(out, encoding="utf-8")
