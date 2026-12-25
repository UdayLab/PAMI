#!/usr/bin/env python3
"""Verify that a documentation change leaves the code of PAMI unchanged.

For every Python file that differs from a git revision (default: origin/main), the program parses the old and the new
version, removes all docstrings and comments, and compares the abstract syntax trees. A file passes if the trees are equal,
i.e., if only docstrings, comments or whitespace changed.

    python tools/docstrings/check_code_unchanged.py [--base origin/main]
"""
import argparse
import ast
import subprocess
import sys


def strip(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="origin/main")
    a = ap.parse_args()
    files = subprocess.run(["git", "diff", "--name-only", a.base, "--", "*.py"], capture_output=True, text=True,
                           check=True).stdout.split()
    failed = 0
    for f in files:
        old = subprocess.run(["git", "show", f"{a.base}:{f}"], capture_output=True, text=True)
        if old.returncode != 0:
            print(f"NEW   {f}")
            continue
        try:
            new = open(f, encoding="utf-8").read()
        except FileNotFoundError:
            print(f"GONE  {f}"); failed += 1; continue
        if strip(ast.parse(old.stdout)) != strip(ast.parse(new)):
            print(f"CODE CHANGED  {f}"); failed += 1
    print(f"{len(files)} changed files, {failed} with code changes")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
