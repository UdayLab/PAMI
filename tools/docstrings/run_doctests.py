#!/usr/bin/env python3
"""Run the examples in the docstrings of PAMI.

    python tools/docstrings/run_doctests.py [module or package ...]

Without arguments, every module of the pattern families is tested. A module whose import fails because an optional
dependency (CUDA, Spark) is missing is reported as skipped. The examples run in a temporary directory, so that an
example that writes a file leaves nothing behind.
"""
import doctest
import importlib
import os
import pkgutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "docs"))
sys.path.insert(0, str(ROOT))
from families import FAMILIES, UNIMPORTABLE  # noqa: E402

FLAGS = doctest.NORMALIZE_WHITESPACE | doctest.ELLIPSIS
OPTIONAL = ("cupy", "pycuda", "cudf", "numba", "pyspark", "mpi4py", "folium", "geopy", "bitarray", "joblib", "tqdm")


def moduleNames(targets):
    for t in targets:
        spec = importlib.util.find_spec(t)
        if spec is None:
            continue
        if spec.submodule_search_locations:
            for m in pkgutil.walk_packages(spec.submodule_search_locations, t + "."):
                leaf = m.name.rsplit(".", 1)[-1]
                private = any(part.startswith("_") for part in m.name.split(".")[1:])
                if not private and leaf != "abstract" and "_old" not in leaf and "_dump" not in leaf \
                        and m.name not in UNIMPORTABLE:
                    yield m.name
        else:
            yield t


def main():
    targets = sys.argv[1:] or [f"PAMI.{f}" for f in FAMILIES]
    failed = attempted = skipped = 0
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for name in moduleNames(targets):
                try:
                    mod = importlib.import_module(name)
                except ImportError as e:
                    if any(o in str(e) for o in OPTIONAL):
                        skipped += 1
                        continue
                    print(f"IMPORT ERROR {name}: {e}"); failed += 1
                    continue
                except Exception as e:  # noqa: BLE001
                    print(f"IMPORT ERROR {name}: {type(e).__name__}: {e}"); failed += 1
                    continue
                r = doctest.testmod(mod, optionflags=FLAGS, report=True)
                failed += r.failed; attempted += r.attempted
                if r.failed:
                    print(f"FAILED {name}: {r.failed} of {r.attempted}")
        finally:
            os.chdir(cwd)
    print(f"{attempted} examples, {failed} failures, {skipped} modules skipped (optional dependencies)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
