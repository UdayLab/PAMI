#!/usr/bin/env python3
"""Run the examples in the docstrings of PAMI and in the pages of the user documentation.

    python tools/docstrings/run_doctests.py [module, package or .rst page ...]

Without arguments, every module of the pattern families is tested, and so is every page of ``finalSphinxDocs``
(outside ``api/generated``) that contains ``>>>`` examples, except the pages listed in ``EXCLUDED_PAGES`` with the
reason why their examples cannot run here; the pages tested at present are getting_started/quickstart.rst,
user_guide/databases.rst, user_guide/parameters.rst, user_guide/terminal.rst and contributing/docstrings.rst. A
module whose import fails because an optional dependency (CUDA, Spark) is missing is reported as skipped. The
examples run in a temporary directory, so that an example that writes a file leaves nothing behind.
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
DOCS = ROOT / "finalSphinxDocs"
# pages whose >>> examples cannot run in CI, with the reason, which the page itself also states
EXCLUDED_PAGES = {}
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


def pageNames():
    """The pages of the documentation that contain >>> examples and are not excluded, relative to DOCS."""
    for path in sorted(DOCS.rglob("*.rst")):
        relative = path.relative_to(DOCS).as_posix()
        if relative.startswith(("api/generated/", "_build/")) or relative in EXCLUDED_PAGES:
            continue
        if any(line.lstrip().startswith(">>>") for line in path.read_text(encoding="utf-8").splitlines()):
            yield relative


def testPage(page):
    """Run the examples of one page in a fresh temporary directory; return (failed, attempted)."""
    candidates = [Path(page), ROOT / page, DOCS / page]       # as given, relative to the repository or to the docs
    path = next((c for c in candidates if c.exists()), DOCS / page)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            r = doctest.testfile(str(path.resolve()), module_relative=False, optionflags=FLAGS, report=True,
                                 encoding="utf-8")
        finally:
            os.chdir(cwd)
    if r.failed:
        print(f"FAILED {page}: {r.failed} of {r.attempted}")
    return r.failed, r.attempted


def main():
    arguments = sys.argv[1:]
    pages = [a for a in arguments if a.endswith(".rst")] if arguments else list(pageNames())
    targets = [a for a in arguments if not a.endswith(".rst")] if arguments else [f"PAMI.{f}" for f in FAMILIES]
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
    for page in pages:
        pageFailed, pageAttempted = testPage(page)
        failed += pageFailed; attempted += pageAttempted
    print(f"{attempted} examples, {failed} failures, {skipped} modules skipped (optional dependencies), "
          f"{len(pages)} documentation pages tested")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
