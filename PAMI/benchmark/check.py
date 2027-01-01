"""Check PAMI algorithms against the expected results of the correctness benchmark.

Usage
  python -m PAMI.benchmark.check PAMI.frequentPattern.basic.FPGrowth.FPGrowth [more classes or .py files]
  python -m PAMI.benchmark.check --all                 every algorithm of every registered pattern type
  python -m PAMI.benchmark.check --changed origin/main  the algorithms that a change (git diff BASE...HEAD) can affect

An algorithm is given by its qualified class name or by its source file. Its pattern type is that of its package in
registry.json, or the one given with --type. The check fails (exit status 1) if an algorithm returns other patterns or
other values than expected on any case of its type, raises an error or exceeds --timeout.

With --changed, the algorithms are selected as follows. (i) An algorithm whose own file is added or modified must pass,
even if it is listed among the known failures of its type. (ii) An algorithm that imports a changed module (for example
an abstract class or PAMI/_databaseIO.py) must pass unless it is a known failure, which is only reported. (iii) A new
algorithm in a package without a registered pattern type fails the check: its pattern type must first be registered with
PAMI/benchmark/register.py (see README.md). (iv) A change of the benchmark itself checks every algorithm.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as c  # noqa: E402

CHILD = r"""
import json, sys
sys.path.insert(0, {here!r}); sys.path.insert(0, {repo!r})
import _common as c
ok, res = c.check_algorithm({alg!r}, {typ!r}, log=lambda m: print(m, flush=True))
print("@@RESULT@@" + json.dumps(dict(ok=ok, results=res)))
"""

DEPS = r"""
import importlib, json, sys
sys.path.insert(0, {repo!r})
importlib.import_module({mod!r})
print(json.dumps(sorted(getattr(m, "__file__", None) or "" for n, m in list(sys.modules.items())
                        if n == "PAMI" or n.startswith("PAMI."))))
"""


def run_child(code, timeout):
    env = dict(os.environ, PYTHONPATH=str(c.REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, cwd=c.REPO,
                          env=env)


def check_one(alg, typ, timeout):
    """Check one algorithm in a fresh process (PAMI classes keep state between runs)."""
    print(f"{alg}  [{typ}]", flush=True)
    try:
        p = run_child(CHILD.format(here=str(c.HERE), repo=str(c.REPO), alg=alg, typ=typ), timeout)
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT after {timeout} s", flush=True)
        return dict(ok=False, error=f"timeout after {timeout} s")
    out = p.stdout.split("@@RESULT@@")
    sys.stdout.write(out[0])
    if len(out) < 2:
        err = (p.stderr.strip().splitlines() or ["no output"])[-1]
        print(f"  ERROR {err}", flush=True)
        return dict(ok=False, error=err)
    return json.loads(out[1])


def qualified_name(arg):
    """A qualified class name from a class name or a source file."""
    if arg.endswith(".py"):
        names = c.algorithms_in_file(Path(arg))
        if not names:
            raise SystemExit(f"{arg} is not an algorithm file (abstract.py and files starting with _ are not)")
        return names[0]
    return arg


def dependencies(alg, timeout=120):
    mod = alg.rsplit(".", 1)[0]
    try:
        p = run_child(DEPS.format(repo=str(c.REPO), mod=mod), timeout)
        files = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else []
    except Exception:
        files = []
    return {str(Path(f).resolve().relative_to(c.REPO)) for f in files if f and Path(f).resolve().is_relative_to(c.REPO)}


def changed_files(base):
    p = subprocess.run(["git", "diff", "--name-status", "--no-renames", f"{base}...HEAD"], capture_output=True,
                       text=True, cwd=c.REPO, check=True)
    out = []
    for line in p.stdout.splitlines():
        status, path = line.split("\t", 1)
        out.append((status[0], path))
    return out


def select_changed(reg, base):
    """(must pass, may fail if known, errors) for the change base...HEAD."""
    changes = changed_files(base)
    changed = {p for s, p in changes if s != "D"}
    algs = c.registered_algorithms(reg)
    must, known_ok, errors, notes = set(), set(), [], []
    if any(p.startswith(c.PREFIX) for p in changed):
        notes.append("The benchmark itself changed, so every registered algorithm is checked.")
        for a, t in algs.items():
            (known_ok if c.is_known_failure(reg, a, t) else must).add(a)
        if any(p.startswith(c.PREFIX + "expected/") or p == c.PREFIX + "registry.json" for p in changed):
            notes.append("**Expected results or the registry changed: a maintainer must review the new reference results "
                         "(for a new pattern type, check how they were produced).**")
    for status, path in changes:
        if status == "D" or not path.startswith("PAMI/") or path.startswith(c.PREFIX) or not path.endswith(".py"):
            continue
        names = c.algorithms_in_file(c.REPO / path)
        if not names:
            continue
        a = names[0]
        if a in algs:
            must.add(a)
            known_ok.discard(a)
        elif status == "A":
            package = str(Path(path).parent)
            errors.append(f"{path} adds the algorithm {a.rsplit('.', 1)[1]} to {package}, which has no registered "
                          f"pattern type. Register its pattern type with PAMI/benchmark/register.py "
                          f"(see PAMI/benchmark/README.md).")
        else:
            notes.append(f"{path}: no benchmark exists for its pattern type yet, so it was not checked.")
    shared = {p for p in changed if p.startswith("PAMI/") and not p.startswith(c.PREFIX) and p.endswith(".py")} - \
        {p for p in changed if c.algorithms_in_file(c.REPO / p) and c.algorithms_in_file(c.REPO / p)[0] in algs}
    if shared:
        for a, t in algs.items():
            if a in must:
                continue
            if dependencies(a) & shared:
                (known_ok if c.is_known_failure(reg, a, t) else must).add(a)
    return {a: algs[a] for a in must}, {a: algs[a] for a in known_ok - must}, errors, notes


def summary(rows, errors, notes):
    lines = ["## PAMI correctness benchmark", ""]
    lines += [f"- {n}" for n in notes] + [f"- :x: {e}" for e in errors]
    if rows:
        lines += ["", "| Algorithm | Pattern type | Result | Cases passed |", "|---|---|---|---|"]
        for a, t, r, required in rows:
            res = r.get("results", [])
            passed = sum(x["ok"] for x in res)
            mark = ":white_check_mark: pass" if r["ok"] else (":x: fail" if required else ":warning: known failure")
            lines.append(f"| `{a}` | {t} | {mark} | {passed}/{len(res) or '-'} {r.get('error', '')} |")
    elif not errors:
        lines.append("No algorithm with a registered pattern type is affected by this change.")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("algorithms", nargs="*")
    ap.add_argument("--type", help="pattern type of the given algorithms (default: that of their package)")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--changed", metavar="BASE")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per algorithm (all cases)")
    ap.add_argument("--json", help="write the results to this file")
    a = ap.parse_args()
    reg = c.load_registry()
    errors, notes, required, optional = [], [], {}, {}
    if a.changed:
        required, optional, errors, notes = select_changed(reg, a.changed)
    elif a.all:
        for alg, t in c.registered_algorithms(reg).items():
            (optional if c.is_known_failure(reg, alg, t) else required)[alg] = t
    else:
        for x in a.algorithms:
            alg = qualified_name(x)
            t = a.type or c.type_of_algorithm(reg, alg)
            if t is None:
                errors.append(f"{alg}: its package has no registered pattern type; give --type or register one with "
                              "PAMI/benchmark/register.py")
                continue
            required[alg] = t
    rows = []
    for alg, t in sorted(required.items()):
        rows.append((alg, t, check_one(alg, t, a.timeout), True))
    for alg, t in sorted(optional.items()):
        rows.append((alg, t, check_one(alg, t, a.timeout), False))
    text = summary(rows, errors, notes)
    print("\n" + text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding='utf-8') as f:
            f.write(text)
    if a.json:
        Path(a.json).write_text(json.dumps([dict(algorithm=x, type=t, required=q, **r) for x, t, r, q in rows], indent=1))
    failed = [x for x, t, r, q in rows if q and not r["ok"]]
    sys.exit(1 if failed or errors else 0)


if __name__ == "__main__":
    main()
