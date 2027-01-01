"""Evaluation and reporting: a summary of the patterns, the report of an experiment and its reproducibility manifest.

Every number in the report is taken from an entry of the experiment's ledger and cites it as ``[L7]``, so that a
reader can find the call that produced it. The report contains no text written by a language model; the
interpretation of the patterns, if added later, must be marked as such.

``manifest.json`` records what is needed to repeat the experiment: the versions of PAMI (and its git commit when it
runs from a git checkout, None in an installed layout), Python and the main packages, the machine, the SHA-256 of the
database, the parameters, the seeds of the samples, and the language model if one was used.
"""

import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

import PAMI
from PAMI.agent._execute import readPatterns


def evaluate(path, top=10):
    """The number of patterns, their lengths, and the patterns with the largest first value (usually the support)."""
    patterns = readPatterns(path)
    lengths = Counter(len(items) for items in patterns)
    ranked = sorted(patterns.items(), key=lambda item: (-(item[1][0] if item[1] else 0), item[0]))
    return {"patterns": len(patterns), "lengths": dict(sorted(lengths.items())),
            "longest": max(lengths) if lengths else 0,
            "top": [{"items": list(items), "values": values} for items, values in ranked[:top]]}


def _version(package):
    try:
        from importlib.metadata import version
        return version(package)
    except Exception:          # noqa: BLE001 - a missing package is reported as None
        return None


def _distribution():
    """The version of the installed ``pami`` distribution, and whether its files contain the PAMI that is running
    (they do not when PAMI runs from a checkout on the path while another version is installed)."""
    from importlib import metadata

    try:
        distribution = metadata.distribution("pami")
    except metadata.PackageNotFoundError:
        return None, False
    here = Path(PAMI.__file__).resolve()
    try:
        running = any(Path(distribution.locate_file(file)).resolve() == here for file in distribution.files or ())
    except Exception:          # noqa: BLE001 - an unreadable record of files says nothing about the running PAMI
        running = False
    return distribution.version, running


def environment():
    """What a run depends on besides the data and the parameters: PAMI, Python, the packages and the machine.

    The git commit is recorded only when PAMI runs from a git checkout, and None in an installed layout. The version
    is ``PAMI.__version__``; the version of the installed ``pami`` distribution is recorded besides it, with whether
    that distribution is the PAMI that ran.
    """
    root = Path(PAMI.__file__).resolve().parents[1]
    commit = None
    if (root / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    timeout=10).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    distributionVersion, installed = _distribution()
    import psutil

    return {
        "pami": {"version": getattr(PAMI, "__version__", None) or distributionVersion, "path": str(root),
                 "commit": commit, "distribution": distributionVersion, "distributionIsRunning": installed},
        "python": sys.version.split()[0],
        "packages": {name: _version(name) for name in ("numpy", "pandas", "psutil", "pyspark", "cupy")},
        "machine": {"system": platform.platform(), "processor": platform.processor(),
                    "cores": psutil.cpu_count(), "memoryGB": round(psutil.virtual_memory().total / 2 ** 30, 1)},
    }


def manifest(experiment, profile, parameters, algorithm, provider):
    """The reproducibility manifest: versions, machine, database checksum, parameters, samples and provider."""
    return {
        "experiment": experiment.id, "algorithm": algorithm, "parameters": parameters,
        "database": {"file": profile["file"], "sha256": profile["sha256"], "bytes": profile["bytes"],
                     **({"madeFrom": profile["madeFrom"]} if profile.get("madeFrom") else {})},
        **environment(),
        "samples": {"seed": 7, "method": "prefix for temporal databases, random lines otherwise"},
        "provider": provider,
        "ledgerVerified": experiment.ledger.verify(),
    }


def write(experiment, profile, spec, parameters, selection, algorithm, run, evaluation, validation, entries,
          provider=None, goal=None, significance=None, preparation=None, conditions=None,
          intent=None):
    """Write ``report.md`` and ``manifest.json`` into the experiment folder; returns the path of the report."""
    def cite(name):
        return f"[{entries[name]}]"

    short = algorithm.rsplit(".", 1)[-1]
    lines = [f"# Experiment {experiment.id}", "", f"Request: {experiment.objective}", ""]
    if intent:
        from PAMI.agent._intent import recordText, summary

        lines += ["## Intent", "", summary(spec), "", "The conditions of the request and the parts of the specification that "
                  "express them:", "", *recordText(intent, "- "), ""]
    lines += ["## Database " + cite("profile"), "",
             f"- File: `{profile['file']}` (SHA-256 `{profile['sha256'][:16]}...`)" + (
                 f", made from `{profile['madeFrom']['file']}` (SHA-256 `{profile['madeFrom']['sha256'][:16]}...`) without its "
                 "timestamps" if profile.get("madeFrom") else ""),
             f"- Kind: {profile['kind']}; {profile['transactions']} transactions, {profile['items']} distinct items",
             f"- Transaction length: minimum {profile['minLength']}, average {profile['averageLength']}, maximum "
             f"{profile['maxLength']}; density {profile['density']}"]
    if profile.get("kind") == "graph":
        # a transaction is a graph and an item a vertex label; the density of items has no meaning for graphs
        graph = profile.get("graph", {})
        lines[-2:] = [f"- Kind: graph; {profile['transactions']} graphs, {profile['items']} vertex labels, "
                      f"{graph.get('vertices')} vertices and {graph.get('edges')} edges",
                      f"- Edges per graph: minimum {profile['minLength']}, average {profile['averageLength']}, "
                      f"maximum {profile['maxLength']}"]
    if profile.get("problems"):
        lines.append("- Problems found: " + ", ".join(f"{k} ({v})" for k, v in profile["problems"].items()))
    if profile.get("blankLinesNote"):
        lines.append(f"- Blank lines: {profile['blankLinesNote']}")
    if preparation:
        lines += ["", "## Preparation " + cite("preparation"), "", "The database was made from a raw table:", ""]
        lines += [f"{number}. {step['step']}: {step['summary']}" + ("" if step["approved"] else " **Refused.**")
                  for number, step in enumerate(preparation, 1)]
    lines += ["", "## Plan " + cite("selection"), "",
              f"- Patterns: {spec['output']} patterns of the family {spec['family']}, with {parameters}",
              f"- Candidates measured on samples: {len(selection['candidates'])}; the choice optimises "
              f"{spec['primary']}", ""]
    lines += ["| Algorithm | Runtime (s) | Peak memory (MB) | Patterns | Sample |", "|---|---|---|---|---|"]
    for row in selection["ranking"]:
        mark = " (chosen)" if row["algorithm"] == algorithm else ""
        lines.append(f"| {row['algorithm'].rsplit('.', 1)[-1]}{mark} | {row['seconds']:.4f} | {row['peakMemoryMB']} "
                     f"| {row['patterns']} | {row['fraction']:.0%} |")
    for name, why in selection.get("dropped", {}).items():
        lines.append(f"\n- Dropped {name.rsplit('.', 1)[-1]}: {why}")
    if selection.get("failedLater"):
        fraction = selection["ranking"][0]["fraction"] if selection["ranking"] else 0
        lines.append(f"\n- The choice comes from an earlier sample ({fraction:.0%} of the database), since no "
                     "candidate finished on a larger one: "
                     + "; ".join(f"{name.rsplit('.', 1)[-1]}: {why}" for name, why in selection["failedLater"].items()))
    for disagreement in selection.get("disagreements") or []:
        groups = " / ".join(", ".join(a.rsplit(".", 1)[-1] for a in group) for group in disagreement["groups"])
        lines.append(f"\n- On {disagreement['fraction']:.0%} of the database the candidates disagreed ({groups}): "
                     f"{disagreement['resolution']}")
    if selection.get("consistency") is not None:
        lines.append(f"\n- Kendall's tau between the last two sample sizes: {selection['consistency']:.2f}")
    columns = run.get("columns") or []
    measure = "support" if len(columns) < 2 or columns[1] == "Support" else columns[1]
    lines += ["", "## Result " + cite("run") + " " + cite("evaluation"), "",
              f"- {short} found {run['patterns']} patterns in {run['seconds']:.4f} s (wall time {run['wallSeconds']} "
              f"s), peak memory {run['peakMemoryMB']} MB"
              + (f", {run['candidates']} candidates" if run.get("candidates") is not None else ""),
              f"- Pattern lengths: {evaluation['lengths']}", "", f"Patterns with the largest {measure}:", ""]
    lines += [f"- {' '.join(top['items'])}: {top['values']}" for top in evaluation["top"]]
    if goal:
        from PAMI.agent._goal import describe

        lines += ["", "## Goal " + cite("goal"), "",
                  f"{describe(goal['goal'])}: **{'met' if goal['met'] else 'not met'}** ({goal['why']})", "",
                  "| Round | Parameters | Counted patterns |", "|---|---|---|"]
        lines += [f"| {number} | {step['parameters']} | "
                  f"{step['patterns'] if step['patterns'] is not None else 'limit exceeded'} |"
                  for number, step in enumerate(goal["rounds"], 1)]
    if significance:
        from PAMI.agent._significance import describe as describeSignificance

        lines += ["", "## Significance " + cite("significance"), "",
                  f"{describeSignificance(significance)}. The correction bounds the family-wise error rate over all "
                  f"itemsets of the {significance['items']} items; {significance['assumption']}. "
                  "`significant.jsonl` holds these patterns with their corrected p-values `p`, and `patterns.jsonl` "
                  "all patterns."]
        with open(significance["patterns"], encoding='utf-8-sig') as file:
            best = sorted(map(json.loads, file), key=lambda record: record["p"])[:10]
        if best:
            lines += ["", "| Pattern | Measures | Corrected p-value |", "|---|---|---|"]
            lines += [f"| {' '.join(record['items'])} | {record['values']} | {record['p']:.3g} |" for record in best]
    if conditions:
        from PAMI.agent._conditions import outcome

        lines += ["", "## Conditions " + cite("conditions"), "",
                  f"{outcome(conditions)}. They were selected from the complete result; `selected.jsonl` holds them, and "
                  f"`{Path(run['output']).name}` holds the complete result."]
    lines += ["", "## Validation " + cite("validation"), ""]
    if validation is None:
        lines.append("Not validated (disabled by the policy).")
    else:
        lines.append(f"Status: **{validation['status']}**" + (f". {validation['note']}" if validation["note"] else ""))
        lines.append("")
        for check in validation["checks"]:
            lines.append(f"- {check['check']}: {'passed' if check['passed'] else 'FAILED'}; {check['details']}")
    lines += ["", "## Reproducibility", "",
              f"`manifest.json` holds the versions, the machine and the database checksum; `ledger.jsonl` holds every "
              f"call (chain of SHA-256, verified: {experiment.ledger.verify()}).", ""]
    report = experiment.path("report.md")
    report.write_text("\n".join(lines), encoding="utf-8")
    experiment.path("manifest.json").write_text(json.dumps(manifest(experiment, profile, parameters, algorithm,
                                                                    provider), indent=1, default=str))
    return report
