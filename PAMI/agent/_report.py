"""Evaluation and reporting: a summary of the patterns, the report of an experiment and its reproducibility manifest.

Every number in the report is taken from an entry of the experiment's ledger and cites it as ``[L7]``, so that a
reader can find the call that produced it. The report contains no text written by a language model; the
interpretation of the patterns, if added later, must be marked as such.

``manifest.json`` records what is needed to repeat the experiment: the versions of PAMI (and its git commit when it
runs from a checkout), Python and the main packages, the machine, the SHA-256 of the database, the parameters, the
seeds of the samples, and the language model if one was used.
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


def manifest(experiment, profile, parameters, algorithm, provider):
    root = Path(PAMI.__file__).resolve().parents[1]
    commit = None
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    import psutil

    return {
        "experiment": experiment.id, "algorithm": algorithm, "parameters": parameters,
        "database": {"file": profile["file"], "sha256": profile["sha256"], "bytes": profile["bytes"]},
        "pami": {"version": getattr(PAMI, "__version__", None) or _version("pami"), "path": str(root),
                 "commit": commit},
        "python": sys.version.split()[0],
        "packages": {name: _version(name) for name in ("numpy", "pandas", "psutil", "pyspark", "cupy")},
        "machine": {"system": platform.platform(), "processor": platform.processor(),
                    "cores": psutil.cpu_count(), "memoryGB": round(psutil.virtual_memory().total / 2 ** 30, 1)},
        "samples": {"seed": 7, "method": "prefix for temporal databases, random lines otherwise"},
        "provider": provider,
        "ledgerVerified": experiment.ledger.verify(),
    }


def write(experiment, profile, spec, parameters, selection, algorithm, run, evaluation, validation, entries,
          provider=None):
    """Write ``report.md`` and ``manifest.json`` into the experiment folder; returns the path of the report."""
    def cite(name):
        return f"[{entries[name]}]"

    short = algorithm.rsplit(".", 1)[-1]
    lines = [f"# Experiment {experiment.id}", "", f"Request: {experiment.objective}", "",
             "## Database " + cite("profile"), "",
             f"- File: `{profile['file']}` (SHA-256 `{profile['sha256'][:16]}...`)",
             f"- Kind: {profile['kind']}; {profile['transactions']} transactions, {profile['items']} distinct items",
             f"- Transaction length: minimum {profile['minLength']}, average {profile['averageLength']}, maximum "
             f"{profile['maxLength']}; density {profile['density']}"]
    if profile.get("problems"):
        lines.append("- Problems found: " + ", ".join(f"{k} ({v})" for k, v in profile["problems"].items()))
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
    if selection.get("consistency") is not None:
        lines.append(f"\n- Kendall's tau between the last two sample sizes: {selection['consistency']:.2f}")
    lines += ["", "## Result " + cite("run") + " " + cite("evaluation"), "",
              f"- {short} found {run['patterns']} patterns in {run['seconds']:.4f} s (wall time {run['wallSeconds']} "
              f"s), peak memory {run['peakMemoryMB']} MB"
              + (f", {run['candidates']} candidates" if run.get("candidates") is not None else ""),
              f"- Pattern lengths: {evaluation['lengths']}", "", "Patterns with the largest support:", ""]
    lines += [f"- {' '.join(top['items'])}: {top['values']}" for top in evaluation["top"]]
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
    report.write_text("\n".join(lines))
    experiment.path("manifest.json").write_text(json.dumps(manifest(experiment, profile, parameters, algorithm,
                                                                    provider), indent=1, default=str))
    return report
