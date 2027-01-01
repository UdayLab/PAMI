"""Show this machine and the language models on it.

Nothing is sent to another computer, and nothing is started or installed. Examples::

    python -m PAMI.assistant.find
    python -m PAMI.assistant.find --folder /data/models
    python -m PAMI.assistant.find --json
"""

import argparse
import json
import re
import sys
from dataclasses import asdict

from PAMI.assistant._discover import findModels
from PAMI.assistant._install import FRONTIER, OTHER_PROGRAMS, gigabytes, plans

_ESCAPES = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def _plain(text):
    """Text of a file or a server without control characters, which could rewrite the screen of the terminal."""
    return _ESCAPES.sub("", str(text))


def machineLines(hardware):
    """The description of the machine, as a list of lines."""
    lines = [f"Operating system: {hardware.osName or hardware.system} ({hardware.system})",
             f"Processor: {hardware.processor or 'unknown'}, {hardware.cores} logical processors",
             f"Memory: {gigabytes(hardware.totalMemory)}, of which {gigabytes(hardware.availableMemory)} are available"]
    lines += [f"GPU: {name}, {gigabytes(memory)}" for name, memory in hardware.gpus]
    lines += [f"GPU: {name}, {gigabytes(memory)}; not used by the llama.cpp that PAMI starts, but Ollama or LM Studio "
              "may use it" for name, memory in hardware.otherGpus]
    return lines if hardware.gpus or hardware.otherGpus else lines + ["GPU: none found"]


def modelLine(model):
    """The name, the program, the size and the state of a found model in one line."""
    parts = [model.program, gigabytes(model.size) if model.size else None, "running" if model.running else None,
             {True: "fits in the memory", False: "may not fit in the memory", None: None}[model.fits],
             "runs on another computer" if model.remote else None]
    return f"{_plain(model.name)} ({', '.join(part for part in parts if part)})"


def report(found, write=print):
    """Print the machine, the programs and the models that were found."""
    write("This computer")
    for line in machineLines(found.hardware):
        write(f"  {_plain(line)}")
    write("\nLanguage models on this computer")
    for program, state in found.programs:
        write(f"  {program}: {state}")
    for model in found.models:
        write(f"  {'*' if model.usable else '-'} {modelLine(model)}\n      {_plain(model.how)}")
    if not found.models:
        write("  none found")


def _alternatives(hardware, write=print):
    write("\nThere are three ways to get a language model; python -m PAMI.assistant.setup leads through them.")
    write("  1. A free open-weight model that PAMI downloads and runs on this computer:")
    for plan in plans(hardware):
        write(f"       {plan.name}: " + (plan.problem if plan.problem else
              f"{gigabytes(plan.missing)} to download, runs on the {plan.device.upper()} of this computer"))
    write(f"  2. A model behind an API. {FRONTIER}")
    write("  3. A plugin: a Python package that adds its own language models to PAMI.")
    write(f"  {OTHER_PROGRAMS}")


def _byName(programs):
    """``{program: status}``; the statuses of a program that runs more than once are joined."""
    result = {}
    for name, status in programs:
        result[name] = f"{result[name]}; {status}" if name in result else status
    return result


def main(argv=None):
    """Run the command and return the exit status."""
    parser = argparse.ArgumentParser(prog="python -m PAMI.assistant.find", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", action="append", default=[], help="a further folder with GGUF files")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)
    found = findModels(args.folder)
    if args.json:
        print(json.dumps({"hardware": asdict(found.hardware), "programs": _byName(found.programs),
                          "models": [dict(asdict(model), id=model.id) for model in found.models]}, indent=2))
        return 0
    report(found)
    if any(model.usable for model in found.models):
        print("\nPAMI can use the models marked with *. Start python -m PAMI.chat (terminal) or python -m PAMI.gui "
              "(browser)\nand choose one of them, or run python -m PAMI.assistant.setup.")
    else:
        _alternatives(found.hardware)
    return 0


if __name__ == "__main__":
    sys.exit(main())
