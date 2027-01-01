"""Run the benchmark of PAMI.assistant from a terminal and rank the models.

Examples::

    python -m PAMI.assistant.benchmark
    python -m PAMI.assistant.benchmark --models Qwen4-35B-A3B --styles zero-shot
    python -m PAMI.assistant.benchmark --url http://localhost:11434 --served qwen4:35b-a3b --served gemma4:12b
    python -m PAMI.assistant.benchmark --report report.json
"""

import argparse
import json
import sys

from PAMI.assistant._registry import DEFAULT_MODEL, MODELS
from PAMI.assistant.benchmark import STYLES, TASKS, evaluate, rankingFile


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m PAMI.assistant.benchmark", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", help=f"models of PAMI to evaluate (default: {DEFAULT_MODEL}); "
                                                    f"a missing model is downloaded: "
                                                    f"{', '.join(MODELS)}")
    parser.add_argument("--url", help="evaluate the models of this OpenAI-compatible server instead")
    parser.add_argument("--served", action="append", default=[], help="name of a model on --url (repeatable)")
    parser.add_argument("--tasks", nargs="+", help="tasks to ask: " + ", ".join(task["id"] for task in TASKS))
    parser.add_argument("--styles", nargs="+", default=list(STYLES), choices=STYLES)
    parser.add_argument("--ungrounded", action="store_true",
                        help="ask the bare models, without the documentation and the tools of PAMI")
    parser.add_argument("--report", help="write the full report, with every answer and check, to this JSON file")
    parser.add_argument("--no-record", action="store_true", help="do not record the best model for this machine")
    args = parser.parse_args(argv)

    from PAMI.assistant import Assistant
    if args.url:
        names = args.served or ["default"]
        assistants = {name: Assistant(model=name, url=args.url) for name in names}
    else:
        assistants = {}
        for name in args.models or [DEFAULT_MODEL]:
            try:
                assistants[name] = Assistant(model=name)
            except ValueError as error:
                print(f"skipped {name}: {error}", file=sys.stderr)
        if not assistants:
            parser.error("no model fits on this machine")
    try:
        report = evaluate(assistants, tasks=args.tasks, styles=args.styles, grounded=not args.ungrounded,
                          record=not args.no_record)
    finally:
        for assistant in assistants.values():
            assistant.close()
    print(f"\n{'model':32s} {'mean':>5s} " + " ".join(f"{area:>9s}" for area in next(iter(
        report["models"].values()))["areas"]) + f" {'s/answer':>9s}")
    for name in report["ranking"]:
        result = report["models"][name]
        print(f"{name:32s} {result['mean']:5.2f} " + " ".join(f"{value:9.2f}" for value in result["areas"].values())
              + f" {result['seconds']:9.1f}")
    print(f"\nBest: {report['best']}" + ("" if args.no_record or args.ungrounded
                                         else f" (recorded in {rankingFile()})"))
    if args.report:
        with open(args.report, "w", encoding='utf-8') as file:
            json.dump(report, file, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
