"""Ask the PAMI assistant from a terminal.

Examples::

    python -m PAMI.assistant "What is the difference between closed and maximal frequent patterns?"
    python -m PAMI.assistant --database retail.txt --kind transactional "Which minSup should I start with?"
    python -m PAMI.assistant --interactive
    python -m PAMI.assistant --hardware
    python -m PAMI.assistant --download
"""

import argparse
import sys

from PAMI.assistant._hardware import detect
from PAMI.assistant._install import chooseModel, chooseVersion
from PAMI.assistant._registry import MODELS


def _hardwareReport(device):
    hardware = detect()
    gib = 1024 ** 3
    print(f"System: {hardware.system}, {hardware.cores} logical processors, "
          f"{hardware.totalMemory / gib:.1f} GiB of memory ({hardware.availableMemory / gib:.1f} GiB available)")
    for name, memory in hardware.gpus:
        print(f"GPU: {name}, {memory / gib:.1f} GiB")
    if not hardware.gpus:
        print("GPU: none reported by nvidia-smi")
    try:
        default = chooseModel(hardware, device)
    except ValueError:
        default = None
    for name, model in MODELS.items():
        try:
            chosen, quantization = chooseVersion(name, hardware, device)
            size = sum(size for _, size, _ in model.quantizations[quantization]) / gib
            print(f"{name}{' (default)' if name == default else ''}: {quantization} on the {chosen.upper()} "
                  f"({size:.1f} GiB of weights)")
        except ValueError as error:
            print(f"{name}: {error}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m PAMI.assistant", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*", help="the question; omit it with --interactive")
    parser.add_argument("--interactive", "-i", action="store_true", help="ask several questions in a session")
    parser.add_argument("--database", help="path of your database, which the assistant may analyse")
    parser.add_argument("--kind", help="kind of that database: transactional, temporal, utility, uncertain, fuzzy, "
                                       "sequence or geo")
    parser.add_argument("--model", default=None, help=f"model to use (default: one that is "
                                                      "downloaded, or else the largest that fits in the memory); "
                                                      f"available: {', '.join(MODELS)}")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--quantization", help="quantization of the model (default: the largest that fits)")
    parser.add_argument("--url", help="OpenAI-compatible server to use instead of starting llama.cpp")
    parser.add_argument("--log", help="file for the log of the llama.cpp server")
    parser.add_argument("--sources", action="store_true", help="print the documentation the answer relies on")
    parser.add_argument("--hardware", action="store_true", help="show the hardware and the quantization chosen")
    parser.add_argument("--download", action="store_true", help="download the model and llama.cpp, then exit")
    args = parser.parse_args(argv)

    if args.hardware:
        _hardwareReport(args.device)
        return 0
    from PAMI.assistant._assistant import Assistant
    try:
        assistant = Assistant(model=args.model, device=args.device, quantization=args.quantization, url=args.url,
                              log=args.log)
    except ValueError as error:
        parser.error(str(error))
    if args.download:
        print(f"Ready: {assistant.download()}")
        return 0
    if not args.question and not args.interactive:
        parser.error("give a question, or use --interactive")
    with assistant:
        def answer(question):
            reply = assistant.ask(question, database=args.database, kind=args.kind)
            print(reply.text)
            if args.sources and reply.sources:
                print("\nSources: " + ", ".join(reply.sources))
        if args.question:
            answer(" ".join(args.question))
        if args.interactive:
            print("Ask about pattern mining or PAMI; an empty line ends the session.")
            while True:
                try:
                    question = input("\n> ").strip()
                except EOFError:
                    break
                if not question:
                    break
                answer(question)
    return 0


if __name__ == "__main__":
    sys.exit(main())
