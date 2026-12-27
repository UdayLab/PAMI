"""``python -m PAMI.chat``: the chat in a terminal."""

import argparse
import sys

from PAMI.chat._terminal import Terminal


def main(arguments=None):
    """Run the chat with the arguments of the command line, and return the exit status."""
    parser = argparse.ArgumentParser(prog="python -m PAMI.chat", description="Find patterns in your data in a "
                                     "conversation with a language model.")
    parser.add_argument("dataset", nargs="*", help="files to add to the chat")
    parser.add_argument("-c", "--continue", dest="last", action="store_true", help="continue the last chat")
    parser.add_argument("-q", "--question", help="ask this first")
    options = parser.parse_args(arguments)
    if not sys.stdin.isatty():
        print("PAMI.chat is a conversation and needs a terminal; use python -m PAMI.agent in a script.",
              file=sys.stderr)
        return 2
    return Terminal().run(options.dataset, options.last, options.question)


if __name__ == "__main__":
    sys.exit(main())
