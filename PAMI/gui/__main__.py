"""``python -m PAMI.gui``: the chat in the browser."""

import argparse

from PAMI.gui._server import launch


def main(arguments=None):
    """Start the interface with the arguments of the command line."""
    parser = argparse.ArgumentParser(prog="python -m PAMI.gui", description="Find patterns in your data in a "
                                     "conversation with a language model, in the browser.")
    parser.add_argument("--port", type=int, default=0, help="port on this computer (default: a free one)")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    parser.add_argument("--max-upload", type=int, default=2048, metavar="MB", help="largest file (default: 2048 MB)")
    options = parser.parse_args(arguments)
    launch(options.port, not options.no_browser, options.max_upload)


if __name__ == "__main__":
    main()
