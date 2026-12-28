"""Set up a language model for PAMI: use one that is on this computer, download a free one, or connect an API.

The command shows this computer and the language models on it, and then asks. It downloads, installs and sends nothing
before you have answered yes. Examples::

    python -m PAMI.assistant.setup                               # asks step by step
    python -m PAMI.assistant.setup --model Qwen3.5-4B            # shows this download and asks
    python -m PAMI.assistant.setup --model Qwen3.5-4B --yes      # downloads without a question, for a script
"""

import argparse
import getpass
import sys

from PAMI.assistant._discover import findModels
from PAMI.assistant._install import FRONTIER, plan
from PAMI.assistant._registry import MODELS
from PAMI.assistant.find import report


def main(argv=None, read=input, write=print, readSecret=getpass.getpass):
    """Run the command and return the exit status: 0 if a model is ready, 1 if not, and 2 for a wrong call."""
    parser = argparse.ArgumentParser(prog="python -m PAMI.assistant.setup", description=__doc__,
                                     epilog=FRONTIER, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help=f"download this free model: {', '.join(MODELS)}")
    parser.add_argument("--quantization", help="version of the model (default: the largest that fits in the memory)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--folder", action="append", default=[], help="a further folder with GGUF files")
    parser.add_argument("--yes", action="store_true", help="download the model of --model without a question")
    args = parser.parse_args(argv)
    if (args.yes or args.quantization) and not args.model:
        parser.error("name the model with --model; PAMI does not choose a download for you")
    if not args.yes and read is input and not sys.stdin.isatty():
        parser.error("this command asks questions and needs a terminal; in a script, use --model NAME --yes")

    from PAMI.chat._choose import ModelChooser
    from PAMI.chat._conversation import Models
    from PAMI.chat._providers import ChatError
    from PAMI.chat._store import Store
    models = Models(Store())
    chooser = ModelChooser(models, read, write, readSecret, keepsKeys=False)
    try:
        if args.model:
            item = plan(args.model, args.quantization, args.device)
            chosen = chooser.install(item, confirmed=args.yes)
            if chosen is not None:
                write(f"To ask it about PAMI: python -m PAMI.assistant --model {item.model.name} --quantization "
                      f"{item.quantization} \"your question\"")
        else:
            found = findModels(args.folder)
            report(found, write)
            write()
            chosen = chooser.choose(found)
    except (ValueError, ChatError) as error:
        write(f"! {error}")
        return 1
    except (KeyboardInterrupt, EOFError):
        write("\n(stopped)")
        return 1
    finally:
        models.close()
    if chosen is None:
        write("No model was set up. PAMI also works without one: python -m PAMI.gui runs its algorithms from forms.")
        return 1
    write(f"{chosen['model']} is ready. Start python -m PAMI.chat (terminal) or python -m PAMI.gui (browser) and "
          "choose it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
