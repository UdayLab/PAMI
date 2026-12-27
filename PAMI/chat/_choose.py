"""The choice of a language model in a terminal, shared by PAMI.chat and ``python -m PAMI.assistant.setup``."""

import re
import sys

from PAMI.assistant._discover import findModels
from PAMI.assistant._install import (FRONTIER, OTHER_PROGRAMS, PLUGIN, REMOTE_DATA, gigabytes, installPackage,
                                     missingPackage, plan, plans)
from PAMI.assistant.find import modelLine
from PAMI.chat._providers import ChatError, vendors

_ESCAPES = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def clean(text):
    """Text of a model or a dataset without control characters, which could rewrite the screen of the terminal."""
    return _ESCAPES.sub("", str(text))


class ModelChooser:
    """Leads the user to a language model: one that is configured, found, downloaded, or reached through an API.

    Nothing is chosen, downloaded, installed or sent before the user has answered a question about it.

    Parameters
    ----------
    models : PAMI.chat._conversation.Models
        The configured connections.
    read, write, readSecret : collections.abc.Callable
        As in :class:`PAMI.chat._terminal.Terminal`.
    keepsKeys : bool
        False in a program that ends after the choice: a key that is not stored would be lost.
    """

    def __init__(self, models, read, write, readSecret, keepsKeys=True):
        self._keepsKeys = keepsKeys
        self._models, self._read, self._write, self._readSecret = models, read, write, readSecret

    def _yes(self, question):
        return self._read(question + " [y/N] ").strip().lower() in ("y", "yes")

    def _pick(self, title, options):
        """The index of the option that the user chooses, or None."""
        self._write(title)
        for number, option in enumerate(options, 1):
            self._write(f"{number:>3}  {clean(option)}")
        choice = self._read("Number (Enter: none): ").strip()
        if not choice:
            return None
        if not choice.isdigit() or not 1 <= int(choice) <= len(options):
            raise ValueError("choose one of the numbers")
        return int(choice) - 1

    def choose(self, found=None):
        """Ask for a model and return ``{'connection', 'model'}``, or None if the user chooses none.

        Parameters
        ----------
        found : PAMI.assistant.Discovery or None
            What was found on this computer; None searches now.
        """
        if found is None:
            self._write("Looking for language models on this computer ...")
            found = findModels()
        connections = self._models.listed()
        files = {connection["values"].get("file") for connection in connections}
        usable = [model for model in found.models if model.usable and (model.file is None or model.file not in files)]
        for model in found.models:
            if not model.usable:
                self._write(f"  Not ready: {clean(modelLine(model))}: {clean(model.how)}")
        place = {True: "remote", False: "this computer"}
        options = [(f"{c['label']} ({c.get('error') or place[c['remote']]})", self._connected, c) for c in connections]
        options += [(f"{modelLine(model)}, found on this computer", self._found, model) for model in usable]
        options += [("Download a free open-weight model that runs on this computer", self._download, None),
                    ("Add an API (Claude, OpenAI, Gemini and others; paid, with your own account), another server or a "
                     "plugin", self._add, None)]
        index = self._pick("Language models:", [text for text, _, _ in options])
        if index is None:
            return None
        _, action, value = options[index]
        chosen = action(value) if value is not None else action()
        if chosen is not None:
            self._write(f"Using {clean(chosen['model'])}.")
        return chosen

    def _connected(self, connection):
        models = self._models.models(connection["id"])
        if not models:
            raise ChatError(f"{connection['label']} offers no model.")
        index = 0 if len(models) == 1 else self._pick("Models:", [model["name"] for model in models])
        return None if index is None else {"connection": connection["id"], "model": models[index]["id"]}

    def _found(self, model):
        if model.fits is False and not self._yes(
                f"{clean(model.name)} may need more memory than is free now, and could make this computer very slow. "
                "Use it anyway?"):
            return None
        if model.needsProgram and self.fetch(plan(device=model.device)) is None:
            return None
        return self._models.choose(model)

    # ---- the download

    def _download(self):
        possible = []
        for item in plans():
            if item.problem:
                self._write(f"  Not possible: {item.name}: {item.problem}")
            else:
                possible.append(item)
        if not possible:
            self._write(f"No free model of PAMI can be downloaded to this computer now. {OTHER_PROGRAMS}")
            return None
        index = self._pick("Free open-weight models that fit this computer, the largest first (PAMI has not compared "
                           "the quality of their answers on this computer):", [
                               f"{item.name}: {gigabytes(item.missing)} to download, runs on the {item.device.upper()}"
                               for item in possible])
        return None if index is None else self.install(possible[index])

    def fetch(self, item, confirmed=False):
        """Show a plan, ask, and download; returns the file, or None if the user refuses."""
        for line in item.lines():
            self._write(f"  {line}")
        item.check()
        if not confirmed and item.missing + item.space and not self._yes("Download it?"):
            self._write("Nothing was downloaded.")
            return None
        received, shown = 0, -1

        def progress(size):
            nonlocal received, shown
            received += size
            if item.missing:
                percent = min(100, 100 * received // max(item.missing, received))
                if percent != shown:
                    shown = percent
                    self._write(f"\r  {gigabytes(received)} received ", end="", flush=True)

        try:
            path = item.run(progress)
        except KeyboardInterrupt:
            self._write("\nThe download was stopped. Start it again to continue it.")
            return None
        except OSError as error:
            raise ChatError(f"The download failed: {error}") from None
        self._write("\nThe files are complete and verified.")
        return path

    def install(self, item, confirmed=False):
        """Download the model of a plan and make it available to the chats."""
        path = self.fetch(item, confirmed)
        return None if path is None else self._models.useFile(path, item.name)

    # ---- APIs, servers and plugins

    def _add(self):
        """Ask for a new connection and one of its models."""
        self._write(f"{FRONTIER}\n{REMOTE_DATA}")
        found, failures = vendors()
        for failure in failures:
            self._write(f"! The plugin {clean(failure['plugin'])} did not load: {clean(failure['error'])}")
        self._write(PLUGIN)
        names = list(found)
        index = self._pick("Add a language model:", [f"{found[name][0].displayName}: {found[name][0].description}"
                                                     for name in names])
        if index is None:
            return None
        provider = found[names[index]][0]
        if provider._package and missingPackage(provider._package):
            if not self._yes(f"{provider.displayName} needs the free Python package {provider._package}. Install it "
                             f"with pip from PyPI into {sys.prefix}?"):
                return None
            self._write("Installing ...")
            try:
                installPackage(provider._package)
            except OSError as error:
                raise ChatError(str(error)) from None
        values, secret = {}, False
        for setting in provider.settings:
            if setting.help:
                self._write(f"  {clean(setting.help)}")
            label = f"{setting.label}: "
            if setting.kind == "choice":
                chosen = self._pick(setting.label, [text for _, text in setting.choices])
                values[setting.name] = setting.default if chosen is None else setting.choices[chosen][0]
            elif setting.kind == "boolean":
                values[setting.name] = self._yes(f"{setting.label}?")
            elif setting.kind == "secret":
                values[setting.name] = self._readSecret(label).strip()
                secret = secret or bool(values[setting.name])
            else:
                values[setting.name] = self._read(label).strip()
        remember = secret and self._yes("Store the key in a file that only you can read? Otherwise it is forgotten "
                                        "when you leave.")
        if secret and not remember and not self._keepsKeys:
            self._write("The key was forgotten and nothing was stored. Add the service in the chat itself, which keeps "
                        "the key in memory until you leave.")
            return None
        connection = self._models.add(names[index], None, values, remember)
        opened = self._models.provider(connection["id"])
        if opened.remote and not self._yes(f"Ask {clean(opened.address)} for its list of models now? This tests the "
                                           "connection: it sends your key, but no message and none of your data."):
            self._write("The connection is stored but not tested. When you choose it later, PAMI asks the service for "
                        "its list of models.")
            return None
        try:
            return self._connected(connection)
        except ChatError:
            self._models.remove(connection["id"])                      # as the browser does: it did not work
            raise
