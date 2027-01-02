"""The web server of PAMI.gui, which serves one user on this computer.

It listens on the loopback address only. Since other users of a shared computer can reach that address too, every
request for data must carry a random token, which only the page opened by the user knows; the check of the ``Host``
header prevents a web site from reaching the server under another name.
"""

import hmac
import json
import os
import secrets
import signal
import tempfile
import threading
import time
import webbrowser
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

from PAMI import feedback
from PAMI.agent import _domain, _prepare, _search
from PAMI.agent._terms import TERMS_SUMMARY, acceptTerms, termsAccepted
from PAMI.agent.teaching import KINDS, _documents, _learner
from PAMI.assistant._discover import FOLDER, FoundModel, findModels, ggufParts
from PAMI.assistant._download import llamaServer
from PAMI.assistant._hardware import detect, deviceFor, memoryNeeded
from PAMI.assistant._install import (FRONTIER, OTHER_PROGRAMS, PLUGIN, REMOTE_DATA, installPackage, missingPackage,
                                     plan, plans)
from PAMI.assistant.find import machineLines, modelLine
from PAMI.chat import _knowledge, _mining, _record, _sections, _studies, _teaching, _terminal, _tools
from PAMI.chat._conversation import Models, PermissionNeeded, answer, rewind
from PAMI.chat._providers import ChatError, LocalChat, vendors
from PAMI.chat._store import Store, addNote, deleteNote, notes

_STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
           "/style.css": ("style.css", "text/css; charset=utf-8")}
_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                               "img-src 'self' data:; form-action 'none'; base-uri 'none'; frame-ancestors ",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}
_MAX_JSON = 2 ** 20
_KEY_SECONDS = 300                                                     # how long the address in a notebook can be opened


class _Refused(Exception):
    """A request that is answered with an error status."""

    def __init__(self, status, message, **more):
        super().__init__(message)
        self.status, self.body = status, dict(more, error=message)


class _Stopped(Exception):
    """The user has stopped the download."""


class _Download:
    """One download at a time, in the background; the page asks for its state."""

    def __init__(self, models):
        self._models, self._lock, self._stop = models, threading.Lock(), threading.Event()
        self.state = None

    def start(self, item, found=None, device="auto"):
        """Download what a plan names; ``found`` is the model for which the program alone is downloaded, and ``device``
        is where the model will run."""
        item.check()
        with self._lock:
            if self.state and self.state["status"] == "running":
                raise _Refused(409, "another download is running")
            self._stop.clear()
            self.state = {"status": "running", "name": item.name, "received": 0, "size": item.missing}
        threading.Thread(target=self._run, args=(item, found, device, self.state), daemon=True).start()

    def stop(self):
        self._stop.set()

    def _run(self, item, found, device, state):
        def progress(size):
            state["received"] += size
            if self._stop.is_set():
                raise _Stopped

        try:
            path = item.run(progress)
            chosen = (self._models.choose(found, device) if found
                      else self._models.useFile(path, item.name, device))
            state.update(chosen, status="done")
        except _Stopped:
            state.update(status="stopped")
        except Exception as error:                                     # shown in the page, whatever it is
            state.update(status="failed", error=str(error))


class Server(ThreadingHTTPServer):
    """The server with the state of the user.

    Parameters
    ----------
    port : int
        Port on the loopback address; 0 takes a free one.
    maxUploadMB : int
        Largest file that can be added.
    """

    daemon_threads = True

    def __init__(self, port=0, maxUploadMB=2048):
        super().__init__(("127.0.0.1", port), _Handler)
        self.token = secrets.token_urlsafe(32)
        self.store = Store()
        self.models = Models(self.store)
        self.found = {}                                                # the models that the page may name by their id
        self.download = _Download(self.models)
        self.maxUpload = maxUploadMB * 2 ** 20
        self.hosts = {"127.0.0.1", "localhost"}                        # any port, for a tunnel of ssh
        self.hostSuffix = None                                         # of the internal names that a proxy may use
        self.frames = "'none'"                                         # the pages that may show this one in a frame
        self.closed = False
        self._keys, self._keyLock = {}, threading.Lock()

    def invite(self):
        """A key that the page can exchange for the token, once and within five minutes."""
        key = secrets.token_urlsafe(32)
        with self._keyLock:
            self._keys[key] = time.monotonic() + _KEY_SECONDS
        return key

    def redeem(self, key):
        """Whether the key is valid; it is not afterwards."""
        with self._keyLock:
            return isinstance(key, str) and self._keys.pop(key, 0) > time.monotonic()

    @property
    def url(self):
        """The address of the page. The token is in the fragment, which a browser does not send or log."""
        return f"http://127.0.0.1:{self.server_address[1]}/#token={self.token}"

    def server_close(self):
        self.closed = True
        self.download.stop()
        _mining.stopAll()
        self.models.close()
        super().server_close()

    def handle_error(self, request, client_address):
        pass                                                           # a browser that closed its connection


def _device(values):
    """The device that a request names; ``'auto'`` if it names none."""
    device = values.get("device") or "auto"
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError("the device must be auto, cpu or gpu")
    return device


def _typedFile(path):
    """The model in a GGUF file whose path the user has typed."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("write the path of a GGUF file")
    path = Path(path.strip()).expanduser().absolute()
    name = LocalChat({"file": str(path)}).models()[0]["name"]          # raises ChatError if it is not a model
    try:
        size = sum(part.stat().st_size for part in ggufParts(path)[1])
    except OSError as error:
        raise ValueError(f"a part of the model is missing: {error.filename}") from None
    return FoundModel(name, FOLDER, size, file=str(path))


def _onDevice(model, device, hardware):
    """A found model as it is on the device that the user wants; only files run with the llama.cpp of PAMI."""
    if model.file is None or device == "auto" and model.device:
        return model
    if device == "gpu" and not hardware.gpus:
        raise ValueError("PAMI finds no NVIDIA GPU on this computer; run the model on the CPU")
    if device == "auto":
        device = deviceFor(model.size, hardware)
    try:
        llamaServer(device, download=False)
        missing = False
    except OSError:
        missing = True
    memory = hardware.gpuMemory if device == "gpu" else hardware.availableMemory
    return replace(model, device=device, needsProgram=missing, fits=memoryNeeded(model.size) <= memory,
                   how=f"PAMI runs the file with llama.cpp on the {device.upper()}"
                       + (", after a download of llama.cpp that you have to allow" if missing else ""))


class _Counted:
    """The stream of a request, which knows how much of an upload is still to come."""

    def __init__(self, file):
        self._file, self.left = file, 0

    def read(self, size):
        data = self._file.read(size)
        self.left = max(0, self.left - len(data))
        return data

    def __getattr__(self, name):
        return getattr(self._file, name)


class _Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "PAMI", ""
    protocol_version = "HTTP/1.1"
    timeout = 600

    def log_message(self, *arguments):
        pass

    def _headers(self):
        policy = _HEADERS["Content-Security-Policy"] + self.server.frames
        return {**_HEADERS, "Content-Security-Policy": policy}

    def _send(self, status, body, contentType="application/json", headers=()):
        self.send_response(status)
        for name, value in {**self._headers(), "Content-Type": contentType, "Content-Length": str(len(body)),
                            **dict(headers)}.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, value, status=200):
        self._send(status, json.dumps(value, default=str).encode())

    def _handle(self):
        if not isinstance(self.rfile, _Counted):
            self.rfile = _Counted(self.rfile)
        self.rfile.left = 0
        length = self.headers.get("Content-Length") or "0"
        self._unread = int(length) if length.isascii() and length.isdigit() else 0
        try:
            host = urlsplit("//" + (self.headers.get("Host") or "")).hostname
            suffix = self.server.hostSuffix
            if host not in self.server.hosts and not (host and suffix and host.endswith(suffix)):
                raise _Refused(403, "this address is not allowed")
            address = urlsplit(self.path)
            if self.command == "GET" and address.path in _STATIC:
                name, contentType = _STATIC[address.path]
                self._send(200, (resources.files("PAMI.gui") / "static" / name).read_bytes(), contentType)
                return
            if self.command == "POST" and address.path == "/api/key":
                if not self.server.redeem(self._body().get("key")):
                    raise _Refused(401, "this address has been used or is too old; run the cell of the notebook again")
                self._json({"token": self.server.token})
                return
            if not hmac.compare_digest((self.headers.get("X-PAMI-Token") or "").encode(), self.server.token.encode()):
                raise _Refused(401, "open the address that PAMI.gui printed in the terminal, or run the "
                                    "cell of the notebook again")
            parts = [unquote(part) for part in address.path.strip("/").split("/")]
            query = {name: values[-1] for name, values in parse_qs(address.query).items()}
            result = self._route(parts, query)
            if result is not None:
                self._json(result)
        except _Refused as error:
            self._json(error.body, error.status)
        except KeyError:
            self._json({"error": "not found"}, 404)
        except (ValueError, ChatError) as error:                       # MiningError is a ValueError
            self._json({"error": str(error)}, 400)
        except RecursionError:
            self._json({"error": "the request is nested too deeply"}, 400)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as error:
            self._json({"error": f"{type(error).__name__}: {error}"}, 500)
        finally:
            if self._unread > _MAX_JSON or self.rfile.left:            # a refused upload: read it, or the browser
                self._discard()                                        # reports a broken connection and not the reason
            elif self._unread:                                         # a body that no route needed
                self.rfile.read(self._unread)

    def _discard(self):
        self.close_connection = True
        left = self._unread or self.rfile.left
        while left > 0 and (block := self.rfile.read(min(left, 2 ** 20))):
            left -= len(block)

    do_GET = do_POST = do_PATCH = do_DELETE = _handle

    def _body(self):
        if self._unread > _MAX_JSON:
            raise _Refused(413, "the request is too large")
        data, self._unread = self.rfile.read(self._unread), 0
        value = json.loads(data or b"{}")
        if not isinstance(value, dict):
            raise ValueError("the request must be a JSON object")
        return value

    # ---- routes

    @staticmethod
    def _feedback(body):
        """Whether to ask after a completed run, the page on GitHub for an answer, or the wish not to be asked again."""
        if body.get("never") is True:
            feedback.never()
            return {}
        if "rating" in body:
            return {"address": feedback.address(body["rating"], part="PAMI.gui"), "note": feedback.PUBLIC}
        return {"ask": feedback.due()}

    def _route(self, parts, query):
        if parts[0] != "api" or len(parts) < 2:
            raise KeyError(self.path)
        kind, rest, method = parts[1], parts[2:], self.command
        store = self.server.store
        if kind == "state" and method == "GET":
            return self._state()
        if kind == "terms" and method == "POST":
            acceptTerms(self._body().get("accept") is True)
            return {}
        if kind == "feedback" and not rest and method == "POST":
            return self._feedback(self._body())
        if kind == "algorithms" and method == "GET":
            return _mining.algorithms(query.get("database"))
        if kind == "notes":
            if not rest and method == "POST":
                addNote(self._body().get("text") or "")
            elif len(rest) == 1 and method == "DELETE":
                deleteNote(rest[0])
            elif rest or method != "GET":
                raise KeyError(self.path)
            return notes()
        if kind == "learner" and not rest:
            if method == "PATCH":
                _learner.prefer(**{name: value for name, value in self._body().items()
                                   if name in ("level", "formats", "language", "style")})
            elif method == "DELETE":
                _learner.forget()
            elif method != "GET":
                raise KeyError(self.path)
            return _teaching.readLearner()
        if kind == "found" and not rest:
            if method == "GET":
                return self._find(_device(query))
            if method == "POST":
                return self._use(self._body())
        if kind == "download" and not rest:
            return self._download(method)
        if kind == "package" and len(rest) == 1 and method == "POST":
            self._body()
            if rest[0] == _documents.PDF_PACKAGE:
                if missingPackage(_documents.PDF_PACKAGE):
                    installPackage(_documents.PDF_PACKAGE)
                return {}
            provider = vendors()[0][rest[0]][0]
            if provider._package and missingPackage(provider._package):
                installPackage(provider._package)
            return {}
        if kind == "connections":
            return self._connections(rest, method)
        if kind == "sections":
            return self._sections(rest, method, query)
        if kind == "search" and not rest and method == "GET":
            return _sections.search(store, query.get("text"))
        if kind == "chats":
            if not rest and method == "POST":
                return self._view(store.create(_tools.SYSTEM_PROMPT, _tools.TOOLS, self._body().get("section")))
            if rest:
                return self._chat(store.chat(rest[0]), rest[1:], method, query)
        raise KeyError(self.path)

    def _state(self):
        found, failures = vendors()
        return {"chats": self.server.store.chats(), "sections": _sections.listed(), "connections": self.server.models.listed(), "vendors": [
            {"vendor": name, "displayName": provider.displayName, "description": provider.description,
             "plugin": plugin, "package": provider._package if provider._package and missingPackage(
                 provider._package) else None, "settings": [vars(setting) for setting in provider.settings]}
            for name, (provider, plugin) in found.items()], "failures": failures,
            "terms": TERMS_SUMMARY if termsAccepted() is None else None, "kinds": _mining.KINDS,
            "targets": _prepare.TARGETS, "layouts": _prepare.LAYOUTS,
            "formats": list(_mining.FORMATS), "maxUpload": self.server.maxUpload,
            "teaching": {"topics": {key: {"title": topic["title"], "database": topic["database"],
                                          "algorithms": list(topic["algorithms"])}
                                    for key, topic in _teaching.TOPICS.items()}, "levels": _teaching.LEVELS,
                         "formats": {key: title for key, (title, _) in KINDS.items()}}}

    def _sections(self, rest, method, query):
        """Create, change and delete sections, and add documents to them; the answer lists all sections."""
        if not rest and method == "POST":
            body = self._body()
            section = _sections.create(body.get("name"), body.get("about"))
            return {"section": section.id, "sections": _sections.listed()}
        if not rest:
            raise KeyError(self.path)
        section = _sections.find(rest[0])
        if rest[1:] == [] and method == "PATCH":
            body = self._body()
            _sections.change(section, body.get("name"), body.get("about"))
        elif rest[1:] == [] and method == "DELETE":
            _sections.delete(self.server.store, section, query.get("chats") == "delete")
        elif rest[1:] == ["files"] and method == "POST":
            self._received(lambda size: _knowledge.addUpload(section, query.get("name", ""), self.rfile, size,
                                                             self.server.maxUpload))
        elif rest[1:] == ["knowledge"] and method == "POST":
            self._link(section)
        elif rest[1:2] == ["documents"] and len(rest) == 3 and method == "DELETE":
            _teaching.removeDocument(section, rest[2])
        else:
            raise KeyError(self.path)
        return {"section": section.id, "sections": _sections.listed()}

    def _received(self, keep):
        """Read the file of an upload with ``keep(size)``."""
        size, self._unread = self._unread, 0
        try:
            self.rfile.left = size
            keep(size)
        except _documents.MissingPackage as error:                     # the whole file has been read
            raise _Refused(409, str(error), package=error.package) from None
        except BaseException:
            self.close_connection = True                               # a part of the file may still be on its way
            raise

    def _link(self, chat):
        """Read a link as knowledge for a chat or a section; files come as uploads."""
        source = self._body().get("source")
        if not isinstance(source, str) or not _domain.isAddress(source):
            raise ValueError("the address must begin with http:// or https://")
        try:
            _knowledge.addAddress(chat, source.strip())
        except _documents.MissingPackage as error:
            raise _Refused(409, str(error), package=error.package) from None

    def _find(self, device):
        """The models on this computer and the possible downloads, for the device on which the user wants to run them."""
        found = findModels()
        self.server.found = {model.id: model for model in found.models}
        models = [_onDevice(model, device, found.hardware) for model in found.models]
        return {"gpu": bool(found.hardware.gpus), "machine": machineLines(found.hardware), "programs": [": ".join(item) for item in found.programs],
                "models": [{"id": model.id, "name": model.name, "line": modelLine(model), "how": model.how,
                            "usable": model.usable, "fits": model.fits, "local": model.file is not None,
                            "file": Path(model.file).name if model.file else None,
                            "download": plan(device=model.device).lines() if model.needsProgram else None}
                           for model in models],
                "downloads": [{"model": item.model.name, "quantization": item.quantization, "name": item.name,
                               "file": Path(item.model.quantizations[item.quantization][0][0]).name,
                               "missing": item.missing, "device": item.device, "problem": item.problem,
                               "lines": item.lines()} for item in plans(found.hardware, device)],
                "frontier": FRONTIER, "remoteData": REMOTE_DATA, "otherPrograms": OTHER_PROGRAMS, "plugin": PLUGIN}

    def _use(self, body):
        """Use a found model, which the page names by its id, or a GGUF file, whose path the user has typed."""
        device = _device(body)
        if body.get("file") is not None:
            model = _typedFile(body["file"])
        else:
            model = self.server.found.get(str(body.get("id")))
            if model is None:
                raise ValueError("this model was not found; search again")
        model = _onDevice(model, device, detect())
        if model.needsProgram:
            item = plan(device=model.device)
            if body.get("download") is not True:
                item.check()
                raise _Refused(400, "PAMI needs the program llama.cpp for this model; allow its download first",
                               program=item.lines())
            self.server.download.start(item, model, device)
            return {"download": self.server.download.state}
        return self.server.models.choose(model, device)

    def _download(self, method):
        download = self.server.download
        if method == "POST":
            body = self._body()
            if body.get("confirmed") is not True or not isinstance(body.get("model"), str):
                raise ValueError("a download needs the name of a model and your confirmation")
            device = _device(body)
            download.start(plan(body["model"], body.get("quantization"), device), device=device)
        elif method == "DELETE":
            download.stop()
        elif method != "GET":
            raise KeyError(self.path)
        return {"download": download.state}

    def _connections(self, rest, method):
        models = self.server.models
        if not rest and method == "POST":
            body = self._body()
            return models.add(body.get("vendor"), body.get("label"), body.get("values") or {},
                              body.get("remember") is True)
        if len(rest) == 1 and method == "DELETE":
            models.remove(rest[0])
            return {}
        if rest[1:] == ["models"] and method == "GET":
            return models.models(rest[0])
        if rest[1:] == ["permission"] and method == "POST":
            body = self._body()
            models.allow(rest[0], body.get("allow") is True, body.get("documents") is True)
            return {}
        raise KeyError(self.path)

    @staticmethod
    def _view(chat):
        """What the page shows of a chat: without the instructions, the replies in the form of a vendor, and the
        results of tools."""
        with chat.lock:
            data = chat.data
            messages = []
            for message in data["messages"]:
                item = {"role": message["role"], "time": message.get("time")}
                if message["role"] == "tool":
                    item.update(name=message["name"], error=message["error"])
                else:
                    item.update(text=message.get("shown", message["content"]), check=message.get("check"),
                                changeable="told" in message)
                messages.append(item)
            view = {key: data[key] for key in ("id", "title", "created", "updated", "model", "datasets", "runs")}
            view.update(section=data.get("section"), pinned=bool(data.get("pinned")))
            view.update({kind: _teaching.items(chat, kind) for kind in ("documents", "lessons", "studies", "lookups")},
                        topic=_teaching.topicOfChat(chat), quizzes=[_teaching.publicQuiz(item) for item in _teaching.items(chat, "quizzes")])
            return json.loads(json.dumps(dict(view, messages=messages, answering=chat.answering.locked())))

    def _chat(self, chat, rest, method, query):
        reading = method == "GET" or method == "DELETE" and not rest
        if not reading and rest[-1:] not in (["stop"], ["cancel"]):
            chat.requireFree()                                         # before the file of an upload is written
        if not rest:
            if method == "PATCH":
                self._change(chat, self._body())
            elif method == "DELETE":
                self.server.store.delete(chat)
                return {}
            elif method != "GET":
                raise KeyError(self.path)
            elif not chat.answering.locked():
                _sections.sync(chat)
            return self._view(chat)
        if rest == ["rewind"] and method == "POST":
            if chat.answering.locked():
                raise _Refused(409, "the model is still answering")
            text = rewind(chat, self._body().get("message"))
            return {"text": text, "chat": self._view(chat)}
        if rest == ["messages"] and method == "POST":
            return self._answer(chat, self._body())
        if rest == ["stop"] and method == "POST":
            chat.requestStop()
            return {}
        if rest == ["example"] and method == "POST":
            _mining.exampleDataset(chat)
            return self._view(chat)
        if rest == ["files"] and method == "POST":
            return self._upload(chat, query)
        if rest == ["knowledge"] and method == "POST":
            self._link(chat)
            return self._view(chat)
        if rest[0] == "lookups" and len(rest) == 3 and method == "POST":
            lookup, body = _knowledge.findLookup(chat, rest[1]), self._body()
            if rest[2] == "start":
                terms = body.get("terms")
                _knowledge.startLookup(chat, lookup, terms if isinstance(terms, dict) else None)
            elif rest[2] == "decline":
                _knowledge.declineLookup(chat, lookup)
            else:
                raise KeyError(self.path)
            return self._view(chat)
        if rest[0] == "datasets":
            return self._datasets(chat, rest[1:], method, query)
        if rest[0] == "studies" and len(rest) == 3:
            return self._studies(chat, _studies.find(chat, rest[1]), rest[2], method, query)
        if rest[0] in ("documents", "lessons", "quizzes"):
            return self._teaching(chat, rest[0], rest[1:], method, query)
        if rest[0] == "runs":
            return self._runs(chat, rest[1:], method, query)
        raise KeyError(self.path)

    @staticmethod
    def _change(chat, body):
        with chat.lock:
            if isinstance(body.get("title"), str) and body["title"].strip():
                chat.data["title"] = body["title"].strip()[:120]
            choice = body.get("model")
            if isinstance(choice, dict) and all(isinstance(choice.get(k), str) for k in ("connection", "model")):
                chat.data["model"] = {"connection": choice["connection"], "model": choice["model"]}
            if isinstance(body.get("pinned"), bool):
                chat.data["pinned"] = body["pinned"]
            chat.save(touch=False)
        if "section" in body:
            _sections.move(chat, body["section"])

    def _upload(self, chat, query):
        """A file that is either a dataset or a document; ``as`` says which, if the user has."""
        wanted = {"document": True, "knowledge": True, "dataset": False}.get(query.get("as"))
        self._received(lambda size: _teaching.addFile(chat, query.get("name", ""), self.rfile, size,
                                                      self.server.maxUpload, wanted))
        return self._view(chat)

    def _teaching(self, chat, kind, rest, method, query):
        if method == "GET" and rest[1:] == ["export"] and kind != "documents":
            name, data, contentType = _teaching.export(chat, rest[0], query.get("format", "docx"),
                                                       query.get("solutions") == "true")
            self._send(200, data, contentType, [("Content-Disposition",
                                                 f"attachment; filename*=UTF-8''{quote(name)}")])
            return None
        if chat.answering.locked():
            raise _Refused(409, "the model is still answering")
        if kind == "documents" and method == "DELETE" and len(rest) == 1:
            _teaching.removeDocument(chat, rest[0])
        elif kind == "lessons" and method == "POST" and not rest:
            body = self._body()
            _teaching.startLesson(chat, body.get("topic"), body.get("level"), body.get("dataset"), body.get("algorithm"))
        elif kind == "lessons" and method == "PATCH" and len(rest) == 1:
            _teaching.moveLesson(chat, rest[0], self._body().get("step"))
        elif kind == "quizzes" and method == "POST" and not rest:
            body = self._body()
            _teaching.startQuiz(chat, body.get("topic"), body.get("questions", 5), body.get("formats"), body.get("level"))
        elif kind == "quizzes" and method == "POST" and rest[1:] == ["answers"]:
            answers = self._body().get("answers")
            if not isinstance(answers, list):
                raise ValueError("the answers must be a list")
            _teaching.submit(chat, rest[0], answers)
        elif kind == "quizzes" and method == "PATCH" and len(rest) == 1:
            body = self._body()
            if body.get("reveal") is True:
                _teaching.reveal(chat, rest[0])
            else:
                _teaching.judge(chat, rest[0], body.get("question"), body.get("points"))
        else:
            raise KeyError(self.path)
        return self._view(chat)

    def _studies(self, chat, study, action, method, query):
        if action == "export" and method == "GET":
            name, data, contentType = _studies.export(chat, study["id"], query.get("format", "docx"))
            self._send(200, data, contentType, [("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")])
            return None
        if method != "POST" or action not in ("start", "cancel"):
            raise KeyError(self.path)
        self._body()
        (_studies.start if action == "start" else _studies.stop)(chat, study)
        return self._view(chat)

    def _datasets(self, chat, rest, method, query):
        if not rest and method == "POST":
            size, self._unread = self._unread, 0
            try:
                self.rfile.left = size
                _mining.addDataset(chat, query.get("name", ""), self.rfile, size, self.server.maxUpload)
            except BaseException:
                self.close_connection = True                           # a part of the file may still be on its way
                raise
            return self._view(chat)
        dataset = chat.find("datasets", rest[0]) if len(rest) in (1, 2) else None
        if dataset is None or rest[1:] not in ([], ["preparation"]):
            raise KeyError(self.path)
        if rest[1:]:
            if method == "POST":
                body = self._body()
                _mining.prepareDataset(chat, dataset, body.get("target"), body.get("options"))
            elif method == "PATCH":
                body = self._body()
                _mining.answerStep(chat, dataset, body.get("step"), body.get("approve"))
            elif method == "DELETE":
                _mining.cancelPreparation(chat, dataset)
            else:
                raise KeyError(self.path)
            return self._view(chat)
        if method == "GET":
            return {"lines": _mining.preview(chat, dataset)}
        if method == "PATCH":
            body = self._body()
            _mining.changeDataset(chat, dataset, body.get("kind"), body.get("sep"))
        elif method == "DELETE":
            _mining.removeDataset(chat, dataset)
        else:
            raise KeyError(self.path)
        return self._view(chat)

    def _runs(self, chat, rest, method, query):
        if not rest and method == "POST":
            body = self._body()
            _mining.propose(chat, body.get("dataset"), body.get("algorithm"), body.get("parameters"))
            return self._view(chat)
        run = chat.find("runs", rest[0]) if len(rest) == 2 else None
        if run is None:
            raise KeyError(self.path)
        if rest[1] == "start" and method == "POST":
            body = self._body()
            _mining.start(chat, run, body.get("parameters"), body.get("seconds"), body.get("memoryMB"))
            return self._view(chat)
        if rest[1] == "cancel" and method == "POST":
            chat.requestStop(run["id"])
            return {}
        if rest[1] == "significance" and method == "POST":
            _mining.significance(chat, run, self._body().get("alpha", 0.05))
            return self._view(chat)
        if rest[1] == "record" and method == "GET":
            name, data = _record.bundle(chat, run)
            self._send(200, data, "application/zip", [("Content-Disposition", f"attachment; filename={quote(name)}")])
            return None
        if rest[1] == "why" and method == "GET":
            items = _terminal.itemsIn(query["items"]) if query.get("items") else None
            return {"text": _studies.explanationText(_studies.explain(
                chat, run["id"], None if items else int(query.get("number") or 0), True, items))}
        if rest[1] == "items" and method == "GET":
            held, texts = _mining.searchable(chat, run), _knowledge.meanings(chat, run)
            return {"items": [[item, (texts.get(item) or [""])[0]] for item in held.vocabulary[:5000]]}
        if rest[1] == "lookup" and method == "POST":
            _knowledge.proposeLookup(chat, run["id"], None, self._body().get("language") or "en")
            return self._view(chat)
        if rest[1] == "compare" and method == "GET":
            return {"text": _studies.comparisonText(_studies.compare(chat, run["id"], query.get("other")))}
        if rest[1] in ("patterns", "export") and method == "GET":
            numbers = [int(number) for number in query.get("numbers", "").split(",") if number]
            notes = []
            names, rows = _mining.patterns(chat, run, query.get("search", ""), int(query.get("minLength") or 1),
                                           query.get("sort") or None, query.get("descending") != "false", numbers,
                                           query.get("significant") == "true", notes)
            if rest[1] == "patterns":
                offset = max(0, int(query.get("offset") or 0))
                held, texts, page = _mining.searchable(chat, run), _knowledge.meanings(chat, run), rows[offset:offset + 50]
                shown = {item for number, _, _ in page for item in held.sets[number - 1]} if texts else ()
                return {"measures": names, "matching": len(rows), "offset": offset, "rows": page,
                        "notes": _search.describe(notes, texts), "single": held.form == "items",
                        "meanings": {item: ", ".join(texts[item]) for item in shown if texts.get(item)}}
            form = query.get("format", "csv")
            data = _mining.export(names, rows, form)
            name = quote(f"{run['name']}_{run['id']}.{form}")
            self._send(200, data, _mining.FORMATS[form],
                       [("Content-Disposition", f"attachment; filename={name}")])
            return None
        raise KeyError(self.path)

    def _answer(self, chat, body):
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("the message is empty")
        if not chat.answering.acquire(blocking=False):
            raise _Refused(409, "the model is still answering")
        try:
            try:
                events = answer(chat, self.server.models, text.strip())
            except PermissionNeeded as needed:
                raise _Refused(403, "permission needed", permission=needed.address,
                               documents=needed.documents) from None
            self.send_response(200)
            for name, value in {**self._headers(), "Content-Type": "application/x-ndjson", "Connection": "close"}.items():
                self.send_header(name, value)
            self.end_headers()
            self.close_connection = True
            connected = True
            for event in events:
                if connected:
                    try:
                        self.wfile.write(json.dumps(event).encode() + b"\n")
                        self.wfile.flush()
                    except OSError:                                    # the page was closed: finish and keep the answer
                        connected = False
        finally:
            chat.answering.release()
        return None


def _openBrowser(url):
    """Open the page through a file that only the user can read, since the arguments of a program, and thus the token,
    are visible to the other users of the computer."""
    handle, name = tempfile.mkstemp(prefix="pami-", suffix=".html")
    with os.fdopen(handle, "w") as file:
        file.write(f'<!DOCTYPE html><meta charset="utf-8"><title>PAMI</title>'
                   f'<meta http-equiv="refresh" content="0;url={url}"><a href="{url}">Open PAMI</a>')
    webbrowser.open(Path(name).as_uri())
    return name


def launch(port=0, browser=True, maxUploadMB=2048):
    """Serve the interface until Ctrl-C is pressed.

    Parameters
    ----------
    port : int
        Port on this computer; 0 takes a free one.
    browser : bool
        Whether to open the page in the browser.
    maxUploadMB : int
        Largest file that can be added, in MB.
    """
    server = Server(port, maxUploadMB)
    page = None
    print(f"PAMI.gui runs at\n\n    {server.url}\n\nKeep this address to yourself: it gives access to your chats. "
          "Ctrl-C ends the program.", flush=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # end as with Ctrl-C, and stop the runs; only the main thread of a program can set this
    before = signal.signal(signal.SIGTERM, signal.default_int_handler) \
        if threading.current_thread() is threading.main_thread() else None
    try:
        if browser:
            page = _openBrowser(server.url)
        while thread.is_alive():
            thread.join(1)
    except KeyboardInterrupt:
        print("\nPAMI.gui has ended.")
    finally:
        server.shutdown()
        server.server_close()
        if before is not None:
            signal.signal(signal.SIGTERM, before)
        if page:
            Path(page).unlink(missing_ok=True)
