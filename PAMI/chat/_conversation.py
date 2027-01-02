"""One turn of a chat: the message of the user, the calls of tools by the language model, and its answer."""

import copy
import json
import queue
import threading

from PAMI.agent._terms import allowRemote, remoteAllowed, withdrawRemote
from PAMI.chat import _intent, _knowledge, _mining, _request, _sections, _studies, _teaching, _tools
from PAMI.chat._providers import ChatError, vendors
from PAMI.chat._store import newId, notes as remembered, now

_ROUNDS = 12
_TITLE = 48


class PermissionNeeded(RuntimeError):
    """The model is remote and the user has not allowed sending the conversation, or the text of ``documents``, to it."""

    def __init__(self, address, documents=()):
        super().__init__(address)
        self.address = address
        self.documents = list(documents)


class Models:
    """The configured connections and the providers that serve them."""

    def __init__(self, store):
        self._store = store
        self._open, self._lock = {}, threading.RLock()

    def add(self, vendor, label, values, remember):
        """Check and store a connection; a key that is not to be remembered stays in memory."""
        found, _ = vendors()
        if not isinstance(vendor, str) or vendor not in found:
            raise ChatError(f"There is no vendor {vendor!r}.")
        provider = found[vendor][0]
        known = {setting.name: setting for setting in provider.settings}
        if not isinstance(values, dict) or not all(isinstance(value, (str, bool, type(None)))
                                                   for value in values.values()):
            raise ChatError("The settings of a connection must be texts.")
        values = {name: value for name, value in values.items() if name in known and value not in (None, "")}
        for setting in provider.settings:
            if setting.required and not values.get(setting.name):
                raise ChatError(f"{setting.label} is missing.")
        secrets = {name: value for name, value in values.items() if known[name].kind == "secret"}
        opened = provider(values)                                      # raises ChatError for invalid values
        name = getattr(opened, "name", None) or provider.displayName
        connection = {"id": newId(), "vendor": vendor, "label": str(label or name)[:80],
                      "values": {key: value for key, value in values.items() if key not in secrets}}
        self._store.saveConnection(connection, secrets, remember)
        self._open[connection["id"]] = opened
        return connection

    def choose(self, found, device="auto"):
        """Use a model that :func:`PAMI.assistant.findModels` found, and return what a chat stores of it. A connection
        with the same values is used again. ``device`` is where PAMI runs a file."""
        if not found.usable:
            raise ChatError(f"{found.name} cannot be used yet: {found.how}.")
        if found.file is not None:
            return self.useFile(found.file, found.name, device)
        values = {"service": "other", "url": found.url + "/v1"}
        if found.remote:                                               # named, so that the permission is asked for
            values["model"] = found.name
        connection = self._reuse("openai", found.name if found.remote else found.program, values)
        return {"connection": connection["id"], "model": found.name}

    def useFile(self, path, label, device="auto"):
        """Use a GGUF file on this computer, and return what a chat stores of it."""
        values = {"file": str(path)} if device == "auto" else {"file": str(path), "device": device}
        connection = self._reuse("local", label, values)
        return {"connection": connection["id"], "model": self.models(connection["id"])[0]["id"]}

    def _reuse(self, vendor, label, values):
        """The connection with these values, which is added if there is none."""
        connection = next((item for item in self._store.connections().values()
                           if item["vendor"] == vendor and item["values"] == values), None)
        return connection or self.add(vendor, label, values, False)

    def remove(self, name):
        try:
            withdrawRemote(self.permission(name))
            withdrawRemote(self.permission(name, documents=True))
        except ChatError:
            pass                                                       # its plugin is gone, or its values are invalid
        self._store.deleteConnection(name)
        provider = self._open.pop(name, None)
        if provider is not None:
            provider.close()

    def provider(self, name):
        with self._lock:                                               # one provider, and one local server, for all pages
            if name not in self._open:
                connection = self._store.connections().get(name)
                if connection is None:
                    raise ChatError("Choose a language model first.")
                found, _ = vendors()
                if connection["vendor"] not in found:
                    raise ChatError(f"The plugin of {connection['label']} is not installed any more.")
                self._open[name] = found[connection["vendor"]][0]({**connection["values"], **self._store.secrets(name)})
            return self._open[name]

    def models(self, name):
        """The models of a connection. Without the permission of the user, a remote service is asked only once, when
        the connection is new; later the list that it gave then is shown."""
        connection = self._store.connections().get(name) or {}
        if "models" in connection and not self.allowed(name):
            return connection["models"]
        found = self.provider(name).models()
        if connection and connection.get("models") != found:
            self._store.updateConnection(name, models=found)
        return found

    def permission(self, name, documents=False):
        """The name under which the permission is recorded: a change of the address needs a new one. It differs from
        the permission of PAMI.agent, which sends less, and the text of documents has a permission of its own."""
        provider = self.provider(name)
        return f"PAMI.chat{' documents' if documents else ''} {provider.vendor} {provider.address}"

    def allowed(self, name, documents=False):
        return not self.provider(name).remote or remoteAllowed(self.permission(name)) and (
            not documents or remoteAllowed(self.permission(name, True)))

    def allow(self, name, allow=True, documents=False):
        """Allow the conversation, and with ``documents`` also passages of the user's documents, or withdraw both."""
        (allowRemote if allow else withdrawRemote)(self.permission(name))
        if documents or not allow:
            (allowRemote if allow else withdrawRemote)(self.permission(name, True))

    def listed(self):
        """The connections for the interface, without any secret."""
        result = []
        for connection in self._store.connections().values():
            item = {key: value for key, value in connection.items() if key != "models"}
            try:
                provider = self.provider(connection["id"])
                item.update(remote=provider.remote, address=provider.address, allowed=self.allowed(connection["id"]))
            except ChatError as error:
                item["error"] = str(error)
            except Exception as error:                                 # whatever the code of a plugin raises
                item["error"] = f"{type(error).__name__}: {error}"
            result.append(item)
        return result

    def close(self):
        for provider in self._open.values():
            provider.close()
        self._open.clear()


def _fit(messages, limit):
    """The latest whole turns that fit into ``limit`` characters, and whether older ones were left out."""
    starts = [index for index, message in enumerate(messages) if message["role"] == "user"]
    sizes = [len(str(message.get("content"))) + len(str(message.get("toolCalls") or "")) for message in messages]
    for start in starts:
        if sum(sizes[start:]) <= limit or start == starts[-1]:
            return messages[start:], start > starts[0]
    return messages, False


def answer(chat, models, text):
    """Answer a message of the user and yield the events that the interface shows.

    The events are those of :meth:`ChatProvider.stream`, and ``tool`` (a tool is called), ``run`` (a run was
    proposed), ``preparation`` (the preparation of a dataset was proposed), ``study`` (a study was
    proposed), ``lesson`` and ``quiz`` (one was opened), ``check`` (the numbers of the answer were compared with PAMI's
    output) and ``error``. If the model fails, the turn is taken back, so that the user can send
    the message again.

    Raises
    ------
    PermissionNeeded
        Before anything is sent, if the user has not allowed the remote model.
    ChatError
        If no model is chosen.
    """
    choice = chat.data["model"] or {}
    provider = models.provider(choice.get("connection"))
    _sections.sync(chat)
    documents = _teaching.documentNames(chat)
    if not models.allowed(choice["connection"], bool(documents)):
        raise PermissionNeeded(provider.address, documents)
    chat.requireFree()
    return _answer(chat, provider, choice["model"], text, lambda: models.allowed(choice["connection"], bool(documents)))


def _streamed(chat, stream):
    """The events of ``stream(cancelled)``, read in a thread, so that Stop works while the service is silent. A thread
    that is left behind ends with the next event or when the connection times out."""
    events, left = queue.Queue(), threading.Event()

    def read():
        try:
            for event in stream(lambda: left.is_set() or chat.stopped()):
                events.put((event, None))
            events.put((None, None))
        except BaseException as error:                                 # it is raised in the thread of the chat
            events.put((None, error))

    threading.Thread(target=read, daemon=True).start()
    try:
        while True:
            try:
                event, error = events.get(timeout=0.2)
            except queue.Empty:
                if chat.stopped():
                    return
                continue
            if error is not None:
                raise error
            if event is None:
                return
            yield event
    finally:
        left.set()


def _answer(chat, provider, model, text, allowed):
    chat.beginAnswer()
    try:
        yield from _turn(chat, provider, model, text, allowed)
    finally:
        chat.endAnswer()


def _turn(chat, provider, model, text, allowed):
    messages = chat.data["messages"]
    with chat.lock:
        start, notes = len(messages), chat.data["notes"]
        kept = [] if messages else ["The user asked to remember in earlier chats: " + note["text"]
                                    for note in remembered()]
        chat.data["notes"] = []
        content = "".join(f"[PAMI note: {note}]\n" for note in kept + notes) + (
            "\n" if kept or notes else "") + text
        messages.append({"role": "user", "content": content, "shown": text, "told": kept + notes, "time": now(),
                         "statedBefore": copy.deepcopy(chat.data.get("stated"))})
        if chat.data["title"] == "New chat":
            line = " ".join(text.split())
            chat.data["title"] = line[:_TITLE] + ("..." if len(line) > _TITLE else "")
        chat.save()
    written, silent = [], False
    try:
        _addMeanings(chat, text, start)
        intent = yield from _understood(chat, provider, model, text, start, allowed)
        for round_ in range(_ROUNDS + 1):
            written, reply = [], None
            sent, shortened = _fit(messages, provider.contextCharacters)
            if silent and sent:                                        # some models say nothing after the result of a tool
                more = "[PAMI note: your last reply was empty. Call the next tool, or answer the user now.]"
                sent = [*sent, {"role": "user", "content": more}] if sent[-1]["role"] == "tool" else [
                    *sent[:-1], dict(sent[-1], content=f"{sent[-1]['content']}\n\n{more}")]
            if shortened and round_ == 0:
                yield {"type": "notice", "text": "The chat is long: its oldest messages are not sent to the model."}
            # the tools are always listed, since a conversation with calls of tools is invalid without them
            if not allowed():
                raise ChatError("The permission to send this chat to the model was withdrawn.")
            for event in _streamed(chat, lambda cancelled, sent=sent: provider.stream(
                    model, chat.data["system"], sent, chat.data["tools"], cancelled)):
                if event["type"] == "done":
                    reply = event["message"]
                else:
                    written = [] if event["type"] == "restart" else written + [event.get("text", "")] \
                        if event["type"] == "text" else written
                    yield event
            if chat.stopped():
                break
            if reply is None:
                raise ChatError("The model gave no answer.")
            calls = reply.get("toolCalls") or []
            if not calls and not reply["content"].strip():
                if not silent and round_ < _ROUNDS:
                    silent = True
                    continue
                raise ChatError("The model gave an empty answer; send the message again or choose another model.")
            silent = False
            with chat.lock:
                messages.append(dict(reply, time=now(), model=model))
                written = []
                if not calls:
                    chat.save()
            if not calls:
                yield from _revised(chat, provider, model, text, intent, allowed)
                yield from _checked(chat, start)
                yield {"type": "end"}
                return
            for call in calls:
                yield {"type": "tool", "name": call["name"]}
                before = len(chat.data["runs"])
                if chat.stopped():
                    result, failed = '{"error": "stopped by the user"}', True
                elif round_ == _ROUNDS:
                    result, failed = '{"error": "too many calls of tools"}', True
                else:
                    result, failed = _tools.call(chat, call["name"], call["arguments"])
                with chat.lock:
                    messages.append({"role": "tool", "id": call["id"], "name": call["name"], "content": result,
                                     "error": failed})
                    proposed = chat.data["runs"][before:] if call["name"] == "propose_run" and not failed else []
                    if proposed:                                       # where the interface shows the card
                        messages[-1]["run"] = proposed[0]["id"]
                    chat.save()
                if proposed:
                    yield {"type": "run", "run": proposed[0]["id"]}
                elif call["name"] == "propose_preparation" and not failed:
                    yield {"type": "preparation", "dataset": json.loads(result)["dataset"]}
                elif call["name"] == "propose_lookup" and not failed:
                    yield {"type": "lookup", "lookup": json.loads(result)["lookup"]}
                elif call["name"] in ("propose_study", "teach", "make_quiz", "write_quiz") and not failed:
                    kind = {"propose_study": "study", "teach": "lesson"}.get(call["name"], "quiz")
                    yield {"type": kind, kind: json.loads(result)[kind]}
            if chat.stopped():
                break
        else:
            raise ChatError("The model called too many tools without an answer; ask a more specific question.")
        with chat.lock:                                                # stopped by the user: keep what was written
            messages.append({"role": "assistant", "content": ("".join(written) + "\n\n(stopped)").strip(),
                             "toolCalls": [], "time": now(), "model": model})
            chat.save()
        yield {"type": "end"}
    except (GeneratorExit, KeyboardInterrupt):                         # Ctrl-C in the terminal
        _takeBack(chat, start, notes)
        raise
    except Exception as error:
        _takeBack(chat, start, notes)
        message = str(error) if isinstance(error, ChatError) else f"{type(error).__name__}: {error}"
        yield {"type": "error", "text": message[:600]}


def _addMeanings(chat, text, start):
    """Put what the user's files say about the items of a message before it, so that no answer depends on whether the
    model looks them up. The answer does not depend on this note."""
    try:
        note = _knowledge.mentioned(chat, text)
    except Exception:                                                  # noqa: BLE001
        return
    if note:
        with chat.lock:
            message = chat.data["messages"][start]
            message["content"] = f"[PAMI note: {note}]\n" + ("" if message["content"].startswith("[PAMI note") else "\n") + message["content"]
            chat.save()


def _asker(chat, provider, model, allowed):
    """A function that sends one prompt without tools, outside the conversation, and returns the reply."""
    def ask(prompt, messages=None):
        if not allowed():
            raise ChatError("The permission to send this chat to the model was withdrawn.")
        sent = messages or [{"role": "user", "content": prompt}]
        text = ""
        for event in _streamed(chat, lambda cancelled: provider.stream(
                model, chat.data["system"] if messages else "You read and check texts carefully.", sent,
                chat.data["tools"] if messages else [], cancelled)):
            if event["type"] == "text" and not messages:
                text += event.get("text", "")
                if len(text) > _intent.LONGEST:
                    return ""
            elif event["type"] == "restart":
                text = ""
            elif event["type"] == "done":
                text = "" if event["message"].get("toolCalls") else event["message"]["content"]
        return text
    return ask


def _understood(chat, provider, model, text, start, allowed):
    """Read what the message asks for and look the facts up (:mod:`PAMI.chat._intent`); both go to the model with the message."""
    if not _intent.ENABLED or not text.strip():
        return None
    messages = chat.data["messages"]
    earlier = "\n".join(f"{message['role']}: {str(message.get('shown') or message['content'])[:300]}"
                        for message in messages[max(0, start - 6):start] if message["role"] != "tool" and message.get("content"))
    yield {"type": "status", "text": "Reading the message"}
    try:
        reading = _intent.read(_asker(chat, provider, model, allowed), text,
                               [f"{item['id']} ({item['name']})" for item in chat.data["datasets"]], earlier,
                               _teaching.documentNames(chat), [f"{run['id']} ({run['name']} on {run['dataset']})"
                                                               for run in chat.data["runs"] if run["status"] == "ok"][-5:])
        if reading is None or chat.stopped():
            return None
        if reading["kind"] == "data" and chat.data["datasets"]:
            stated = _request.merged(chat.data.get("stated"), _request.read(_asker(chat, provider, model, allowed), text))
            with chat.lock:
                chat.data["stated"] = stated
        facts, work = "", any(chat.data.get(kind) for kind in ("datasets", "documents", "runs"))
        if reading["kind"] in _intent._HOW or reading["kind"] == "data" and not work:
            facts = _intent.lookup(reading, text) if reading["kind"] != "data" else ""
            with chat.lock:
                messages[start]["note"] = _intent.note(reading, facts, work)
                messages[start]["content"] = messages[start]["note"] + messages[start]["content"]
        with chat.lock:
            messages[start]["intent"] = {key: reading[key] for key in ("kind", "parts")}
            chat.save()
        return dict(reading, facts=facts)
    except Exception:                                                  # noqa: BLE001 - the answer does not depend on it
        return None


def _revised(chat, provider, model, text, intent, allowed):
    """Compare the answer with what the message asks for, and let the model correct it once."""
    if not intent or intent["kind"] not in _intent._HOW or chat.stopped():
        return
    messages, ask = chat.data["messages"], _asker(chat, provider, model, allowed)
    yield {"type": "status", "text": "Checking the answer"}
    try:
        faults = _intent.problems(ask, intent, text, intent["facts"], messages[-1]["content"])
        if not faults or chat.stopped():
            return
        sent, _ = _fit(messages, provider.contextCharacters)
        better = ask(None, [*sent, {"role": "user", "content": _intent.request(faults)}]).strip()
    except Exception:                                                  # noqa: BLE001 - the first answer stands
        return
    if not better or chat.stopped() or sum(map(len, (
            _intent.wrongNames(better), _intent.codeFaults(better)))) > sum(map(len, (
                _intent.wrongNames(messages[-1]["content"]), _intent.codeFaults(messages[-1]["content"])))):
        return
    with chat.lock:
        messages[-1].update(content=better, faults=faults)
        messages[-1].pop("native", None)                               # it belongs to the first answer
        chat.save()
    yield {"type": "restart"}
    yield {"type": "text", "text": better}


def _checked(chat, start):
    """Compare the numbers of the answer with the output of PAMI; the model learns of a wrong one in its next turn."""
    try:
        outcome = _mining.checkAnswer(chat, start)
    except Exception as error:                                         # the answer stands, only its check failed
        outcome = {"status": "notChecked", "text": f"The numbers were not checked: {type(error).__name__}: {error}"}
    if outcome:
        with chat.lock:
            chat.data["messages"][-1]["check"] = outcome
            if outcome["status"] == "unsupported":
                chat.data["notes"].append("A check of your last answer found: " + outcome["text"] + ". Correct them.")
            chat.save()
        yield {"type": "check", **outcome}


def rewind(chat, position):
    """Take back a message of the user and everything after it, so that it can be sent again or changed.

    Runs that have been started, datasets and documents stay. Returns the text of the message.

    Raises
    ------
    ValueError
        If there is no message of the user at this position, or if an earlier version of PAMI has written the chat.
    """
    with chat.lock:
        messages = chat.data["messages"]
        if type(position) is not int or not 0 <= position < len(messages) or messages[position]["role"] != "user":
            raise ValueError("there is no message of yours at this place")
        later = [message for message in messages[position:] if message["role"] == "user"]
        if any("told" not in message for message in later):
            raise ValueError("this message was sent with an earlier version of PAMI and cannot be changed; copy it instead")
        text = later[0]["shown"]
        if "statedBefore" not in later[0]:                             # from an earlier version
            chat.data.pop("stated", None)                              # the conditions are read again with the new text
        learnt = {kind: list(chat.data.get(kind) or ()) for kind in ("lessons", "quizzes")}
        _takeBack(chat, position, [note for message in later for note in message["told"]])
        chat.data.update(learnt)                                       # the answers of the user in a quiz are not lost
        for kind in ("runs", "studies", "lessons", "quizzes", "lookups", "documents"):
            for item in chat.data.get(kind) or ():
                item["position"] = min(item.get("position", 0), position)
        chat.save()
    return text


def _takeBack(chat, start, notes):
    """Remove an unfinished turn, with the runs that it proposed and the user has not started."""
    with chat.lock:
        messages = chat.data["messages"]
        runs = [message["run"] for message in messages[start:] if message.get("run")]
        if start < len(messages) and "statedBefore" in messages[start]:    # what the user had said before this turn
            stated = messages[start]["statedBefore"]
            chat.data.pop("stated", None)
            if stated is not None:
                chat.data["stated"] = stated
        del messages[start:]
        chat.data["notes"] = notes + chat.data["notes"]
        for run in runs:
            chat.data["runs"] = [item for item in chat.data["runs"] if item["id"] != run
                                 or item["status"] != "proposed"]
        _teaching.takeBack(chat, start)
        _studies.takeBack(chat, start)
        _knowledge.forget(chat, start)
        chat.save()
