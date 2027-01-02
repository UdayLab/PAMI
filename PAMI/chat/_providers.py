"""The language models of PAMI.chat: one interface, three built-in vendors and plugins.

A *vendor* is a class derived from :class:`ChatProvider`; a *connection* is one configuration of it, such as an API key
or the address of a server, and offers one or more models. The built-in vendors are

- ``local``: the open-weight model of PAMI.assistant, which runs on this machine;
- ``anthropic``: Claude, through the official ``anthropic`` package;
- ``openai``: every service with the OpenAI chat API, such as OpenAI, Google Gemini, Mistral, DeepSeek, Groq,
  OpenRouter, Ollama, LM Studio, vLLM and llama-server.

Another package adds a vendor as an extension adds a language model to an editor: it declares an entry point in the
group ``pami.chat_providers`` that names a subclass of :class:`ChatProvider`, and the vendor appears in the interface
once the package is installed. A script may call :func:`registerProvider` before it starts the chat instead.

The conversation has one neutral form for all vendors, a list of messages::

    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "toolCalls": [{"id", "name", "arguments"}], "native": {...}}
    {"role": "tool", "id": str, "name": str, "content": str, "error": bool}

``native`` is optional: a vendor stores there the reply in its own form when it needs that form again.
"""

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from PAMI.assistant._discover import ggufParts, isCloudModel
from PAMI.assistant._server import LlamaServer, isRemote

ENTRY_POINTS = "pami.chat_providers"


class ChatError(RuntimeError):
    """The language model gave no answer; the message tells the user why and, where possible, what to do."""


@dataclass(frozen=True)
class Setting:
    """One field of the form in which the user configures a vendor.

    Attributes
    ----------
    name : str
        Key of the value in ``ChatProvider.values``.
    label : str
        Label of the field.
    kind : str
        ``'text'``, ``'secret'`` (never sent back to the browser), ``'boolean'`` or ``'choice'``.
    default : object
        Value of a field that the user leaves empty.
    required : bool
        Whether the user must fill it in.
    help : str
        A sentence shown below the field.
    choices : tuple
        The values of a ``'choice'``, each a pair (value, label).
    """

    name: str
    label: str
    kind: str = "text"
    default: object = ""
    required: bool = False
    help: str = ""
    choices: tuple = ()


class ChatProvider:
    """A vendor of language models for the chat. A plugin derives from this class.

    A subclass sets ``vendor``, ``displayName`` and ``settings`` and implements :meth:`models` and :meth:`stream`.

    Parameters
    ----------
    values : dict
        The values of the settings, by the name of the setting.

    Attributes
    ----------
    vendor : str
        Unique short name of the vendor.
    displayName : str
        Name shown to the user.
    description : str
        A sentence shown when the user chooses a vendor.
    settings : tuple of Setting
        The fields of the configuration form.
    contextCharacters : int
        The number of characters of a conversation that is sent at most; older turns are left out beyond it.
    """

    vendor = None
    displayName = None
    description = ""
    settings = ()
    contextCharacters = 400_000
    _package = None                                                    # a Python package that it needs

    def __init__(self, values):
        self.values = {setting.name: setting.default for setting in self.settings}
        self.values.update({name: value for name, value in values.items() if value not in (None, "")})

    @property
    def remote(self):
        """Whether the conversation leaves this machine; the user is then asked for permission first. The default is
        True, so that a plugin that does not say otherwise needs the permission."""
        return True

    @property
    def address(self):
        """Where the conversation is sent, shown in the question for the permission."""
        return self.displayName

    def models(self):
        """The models of this connection.

        Returns
        -------
        list of dict
            ``{'id': str, 'name': str}`` for every model.
        """
        raise NotImplementedError

    def stream(self, model, system, messages, tools, cancelled):
        """Answer the conversation and yield the reply while it is written.

        Parameters
        ----------
        model : str
            The id of the model.
        system : str
            The instructions of PAMI.
        messages : list of dict
            The conversation in the neutral form of this module.
        tools : list of dict
            ``{'name', 'description', 'parameters'}``, the parameters being a JSON Schema.
        cancelled : collections.abc.Callable
            Returns True when the user has stopped the reply; the generator should then return.

        Yields
        ------
        dict
            ``{'type': 'text', 'text': ...}`` for a piece of the answer, ``{'type': 'status', 'text': ...}`` for a
            state such as the loading of a model, ``{'type': 'restart'}`` when the pieces so far are void, and at the
            end ``{'type': 'done', 'message': {...}}`` with the assistant message in the neutral form.

        Raises
        ------
        ChatError
            If the model cannot answer.
        """
        raise NotImplementedError

    def close(self):
        """Release what the connection holds, such as a server process."""


class _NoRedirect(HTTPRedirectHandler):
    """A redirected request would carry the API key and the conversation to a host that the user did not name."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(request, timeout):
    # a server on this machine is never reached through a proxy, which would send the conversation elsewhere
    handlers = [_NoRedirect()] + ([] if isRemote(request.full_url) else [ProxyHandler({})])
    return build_opener(*handlers).open(request, timeout=timeout)


def _publicAddress(url):
    parts = urlsplit(url)                                              # without a user name, a password or a query
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path.rstrip("/"), "", ""))


# (label, address, environment variable of the API key) of well-known services with the OpenAI chat API
SERVICES = {
    "openai": ("OpenAI", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "mistral": ("Mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek": ("DeepSeek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "groq": ("Groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("OpenRouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("Ollama (this computer)", "http://127.0.0.1:11434/v1", None),
    "lmstudio": ("LM Studio (this computer)", "http://127.0.0.1:1234/v1", None),
    "other": ("Another server", "", None),
}


class OpenAIChat(ChatProvider):
    """Every service with the OpenAI chat API, streamed over HTTP."""

    vendor = "openai"
    displayName = "OpenAI-compatible service"
    description = "OpenAI, Gemini, Mistral, DeepSeek, Groq, OpenRouter, Ollama, LM Studio, vLLM or your own server."
    settings = (
        Setting("service", "Service", "choice", "openai", choices=tuple((k, v[0]) for k, v in SERVICES.items())),
        Setting("url", "Address", help="Needed for another server only, for example http://127.0.0.1:8000/v1."),
        Setting("apiKey", "API key", "secret", help="Not needed for a server on this computer."),
        Setting("model", "Model", help="Fill in only if the service does not list its models."),
    )

    def __init__(self, values):
        super().__init__(values)
        label, address, variable = SERVICES.get(self.values["service"], SERVICES["other"])
        url = self.values["url"].strip() or address
        if not url:
            raise ChatError("Enter the address of the server.")
        if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname:
            raise ChatError("The address must begin with http:// or https://.")
        parts = urlsplit(url)
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ChatError("Enter the address without a user name, a password or a query, and the key in its own "
                            "field, where it is kept secret.")
        self.url = url.rstrip("/") + ("" if parts.path.strip("/") else "/v1")
        # the key of the environment is used only for the service it belongs to, never for another address
        fromEnvironment = os.environ.get(variable, "") if variable and url == address else ""
        self.apiKey = self.values["apiKey"] or fromEnvironment
        self.name = label

    @property
    def _cloud(self):
        """Whether Ollama on this computer passes the conversation on to its servers."""
        return not isRemote(self.url) and isCloudModel(self.values["model"].strip())

    @property
    def remote(self):
        return isRemote(self.url) or self._cloud

    @property
    def address(self):
        return _publicAddress(self.url) + (", which passes it on to the servers of Ollama" if self._cloud else "")

    def _request(self, path, payload=None, timeout=600):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.apiKey:
            headers["Authorization"] = f"Bearer {self.apiKey}"
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(self.url + path, data=data, headers=headers, method="GET" if data is None else "POST")
        try:
            return _open(request, timeout)
        except HTTPError as error:
            detail = _detail(error.read().decode(errors="replace"))
            if error.code in (401, 403):
                raise ChatError(f"{self.address} refused the API key ({error.code}). {detail}") from None
            if error.code == 404:
                raise ChatError(f"{self.address} does not know this model or address (404). {detail}") from None
            if error.code == 429:
                raise ChatError(f"{self.address} reports too many requests or no credit (429). {detail}") from None
            if "tool" in detail.lower() and payload and payload.get("tools"):
                raise ChatError("This model cannot call tools, which PAMI needs to read your data and to run "
                                f"algorithms; choose another model. {detail}") from None
            raise ChatError(f"{self.address} answered with the error {error.code}. {detail}") from None
        except (URLError, OSError) as error:
            raise ChatError(f"Cannot reach {self.address}: {getattr(error, 'reason', error)}.") from None

    def models(self):
        named = self.values["model"].strip()
        if named:
            return [{"id": named, "name": named}]
        with self._request("/models", timeout=20) as response:
            try:
                listed = json.load(response).get("data") or []
            except (ValueError, AttributeError):
                raise ChatError(f"{self.address} gave no list of models; enter the name of the model.") from None
        # Ollama lists the models on its servers too; such a model needs a connection that names it, and a permission
        return [{"id": item["id"], "name": item.get("name") or item["id"]} for item in listed
                if item.get("id") and (isRemote(self.url) or not isCloudModel(item["id"]))]

    def _messages(self, model, system, messages):
        result = [{"role": "system", "content": system}]
        for message in messages:
            if message["role"] == "tool":
                result.append({"role": "tool", "tool_call_id": message["id"], "content": message["content"]})
            elif message.get("toolCalls"):
                calls = [{"id": call["id"], "type": "function",
                          "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}
                         for call in message["toolCalls"]]
                reply = {"role": "assistant", "content": message["content"] or None, "tool_calls": calls}
                native = message.get("native") or {}
                if (native.get("vendor"), native.get("address"), native.get("model")) == (
                        self.vendor, self.address, model):
                    # Gemini and DeepSeek reject a call of a tool that comes back without these
                    for call, extra in zip(calls, native["extra"]):
                        call.update({"extra_content": extra} if extra else {})
                    reply.update({"reasoning_content": native["reasoning"]} if native["reasoning"] else {})
                result.append(reply)
            else:
                result.append({"role": message["role"], "content": message["content"]})
        return result

    def stream(self, model, system, messages, tools, cancelled):
        if isCloudModel(model) and not self.remote:
            raise ChatError(f"{model} runs on the servers of Ollama and not on this computer. Choose it under the "
                            "models found, so that PAMI can ask for your permission.")
        payload = {"model": model, "messages": self._messages(model, system, messages), "stream": True}
        if tools:
            payload["tools"] = [{"type": "function", "function": tool} for tool in tools]
        text, reasoning, calls, finished = [], [], {}, None
        with self._request("/chat/completions", payload) as response:
            for event in _events(response, cancelled):
                if event.get("error"):
                    raise ChatError(f"{self.address} stopped with an error. {_detail(json.dumps(event))}")
                for choice in event.get("choices") or []:
                    finished = choice.get("finish_reason") or finished
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if isinstance(content, list):                      # parts, as reasoning models of Mistral send them
                        content = "".join(part.get("text") or "" for part in content if isinstance(part, dict)
                                          and part.get("type") == "text")
                    if content:
                        text.append(content)
                        yield {"type": "text", "text": content}
                    elif delta.get("reasoning_content") or delta.get("reasoning"):
                        reasoning.append(delta.get("reasoning_content") or "")
                        yield {"type": "status", "text": "Thinking"}
                    for position, part in enumerate(delta.get("tool_calls") or []):
                        index = part.get("index", position)
                        while part.get("id") and calls.get(index, part).get("id") not in ("", part["id"]):
                            index += 1                                 # a service that numbers every call 0
                        call = calls.setdefault(index, {"id": "", "name": "", "arguments": "", "extra": None})
                        call["extra"] = part.get("extra_content") or call["extra"]
                        function = part.get("function") or {}
                        call["id"] = part.get("id") or call["id"]
                        call["name"] = function.get("name") or call["name"]
                        call["arguments"] += function.get("arguments") or ""
        if cancelled():
            return
        if finished is None and not text and not calls:
            raise ChatError(f"{self.address} closed the connection without an answer.")
        if finished == "length" and calls:
            raise ChatError("The reply was cut off at the length limit of the model; ask again with a shorter request.")
        # Claude accepts these characters only, should the user continue the chat with it
        toolCalls = [{"id": re.sub(r"[^A-Za-z0-9_-]", "_", call["id"]) or f"call_{uuid.uuid4().hex[:12]}",
                      "name": call["name"], "arguments": _arguments(call)} for _, call in sorted(calls.items())]
        message = {"role": "assistant", "content": _joined(text), "toolCalls": toolCalls}
        if toolCalls:
            message["native"] = {"vendor": self.vendor, "address": self.address, "model": model,
                                 "reasoning": "".join(reasoning),
                                 "extra": [call["extra"] for _, call in sorted(calls.items())]}
        yield {"type": "done", "message": message}


def _joined(pieces):
    """The pieces of a reply as one text; an emoji may have come in two halves."""
    return "".join(pieces).encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _detail(body):
    """The message of an error reply, at most 300 characters."""
    try:
        value = json.loads(body)
        value = value[0] if isinstance(value, list) and value else value
        error = value.get("error", value)
        body = error.get("message", body) if isinstance(error, dict) else str(error)
    except (ValueError, AttributeError):
        pass
    return str(body).strip()[:300]


def _arguments(call):
    """The arguments of a tool call; what is not a JSON object is returned under a key that no tool accepts, so that
    the model is told and can correct it."""
    try:
        value = json.loads(call["arguments"] or "{}")
    except ValueError:
        value = None
    return value if isinstance(value, dict) else {"INVALID_JSON": call["arguments"][:2000]}


def _events(response, cancelled):
    """The JSON objects of a stream of server-sent events."""
    for raw in response:
        if cancelled():
            return
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


class LocalChat(ChatProvider):
    """An open-weight model on this machine, started with llama.cpp when the first question is asked: one that PAMI has
    downloaded, or a GGUF file that the user chose. Neither is downloaded here."""

    vendor = "local"
    displayName = "Local model (on this computer)"
    description = "An open-weight model that runs on this computer. Nothing that you write or upload leaves it."
    settings = (
        Setting("device", "Run on", "choice", "auto", choices=(("auto", "GPU if it fits, otherwise CPU"),
                                                                ("gpu", "GPU"), ("cpu", "CPU"))),
        Setting("file", "Model file", help="A GGUF file on this computer. Leave empty for the models that PAMI has "
                                           "downloaded."),
    )
    contextCharacters = 60_000                                         # of a context of 32,768 tokens
    remote = False
    address = "this computer"

    def __init__(self, values):
        super().__init__(values)
        self._assistant = None
        self._name = None
        self._answering = 0
        self._lock = threading.Lock()

    def _file(self):
        """The GGUF file that the user chose, or None."""
        if not self.values["file"].strip():
            return None
        path = Path(self.values["file"].strip()).expanduser()
        try:
            with open(path, "rb") as file:
                if file.read(4) == b"GGUF":
                    return path
        except OSError as error:
            raise ChatError(f"Cannot read the model file {path}: {error.strerror or error}.") from None
        raise ChatError(f"{path} is not a model in the GGUF format.")

    def device(self):
        """``'cpu'`` or ``'gpu'``, on which the GGUF file of the user runs."""
        from PAMI.assistant import detect
        from PAMI.assistant._hardware import deviceFor
        path, device, hardware = self._file(), self.values["device"], detect()
        if device == "gpu" and not hardware.gpus:
            raise ChatError("PAMI finds no NVIDIA GPU on this computer; run the model on the CPU.")
        try:
            size = sum(part.stat().st_size for part in ggufParts(path)[1])
        except OSError as error:
            raise ChatError(f"A part of the model is missing: {error.filename}.") from None
        return deviceFor(size, hardware) if device == "auto" else device

    def models(self):
        from PAMI.assistant import MODELS
        from PAMI.assistant._install import downloaded
        path = self._file()
        if path is not None:
            name, _ = ggufParts(path)
            return [{"id": name, "name": name}]
        # a connection of an earlier version may allow the download
        found = [name for name in MODELS if self.values.get("download") or downloaded(MODELS[name])]
        if not found:
            raise ChatError("PAMI has downloaded no model yet. The list of language models shows those that are on this "
                            "computer and free ones to download; choose one there, or name a GGUF file.")
        return [{"id": name, "name": name} for name in found]

    def _start(self, model):
        """An assistant whose server runs the model."""
        from PAMI.assistant import MODELS, Assistant
        from PAMI.assistant._download import llamaServer
        from PAMI.assistant._install import downloaded
        path, device = self._file(), self.values["device"]
        if path is not None:
            device = self.device()
            server = LlamaServer(llamaServer(device, download=False), path, device=device, contextSize=32768)
            return Assistant(server=server)
        download = bool(self.values.get("download"))
        assistant = Assistant(model=model, device=device, contextSize=32768, download=download)
        present = downloaded(MODELS[model])
        if not download and present and assistant.quantization not in present:
            assistant.quantization = present[0]                        # the smallest one that is there
        assistant._connect()
        return assistant

    def _connect(self, model):
        with self._lock:
            if self._assistant is None or self._name != model:
                if self._answering:
                    raise ChatError(f"The model {self._name} is answering in another chat; ask again after it.")
                self.close()
                try:
                    self._assistant = self._start(model)
                except FileNotFoundError as error:
                    raise ChatError("The model or the program llama.cpp is not on this computer yet; "
                                    f"python -m PAMI.assistant.setup downloads them if you allow it. ({error})"
                                    ) from None
                except (ValueError, OSError, RuntimeError) as error:
                    self.close()
                    raise ChatError(f"The local model did not start: {error}") from None
                self._name = model
            server = self._assistant._connect()
            self._answering += 1
            return server

    def stream(self, model, system, messages, tools, cancelled):
        yield {"type": "status", "text": "Starting the local model"}
        server = self._connect(model)
        try:
            client = OpenAIChat({"service": "other", "url": server.url + "/v1", "apiKey": server.apiKey})
            yield from client.stream(server.model, system, messages, tools, cancelled)
        finally:
            with self._lock:
                self._answering -= 1

    def close(self):
        if self._assistant is not None:
            self._assistant.close()
            self._assistant = None


class AnthropicChat(ChatProvider):
    """Claude, through the official ``anthropic`` package."""

    vendor = "anthropic"
    displayName = "Claude (Anthropic)"
    description = "Claude through the API of Anthropic. It needs the package anthropic: pip install anthropic."
    settings = (
        Setting("apiKey", "API key", "secret",
                help="Leave empty if you signed in with 'ant auth login' or set ANTHROPIC_API_KEY."),
        Setting("effort", "Effort", "choice", "medium", choices=(("low", "Low"), ("medium", "Medium"),
                                                                  ("high", "High"))),
    )
    address = "the API of Anthropic"
    _package = "anthropic"
    _PREFERRED = ("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5", "claude-fable-5-2")
    # the models whose declined requests Anthropic can answer with another model, on the server
    _FALLBACKS = ("claude-opus-5", "claude-sonnet-5-5", "claude-sonnet-5-6", "claude-fable-5")
    _WITHOUT_EFFORT = ("claude-haiku-4", "claude-sonnet-4-5")

    def __init__(self, values, client=None):
        super().__init__(values)
        self._client = client

    def _connect(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise ChatError("Claude needs the package anthropic: pip install anthropic, and start PAMI.chat "
                                "again.") from None
            # without a key, the SDK reads the environment or the sign-in of 'ant auth login'
            self._client = anthropic.Anthropic(**({"api_key": self.values["apiKey"]} if self.values["apiKey"] else {}))
        return self._client

    def models(self):
        client = self._connect()
        with _anthropicErrors():
            listed = [{"id": model.id, "name": getattr(model, "display_name", None) or model.id}
                      for model in client.models.list()]
        order = {name: index for index, name in enumerate(self._PREFERRED)}
        return sorted(listed, key=lambda model: order.get(model["id"], len(order)))

    def _messages(self, messages, thinking=True):
        result = []
        for message in messages:
            if message["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": message["id"], "content": message["content"]}
                if message.get("error"):
                    block["is_error"] = True
                # the results of one reply belong into one message
                if result and result[-1]["role"] == "user" and isinstance(result[-1]["content"], list):
                    result[-1]["content"].append(block)
                else:
                    result.append({"role": "user", "content": [block]})
            elif message["role"] == "assistant":
                native = message.get("native") or {}
                if native.get("vendor") == self.vendor:
                    blocks = [block for block in native["blocks"]
                              if thinking or block.get("type") not in ("thinking", "redacted_thinking")]
                else:
                    blocks = [{"type": "text", "text": message["content"]}] if message["content"].strip() else []
                    blocks += [{"type": "tool_use", "id": call["id"], "name": call["name"],
                                "input": call["arguments"]} for call in message.get("toolCalls") or []]
                if blocks:
                    result.append({"role": "assistant", "content": blocks})
            else:
                result.append({"role": "user", "content": message["content"]})
        return result

    def _request(self, model, system, messages, tools, thinking):
        request = {"model": model, "max_tokens": 64000, "system": system, "cache_control": {"type": "ephemeral"},
                   "messages": self._messages(messages, thinking)}
        if tools:
            request["tools"] = [{"name": tool["name"], "description": tool["description"],
                                 "input_schema": tool["parameters"], "eager_input_streaming": True} for tool in tools]
        if not model.startswith(self._WITHOUT_EFFORT):
            request["output_config"] = {"effort": self.values["effort"]}
        if model.startswith(self._FALLBACKS):
            request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return request

    def stream(self, model, system, messages, tools, cancelled):
        client = self._connect()
        thinking, attempts = True, 0
        while True:
            request = self._request(model, system, messages, tools, thinking)
            endpoint = client.beta.messages if "betas" in request else client.messages
            try:
                with _anthropicErrors(), endpoint.stream(**request) as stream:
                    for event in stream:
                        if cancelled():
                            return
                        if event.type == "text":
                            yield {"type": "text", "text": event.text}
                        elif event.type == "content_block_start" and event.content_block.type == "thinking":
                            yield {"type": "status", "text": "Thinking"}
                    response = stream.get_final_message()
                break
            except _ThinkingRejected:
                # the reasoning of earlier replies belongs to another conversation or account: go on without it, once
                if not thinking:
                    raise ChatError("Claude rejected the history of this chat; open a new chat.") from None
                thinking = False
            except ValueError as error:                               # a tool input that the SDK could not parse
                attempts += 1
                if attempts > 2:
                    raise ChatError(f"The reply of Claude could not be read: {error}") from None
                yield {"type": "restart"}
        if response.stop_reason == "refusal":
            raise ChatError("Claude declined this request. Rephrase it, or choose another model.")
        if response.stop_reason == "schema_enforcement_failed":
            raise ChatError("The reply of Claude was not valid; send the message again.")
        blocks = [block.to_dict() for block in response.content]
        calls = [{"id": block["id"], "name": block["name"], "arguments": block.get("input") or {}}
                 for block in blocks if block["type"] == "tool_use"]
        if calls and response.stop_reason != "tool_use":
            raise ChatError("The reply of Claude was cut off; ask again with a shorter request.")
        text = "".join(block["text"] for block in blocks if block["type"] == "text")
        yield {"type": "done", "message": {"role": "assistant", "content": text, "toolCalls": calls,
                                            "native": {"vendor": self.vendor, "model": response.model,
                                                       "blocks": blocks}}}

    def close(self):
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()


class _ThinkingRejected(Exception):
    """The API rejected a thinking block of an earlier reply."""


class _anthropicErrors:
    """Turn the errors of the SDK into messages for the user."""

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if error is None or isinstance(error, (ChatError, GeneratorExit, KeyboardInterrupt)):
            return False
        try:
            import anthropic
        except ImportError:                                            # a client given by a test
            return False
        advice = "Enter an API key in the settings of the connection, or sign in with 'ant auth login'."
        if isinstance(error, anthropic.BadRequestError):
            if "signature" in str(error) and "thinking" in str(error):
                raise _ThinkingRejected from None
            raise ChatError(f"Claude rejected the request. {_detail(error.message)}") from None
        if isinstance(error, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
            raise ChatError(f"Anthropic refused the credentials. {advice}") from None
        if isinstance(error, anthropic.NotFoundError):
            raise ChatError("Anthropic does not offer this model to your account; choose another one.") from None
        if isinstance(error, anthropic.RateLimitError):
            raise ChatError("Anthropic reports too many requests; wait a moment and send the message again.") from None
        if isinstance(error, anthropic.APIStatusError):
            raise ChatError(f"The API of Anthropic answered with an error. {_detail(error.message)}") from None
        if isinstance(error, anthropic.APIConnectionError):
            raise ChatError("Cannot reach the API of Anthropic; check the connection to the Internet.") from None
        if isinstance(error, (anthropic.AnthropicError, TypeError)) and "auth" in str(error).lower():
            raise ChatError(f"There are no credentials for Claude. {advice}") from None
        return False


_BUILT_IN = (LocalChat, AnthropicChat, OpenAIChat)
_registered = {}                                                       # the vendors added by a script


def registerProvider(provider):
    """Add a vendor of language models, for a script that starts the interface itself.

    Parameters
    ----------
    provider : type
        A subclass of :class:`ChatProvider`.

    Returns
    -------
    type
        The class, so that the function can be used as a decorator.

    Raises
    ------
    TypeError
        If it is not a subclass of :class:`ChatProvider` with a vendor and a display name.
    """
    problem = _problem(provider)
    if problem:
        raise TypeError(problem)
    _registered[provider.vendor] = provider
    return provider


def _problem(provider):
    if not (isinstance(provider, type) and issubclass(provider, ChatProvider)):
        return "a chat provider must be a subclass of PAMI.chat.ChatProvider"
    if not (isinstance(provider.vendor, str) and provider.vendor and provider.displayName):
        return f"{provider.__name__} must set vendor and displayName"
    if provider.vendor in {p.vendor for p in _BUILT_IN} and provider not in _BUILT_IN:
        return f"the vendor {provider.vendor!r} is built in; choose another name"
    return None


def vendors():
    """The available vendors and the plugins that could not be loaded.

    Returns
    -------
    tuple of (dict, list)
        ``{vendor: (class, name of the plugin or None)}``, and ``{'plugin', 'error'}`` for every plugin that failed;
        a faulty plugin never prevents the interface from starting.
    """
    found = {provider.vendor: (provider, None) for provider in _BUILT_IN}
    failures = []
    for entry in metadata.entry_points(group=ENTRY_POINTS):
        name = entry.dist.name if entry.dist else entry.name
        try:
            provider = entry.load()
            problem = _problem(provider)
        except Exception as error:                                      # whatever the code of the plugin raises
            problem = f"{type(error).__name__}: {error}"
        if problem is None and provider.vendor in found:
            problem = f"the vendor {provider.vendor!r} is provided twice"
        if problem:
            failures.append({"plugin": name, "error": problem[:300]})
        else:
            found[provider.vendor] = (provider, name)
    found.update({provider.vendor: (provider, "registered by a script") for provider in _registered.values()})
    return found, failures
