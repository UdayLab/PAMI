"""Language-model providers of PAMI.agent: one interface for local open-weight models and commercial APIs.

The agents ask a model for two things only: to turn a request in natural language into a typed mining
specification, and to write the interpretation part of a report. Every answer that the program acts on is
structured JSON, validated against a schema, so that a malformed or invented field is rejected instead of executed;
on a validation error the model is asked again, at most ``repairs`` times, with the error.

What a provider receives: the user's request, the profile of the database (counts, kinds, statistics) and the
metadata of the algorithms, never the rows of the database. A remote provider is marked ``remote = True`` so that the
orchestrator can say what leaves the machine.

Providers
---------
- :class:`LocalProvider`: an open-weight model of PAMI.assistant (one that is already downloaded, or else the largest
  that fits in the memory), served by llama-server on this machine; nothing leaves the machine.
- :class:`OpenAICompatibleProvider`: any server with the OpenAI chat API, such as llama-server, vLLM or Ollama.
- :class:`AnthropicProvider`: Claude through the official ``anthropic`` SDK (``pip install anthropic``); the
  credentials come from the environment (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile).
"""

import json
import re


class ProviderError(RuntimeError):
    """The model gave no valid answer after the allowed repairs, or refused."""


def validate(value, schema, path="$"):
    """The problems of ``value`` against a small subset of JSON Schema (type, enum, anyOf, properties, required,
    additionalProperties, items, minimum, maximum); an empty list if it is valid."""
    if "anyOf" in schema:
        options = [validate(value, option, path) for option in schema["anyOf"]]
        if all(options):
            return [f"{path} matches none of the allowed forms: " + " or ".join("; ".join(o) for o in options)]
        rest = {key: item for key, item in schema.items() if key != "anyOf"}
        return validate(value, rest, path) if rest else []
    problems = []
    kind = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float),
             "null": type(None)}
    if kind:
        allowed = kind if isinstance(kind, list) else [kind]
        ok = any(isinstance(value, types[k]) and not (k in ("integer", "number") and isinstance(value, bool))
                 for k in allowed)
        if not ok:
            return [f"{path} must be {' or '.join(allowed)}"]
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path} must be one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{path} must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{path} must be at most {schema['maximum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                problems.append(f"{path}.{name} is required")
        for name, item in value.items():
            if name in properties:
                problems += validate(item, properties[name], f"{path}.{name}")
            elif schema.get("additionalProperties") is False:
                problems.append(f"{path}.{name} is not allowed")
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            problems += validate(item, schema["items"], f"{path}[{index}]")
    return problems


def _firstJson(text):
    """The first JSON object in a reply, also inside a ```json block."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start = text.find("{")
    while start != -1:
        depth, inString, escape = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if inString:
                escape = char == "\\" and not escape
                if char == '"' and not escape:
                    inString = False
                continue
            if char == '"':
                inString = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:index + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError("the reply contains no JSON object")


class ModelProvider:
    """The interface of a language model for the agents."""

    name = "model"
    remote = False
    repairs = 2

    def chat(self, messages, system=None, maxTokens=4096):
        """The text of the model's reply to ``messages`` (``[{"role": "user", "content": ...}, ...]``)."""
        raise NotImplementedError

    def structured(self, messages, schema, system=None, maxTokens=4096):
        """A JSON object that satisfies ``schema``.

        Raises
        ------
        ProviderError
            If no valid object is returned within ``repairs`` repairs.
        """
        instruction = ("Answer with one JSON object only, no other text, that satisfies this JSON Schema:\n"
                       + json.dumps(schema))
        conversation = list(messages)
        conversation[-1] = dict(conversation[-1], content=conversation[-1]["content"] + "\n\n" + instruction)
        last = None
        for _ in range(self.repairs + 1):
            reply = self.chat(conversation, system=system, maxTokens=maxTokens)
            try:
                value = _firstJson(reply)
                problems = validate(value, schema)
            except ValueError as error:
                value, problems = None, [str(error)]
            if not problems:
                return value
            last = problems
            conversation += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": "That answer is invalid: " + "; ".join(problems[:10])
                              + ". Answer again with the corrected JSON object only."}]
        raise ProviderError(f"{self.name} gave no valid answer: {'; '.join(last[:5])}")

    def metadata(self):
        """The provider and model, recorded in every experiment for reproducibility."""
        return {"provider": type(self).__name__, "model": self.name, "remote": self.remote}


class OpenAICompatibleProvider(ModelProvider):
    """A model on a server with the OpenAI chat API (llama-server, vLLM, Ollama, ...).

    Parameters
    ----------
    url : str
        Base URL, for example ``'http://127.0.0.1:8080'``.
    model : str, default='default'
        Model name on the server.
    apiKey : str or None
        Bearer token, if the server needs one.
    remote : bool or None, default=None
        Whether the server runs on another machine; None derives it from ``url``, whose server is on this machine if
        its host is ``localhost`` or a loopback address. The user is asked before data are sent to a remote server.
    """

    def __init__(self, url, model="default", apiKey=None, remote=None, timeout=1800):
        from PAMI.assistant._server import ChatServer, isRemote

        self.server = ChatServer(url, model, apiKey, timeout)
        self.name = model
        self.remote = isRemote(url) if remote is None else bool(remote)

    def chat(self, messages, system=None, maxTokens=4096):
        conversation = ([{"role": "system", "content": system}] if system else []) + list(messages)
        reply = self.server.chat(conversation, maxTokens=maxTokens)
        return reply.get("content") or ""


class LocalProvider(OpenAICompatibleProvider):
    """An open-weight model of PAMI.assistant on this machine, downloaded if necessary and started on first use.

    Without a ``model``, one that is already downloaded and fits in the memory is taken, or else the largest one that
    fits (see :class:`PAMI.assistant.Assistant`)."""

    def __init__(self, model=None, device="auto", quantization=None, contextSize=16384, log=None):
        from PAMI.assistant import Assistant

        self._assistant = Assistant(model=model, device=device, quantization=quantization, contextSize=contextSize,
                                    log=log)
        self.name = self._assistant.modelName
        self.remote = False
        self.server = None

    def downloadPlan(self):
        """What the first use would download: a ``PAMI.assistant._install.Plan``, or None if everything is there."""
        from PAMI.assistant._install import plan

        found = plan(self.name, self._assistant.quantization, self._assistant.device)
        return found if found.missing else None

    def chat(self, messages, system=None, maxTokens=4096):
        if self.server is None:
            self.server = self._assistant._connect()
        return super().chat(messages, system, maxTokens)

    def close(self):
        self._assistant.close()


class AnthropicProvider(ModelProvider):
    """Claude through the official ``anthropic`` SDK.

    A reply cut off at ``max_tokens`` is requested again with twice the limit, up to the class attribute
    ``maxTokensCap`` (64,000 tokens). The models that actually answered, which after a server-side fallback may
    differ from ``model``, are recorded and given by :meth:`metadata`.

    Parameters
    ----------
    model : str, default='claude-opus-5-6'
        The model. Claude Opus 5.6 requires 30-day data retention; under zero data retention use
        ``'claude-opus-5-5'``.
    effort : str, default='medium'
        ``output_config.effort``: low, medium, high, xhigh or max.
    fallbacks : bool, default=True
        Re-run a request that the model declines on Anthropic's recommended fallback model, server-side.
    client : object or None, default=None
        The client that sends the requests; None creates ``anthropic.Anthropic()``, which reads the API key from
        the environment variable ``ANTHROPIC_API_KEY``. Another object with the same ``messages.create`` and
        ``beta.messages.create`` methods, such as a stub in a test, may be given instead.
    """

    remote = True
    maxTokensCap = 64000

    def __init__(self, model="claude-opus-5-6", effort="medium", fallbacks=True, client=None):
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise ProviderError("AnthropicProvider needs the anthropic package: pip install anthropic") from None
            client = anthropic.Anthropic()
        self.client = client
        self.name = model
        self.effort = effort
        self.fallbacks = fallbacks
        self.answeredBy = []

    def _create(self, messages, system, maxTokens, outputFormat=None):
        while True:
            request = {"model": self.name, "max_tokens": maxTokens, "messages": list(messages),
                       "output_config": {"effort": self.effort}}
            if system:
                request["system"] = system
            if outputFormat:
                request["output_config"]["format"] = outputFormat
            if self.fallbacks:
                response = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                            fallbacks="default", **request)
            else:
                response = self.client.messages.create(**request)
            answered = getattr(response, "model", None)
            if answered and answered not in self.answeredBy:
                self.answeredBy.append(answered)
            if response.stop_reason == "refusal":
                raise ProviderError(f"{self.name} declined the request")
            if response.stop_reason != "max_tokens" or maxTokens >= self.maxTokensCap:
                return response
            maxTokens = min(self.maxTokensCap, 2 * maxTokens)        # the reply was cut off: allow a longer one

    @staticmethod
    def _text(response):
        return next((block.text for block in reversed(response.content) if block.type == "text"), "")

    def chat(self, messages, system=None, maxTokens=4096):
        return self._text(self._create(messages, system, maxTokens))

    def structured(self, messages, schema, system=None, maxTokens=4096):
        """A JSON object constrained by the API's structured outputs, and validated again here."""
        for _ in range(self.repairs + 1):
            response = self._create(messages, system, maxTokens, {"type": "json_schema", "schema": schema})
            if response.stop_reason != "end_turn":           # e.g. max_tokens, schema_enforcement_failed
                continue
            try:
                value = json.loads(self._text(response))
            except json.JSONDecodeError:
                continue
            if not validate(value, schema):
                return value
        raise ProviderError(f"{self.name} gave no valid structured answer")

    def metadata(self):
        """The provider, the requested model and the models that actually answered (``answeredBy``)."""
        return dict(super().metadata(), answeredBy=list(self.answeredBy))
