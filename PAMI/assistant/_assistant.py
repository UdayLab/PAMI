"""The Assistant class: a local language model that answers questions about pattern mining and PAMI."""

import json
from dataclasses import dataclass, field

from PAMI.assistant import _tools
from PAMI.assistant._download import llamaServer, modelFiles
from PAMI.assistant._hardware import _size, detect, deviceFor
from PAMI.assistant._install import chooseModel, chooseVersion
from PAMI.assistant._knowledge import index
from PAMI.assistant._registry import DEFAULT_MODEL, MODELS
from PAMI.assistant._server import ChatServer, LlamaServer

SYSTEM_PROMPT = """You are the assistant of PAMI, a Python library of pattern-mining algorithms. You teach pattern \
mining, explain its concepts and measures (support, periodicity, utility, membership, probability, ...) with small \
worked examples, help users choose an algorithm for their data, and explain the statistics of their databases.

Rules:
- Ground every statement about PAMI in the documentation passages given to you or returned by the tools, and name the \
class you rely on (for example PAMI.frequentPattern.basic.FPGrowth.FPGrowth).
- Never compute supports, utilities, periods or statistics by hand: call run_algorithm or database_statistics and \
report what they return. Never invent an algorithm, a parameter or a result.
- When asked which algorithm to use, first determine the kind of database and the kind of pattern, then call \
list_algorithms, and justify the choice with the documentation.
- Before you give code or a command that runs an algorithm, call describe_algorithm and state its validity \
constraints (the "constraints" of the result): the valid values of every threshold and the format of the input \
database. Check the user's values against them and say which value is invalid and why; advise calling \
PAMI.constraints.check("<algorithm>", ...) before mine(), since not every algorithm rejects an invalid value itself.
- To show the error for an invalid parameter, run the algorithm with that parameter and quote the error it returns.
- If the documentation does not answer the question, say so.
- Answer concisely, with definitions before their use."""

_MAX_ROUNDS = 8


@dataclass
class Answer:
    """The answer to a question.

    Attributes
    ----------
    text : str
        The answer.
    sources : list of str
        The classes and families of the documentation that were given to the model or returned by its tools.
    toolCalls : list of dict
        The tools the model called, with their arguments and results, in order.
    """

    text: str
    sources: list = field(default_factory=list)
    toolCalls: list = field(default_factory=list)

    def __str__(self):
        return self.text


class Assistant:
    """A local language model that teaches pattern mining and helps to use PAMI.

    The assistant runs an open-weight model on this machine with llama.cpp, on the GPU when the model fits in its
    memory and otherwise on the CPU, or uses an OpenAI-compatible server given by ``url`` (llama-server, vLLM, SGLang
    or Ollama). Every answer is grounded in the docstrings of PAMI, which are retrieved for the question, and in the
    results of tools that run PAMI itself: the algorithm list, database statistics and mining runs, so that numbers
    are computed and not invented. Nothing is sent outside this machine unless ``url`` names another one.

    Parameters
    ----------
    model : str or None, default=None
        Name of a model of :data:`PAMI.assistant.MODELS`. None takes a model that is already downloaded and fits in
        the memory, or else one that fits; among several, the best one that the benchmark
        (:mod:`PAMI.assistant.benchmark`) recorded for this hardware, and then the largest.
    device : str, default='auto'
        ``'cpu'``, ``'gpu'`` or ``'auto'``, which uses an NVIDIA GPU when the model fits in its memory.
    quantization : str or None, default=None
        A quantization of the model, such as ``'UD-Q4_K_M'``; None takes the largest one that is downloaded and
        fits in the memory, or else the largest one that fits.
    url : str or None, default=None
        Use the OpenAI-compatible server at this URL instead of starting one; ``model`` is then the server's name of
        the model, and ``device`` and ``quantization`` are ignored.
    apiKey : str or None, default=None
        API key of the server at ``url``.
    download : bool, default=True
        Download the model and llama.cpp if they are missing (several GiB; each file is verified by SHA-256).
    contextSize : int, default=16384
        Tokens of context of a server started by the assistant.
    threads : int or None, default=None
        CPU threads of a server started by the assistant; None lets llama.cpp choose.
    log : str or None, default=None
        File for the log of a server started by the assistant.
    server : object or None, default=None
        An object with ``chat(messages, tools)`` and ``close()``, used instead of a server (for tests).

    Raises
    ------
    ValueError
        If ``model`` is not in :data:`PAMI.assistant.MODELS`, or ``device`` or ``quantization`` is invalid, or no
        quantization fits in the memory.

    Examples
    --------
    >>> from PAMI.assistant import Assistant
    >>> with Assistant() as assistant:                                   # doctest: +SKIP
    ...     print(assistant.ask("Which algorithm finds periodic-frequent patterns, and what is maxPer?"))
    """

    def __init__(self, model=None, device="auto", quantization=None, url=None, apiKey=None, download=True,
                 contextSize=16384, threads=None, log=None, server=None):
        self.url = url
        self._server = server
        self._history = []
        self._settings = dict(contextSize=contextSize, threads=threads, log=log, download=download)
        if server is not None or url is not None:
            self.modelName = model or "default"
            self.device = self.quantization = None
            if url is not None and server is None:
                self._server = ChatServer(url, model=self.modelName, apiKey=apiKey)
            return
        hardware = detect()
        if model is None:
            model = chooseModel(hardware, device) if quantization is None else DEFAULT_MODEL
        name = model
        if name not in MODELS:
            raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODELS)}, or pass url=... for a model "
                             f"served elsewhere.")
        self.model = MODELS[name]
        self.modelName = name
        if quantization is None:
            self.device, self.quantization = chooseVersion(name, hardware, device)
        else:
            if quantization not in self.model.quantizations:
                raise ValueError(f"{name} has no quantization {quantization!r}; choose from "
                                 f"{', '.join(self.model.quantizations)}.")
            if device not in ("auto", "cpu", "gpu"):
                raise ValueError(f"device must be 'auto', 'cpu' or 'gpu', not {device!r}.")
            fits = hardware.gpus and deviceFor(_size(self.model.quantizations[quantization]), hardware) == "gpu"
            self.device = "gpu" if device == "gpu" or device == "auto" and fits else "cpu"
            self.quantization = quantization

    def download(self):
        """Download and verify the model files and llama.cpp, and return the path of the first model file."""
        files = modelFiles(self.model, self.quantization)
        llamaServer(self.device)
        return files[0]

    def _connect(self):
        if self._server is None:
            files = modelFiles(self.model, self.quantization, download=self._settings["download"])
            program = llamaServer(self.device, download=self._settings["download"])
            self._server = LlamaServer(program, files[0], device=self.device,
                                       contextSize=self._settings["contextSize"],
                                       threads=self._settings["threads"], log=self._settings["log"])
        return self._server

    def ask(self, question, database=None, kind=None, remember=True, grounded=True):
        """Answer a question about pattern mining or PAMI.

        Parameters
        ----------
        question : str
            The question.
        database : str or None, default=None
            Path of the user's database, which the model may analyse with its tools.
        kind : str or None, default=None
            Kind of that database: transactional, temporal, utility, uncertain, fuzzy, sequence or geo.
        remember : bool, default=True
            Keep the question and the answer for follow-up questions; :meth:`reset` forgets them.
        grounded : bool, default=True
            Give the model the documentation retrieved for the question and the tools of PAMI; False asks the bare
            model, as the benchmark does to measure what the grounding adds.

        Returns
        -------
        Answer
            The answer, its sources and the tools that were called; ``str(answer)`` is the text.
        """
        if not grounded:
            messages = [*self._history, {"role": "user", "content": question}]
            text = (self._connect().chat(messages).get("content") or "").strip()
            if remember:
                self._history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
            return Answer(text=text)
        passages = index().search(question, k=6)
        context = "\n\n".join(f"[{p.source} | {p.section}]\n{p.text[:1500]}" for p in passages)
        sources = list(dict.fromkeys(p.source for p in passages))
        prompt = question
        if database is not None:
            prompt += f"\n\nThe user's database is {database!r}" + (f" ({kind} database)." if kind else ".")
        prompt += f"\n\nDocumentation passages retrieved for this question:\n\n{context or '(none)'}"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self._history,
                    {"role": "user", "content": prompt}]
        calls = []
        server = self._connect()
        reply = {}
        for _ in range(_MAX_ROUNDS):
            reply = server.chat(messages, tools=_tools.schemas())
            requested = reply.get("tool_calls") or []
            if not requested:
                break
            messages.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": requested})
            for request in requested:
                function = request.get("function", {})
                result = _tools.call(function.get("name", ""), function.get("arguments") or "{}")
                calls.append({"tool": function.get("name"), "arguments": function.get("arguments"),
                              "result": result})
                for found in _sourcesOf(result):
                    if found not in sources:
                        sources.append(found)
                messages.append({"role": "tool", "tool_call_id": request.get("id", ""),
                                 "content": json.dumps(result, default=str)[:12000]})
        else:
            reply = server.chat(messages + [{"role": "user", "content": "Answer now with what the tools returned."}])
        text = (reply.get("content") or "").strip()
        if remember:
            self._history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
        return Answer(text=text, sources=sources, toolCalls=calls)

    def reset(self):
        """Forget the earlier questions and answers."""
        self._history = []

    def close(self):
        """Stop the model server that the assistant started."""
        if self._server is not None:
            self._server.close()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


def _sourcesOf(result):
    found = []
    if isinstance(result, dict):
        for key in ("class", "algorithm"):
            if isinstance(result.get(key), str) and result[key].startswith("PAMI."):
                found.append(result[key])
    elif isinstance(result, list):
        found += [item["source"] for item in result if isinstance(item, dict) and "source" in item]
    return found
