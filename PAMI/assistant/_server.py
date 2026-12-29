"""Clients of OpenAI-compatible chat servers, and a llama-server started and stopped by PAMI.assistant.

PAMI.assistant speaks the chat-completions protocol of OpenAI, which llama.cpp's llama-server, vLLM, SGLang and Ollama
all serve. A server that PAMI starts listens on 127.0.0.1 only, with a random API key, and is stopped when the
assistant is closed or Python exits.
"""

import atexit
import ipaddress
import json
import os
import secrets
import socket
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


def isRemote(url):
    """Whether the host of ``url`` is neither ``localhost`` nor a loopback address, and so another machine."""
    host = (urlsplit(url if "//" in str(url) else f"//{url}").hostname or "").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:
        return True


class _NoRedirect(HTTPRedirectHandler):
    """A redirected request would carry the API key to a host that the user did not name."""

    def redirect_request(self, *arguments):
        return None


def _open(request, timeout):
    """Open ``request``; one to a server on this machine never goes through a proxy (``http_proxy``), which would
    send the conversation to another machine."""
    handlers = [_NoRedirect()] + ([] if isRemote(request.full_url) else [ProxyHandler({})])
    return build_opener(*handlers).open(request, timeout=timeout)


class ChatServer:
    """A client of a running OpenAI-compatible chat server.

    Parameters
    ----------
    url : str
        Base URL of the server, for example ``'http://127.0.0.1:8080'`` or ``'http://localhost:11434'`` (Ollama).
    model : str, default='default'
        Name of the model on the server; llama-server serves one model and ignores it.
    apiKey : str or None, default=None
        Sent as a bearer token when given.
    timeout : float, default=600
        Seconds to wait for one reply.
    """

    def __init__(self, url, model="default", apiKey=None, timeout=600):
        self.url = url.rstrip("/")
        self.model = model
        self.apiKey = apiKey
        self.timeout = timeout

    def _post(self, path, payload):
        headers = {"Content-Type": "application/json"}
        if self.apiKey:
            headers["Authorization"] = f"Bearer {self.apiKey}"
        request = Request(self.url + path, data=json.dumps(payload).encode(), headers=headers, method="POST")
        try:
            with _open(request, self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode(errors="replace")[:500]
            raise RuntimeError(f"The chat server answered {error.code}: {detail}") from None
        except URLError as error:
            raise ConnectionError(f"Cannot reach the chat server at {self.url}: {error.reason}") from None

    def chat(self, messages, tools=None, temperature=0.2, maxTokens=2048):
        """Send the conversation and return the reply message.

        Parameters
        ----------
        messages : list of dict
            The conversation, as ``{'role': ..., 'content': ...}`` messages.
        tools : list of dict or None, default=None
            Function definitions the model may call, in the OpenAI format.
        temperature : float, default=0.2
            Sampling temperature; low values keep explanations close to the documentation.
        maxTokens : int, default=2048
            Maximum number of tokens of the reply.

        Returns
        -------
        dict
            The reply message, with ``content`` and possibly ``tool_calls``.
        """
        payload = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": maxTokens}
        if tools:
            payload["tools"] = tools
        reply = self._post("/v1/chat/completions", payload)
        try:
            return reply["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"Unexpected reply of the chat server: {str(reply)[:300]}") from None

    def close(self):
        """Nothing to release for a server that PAMI did not start."""


def _freePort():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class LlamaServer(ChatServer):
    """A llama-server process that serves one GGUF model on this machine.

    Parameters
    ----------
    program : pathlib.Path
        The llama-server program.
    modelFile : pathlib.Path
        The first GGUF file of the model.
    device : str, default='cpu'
        ``'gpu'`` offloads every layer to the GPU.
    contextSize : int, default=16384
        Tokens of context; the documentation retrieved for a question takes a few thousand.
    threads : int or None, default=None
        CPU threads; None lets llama.cpp choose.
    startupTimeout : float, default=900
        Seconds to wait for the model to load.
    log : str or None, default=None
        File for the log of the server; None discards it.

    Raises
    ------
    RuntimeError
        If the server exits or does not become ready within ``startupTimeout``.
    """

    def __init__(self, program, modelFile, device="cpu", contextSize=16384, threads=None, startupTimeout=900,
                 log=None):
        port = _freePort()
        super().__init__(f"http://127.0.0.1:{port}", apiKey=secrets.token_hex(16))
        command = [str(program), "--model", str(modelFile), "--host", "127.0.0.1", "--port", str(port),
                   "--ctx-size", str(contextSize), "--parallel", "1", "--jinja", "--offline"]
        if threads:
            command += ["--threads", str(threads)]
        command += ["--n-gpu-layers", "999" if device == "gpu" else "0"]
        environment = None
        if os.name == "nt":                                  # without /dev/stdin; neither is in the process list
            environment = {**os.environ, "LLAMA_API_KEY": self.apiKey}
        else:
            command += ["--api-key-file", "/dev/stdin"]
        self._log = open(log, "ab") if log else subprocess.DEVNULL
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=self._log, stderr=self._log,
                                        start_new_session=True, env=environment)
        if environment is None:
            self.process.stdin.write((self.apiKey + "\n").encode())
        self.process.stdin.close()
        atexit.register(self.close)
        deadline = time.monotonic() + startupTimeout
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.process.returncode} while loading "
                                   f"{modelFile.name}" + (f"; see {log}." if log else "; pass log=... to see why."))
            try:
                with _open(Request(self.url + "/health"), 5) as response:
                    if response.status == 200:
                        break
            except (URLError, OSError):
                pass
            if time.monotonic() > deadline:
                self.close()
                raise RuntimeError(f"llama-server did not load {modelFile.name} within {startupTimeout:g} seconds.")
            time.sleep(1)

    def close(self):
        """Stop the server."""
        process = getattr(self, "process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if self._log not in (None, subprocess.DEVNULL):
            self._log.close()
            self._log = None
