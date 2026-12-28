"""The language models that are already on this machine: those of running servers and those stored on the disk.

Only this machine is asked: the usual ports of the servers are read on the loopback interface, without a proxy and
without following a redirection, and the folders in which the known programs keep their models are listed. No program is
started, nothing is installed, and of a model file only the header is read.
"""

import hashlib
import ipaddress
import json
import os
import platform
import re
import shutil
import struct
import threading
import time
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import urlsplit

from PAMI.assistant._download import cacheFolder, llamaServer
from PAMI.assistant._hardware import Hardware, detect, deviceFor, memoryNeeded

OLLAMA, LM_STUDIO, LLAMA_CPP, VLLM = "Ollama", "LM Studio", "llama-server", "vLLM"
GPT4ALL, JAN, HUGGING_FACE, PAMI, FOLDER = "GPT4All", "Jan", "Hugging Face cache", "PAMI", "your folder"
SERVERS = ((OLLAMA, 11434), (LM_STUDIO, 1234), (LLAMA_CPP, 8080), (VLLM, 8000), (GPT4ALL, 4891), (JAN, 1337))
_OWNERS = {"llamacpp": LLAMA_CPP, "vllm": VLLM}       # what a server calls itself, whatever its port is

_MAX_REPLY = 4 * 1024 ** 2
_MAX_HEADER = 1024 ** 2
_MAX_FILES = 50_000                                    # entries of one folder tree
_SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})$")
# models that embed, rank, hear, speak or draw, by the words of their names and by the architecture of a GGUF file
_NO_CHAT = re.compile(r"(^|[-_/. ])(embed\w*|\w*embedding\w*|rerank\w*|bge|gte|e5|minilm|clip|mmproj|whisper|tts|asr)"
                      r"([-_/.: \d]|$)", re.IGNORECASE)
_NO_CHAT_ARCHITECTURE = re.compile(r"bert|clip|embed|t5encoder|whisper|wavtokenizer|flux|^sd|diffusion")


@dataclass(frozen=True)
class FoundModel:
    """A language model on this machine.

    Attributes
    ----------
    name : str
        Name of the model, as its program calls it.
    program : str
        The program that serves or keeps the model, such as ``'Ollama'``.
    size : int or None
        Size of the weights in bytes, if it is known.
    running : bool
        Whether a running server offers the model.
    fits : bool or None
        Whether the memory is estimated to suffice; None if the size is not known.
    usable : bool
        Whether PAMI can use the model now.
    how : str
        How PAMI uses the model, or what the user has to do first.
    remote : bool
        Whether the model runs on another computer although a program on this one offers it, as the cloud models of
        Ollama do.
    url : str or None
        Address of the server, for a running one.
    file : str or None
        The (first) GGUF file, for a model that PAMI runs with its own llama.cpp.
    device : str or None
        ``'cpu'`` or ``'gpu'``, on which PAMI runs the file.
    needsProgram : bool
        Whether llama.cpp has to be downloaded before PAMI can run the file.
    """

    name: str
    program: str
    size: int | None = None
    running: bool = False
    fits: bool | None = None
    usable: bool = True
    how: str = ""
    remote: bool = False
    url: str | None = None
    file: str | None = None
    device: str | None = None
    needsProgram: bool = False

    @property
    def id(self):
        """A short key of the model, the same in every search."""
        text = "\n".join((self.program, self.name, self.url or "", self.file or ""))
        return hashlib.sha256(text.encode(errors="replace")).hexdigest()[:16]


@dataclass(frozen=True)
class Discovery:
    """The result of :func:`findModels`.

    Attributes
    ----------
    hardware : Hardware
        The machine, as :func:`PAMI.assistant.detect` describes it.
    programs : tuple of (str, str)
        The programs for language models that were found, and the state of each.
    models : tuple of FoundModel
        The models; those that PAMI can use now come first.
    """

    hardware: Hardware
    programs: tuple
    models: tuple


def isCloudModel(name):
    """Whether Ollama runs the model of this name on its servers, although the program on this machine offers it."""
    tag = str(name).rpartition(":")[2] if ":" in str(name) else ""
    return tag == "cloud" or tag.endswith("-cloud")


# ---- running servers

def _get(host, port, path, timeout):
    """The JSON object that a server on the loopback interface returns, or None."""
    connection = HTTPConnection(host, port, timeout=timeout)       # neither proxies nor redirections
    try:
        connection.request("GET", path, headers={"Accept": "application/json"})
        response = connection.getresponse()
        value = json.loads(response.read(_MAX_REPLY)) if response.status == 200 else None
        return value if isinstance(value, dict) else None
    except (OSError, HTTPException, ValueError, RecursionError):
        return None
    finally:
        connection.close()


def _ollamaAddress():
    """Host and port of Ollama from ``OLLAMA_HOST``, or None if it names another machine, which is not asked."""
    value = os.environ.get("OLLAMA_HOST", "").strip().strip("\"'")
    if not value:
        return "127.0.0.1", 11434
    try:
        parts = urlsplit(value if "//" in value else f"//{value}")
        host = parts.hostname or "127.0.0.1"
        port = parts.port or {"http": 80, "https": 443}.get(parts.scheme, 11434)
        if host.lower() == "localhost":
            return "127.0.0.1", port
        address = ipaddress.ip_address(host)
    except ValueError:                                                # a name, or an invalid address
        return None
    if address.is_unspecified:                                        # a server on every interface
        return ("127.0.0.1" if address.version == 4 else "::1"), port
    return (host, port) if address.is_loopback else None


def _size(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _askServer(program, host, port, timeout):
    """The program and the models (name, size, loaded, remote) of a running server, or None if there is none."""
    if program == OLLAMA:
        reply = _get(host, port, "/api/tags", timeout)
        listed = reply.get("models") if reply else None
        if not isinstance(listed, list):
            return None
        models = []
        for item in listed:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                details = item.get("details") if isinstance(item.get("details"), dict) else {}
                remote = bool(item.get("remote_host") or item.get("remote_model")) or isCloudModel(item["name"])
                if not _NO_CHAT_ARCHITECTURE.search(str(details.get("family") or "").lower()):
                    models.append((item["name"], None if remote else _size(item.get("size")), False, remote))
        return program, models
    reply = _get(host, port, "/v1/models", timeout)
    listed = reply.get("data") if reply else None
    if not isinstance(listed, list):
        return None
    models = []
    for item in listed:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
            program = _OWNERS.get(str(item.get("owned_by")).lower(), program)
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            models.append((item["id"], _size(meta.get("size")), program in (LLAMA_CPP, VLLM), False))
    return program, models


def _runningServers(timeout):
    """``{(program, address): models}`` of the servers that answer; all are asked at the same time."""
    addresses = []
    for program, port in SERVERS:
        address = _ollamaAddress() if program == OLLAMA else ("127.0.0.1", port)
        if address is not None:
            addresses.append((program, *address))
    answers = {}

    def ask(index, program, host, port):
        answer = _askServer(program, host, port, timeout)
        if answer is not None:
            shown = f"[{host}]" if ":" in host else host
            answers[index] = (answer[0], f"http://{shown}:{port}", answer[1])

    threads = [threading.Thread(target=ask, args=(index, *address), daemon=True)
               for index, address in enumerate(addresses)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 2 * timeout                         # a server that sends byte by byte is left alone
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    return {(program, url): models for program, url, models in (value for _, value in sorted(answers.copy().items()))}


# ---- models on the disk

def _files(root, depth=8):
    """The files below a folder, at most ``_MAX_FILES`` and without following links to folders."""
    root, count = str(root), 0
    for folder, names, files in os.walk(root):                        # an unreadable folder is skipped
        if os.path.relpath(folder, root).count(os.sep) >= depth:
            names.clear()
        names.sort()
        for name in sorted(files):
            count += 1
            if count > _MAX_FILES:
                return
            yield Path(folder, name)


def _header(path):
    """The metadata of a GGUF file before the tables of its tokenizer, or None if it is not a GGUF file."""
    try:
        with open(path, "rb") as file:
            data = file.read(24)
            if len(data) < 24 or data[:4] != b"GGUF":
                return None
            data += file.read(_MAX_HEADER)
    except OSError:
        return None
    formats = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    position, result = 24, {}

    def number(form):
        nonlocal position
        value = struct.unpack_from(form, data, position)[0]
        position += struct.calcsize(form)
        return value

    def text():
        nonlocal position
        length = number("<Q")
        if position + length > len(data):
            raise ValueError("the text is longer than the header")
        position += length
        return data[position - length:position].decode("utf-8", errors="replace")

    try:
        for _ in range(struct.unpack_from("<Q", data, 16)[0]):
            key, kind = text(), number("<I")
            if key.startswith("tokenizer."):
                break
            if kind == 9:
                kind, length = number("<I"), number("<Q")
                if length > len(data):
                    break
                for _ in range(length):
                    text() if kind == 8 else number(formats[kind])
            else:
                result[key] = text() if kind == 8 else number(formats[kind])
    except (struct.error, ValueError, KeyError, OverflowError):       # the end of the part that was read
        pass
    return result


def ggufParts(path):
    """The name of the model in a GGUF file, and the paths of all parts of the model. The parts of a split model are
    named after its first one, whose number the name ends with."""
    path, split = Path(path), _SPLIT.match(Path(path).stem)
    if split:
        return split[1], [path.with_name(f"{split[1]}-{number:05}-of-{split[3]}{path.suffix}")
                          for number in range(1, min(int(split[3]), 1000) + 1)]
    # Jan names the folder, not the file
    return path.parent.name if path.stem.lower() in ("model", "ggml-model") else path.stem, [path]


def _ggufModels(root):
    """``(name, size, first file)`` of the complete chat models in the GGUF files below a folder."""
    for path in _files(root):
        if path.suffix.lower() != ".gguf" or _NO_CHAT.search(path.stem):
            continue
        name, parts = ggufParts(path)
        if path != parts[0]:
            continue
        try:
            size = sum(part.stat().st_size for part in parts)         # a missing part is an incomplete download
        except OSError:
            continue
        header = _header(path)
        if header is None or header.get("general.type", "model") != "model":
            continue
        architecture = str(header.get("general.architecture", ""))
        if _NO_CHAT_ARCHITECTURE.search(architecture) or header.get(f"{architecture}.pooling_type"):
            continue
        yield name, size, path


def _ollamaFolders():
    configured = os.environ.get("OLLAMA_MODELS", "").strip()
    if configured:
        return [Path(configured).expanduser()]
    return [Path.home() / ".ollama" / "models", Path("/usr/share/ollama/.ollama/models")]


def _ollamaModels(root):
    """``(name, size, remote)`` of the models in the manifests of Ollama."""
    manifests = root / "manifests"
    for path in _files(manifests):
        try:
            if path.stat().st_size > 1024 ** 2:
                continue
            layers = json.loads(path.read_text(encoding="utf-8"))["layers"]
            sizes = {str(layer["mediaType"]): layer["size"] for layer in layers}
            parts = path.relative_to(manifests).parts                 # host / namespace / model / tag
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            continue
        if len(parts) < 3:
            continue
        name = "/".join(part for part in parts[1:-1] if part != "library") + ":" + parts[-1]
        if parts[0] != "registry.ollama.ai":
            name = f"{parts[0]}/{name}"
        size = _size(sizes.get("application/vnd.ollama.image.model"))
        if (size or isCloudModel(name)) and not _NO_CHAT.search(name):
            yield name, size, isCloudModel(name)


def _jsonFile(path, limit=64 * 1024 ** 2):
    try:
        if path.stat().st_size <= limit:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _snapshots(root):
    """``(name, size)`` of the complete language models in the format of Transformers in the Hugging Face cache."""
    try:
        repositories = sorted(root.glob("models--*"))
    except OSError:
        return
    for repository in repositories:
        name = repository.name[len("models--"):].replace("--", "/")
        if _NO_CHAT.search(name):
            continue
        for config in sorted(repository.glob("snapshots/*/config.json")):
            content = _jsonFile(config, 1024 ** 2)
            kinds = content.get("architectures")
            kinds = [str(kind) for kind in kinds] if isinstance(kinds, list) else []
            if not any(kind.endswith("ForCausalLM") or kind.endswith("ForConditionalGeneration")
                       and "text_config" in content for kind in kinds):
                continue
            folder, weights = config.parent, []
            for single in ("model.safetensors", "pytorch_model.bin"):
                table = _jsonFile(folder / f"{single}.index.json").get("weight_map")
                weights = ([folder / str(file) for file in set(table.values())] if isinstance(table, dict) and table
                           else [folder / single])
                if all(file.is_file() for file in weights):
                    yield name, sum(file.stat().st_size for file in weights)
                    break
            else:
                continue
            break                                                     # one revision is enough


def _applicationData():
    """The folder in which programs keep their data on this operating system."""
    if platform.system() == "Windows":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Application Support"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def _cache():
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


def _huggingFaceFolder():
    home = Path(os.environ.get("HF_HOME") or _cache() / "huggingface").expanduser()
    return Path(os.environ.get("HF_HUB_CACHE") or home / "hub").expanduser()


def _ggufFolders():
    """``{program: folders}`` in which the known programs keep GGUF files."""
    home, system, data = Path.home(), platform.system(), _applicationData()
    if system == "Windows":
        roaming = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming")
        jan, llama = roaming / "Jan" / "data", data / "llama.cpp"
    elif system == "Darwin":
        jan, llama = data / "Jan" / "data", home / "Library" / "Caches" / "llama.cpp"
    else:
        jan = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "Jan" / "data"
        llama = _cache() / "llama.cpp"
    return {
        PAMI: [cacheFolder() / "models"],
        LM_STUDIO: [home / ".lmstudio" / "models", home / ".cache" / "lm-studio" / "models"],
        LLAMA_CPP: [Path(os.environ.get("LLAMA_CACHE") or llama).expanduser()],
        GPT4ALL: [data / "nomic.ai" / "GPT4All"],
        JAN: [jan / "models", jan / "llamacpp" / "models", home / "jan" / "models"],
        HUGGING_FACE: [_huggingFaceFolder()],
    }


# ---- everything together

def _installed(program):
    """Whether a program is installed, although it does not run."""
    if program == OLLAMA:
        return bool(shutil.which("ollama")) or Path("/Applications/Ollama.app").exists()
    if program == LM_STUDIO:
        return (bool(shutil.which("lms")) or Path("/Applications/LM Studio.app").exists()
                or (Path.home() / ".lmstudio").is_dir())
    return bool(shutil.which({LLAMA_CPP: "llama-server", VLLM: "vllm"}.get(program, "")))


def findModels(folders=(), timeout=1.0):
    """Find the language models on this machine.

    The servers of Ollama, LM Studio, llama.cpp, vLLM, GPT4All and Jan are asked on the loopback interface, and the
    folders of these programs, of PAMI and of Hugging Face are searched for models. Embedding models, vision
    projectors and incomplete downloads are left out. Nothing is sent to another machine and no program is started.

    Parameters
    ----------
    folders : sequence of str or pathlib.Path, default=()
        Further folders in which GGUF files are searched.
    timeout : float, default=1.0
        Seconds to wait for a server.

    Returns
    -------
    Discovery
        The machine, the programs and the models.

    Examples
    --------
    >>> from PAMI.assistant import findModels
    >>> for model in findModels().models:                                # doctest: +SKIP
    ...     print(model.name, model.program, model.usable, model.how)
    """
    hardware = detect()
    memory = max(hardware.availableMemory, hardware.gpuMemory)

    def fits(size):
        return None if size is None else memoryNeeded(size) <= memory

    programs, models, busy = [], [], set()
    for (program, url), listed in _runningServers(timeout).items():
        busy.add(program)
        programs.append((program, f"running at {url}"))
        for name, size, loaded, remote in listed:
            if remote:
                how = ("through Ollama, but on its servers in the Internet: your account at Ollama, and your "
                       "permission before anything is sent")
            else:
                how = f"through the running {program}; it needs a model that supports tool calls"
            if not _NO_CHAT.search(name):
                models.append(FoundModel(name, program, size, True, True if loaded else fits(size), True, how, remote,
                                         url))
    if OLLAMA not in busy:
        stopped = {}
        for folder in _ollamaFolders():
            for name, size, remote in _ollamaModels(folder):
                stopped.setdefault(name, FoundModel(name, OLLAMA, size, fits=fits(size), usable=False, remote=remote,
                                                    how="start Ollama first (its application, or: ollama serve)"))
        models += stopped.values()
        if stopped or _installed(OLLAMA):
            programs.append((OLLAMA, "installed, not running"))
    for program in (LM_STUDIO, LLAMA_CPP, VLLM):
        if program not in busy and _installed(program):
            programs.append((program, "installed, not running"))

    missing = {}
    for device in ("cpu", "gpu"):
        try:
            llamaServer(device, download=False)
            missing[device] = False
        except OSError:
            missing[device] = True
    # the servers of LM Studio, Jan and GPT4All list all of their models, that of llama.cpp only the loaded one
    places = [(program, folder) for program, places in _ggufFolders().items() if program not in busy - {LLAMA_CPP}
              for folder in places] + [(FOLDER, Path(folder).expanduser()) for folder in folders]
    seen = set()
    for program, folder in places:
        for name, size, path in _ggufModels(folder):
            real = os.path.realpath(path)
            if real not in seen:
                seen.add(real)
                device = deviceFor(size, hardware)
                how = f"PAMI runs the file with llama.cpp on the {device.upper()}" + (
                    ", after a download of llama.cpp that you have to allow" if missing[device] else "")
                models.append(FoundModel(name, program, size, fits=fits(size), how=how, file=os.path.abspath(path),
                                         device=device, needsProgram=missing[device]))
    for name, size in _snapshots(_huggingFaceFolder()):
        models.append(FoundModel(name, HUGGING_FACE, size, fits=fits(size), usable=False,
                                 how=f"serve it first with a program such as vLLM (vllm serve {name})"))
    models.sort(key=lambda model: (not model.usable, model.remote, model.fits is False, not model.running))
    return Discovery(hardware, tuple(programs), tuple(models))
