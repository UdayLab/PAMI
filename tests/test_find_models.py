"""The search for language models and the guided setup, with fake servers, folders, programs and downloads only."""

import hashlib
import json
import struct
import threading
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from PAMI.assistant import _discover, _download, _hardware, _install, find, findModels, setup
from PAMI.assistant._hardware import Hardware
from PAMI.assistant._registry import Build, Model
from PAMI.chat import ChatError, _choose
from PAMI.chat._conversation import Models
from PAMI.chat._providers import LocalChat, OpenAIChat
from PAMI.chat._store import Store
from PAMI.gui._server import Server

GiB = 1024 ** 3


def machine(memory=16 * GiB, gpus=()):
    return Hardware(cores=8, totalMemory=memory, availableMemory=memory, gpus=gpus, system="Linux-x86_64",
                    osName="Test OS 1.0", processor="Test processor")


def gguf(path, architecture="llama", size=0, **more):
    """Write a file with the header of a GGUF model."""
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    entries = {"general.architecture": architecture, **more}
    body = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries) + 2)
    body += text("general.tags") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("b")
    for key, value in entries.items():
        body += text(key) + (struct.pack("<I", 8) + text(value) if isinstance(value, str)
                             else struct.pack("<II", 4, value))
    body += text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 10 ** 6)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body + b"\0" * size)
    return path


@pytest.fixture(autouse=True)
def emptyMachine(tmp_path, monkeypatch):
    """A machine without any program, model, server or network."""
    for name in ("OLLAMA_HOST", "OLLAMA_MODELS", "HF_HOME", "HF_HUB_CACHE", "LLAMA_CACHE", "XDG_CACHE_HOME",
                 "XDG_DATA_HOME", "XDG_CONFIG_HOME", "PAMI_LLAMA_SERVER"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(home / "AppData" / "Local"))
    monkeypatch.setenv("APPDATA", str(home / "AppData" / "Roaming"))
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(_discover, "SERVERS", ())
    monkeypatch.setattr(_discover, "detect", machine)
    monkeypatch.setattr(_install, "detect", machine)
    monkeypatch.setattr(_download.shutil, "which", lambda name: None)
    monkeypatch.setattr(_discover, "_ollamaFolders", lambda folders=_discover._ollamaFolders: [
        folder for folder in folders() if folder != Path("/usr/share/ollama/.ollama/models")])

    def noNetwork(request, timeout):
        raise AssertionError(f"a request to {request.full_url}")

    monkeypatch.setattr(_download, "urlopen", noNetwork)
    return home


@pytest.fixture
def serve():
    """Start fake servers: serve({path: reply}) returns the port and the list of the requested paths."""
    servers = []

    def start(replies, status=200, headers=()):
        asked = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *arguments):
                pass

            def do_GET(self):
                asked.append(self.path)
                reply = replies.get(self.path)
                body = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
                self.send_response(404 if reply is None else status)
                for name, value in headers:
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server.server_address[1], asked

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


# ---- the machine

def test_hardware_of_each_system(monkeypatch, tmp_path):
    monkeypatch.setattr(_hardware, "_nvidiaGpus", lambda: ())
    monkeypatch.setattr(_hardware, "_output", lambda *command: "Apple M4\n" if "sysctl" in command else "")
    monkeypatch.setattr(_hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(_hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(_hardware.platform, "mac_ver", lambda: ("26.1", ("", "", ""), "arm64"))
    found = _hardware.detect()
    assert (found.system, found.osName, found.processor) == ("Darwin-arm64", "macOS 26.1", "Apple M4")
    assert found.otherGpus[0][0].startswith("Apple M4 GPU") and found.gpus == () and found.gpuMemory == 0

    monkeypatch.setattr(_hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(_hardware.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(_hardware.platform, "release", lambda: "11")
    monkeypatch.setattr(_hardware.platform, "version", lambda: "10.0.26100")
    monkeypatch.setattr(_hardware.platform, "processor", lambda: "Intel64 Family 6")
    found = _hardware.detect()
    assert found.osName == "Windows 11 (10.0.26100)" and found.processor

    monkeypatch.setattr(_hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(_hardware.platform, "freedesktop_os_release", lambda: {"PRETTY_NAME": "Test Linux 1"})
    assert _hardware.detect().osName == "Test Linux 1"
    device = tmp_path / "card1" / "device"
    device.mkdir(parents=True)
    (device / "vendor").write_text("0x1002\n")
    (device / "mem_info_vram_total").write_text(f"{8 * GiB}\n")
    (tmp_path / "card1-DP-1" / "device").mkdir(parents=True)
    assert _hardware._amdGpus(tmp_path) == (("AMD GPU", 8 * GiB),)
    (device / "mem_info_vram_total").write_text("odd")
    assert _hardware._amdGpus(tmp_path) == ()


@pytest.mark.parametrize("output", ["", "odd\n", "a, b, c\n", "GPU, [N/A]\n"])
def test_odd_output_of_a_tool(monkeypatch, output):
    monkeypatch.setattr(_hardware, "_output", lambda *command: output)
    assert _hardware._nvidiaGpus() == ()


# ---- running servers

def test_running_servers(monkeypatch, serve):
    ollama, asked = serve({"/api/tags": {"models": [
        {"name": "llama3:8b", "size": 5 * GiB, "details": {"family": "llama"}},
        {"name": "nomic-embed-text:latest", "size": GiB, "details": {"family": "nomic-bert"}},
        {"name": "big:120b-cloud", "size": 300, "remote_host": "https://ollama.com:443"},
        {"size": 1}, "odd"]}})
    studio, _ = serve({"/v1/models": {"data": [{"id": "qwen"}, {"id": "text-embedding-nomic-embed-text-v1.5"}]}})
    vllm, _ = serve({"/v1/models": {"data": [{"id": "org/model", "owned_by": "vllm"}]}})
    web, _ = serve({"/v1/models": b"<html>a web page</html>"})
    elsewhere, _ = serve({"/v1/models": {}}, 302, [("Location", "http://203.0.113.1/")])
    monkeypatch.setattr(_discover, "SERVERS", ((_discover.OLLAMA, 0), (_discover.LM_STUDIO, studio),
                                               (_discover.LLAMA_CPP, vllm), (_discover.GPT4ALL, web),
                                               (_discover.JAN, elsewhere)))
    monkeypatch.setenv("OLLAMA_HOST", f"0.0.0.0:{ollama}")
    monkeypatch.setenv("http_proxy", "http://203.0.113.1:1")
    found = findModels()
    models = {model.name: model for model in found.models}
    assert set(models) == {"llama3:8b", "big:120b-cloud", "qwen", "org/model"} and asked == ["/api/tags"]
    assert models["llama3:8b"].size == 5 * GiB and models["llama3:8b"].fits and models["llama3:8b"].running
    assert models["qwen"].fits is None and models["org/model"].program == _discover.VLLM
    assert models["big:120b-cloud"].remote and not models["llama3:8b"].remote
    assert found.models[-1].name == "big:120b-cloud"                  # what leaves the computer comes last
    assert dict(found.programs)["Ollama"] == f"running at http://127.0.0.1:{ollama}"


@pytest.mark.parametrize("value, expected", [
    ("", ("127.0.0.1", 11434)), ("0.0.0.0", ("127.0.0.1", 11434)), (":9000", ("127.0.0.1", 9000)),
    ("http://localhost:9000", ("127.0.0.1", 9000)), ("[::1]:9000", ("::1", 9000)), ("192.0.2.7:11434", None),
    ("https://ollama.example.com", None), ("localhost:odd", None)])
def test_only_this_machine_is_asked(monkeypatch, value, expected):
    monkeypatch.setenv("OLLAMA_HOST", value)
    assert _discover._ollamaAddress() == expected


def test_a_server_that_hangs_is_left(monkeypatch):
    import socket
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        monkeypatch.setattr(_discover, "SERVERS", ((_discover.JAN, silent.getsockname()[1]),))
        assert findModels(timeout=0.2).models == ()


# ---- models on the disk

def test_gguf_files(emptyMachine, tmp_path):
    folder = tmp_path / "models"
    gguf(folder / "tiny.gguf", size=1000)
    for number in (1, 2):
        gguf(folder / f"split-0000{number}-of-00002.gguf")
    gguf(folder / "half-00001-of-00002.gguf")
    gguf(folder / "mmproj-tiny.gguf", "clip")
    gguf(folder / "projector.gguf", "clip")
    gguf(folder / "bge-small.gguf", "bert")
    gguf(folder / "vectors.gguf", "qwen3", **{"qwen3.pooling_type": 3})
    gguf(folder / "lora.gguf", **{"general.type": "adapter"})
    (folder / "broken.gguf").write_bytes(b"GGUF")
    (folder / "page.gguf").write_bytes(b"<html>" * 10)
    gguf(folder / "tiny.gguf.partial")
    gguf(folder / "jan" / "model.gguf")
    found = findModels([folder, folder, tmp_path / "missing"])
    assert sorted(model.name for model in found.models) == ["jan", "split", "tiny"]
    split = next(model for model in found.models if model.name == "split")
    assert split.size == sum(path.stat().st_size for path in folder.glob("split*"))
    assert split.file.endswith("split-00001-of-00002.gguf") and split.usable and split.program == "your folder"


@pytest.mark.parametrize("system, places", [
    ("Linux", {"LM Studio": ".lmstudio/models", "GPT4All": ".local/share/nomic.ai/GPT4All",
               "Jan": ".config/Jan/data/llamacpp/models", "llama-server": ".cache/llama.cpp"}),
    ("Darwin", {"LM Studio": ".cache/lm-studio/models", "GPT4All": "Library/Application Support/nomic.ai/GPT4All",
                "Jan": "Library/Application Support/Jan/data/models", "llama-server": "Library/Caches/llama.cpp"}),
    ("Windows", {"LM Studio": ".lmstudio/models", "GPT4All": "AppData/Local/nomic.ai/GPT4All",
                 "Jan": "AppData/Roaming/Jan/data/models", "llama-server": "AppData/Local/llama.cpp"})])
def test_folders_of_the_programs(emptyMachine, monkeypatch, system, places):
    monkeypatch.setattr(_discover.platform, "system", lambda: system)
    for number, folder in enumerate(places.values()):
        gguf(emptyMachine / folder / f"chat{number}.gguf")
    assert {model.program for model in findModels().models} == set(places)


def test_ollama_that_does_not_run(emptyMachine, tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "ollama"))
    library = tmp_path / "ollama" / "manifests" / "registry.ollama.ai" / "library"
    for name, content in {"llama3/8b": {"layers": [{"mediaType": "application/vnd.ollama.image.model", "size": 77}]},
                          "odd/latest": ["x"], "nomic-embed-text/latest": {"layers": [
                              {"mediaType": "application/vnd.ollama.image.model", "size": 7}]}}.items():
        (library / name).parent.mkdir(parents=True)
        (library / name).write_text(json.dumps(content))
    found = findModels()
    model, = found.models
    assert (model.name, model.size, model.usable, model.running) == ("llama3:8b", 77, False, False)
    assert "start Ollama first" in model.how and found.programs == (("Ollama", "installed, not running"),)
    with pytest.raises(ChatError, match="start Ollama first"):
        Models(Store()).choose(model)


def test_hugging_face_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    hub = tmp_path / "hf" / "hub"

    def snapshot(name, architecture, files):
        folder = hub / f"models--org--{name}" / "snapshots" / "abc"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({"architectures": [architecture]}))
        for file, content in files.items():
            (folder / file).write_text(content)

    index = json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}})
    snapshot("whole", "LlamaForCausalLM", {"model.safetensors.index.json": index, "one.safetensors": "1",
                                           "two.safetensors": "22"})
    snapshot("half", "LlamaForCausalLM", {"model.safetensors.index.json": index, "one.safetensors": "1"})
    snapshot("sentences", "BertModel", {"model.safetensors": "1"})
    snapshot("Qwen3-Embedding-8B", "Qwen3ForCausalLM", {"model.safetensors": "1"})
    gguf(hub / "models--org--chat-GGUF" / "snapshots" / "abc" / "chat-Q4.gguf")
    found = {model.name: model for model in findModels().models}
    assert set(found) == {"org/whole", "chat-Q4"}
    assert found["org/whole"].size == 3 and not found["org/whole"].usable and "vllm serve" in found["org/whole"].how
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "other"))
    assert findModels().models == ()


def test_command_prints_the_result(tmp_path, capsys):
    assert find.main([]) == 0
    text = capsys.readouterr().out
    assert "Test OS 1.0" in text and "none found" in text and "cannot be downloaded" in text and "plugin" in text
    assert "Qwen3.5-9B" in text and "GiB to download" in text and _install.OTHER_PROGRAMS in text
    gguf(tmp_path / "models" / "tiny\x1b[2J.gguf")
    assert find.main(["--folder", str(tmp_path / "models")]) == 0
    text = capsys.readouterr().out
    assert "* tiny[2J (your folder" in text and "\x1b" not in text
    assert find.main(["--json", "--folder", str(tmp_path / "models")]) == 0
    assert json.loads(capsys.readouterr().out)["models"][0]["usable"] is True


# ---- the use of a found model

def test_cloud_model_needs_a_permission(monkeypatch, serve):
    port, _ = serve({"/api/tags": {"models": [{"name": "big:cloud"}, {"name": "small:1b"}]},
                     "/v1/models": {"data": [{"id": "big:cloud"}, {"id": "small:1b"}]}})
    monkeypatch.setattr(_discover, "SERVERS", ((_discover.OLLAMA, 0),))
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{port}")
    models = Models(Store())
    chosen = {model.name: models.choose(model) for model in findModels().models}
    cloud, local = (chosen[name]["connection"] for name in ("big:cloud", "small:1b"))
    assert not models.allowed(cloud) and "servers of Ollama" in models.provider(cloud).address
    assert models.allowed(local) and [model["id"] for model in models.models(local)] == ["small:1b"]
    with pytest.raises(ChatError, match="servers of Ollama"):
        next(models.provider(local).stream("big:cloud", "", [], [], lambda: False))
    assert models.choose(findModels().models[0])["connection"] == local          # used again
    assert OpenAIChat({"service": "other", "url": "https://example.com/v1", "model": "x:cloud"}).address == (
        "https://example.com/v1")


def test_file_runs_with_llama_cpp(tmp_path, monkeypatch):
    path = gguf(tmp_path / "models" / "chat-00001-of-00001.gguf")
    started = []

    class FakeServer:
        url, apiKey, model = "http://127.0.0.1:9", "key", "default"

        def __init__(self, program, file, device, contextSize):
            started.append((program, file, device))

        def close(self):
            started.append("closed")

    monkeypatch.setattr("PAMI.chat._providers.LlamaServer", FakeServer)
    provider = LocalChat({"file": str(path)})
    assert provider.models() == [{"id": "chat", "name": "chat"}] and not provider.remote
    with pytest.raises(ChatError, match="PAMI.assistant.setup"):                 # llama.cpp is missing
        provider._connect("chat")
    program = tmp_path / "llama-server"
    program.write_text("")
    monkeypatch.setenv("PAMI_LLAMA_SERVER", str(program))
    provider._connect("chat")
    provider.close()
    assert started == [(program, path, "cpu"), "closed"]
    (tmp_path / "notes.txt").write_text("private")
    for name in ("notes.txt", "missing.gguf"):
        with pytest.raises(ChatError):
            LocalChat({"file": str(tmp_path / name)}).models()
    with pytest.raises(ChatError, match="no model yet"):
        LocalChat({}).models()


# ---- the guided setup

class FakeDownloads:
    """Serves the files of a small registry, with interruptions and errors on request."""

    def __init__(self, monkeypatch):
        self.weights, self.archive = gguf(Path(_download.cacheFolder()).parent / "w.gguf").read_bytes() * 50, b"archive"
        self.requests, self.cut, self.wrong = [], None, False
        weights = ("tiny.gguf", len(self.weights), hashlib.sha256(self.weights).hexdigest())
        model = Model("Tiny-1B", "example/Tiny-GGUF", "0" * 40, "Apache-2.0", "https://example.com/tiny",
                      {"Q4": (weights,)}, "A test model.")
        build = Build("llama-test", "https://example.com/llama.tar.gz", hashlib.sha256(self.archive).hexdigest(),
                      len(self.archive))
        for module in (_install, setup):
            monkeypatch.setattr(module, "MODELS", {model.name: model})
        for module in (_install, _download):
            monkeypatch.setattr(module, "BUILDS", {"test": build})
            monkeypatch.setattr(module, "buildFor", lambda device: "test")
        monkeypatch.setattr(_download, "_safeExtract",
                            lambda archive, folder: (folder / "llama-server").write_text("program"))
        monkeypatch.setattr(_download, "urlopen", self)

    def __call__(self, request, timeout):
        content = self.archive if request.full_url.endswith(".tar.gz") else self.weights
        start = int((request.get_header("Range") or "bytes=0-")[6:-1])
        self.requests.append((request.full_url.rsplit("/", 1)[1], start))
        content = content[start:]
        if content and self.wrong and not request.full_url.endswith(".tar.gz"):
            content = b"\0" * len(content)
        if self.cut and not request.full_url.endswith(".tar.gz"):
            content, self.cut = content[:self.cut], None
        response = BytesIO(content)
        response.status = 206 if start else 200
        return response


@pytest.fixture
def downloads(monkeypatch):
    return FakeDownloads(monkeypatch)


def run(arguments=(), typed=(), secrets=()):
    typed, secrets, written = iter(typed), iter(secrets), []

    def read(prompt):
        written.append(prompt)
        return next(typed)

    status = setup.main(list(arguments), read, lambda *a, **k: written.append(" ".join(map(str, a))),
                        lambda prompt: next(secrets))
    return status, "\n".join(written)


def test_setup_downloads_after_a_yes(downloads):
    status, text = run(typed=["1", "1", "y"])
    assert status == 0 and "Tiny-1B is ready" not in text and "tiny is ready" in text
    for word in ("Apache-2.0", "Licence: MIT", "Free disk space", str(_download.cacheFolder()), "of memory",
                 "Still to download"):
        assert word in text.partition("Download it?")[0]
    assert [name for name, _ in downloads.requests] == ["llama.tar.gz", "tiny.gguf"]
    connection, = Store().connections().values()
    assert connection["vendor"] == "local" and Path(connection["values"]["file"]).read_bytes() == downloads.weights
    status, text = run(["--model", "Tiny-1B", "--yes"])
    assert status == 0 and len(downloads.requests) == 2 and len(Store().connections()) == 1     # nothing twice


def test_setup_refused(downloads):
    for typed in (["1", "1", "n"], ["1", ""], [""]):
        status, text = run(typed=typed)
        assert status == 1 and "No model was set up" in text
    assert downloads.requests == [] and Store().connections() == {}


def test_setup_without_questions(downloads, capsys):
    status, text = run(["--model", "Tiny-1B", "--yes"])
    assert status == 0 and "--model Tiny-1B --quantization Q4" in text and "Download it?" not in text
    for arguments in (["--yes"], ["--quantization", "Q4"]):
        with pytest.raises(SystemExit):
            run(arguments)
    assert "name the model" in capsys.readouterr().err
    assert run(["--model", "Other", "--yes"])[0] == 1


def test_setup_needs_a_terminal(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", BytesIO())
    with pytest.raises(SystemExit):
        setup.main([])
    assert "--yes" in capsys.readouterr().err


def test_setup_with_too_little_memory_or_disk(downloads, monkeypatch):
    monkeypatch.setattr(_install, "detect", lambda: machine(GiB))
    status, text = run(["--model", "Tiny-1B", "--yes"])
    assert status == 1 and "of free memory" in text
    status, text = run(typed=["1"])
    assert status == 1 and "Not possible: Tiny-1B" in text and _install.OTHER_PROGRAMS in text
    monkeypatch.setattr(_install, "detect", machine)
    monkeypatch.setattr(_install, "_freeSpace", lambda folder: GiB)
    status, text = run(["--model", "Tiny-1B", "--yes"])
    assert status == 1 and "too little free disk space" in text and downloads.requests == []


def test_setup_continues_an_interrupted_download(downloads):
    downloads.cut = 100
    status, text = run(["--model", "Tiny-1B", "--yes"])
    assert status == 1 and "Start it again to continue" in text and Store().connections() == {}
    assert _install.plan("Tiny-1B").missing == len(downloads.weights) - 100
    status, _ = run(["--model", "Tiny-1B", "--yes"])
    assert status == 0 and downloads.requests[-1] == ("tiny.gguf", 100)


def test_complete_partial_file_is_only_verified(downloads):
    item = _install.plan("Tiny-1B")
    blob = _download.modelFolder(item.model) / "blobs" / item.model.quantizations["Q4"][0][2]
    blob.parent.mkdir(parents=True)
    _download.partialFile(blob).write_bytes(downloads.weights)
    item.run(False)
    assert blob.exists() and [name for name, _ in downloads.requests] == ["llama.tar.gz"]


def test_setup_discards_a_wrong_checksum(downloads):
    downloads.wrong = True
    status, text = run(["--model", "Tiny-1B", "--yes"])
    assert status == 1 and "SHA-256" in text and Store().connections() == {}
    assert not [path for path in (_download.cacheFolder() / "models").rglob("*") if path.is_file()]


def test_setup_of_an_api(downloads, monkeypatch):
    installed = []
    monkeypatch.setattr(_choose, "missingPackage", lambda package: True)
    monkeypatch.setattr(_choose, "installPackage", installed.append)
    status, text = run(typed=["2", "2", "n"])                                   # Claude, but no installation
    assert status == 1 and installed == [] and "cannot be downloaded" in text and "billed" not in text.lower()[:200]
    # OpenAI with a key that is stored, and no test of the connection
    status, text = run(typed=["2", "3", "1", "", "", "y", "n"], secrets=["secret-key"])
    assert status == 1 and "secret-key" not in text and "not tested" in text
    connection, = Store().connections().values()
    assert Store().secrets(connection["id"]) == {"apiKey": "secret-key"}
    # a key that is not stored would be lost at the end of the command
    status, text = run(typed=["3", "3", "2", "", "", "n"], secrets=["other-key"])
    assert status == 1 and "nothing was stored" in text and len(Store().connections()) == 1
    # Claude after the installation of its package
    status, text = run(typed=["3", "2", "y", "", "y", "n"], secrets=["key"])
    assert installed == ["anthropic"] and len(Store().connections()) == 2


def test_setup_uses_a_found_model(tmp_path, monkeypatch):
    program = tmp_path / "llama-server"
    program.write_text("")
    monkeypatch.setenv("PAMI_LLAMA_SERVER", str(program))
    path = gguf(tmp_path / "models" / "chat.gguf")
    status, text = run(["--folder", str(path.parent)], ["1"])
    assert status == 0 and "chat is ready" in text
    monkeypatch.setattr(_discover, "detect", lambda: machine(GiB))
    other = gguf(tmp_path / "large" / "large.gguf")
    status, text = run(["--folder", str(other.parent)], ["2", "n"])
    assert status == 1 and "very slow" in text


@pytest.mark.parametrize("system, processor, device, expected", [
    ("Linux", "x86_64", "cpu", "linux-x64-cpu"), ("Linux", "x86_64", "gpu", "linux-x64-cuda"),
    ("Linux", "aarch64", "cpu", "linux-arm64-cpu"), ("Darwin", "arm64", "cpu", "macos-arm64-cpu"),
    ("Darwin", "x86_64", "cpu", None), ("Windows", "AMD64", "gpu", "windows-x64-cuda"),
    ("Windows", "ARM64", "cpu", "windows-arm64-cpu"), ("FreeBSD", "amd64", "cpu", None)])
def test_build_for_each_platform(monkeypatch, system, processor, device, expected):
    monkeypatch.setattr(_download.platform, "system", lambda: system)
    monkeypatch.setattr(_download.platform, "machine", lambda: processor)
    assert _download.buildFor(device) == expected


def test_zip_archive(tmp_path):
    import zipfile
    for name, safe in (("bin/llama-server.exe", True), ("../outside", False)):
        archive = tmp_path / "a.zip"
        with zipfile.ZipFile(archive, "w") as file:
            file.writestr(name, "x")
        if safe:
            _download._safeExtract(archive, tmp_path / "out")
            assert (tmp_path / "out" / name).read_text() == "x"
        else:
            with pytest.raises(OSError, match="Unsafe"):
                _download._safeExtract(archive, tmp_path / "out")


def test_small_machines_are_served():
    names = {memory: [item.name for item in _install.plans(machine(memory * GiB)) if not item.problem]
             for memory in (5, 12, 28)}                               # free memory of machines with 8, 16 and 32 GB
    assert names[5] == ["Qwen3.5-4B (Q4_K_M)"] and names[12][0].startswith("Qwen3.5-9B")
    assert names[28][0].startswith("Qwen4-35B-A3B")


# ---- the browser

@pytest.fixture
def call():
    server = Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def request(method, path, body=None, token=None):
        connection = HTTPConnection("127.0.0.1", urlsplit(server.url).port, timeout=30)
        connection.request(method, "/api/" + path, json.dumps(body) if body is not None else None,
                           {"X-PAMI-Token": server.token if token is None else token})
        response = connection.getresponse()
        value = json.loads(response.read())
        connection.close()
        return response.status, value

    yield request
    server.shutdown()
    server.server_close()


def finished(call):
    import time
    for _ in range(200):
        state = call("GET", "download")[1]["download"]
        if state["status"] != "running":
            return state
        time.sleep(0.02)
    raise AssertionError("the download did not end")


def test_browser_finds_and_downloads(call, downloads, monkeypatch):
    assert call("GET", "found", token="wrong")[0] == call("POST", "download", {}, token="wrong")[0] == 401
    status, found = call("GET", "found")
    assert status == 200 and found["models"] == [] and "cannot be downloaded" in found["frontier"]
    item, = found["downloads"]
    assert item["problem"] == "" and any("Apache-2.0" in line for line in item["lines"])
    assert call("POST", "download", {"model": "Tiny-1B"})[0] == 400 and downloads.requests == []   # not confirmed
    downloads.wrong = True
    call("POST", "download", {"model": "Tiny-1B", "confirmed": True})
    state = finished(call)
    assert state["status"] == "failed" and "SHA-256" in state["error"]
    downloads.wrong = False
    call("POST", "download", {"model": "Tiny-1B", "quantization": "Q4", "confirmed": True})
    state = finished(call)
    assert (state["status"], state["model"]) == ("done", "tiny")
    model, = call("GET", "found")[1]["models"]
    assert call("POST", "found", {"id": model["id"]})[1] == {"connection": state["connection"], "model": "tiny"}
    assert call("POST", "found", {"id": "/etc/passwd"})[0] == 400
    assert call("DELETE", "found")[0] == 404 and call("POST", "package/unknown", {})[0] == 404


def test_browser_fetches_the_program_for_a_file(call, downloads, tmp_path, monkeypatch, emptyMachine):
    gguf(emptyMachine / ".lmstudio" / "models" / "chat.gguf")
    model, = call("GET", "found")[1]["models"]
    assert model["download"] and call("POST", "found", {"id": model["id"]})[0] == 400
    assert call("POST", "found", {"id": model["id"], "download": True})[1]["download"]["name"] == "llama.cpp"
    state = finished(call)
    assert (state["status"], state["model"]) == ("done", "chat")
    assert [name for name, _ in downloads.requests] == ["llama.tar.gz"]


def test_browser_installs_only_the_package_of_a_vendor(call, monkeypatch):
    installed = []
    monkeypatch.setattr("PAMI.gui._server.missingPackage", lambda package: True)
    monkeypatch.setattr("PAMI.gui._server.installPackage", installed.append)
    vendors = {vendor["vendor"]: vendor["package"] for vendor in call("GET", "state")[1]["vendors"]}
    assert vendors["anthropic"] == "anthropic" and vendors["openai"] is None
    assert call("POST", "package/anthropic", {})[0] == call("POST", "package/openai", {})[0] == 200
    assert installed == ["anthropic"]


def test_browser_adds_a_local_model_for_a_device(call, downloads, tmp_path, monkeypatch, emptyMachine):
    found = call("GET", "found?device=cpu")[1]
    assert found["gpu"] is False and found["downloads"][0]["device"] == "cpu" and found["downloads"][0]["problem"] == ""
    assert "NVIDIA GPU" in call("GET", "found?device=gpu")[1]["downloads"][0]["problem"]
    assert call("GET", "found?device=tpu")[0] == 400

    def typed(path, device, **body):                                   # what the page does with the path of a file
        added = call("POST", "connections", {"vendor": "local", "values": {"file": str(path), "device": device}})[1]
        return added["id"], *call("POST", f"connections/{added['id']}/ready", body)

    path = gguf(tmp_path / "elsewhere" / "chat.gguf")
    name, status, refused = typed(path, "cpu")
    assert status == 400 and any("llama.cpp" in line for line in refused["program"]) and downloads.requests == []
    (tmp_path / "notes.txt").write_text("private")
    for wrong, text in (("missing.gguf", "Cannot read"), ("notes.txt", "not a model in the GGUF format")):
        assert text in typed(tmp_path / wrong, "cpu", download=True)[2]["error"]
    assert "no NVIDIA GPU" in typed(path, "gpu", download=True)[2]["error"]
    split = gguf(tmp_path / "elsewhere" / "big-00001-of-00002.gguf")
    assert "missing" in typed(split, "auto", download=True)[2]["error"] and downloads.requests == []
    assert call("POST", "found", {"file": str(path)})[0] == 400                  # only models that were found
    call("POST", f"connections/{name}/ready", {"download": True})
    state = finished(call)
    assert (state["status"], state["model"], state["connection"]) == ("done", "chat", name)
    assert [name for name, _ in downloads.requests] == ["llama.tar.gz"]
    assert call("POST", f"connections/{name}/ready", {})[1] == {"connection": name, "model": "chat"}
    call("POST", "download", {"model": "Tiny-1B", "quantization": "Q4", "device": "cpu", "confirmed": True})
    state = finished(call)
    assert state["status"] == "done" and Store().connections()[state["connection"]]["values"]["device"] == "cpu"
    gguf(emptyMachine / ".lmstudio" / "models" / "other.gguf")
    monkeypatch.setattr("PAMI.assistant._discover.detect", lambda: machine(gpus=(("Test GPU", 8 * GiB),)))
    models = {model["name"]: model for model in call("GET", "found?device=cpu")[1]["models"]}
    assert models["other"]["file"] == "other.gguf" and call("GET", "found")[1]["downloads"][0]["file"] == "tiny.gguf"
    assert models["other"]["local"] and "on the CPU" in models["other"]["how"] and not models["other"]["download"]


def test_every_model_of_the_registry_can_be_planned():
    large = machine(128 * GiB, gpus=(("Test GPU", 80 * GiB),))
    for device in ("cpu", "gpu"):
        for item in _install.plans(large, device):
            assert (item.device, item.problem) == (device, "") and item.model.license == "Apache-2.0", item.name
            assert all(len(sha256) == 64 and size > GiB for _, size, sha256
                       in item.model.quantizations[item.quantization])
