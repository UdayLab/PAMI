"""Verified downloads of the model files and of llama.cpp into ``~/.cache/pami``.

A model file is stored once under its SHA-256 (``models/<repository>/blobs/<sha256>``), because quantizations of the
same model can share files, and is linked under its repository path. A file is moved into place only after its size
and SHA-256 match the registry, so an interrupted or corrupted download is never used; an interrupted download is
resumed from its partial file.
"""

import hashlib
import os
import platform
import shutil
import sys
import tarfile
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

from PAMI.assistant._registry import BUILDS

_AGENT = "PAMI assistant (https://github.com/UdayLab/PAMI)"
_CHUNK = 8 * 1024 ** 2


def cacheFolder():
    """The folder of the downloads: ``$PAMI_CACHE`` if set, else ``~/.cache/pami``."""
    return Path(os.environ.get("PAMI_CACHE") or Path.home() / ".cache" / "pami")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def partialFile(target):
    """The file that holds an interrupted download of ``target``."""
    return target.with_name(target.name + ".partial")


def _fetch(url, target, sha256, size=None, progress=True):
    """Download url to target, resuming a partial file, and keep it only if its SHA-256 matches. ``progress`` is a
    bool, or a function that gets the number of new bytes; what it raises interrupts the download."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = partialFile(target)
    offset = partial.stat().st_size if partial.exists() else 0
    if size is None or offset < size:                  # else it was interrupted after the last byte
        try:
            _receive(url, partial, offset, size, progress, target.name)
        except HTTPException as error:
            raise OSError(f"The download of {url} was interrupted ({error!r}). Start it again to continue.") from None
    if size is not None and partial.stat().st_size != size:
        received = partial.stat().st_size
        if received > size:
            partial.unlink()
        raise OSError(f"Incomplete download of {url}: {received} of {size} bytes. Start it again to continue.")
    if _sha256(partial) != sha256:
        partial.unlink()
        raise OSError(f"The SHA-256 of {url} does not match the registry; the download was discarded.")
    partial.replace(target)
    return target


def _receive(url, partial, offset, size, progress, name):
    headers = {"User-Agent": _AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        if offset and response.status != 206:          # the server ignored the range: start again
            offset = 0
        with open(partial, "ab" if offset else "wb") as output:
            received, shown = offset, -1
            for block in iter(lambda: response.read(_CHUNK), b""):
                output.write(block)
                received += len(block)
                if callable(progress):
                    progress(len(block))
                elif progress and size:
                    percent = received * 100 // size
                    if percent != shown and percent % 5 == 0:
                        shown = percent
                        print(f"\r{name}: {percent}% of {size / 1024 ** 3:.1f} GiB", end="", file=sys.stderr)
    if progress and size and not callable(progress):
        print(file=sys.stderr)


def modelFolder(model):
    """The folder of the files of a model of the registry."""
    return cacheFolder() / "models" / model.repository.replace("/", "--")


def modelFiles(model, quantization, download=True, progress=True):
    """The local paths of the GGUF files of a quantization, downloaded and verified if needed.

    Parameters
    ----------
    model : PAMI.assistant._registry.Model
        The model.
    quantization : str
        A key of ``model.quantizations``.
    download : bool, default=True
        Download the missing files; with False, a missing file raises FileNotFoundError.
    progress : bool or collections.abc.Callable, default=True
        Print the progress of a download on the standard error, or call the function with the number of new bytes.

    Returns
    -------
    list of pathlib.Path
        The files in order; llama.cpp is given the first.

    Raises
    ------
    ValueError
        If ``quantization`` is not a quantization of the model.
    FileNotFoundError
        If a file is missing and ``download`` is False.
    OSError
        If a download fails or its SHA-256 does not match.
    """
    if quantization not in model.quantizations:
        raise ValueError(f"{model.name} has no quantization {quantization!r}; choose from "
                         f"{', '.join(model.quantizations)}.")
    root = modelFolder(model)
    paths = []
    for name, size, sha256 in model.quantizations[quantization]:
        blob = root / "blobs" / sha256
        link = root / name
        if not blob.exists():
            if link.is_file() and not link.is_symlink() and link.stat().st_size == size and _sha256(link) == sha256:
                blob.parent.mkdir(parents=True, exist_ok=True)
                link.replace(blob)                     # a file downloaded before blobs were used
            elif not download:
                raise FileNotFoundError(f"{name} of {model.name} is not downloaded; call Assistant.download() or "
                                        f"python -m PAMI.assistant --download.")
            else:
                url = f"https://huggingface.co/{model.repository}/resolve/{model.revision}/{name}"
                _fetch(url, blob, sha256, size, progress)
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                link.unlink()
            try:
                link.symlink_to(os.path.relpath(blob, link.parent))
            except OSError:                            # Windows allows symbolic links to administrators only
                try:
                    os.link(blob, link)
                except OSError:
                    shutil.copyfile(blob, link)
        paths.append(link)
    return paths


def buildFor(device):
    """The key of :data:`BUILDS` for this platform and device, or None if PAMI has no prebuilt llama.cpp for it."""
    system = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}.get(platform.system())
    machine = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower())
    key = f"{system}-{machine}-{'cuda' if device == 'gpu' else 'cpu'}"
    return key if key in BUILDS else None


def _safeExtract(archive, folder):
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as file:
            for name in file.namelist():
                if not (folder / name).resolve().is_relative_to(folder.resolve()):
                    raise OSError(f"Unsafe path {name!r} in {archive.name}.")
            file.extractall(folder)
        return
    if not hasattr(tarfile, "data_filter"):
        raise OSError("This version of Python cannot extract an archive safely. Install its latest update, or set "
                      "PAMI_LLAMA_SERVER to a llama-server on this computer.")
    root = folder.resolve()

    def inside(path):
        return path.resolve().is_relative_to(root)

    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            escapes = not inside(folder / member.name)
            if member.issym():                         # a symbolic link is resolved from its own folder
                escapes = escapes or not inside((folder / member.name).parent / member.linkname)
            elif member.islnk():                       # a hard link names a member of the archive
                escapes = escapes or not inside(folder / member.linkname)
            if escapes:
                raise OSError(f"Unsafe path {member.name!r} in {archive.name}.")
        tar.extractall(folder, filter="data")


def archiveFile(url):
    """The file into which an archive of llama.cpp is downloaded."""
    return cacheFolder() / "llama.cpp" / "download" / url.rsplit("/", 1)[1]


def llamaServer(device="cpu", download=True, progress=False):
    """The path of the llama-server program.

    The program is looked up in this order: the environment variable ``PAMI_LLAMA_SERVER``, a ``llama-server`` on the
    ``PATH``, and the build that PAMI downloads into ``~/.cache/pami/llama.cpp`` (Linux, Windows and Apple silicon).

    Parameters
    ----------
    device : str, default='cpu'
        ``'cpu'`` or ``'gpu'``; on a GPU the CUDA build is used.
    download : bool, default=True
        Download and verify the build if it is missing.
    progress : bool or collections.abc.Callable, default=False
        As in :func:`modelFiles`.

    Returns
    -------
    pathlib.Path
        The program.

    Raises
    ------
    FileNotFoundError
        If no program is found and PAMI has no build for this platform, or ``download`` is False.
    OSError
        If the download fails or its SHA-256 does not match.
    """
    configured = os.environ.get("PAMI_LLAMA_SERVER")
    if configured:
        if not Path(configured).is_file():
            raise FileNotFoundError(f"PAMI_LLAMA_SERVER is {configured!r}, which is not a file.")
        return Path(configured)
    onPath = shutil.which("llama-server")
    if onPath and device == "cpu":
        return Path(onPath)
    key = buildFor(device)
    if key is None:
        if onPath:
            return Path(onPath)
        raise FileNotFoundError("PAMI has no prebuilt llama.cpp for this platform: install llama.cpp "
                                "(https://github.com/ggml-org/llama.cpp), and put llama-server on the PATH or set "
                                "PAMI_LLAMA_SERVER.")
    build = BUILDS[key]
    folder = cacheFolder() / "llama.cpp" / build.name
    program = "llama-server.exe" if key.startswith("windows") else "llama-server"
    found = sorted(folder.rglob(program)) if folder.exists() else []
    if found:
        return found[0]
    if not download:
        raise FileNotFoundError(f"llama.cpp ({build.name}) is not downloaded.")
    staging = folder.with_name(folder.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for url, sha256, size in ((build.url, build.sha256, build.size), *build.extra):
        archive = _fetch(url, archiveFile(url), sha256, size, progress)
        _safeExtract(archive, staging)
    staging.replace(folder)
    return sorted(folder.rglob(program))[0]
