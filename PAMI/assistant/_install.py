"""What a download would fetch, whether this machine can take it, and the download itself.

A :class:`Plan` is made without any request to the network: it states the name, the licence, the size, the target folder
and the free disk space, so that the user can decide. Only :meth:`Plan.run` downloads, and every file is verified by its
SHA-256 (:mod:`PAMI.assistant._download`). The files go into the cache folder of the user, so that no administrator
rights are needed.
"""

import importlib
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from importlib.util import find_spec

from PAMI.assistant._download import (archiveFile, buildFor, cacheFolder, llamaServer, modelFiles, modelFolder,
                                      partialFile)
from PAMI.assistant._hardware import chooseQuantization, detect, memoryNeeded
from PAMI.assistant._registry import BUILDS, MODELS, Model

GiB = 1024 ** 3
_RESERVE = GiB                                                         # disk space that stays free
_UNPACKED = 4                                                          # size of an unpacked archive, at most

FRONTIER = ("Frontier models such as Claude, GPT and Gemini cannot be downloaded. They run at their provider and are "
            "used through an API with your own account and key; the provider bills you for the use. Open-weight "
            "models are free and run on this computer.")
REMOTE_DATA = ("A model on another computer receives your messages, saved notes and the description of the section of a chat, "
               "the names, columns and statistics of your datasets, the outcomes of your runs, and the patterns that it asks for, with the names of "
               "their items. The rows of your datasets are not sent, and PAMI asks you once before it sends any of "
               "this.")
OTHER_PROGRAMS = ("PAMI does not install system-wide programs. Ollama (https://ollama.com/download) and LM Studio "
                  "(https://lmstudio.ai/download) are installed from their own pages; PAMI then finds their models.")
PLUGIN = ("A plugin is a Python package that adds language models. Install it with pip, and it appears in this list; "
          "the guide to the chats in the documentation of PAMI shows how to write one.")


def gigabytes(size):
    """A size in the unit in which programs show downloads, for example ``'2.6 GiB'`` or ``'24 MiB'``."""
    return f"{size / GiB:.1f} GiB" if size >= 0.1 * GiB else f"{size / 1024 ** 2:.0f} MiB"


@dataclass(frozen=True)
class Plan:
    """A possible download of an open-weight model and of llama.cpp, the program that runs it.

    Attributes
    ----------
    model : PAMI.assistant._registry.Model or None
        The model; None for the program alone.
    quantization : str or None
        The version of the model.
    device : str
        ``'cpu'`` or ``'gpu'``.
    size : int
        Size of the weights in bytes.
    missing : int
        Bytes of the model and the program that still have to be downloaded.
    space : int
        Bytes of disk space that the download needs, with those of the unpacked program.
    free : int
        Free bytes on the disk of the target folder.
    folder : str
        The target folder.
    program : str or None
        The build of llama.cpp to download, or None if the program is there.
    problem : str
        Why the download is not possible, or an empty text.
    """

    model: Model | None
    quantization: str | None
    device: str
    size: int
    missing: int
    space: int
    free: int
    folder: str
    program: str | None
    problem: str

    @property
    def name(self):
        """Name of the model with its version, or of the program."""
        return f"{self.model.name} ({self.quantization})" if self.model else "llama.cpp"

    def lines(self):
        """What the user has to know before the download, as a list of sentences."""
        result = []
        if self.model:
            result += [f"Model: {self.name}. {self.model.description}",
                       f"Licence: {self.model.license}. Source: {self.model.source}, converted by "
                       f"https://huggingface.co/{self.model.repository}",
                       f"Weights: {gigabytes(self.size)}; about {gigabytes(memoryNeeded(self.size))} of memory while "
                       f"it runs on the {self.device.upper()} (an estimate)"]
        if self.program:
            result.append(f"Program: llama.cpp ({self.program}). Licence: MIT"
                          + (", and that of NVIDIA for the CUDA runtime" if self.device == "gpu" else "")
                          + ". Source: https://github.com/ggml-org/llama.cpp")
        result += [f"Still to download: {gigabytes(self.missing)}. Each file is verified by its SHA-256, and an "
                   "interrupted download is continued.",
                   f"Folder: {self.folder}", f"Free disk space: {gigabytes(self.free)}"]
        return result

    def check(self):
        """Raise ValueError if the download is not possible on this machine."""
        if self.problem:
            raise ValueError(self.problem)

    def run(self, progress=True):
        """Download and verify what is missing, and return the first file of the model, or the program.

        Parameters
        ----------
        progress : bool or collections.abc.Callable, default=True
            Print the progress on the standard error, or call the function with the number of new bytes.

        Raises
        ------
        ValueError
            If the machine cannot take the download.
        OSError
            If the download fails or a checksum does not match.
        """
        self.check()
        program = llamaServer(self.device, progress=progress)          # first: it is small, and shows a missing build
        return modelFiles(self.model, self.quantization, progress=progress)[0] if self.model else program


def _left(target, size):
    if target.exists():
        return 0
    partial = partialFile(target)
    return max(0, size - (partial.stat().st_size if partial.exists() else 0))


def _freeSpace(folder):
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free


def plan(name=None, quantization=None, device="auto", hardware=None):
    """Plan the download of a model and its program, without any request to the network.

    Parameters
    ----------
    name : str or None, default=None
        A model of :data:`PAMI.assistant.MODELS`; None plans the program alone.
    quantization : str or None, default=None
        The version of the model; None takes the largest one that fits in the memory.
    device : str, default='auto'
        ``'cpu'``, ``'gpu'`` or ``'auto'``.
    hardware : Hardware or None, default=None
        The machine; None detects it.

    Returns
    -------
    Plan
        The plan, whose ``problem`` says why the machine cannot take it.

    Raises
    ------
    ValueError
        If the model, the version or the device is not known.
    """
    hardware = hardware or detect()
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError(f"device must be 'auto', 'cpu' or 'gpu', not {device!r}.")
    model, problem, size, missing = None, "", 0, 0
    if name is None:
        device = "gpu" if device == "gpu" or device == "auto" and hardware.gpus else "cpu"
    else:
        if name not in MODELS:
            raise ValueError(f"Unknown model {name!r}; choose from {', '.join(MODELS)}.")
        model = MODELS[name]
        if quantization is not None and quantization not in model.quantizations:
            raise ValueError(f"{name} has no quantization {quantization!r}; choose from "
                             f"{', '.join(model.quantizations)}.")
        chosen = model if quantization is None else Model(name, model.repository, model.revision, model.license,
                                                          model.source, {quantization:
                                                                         model.quantizations[quantization]})
        try:
            device, quantization = chooseQuantization(chosen, hardware, device)
        except ValueError as error:
            quantization = quantization or next(iter(model.quantizations))
            needed = memoryNeeded(sum(size for _, size, _ in model.quantizations[quantization]))
            problem = str(error) if device == "gpu" else (
                f"it needs about {gigabytes(needed)} of free memory, and {gigabytes(hardware.availableMemory)} are "
                "available; closing other programs may help")
            device = "gpu" if device == "gpu" else "cpu"
        files = model.quantizations[quantization]
        size = sum(size for _, size, _ in files)
        missing = sum(_left(modelFolder(model) / "blobs" / sha256, size) for _, size, sha256 in files)
    space, program = missing, None
    try:
        llamaServer(device, download=False)
    except OSError as error:
        key = buildFor(device)
        if key is None:
            problem = problem or str(error)
        else:
            program, build = BUILDS[key].name, BUILDS[key]
            archives = [(build.url, build.size), *((url, size) for url, _, size in build.extra)]
            left = sum(_left(archiveFile(url), size) for url, size in archives)
            missing += left
            space += left + _UNPACKED * sum(size for _, size in archives)
    folder = cacheFolder()
    free = _freeSpace(folder)
    if not problem and space and space + _RESERVE > free:
        problem = (f"There is too little free disk space: {folder} has {gigabytes(free)}, and "
                   f"{gigabytes(space + _RESERVE)} are needed. Free some space, or set the environment variable "
                   "PAMI_CACHE to a folder on another disk.")
    return Plan(model, quantization, device, size, missing, space, free, str(folder), program, problem)


def plans(hardware=None, device="auto"):
    """The plans of all models of PAMI for a device, from the largest to the smallest; those that are not possible name
    the problem."""
    hardware = hardware or detect()
    return [plan(name, device=device, hardware=hardware) for name in MODELS]


def downloaded(model):
    """The quantizations of a model of the registry that are completely on this machine, the smallest first."""
    folder = modelFolder(model) / "blobs"
    return [name for name, files in model.quantizations.items() if all((folder / sha256).exists()
                                                                       for _, _, sha256 in files)]


def chooseVersion(name, hardware, device="auto"):
    """The device and the version (quantization) of a model for this machine: the largest version that is already
    downloaded and fits in the memory, or else the largest one that fits, as
    :func:`PAMI.assistant._hardware.chooseQuantization` returns it."""
    model = MODELS[name]
    present = {version: model.quantizations[version] for version in downloaded(model)}
    if present:
        try:
            return chooseQuantization(replace(model, quantizations=present), hardware, device)
        except ValueError:
            pass                                                       # what is there does not fit in the free memory
    return chooseQuantization(model, hardware, device)


def chooseModel(hardware, device="auto"):
    """The model to use when the user names none.

    A model that is already downloaded and fits in the memory comes first, so that nothing is downloaded without need;
    otherwise it is one that fits. Among several, the one that the benchmark of PAMI.assistant recorded as the best
    for this hardware is preferred, and then the largest.

    Raises
    ------
    ValueError
        If ``device`` is invalid, or no model fits in the memory.
    """
    from PAMI.assistant.benchmark import bestModel

    recorded = bestModel()
    names = sorted(MODELS, key=lambda name: name != recorded)          # stable: the others stay the largest first
    fitting, problem = [], None
    for name in names:
        try:
            version = chooseVersion(name, hardware, device)[1]
        except ValueError as error:
            problem = error                                            # that of the smallest model remains
            continue
        if version in downloaded(MODELS[name]):
            return name
        fitting.append(name)
    if not fitting:
        raise problem
    return fitting[0]


def missingPackage(package):
    """Whether an optional Python package is not installed."""
    return find_spec(package) is None


def installPackage(package):
    """Install a Python package with pip into the environment of this Python; the caller has asked the user before.

    Raises
    ------
    OSError
        If pip fails; the message quotes its last lines.
    """
    try:
        done = subprocess.run([sys.executable, "-m", "pip", "install", package], capture_output=True, text=True,
                              errors="replace", timeout=900, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise OSError(f"pip did not install {package} within 15 minutes.") from None
    if done.returncode:
        raise OSError(f"pip could not install {package}: {(done.stderr or done.stdout).strip()[-600:]}")
    importlib.invalidate_caches()
