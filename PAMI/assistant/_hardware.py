"""Detection of the processors and memory of the machine, and the choice of a backend and a quantization."""

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass

_GiB = 1024 ** 3
# Memory kept free besides the weights: the KV cache of a 16K-token context, the server and the Python process.
HEADROOM = 6 * _GiB


@dataclass(frozen=True)
class Hardware:
    """The resources of the machine that decide which backend and which quantization PAMI.assistant uses.

    Attributes
    ----------
    cores : int
        Number of logical processors.
    totalMemory : int
        Physical memory in bytes.
    availableMemory : int
        Memory available to a new process, in bytes.
    gpus : tuple of (str, int)
        Name and memory in bytes of each NVIDIA GPU that ``nvidia-smi`` reports.
    system : str
        ``platform.system()`` and ``platform.machine()``, for example ``'Linux-x86_64'``.
    """

    cores: int
    totalMemory: int
    availableMemory: int
    gpus: tuple
    system: str

    @property
    def gpuMemory(self):
        """Memory of the largest GPU in bytes, or 0 without a GPU."""
        return max((memory for _, memory in self.gpus), default=0)


def _nvidiaGpus():
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return ()
    try:
        output = subprocess.run([tool, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    gpus = []
    for line in output.splitlines():
        name, _, memory = line.rpartition(",")
        if name and memory.strip().isdigit():
            gpus.append((name.strip(), int(memory) * 1024 ** 2))
    return tuple(gpus)


def detect():
    """Detect the processors, the memory and the NVIDIA GPUs of this machine.

    Returns
    -------
    Hardware
        The resources of the machine.
    """
    import psutil
    memory = psutil.virtual_memory()
    return Hardware(cores=os.cpu_count() or 1, totalMemory=memory.total, availableMemory=memory.available,
                    gpus=_nvidiaGpus(), system=f"{platform.system()}-{platform.machine()}")


def _size(files):
    return sum(size for _, size, _ in files)


def chooseQuantization(model, hardware, device="auto"):
    """Choose the device and the largest quantization of ``model`` that fits in the memory of ``hardware``.

    On a GPU the weights must fit in the memory of the largest GPU, so that every layer runs on it; on a CPU they
    must fit in the available memory. :data:`HEADROOM` is kept free in both cases.

    Parameters
    ----------
    model : PAMI.assistant._registry.Model
        The model whose quantizations are considered.
    hardware : Hardware
        The machine, as :func:`detect` returns it.
    device : str, default='auto'
        ``'cpu'``, ``'gpu'`` or ``'auto'``, which takes the GPU when the model fits in its memory.

    Returns
    -------
    tuple of (str, str)
        The device, ``'cpu'`` or ``'gpu'``, and the name of the quantization.

    Raises
    ------
    ValueError
        If ``device`` is not one of the three values, if ``'gpu'`` is asked for on a machine without an NVIDIA GPU,
        or if no quantization fits in the memory.
    """
    if device not in ("auto", "cpu", "gpu"):
        raise ValueError(f"device must be 'auto', 'cpu' or 'gpu', not {device!r}.")
    ordered = sorted(model.quantizations.items(), key=lambda item: _size(item[1]))
    if device in ("auto", "gpu") and hardware.gpus:
        fitting = [name for name, files in ordered if _size(files) + HEADROOM <= hardware.gpuMemory]
        if fitting:
            return "gpu", fitting[-1]
    if device == "gpu":
        if not hardware.gpus:
            raise ValueError("device='gpu' needs an NVIDIA GPU, and nvidia-smi reports none.")
        smallest = _size(ordered[0][1])
        raise ValueError(f"No quantization of {model.name} fits in {hardware.gpuMemory / _GiB:.1f} GiB of GPU "
                         f"memory (the smallest needs {(smallest + HEADROOM) / _GiB:.1f} GiB).")
    fitting = [name for name, files in ordered if _size(files) + HEADROOM <= hardware.availableMemory]
    if not fitting:
        smallest = _size(ordered[0][1])
        raise ValueError(f"No quantization of {model.name} fits in the {hardware.availableMemory / _GiB:.1f} GiB of "
                         f"available memory (the smallest needs {(smallest + HEADROOM) / _GiB:.1f} GiB); choose a "
                         f"smaller model or connect to a server with Assistant(url=...).")
    return "cpu", fitting[-1]
