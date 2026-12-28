"""Detection of the processors and memory of the machine, and the choice of a backend and a quantization."""

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

_GiB = 1024 ** 3
# Memory kept free at most besides the weights: the KV cache of the context, the server and the Python process.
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
    osName : str
        Name and version of the operating system, for example ``'Ubuntu 24.04.1 LTS'``.
    processor : str
        Name of the processor.
    otherGpus : tuple of (str, int)
        Name and memory of the AMD GPUs on Linux and of the GPU of Apple silicon, which uses the main memory. They are
        reported only: PAMI itself runs a model on an NVIDIA GPU or on the CPU.
    """

    cores: int
    totalMemory: int
    availableMemory: int
    gpus: tuple
    system: str
    osName: str = ""
    processor: str = ""
    otherGpus: tuple = ()

    @property
    def gpuMemory(self):
        """Memory of the largest GPU in bytes, or 0 without a GPU."""
        return max((memory for _, memory in self.gpus), default=0)


def _output(program, *arguments):
    """The output of a program of the system, or an empty text if it is missing or fails."""
    tool = shutil.which(program)
    if tool is None:
        return ""
    try:
        return subprocess.run([tool, *arguments], capture_output=True, text=True, errors="replace", timeout=30,
                              check=True, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _nvidiaGpus():
    gpus = []
    for line in _output("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits").splitlines():
        name, _, memory = line.rpartition(",")
        if name and memory.strip().isdigit():
            gpus.append((name.strip(), int(memory) * 1024 ** 2))
    return tuple(gpus)


def _amdGpus(folder="/sys/class/drm"):
    """The AMD GPUs that the driver of Linux reports; no tool of the vendor is needed."""
    gpus = []
    for device in sorted(Path(folder).glob("card[0-9]*/device")):
        try:
            if device.parent.name[4:].isdigit() and (device / "vendor").read_text().strip() == "0x1002":
                product = device / "product_name"
                name = product.read_text(errors="replace").strip() if product.is_file() else ""
                gpus.append((name or "AMD GPU", int((device / "mem_info_vram_total").read_text())))
        except (OSError, ValueError):
            continue
    return tuple(gpus)


def _osName():
    system = platform.system()
    if system == "Linux":
        try:
            return platform.freedesktop_os_release()["PRETTY_NAME"]
        except (OSError, KeyError):
            pass
    elif system == "Darwin":
        return f"macOS {platform.mac_ver()[0]}".strip()
    return f"{system} {platform.release()}" + (f" ({platform.version()})" if system == "Windows" else "")


def _processor():
    system, name = platform.system(), ""
    if system == "Linux":
        try:
            lines = Path("/proc/cpuinfo").read_text(errors="replace").splitlines()
            name = next((line.partition(":")[2] for line in lines if line.startswith("model name")), "")
        except OSError:
            pass
    elif system == "Darwin":
        name = _output("sysctl", "-n", "machdep.cpu.brand_string")
    elif system == "Windows":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])
        except (ImportError, OSError):
            pass
    return name.strip() or platform.processor() or platform.machine()


def detect():
    """Detect the operating system, the processors, the memory and the GPUs of this machine.

    Returns
    -------
    Hardware
        The resources of the machine.
    """
    import psutil
    memory = psutil.virtual_memory()
    system, processor = platform.system(), _processor()
    other = _amdGpus() if system == "Linux" else ()
    if (system, platform.machine()) == ("Darwin", "arm64"):
        other = ((f"{processor} GPU (shares the main memory)", memory.total),)
    return Hardware(cores=os.cpu_count() or 1, totalMemory=memory.total, availableMemory=memory.available,
                    gpus=_nvidiaGpus(), system=f"{system}-{platform.machine()}", osName=_osName(),
                    processor=processor, otherGpus=other)


def _size(files):
    return sum(size for _, size, _ in files)


def memoryNeeded(size):
    """An estimate of the memory in bytes that a model with ``size`` bytes of weights needs while it runs.

    The KV cache and the buffers grow with the model: a quarter of the weights and 1.5 GiB are added for them and for
    the Python process, but at most :data:`HEADROOM`.
    """
    return size + min(HEADROOM, size // 4 + 3 * _GiB // 2)


def deviceFor(size, hardware):
    """``'gpu'`` if a model with ``size`` bytes of weights fits in the memory of the NVIDIA GPU, else ``'cpu'``."""
    return "gpu" if memoryNeeded(size) <= hardware.gpuMemory else "cpu"


def chooseQuantization(model, hardware, device="auto"):
    """Choose the device and the largest quantization of ``model`` that fits in the memory of ``hardware``.

    On a GPU the weights must fit in the memory of the largest GPU, so that every layer runs on it; on a CPU they
    must fit in the available memory. The memory that :func:`memoryNeeded` adds to the weights is kept free in both
    cases.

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
        fitting = [name for name, files in ordered if memoryNeeded(_size(files)) <= hardware.gpuMemory]
        if fitting:
            return "gpu", fitting[-1]
    if device == "gpu":
        if not hardware.gpus:
            raise ValueError("device='gpu' needs an NVIDIA GPU, and nvidia-smi reports none.")
        smallest = _size(ordered[0][1])
        raise ValueError(f"No quantization of {model.name} fits in {hardware.gpuMemory / _GiB:.1f} GiB of GPU "
                         f"memory (the smallest needs {memoryNeeded(smallest) / _GiB:.1f} GiB).")
    fitting = [name for name, files in ordered if memoryNeeded(_size(files)) <= hardware.availableMemory]
    if not fitting:
        smallest = _size(ordered[0][1])
        raise ValueError(f"No quantization of {model.name} fits in the {hardware.availableMemory / _GiB:.1f} GiB of "
                         f"available memory (the smallest needs {memoryNeeded(smallest) / _GiB:.1f} GiB); choose a "
                         f"smaller model or connect to a server with Assistant(url=...).")
    return "cpu", fitting[-1]
