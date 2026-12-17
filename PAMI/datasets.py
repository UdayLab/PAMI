"""Load named benchmark datasets from the PAMI dataset catalog."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from PAMI._datasetCatalog import CATALOG, SPACE_SEPARATED_TRANSACTIONS


_BASE_URL = "https://u-aizu.ac.jp/~udayrage/datasets/"


def _variants(kind):
    try:
        return CATALOG[kind]
    except KeyError:
        raise ValueError(f"Unknown dataset kind {kind!r}. Choose from {', '.join(CATALOG)}.") from None


def available(kind=None):
    """List dataset names, optionally restricted to a kind."""
    if kind is None:
        return sorted({name for variants in CATALOG.values() for name in variants})
    return sorted(_variants(kind))


def load(name, kind="transactional"):
    """Download once and return the local file path for this dataset variant."""
    variants = _variants(kind)
    if name not in variants:
        kinds = [key for key, entries in CATALOG.items() if name in entries]
        if kinds:
            raise ValueError(f"{name!r} is available in these kinds: {', '.join(kinds)}.")
        raise ValueError(f"Unknown dataset {name!r}. See datasets.available().")

    source = variants[name]
    normalize = kind == "transactional" and name in SPACE_SEPARATED_TRANSACTIONS
    folder = Path.home() / ".cache" / "pami" / "datasets" / kind
    target = folder / (f"{name}.tsv" if normalize else Path(source).name)
    if target.is_file():
        return str(target)

    folder.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        request = Request(urljoin(_BASE_URL, source), headers={
            "User-Agent": "PAMI dataset loader (https://github.com/UdayLab/PAMI)"
        })
        with urlopen(request, timeout=60) as response:
            with NamedTemporaryFile(dir=folder, delete=False) as output:
                temporary = Path(output.name)
                if normalize:
                    received = 0
                    for line in response:
                        received += len(line)
                        output.write(b"\t".join(line.split()) + b"\n")
                else:
                    copyfileobj(response, output)
                    received = output.tell()
                length = response.headers.get("Content-Length")
                if not received or (length is not None and received != int(length)):
                    raise OSError(f"Incomplete download of {name!r} ({kind}).")
        temporary.replace(target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return str(target)
