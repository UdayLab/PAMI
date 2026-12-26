"""datasets: download the benchmark databases of the PAMI dataset catalog.

As ``sklearn.datasets`` and ``tensorflow_datasets`` do for machine learning, this module gives the benchmark
databases of pattern mining (Retail, Mushroom, T10I4D100K, Kosarak, air pollution, ...) by name. A database is
downloaded once into ``~/.cache/pami/datasets/<kind>/`` and its local path is returned, so that it can be passed as
``iFile`` to any miner of the matching family. A georeferenced database comes as an archive of the database and its
neighbourhood files; it is unpacked, and the path of its folder is returned. :func:`available` lists the names
of the databases and :func:`load` downloads one and returns the path of its local file.
"""

import warnings
import zipfile
from pathlib import Path
from shutil import copyfileobj, rmtree
from tempfile import NamedTemporaryFile
from urllib.parse import urljoin
from urllib.request import Request, urlopen

from PAMI._datasetCatalog import CATALOG, KIND_ALIASES, SPACE_SEPARATED_TRANSACTIONS


_BASE_URL = "https://u-aizu.ac.jp/~udayrage/datasets/"


def _kind(kind):
    """The kind name of the catalog, after replacing a deprecated kind name of an earlier release."""
    if kind in KIND_ALIASES:
        warnings.warn(f"The dataset kind {kind!r} is deprecated; use {KIND_ALIASES[kind]!r}.", DeprecationWarning,
                      stacklevel=3)
        return KIND_ALIASES[kind]
    return kind


def _unpack(archive, folder):
    """Unpack a zip archive into folder, refusing members whose paths leave folder."""
    folder = folder.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.namelist():
            if not (folder / member).resolve().is_relative_to(folder):
                raise OSError(f"Unsafe path {member!r} in the archive {archive.name!r}.")
        zipped.extractall(folder)


def _variants(kind):
    try:
        return CATALOG[kind]
    except KeyError:
        raise ValueError(f"Unknown dataset kind {kind!r}. Choose from {', '.join(CATALOG)}.") from None


def available(kind=None):
    """List the names of the benchmark databases of the catalog.

    Parameters
    ----------
    kind : str or None, default=None
        Kind of database: ``'transactional'``, ``'temporal'``, ``'utility'``, ``'externalUtility'``,
        ``'fuzzyTransactional'``, ``'fuzzyTemporal'``, ``'georeferencedTransactional'``, ``'georeferencedTemporal'``
        or ``'uncertain'``. The kinds ``'fuzzy'`` and ``'spatiotemporal'`` of earlier releases are deprecated aliases
        of ``'fuzzyTransactional'`` and ``'georeferencedTemporal'``. None lists the names of all kinds; a name
        available in several kinds is listed once.

    Returns
    -------
    list of str
        The database names in alphabetical order.

    Raises
    ------
    ValueError
        If ``kind`` is not a kind of the catalog.

    See Also
    --------
    load : Download a database and return its local path.

    Examples
    --------
    >>> from PAMI import datasets
    >>> "Retail" in datasets.available("transactional")
    True
    >>> datasets.available("uncertain")  # doctest: +ELLIPSIS
    [...]
    >>> datasets.available("graph")
    Traceback (most recent call last):
        ...
    ValueError: Unknown dataset kind 'graph'. Choose from transactional, temporal, utility, externalUtility, fuzzyTransactional, fuzzyTemporal, georeferencedTransactional, georeferencedTemporal, uncertain.
    """
    if kind is None:
        return sorted({name for variants in CATALOG.values() for name in variants})
    return sorted(_variants(_kind(kind)))


def load(name, kind="transactional"):
    r"""Download a benchmark database once and return the path of the local file.

    The file is fetched from the PAMI dataset server (or from the source named in the catalog) into
    ``~/.cache/pami/datasets/<kind>/`` and later calls return the cached file without a download. The download is
    written to a temporary file and moved into place only if it is complete, so an interrupted download leaves no
    partial file. The transactional databases whose items are separated by spaces in the original source (for example
    the FIMI databases) are rewritten with tab separators and saved as ``<name>.tsv``, so that every transactional file
    uses the default separator ``sep='\t'`` of the miners.

    Parameters
    ----------
    name : str
        Name of the database, as listed by :func:`available`.
    kind : str, default='transactional'
        Kind of database: ``'transactional'``, ``'temporal'``, ``'utility'``, ``'externalUtility'``,
        ``'fuzzyTransactional'``, ``'fuzzyTemporal'``, ``'georeferencedTransactional'``, ``'georeferencedTemporal'``
        or ``'uncertain'``. The kinds ``'fuzzy'`` and ``'spatiotemporal'`` of earlier releases are deprecated aliases
        of ``'fuzzyTransactional'`` and ``'georeferencedTemporal'``.

    Returns
    -------
    str
        Path of the local file; for a georeferenced database, the path of the folder into which its archive was
        unpacked (``~/.cache/pami/datasets/<kind>/<name>/``), which holds the database and its neighbourhood files.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, or if ``name`` is not available in ``kind`` (the message lists the kinds that have it).
    OSError
        If the download fails or is incomplete (the received size differs from ``Content-Length``), or if an
        archive holds a path outside its folder.

    See Also
    --------
    available : List the database names.

    Examples
    --------
    >>> from PAMI import datasets
    >>> datasets.load("NoSuchDatabase")
    Traceback (most recent call last):
        ...
    ValueError: Unknown dataset 'NoSuchDatabase'. See datasets.available().

    A download needs network access:

    >>> path = datasets.load("Retail")  # doctest: +SKIP
    >>> from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    >>> miner = FPGrowth(path, minSup=0.01)  # doctest: +SKIP
    >>> miner.mine()  # doctest: +SKIP
    """
    kind = _kind(kind)
    variants = _variants(kind)
    if name not in variants:
        kinds = [key for key, entries in CATALOG.items() if name in entries]
        if kinds:
            raise ValueError(f"{name!r} is available in these kinds: {', '.join(kinds)}.")
        raise ValueError(f"Unknown dataset {name!r}. See datasets.available().")

    source = variants[name]
    normalize = kind == "transactional" and name in SPACE_SEPARATED_TRANSACTIONS
    folder = Path.home() / ".cache" / "pami" / "datasets" / kind
    archive = source.endswith(".zip")
    target = folder / (f"{name}.tsv" if normalize else Path(source).name)
    unpacked = folder / name
    if archive and unpacked.is_dir():
        return str(unpacked)
    if not archive and target.is_file():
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
        if archive:
            staging = folder / (name + ".partial")
            if staging.exists():
                rmtree(staging)
            _unpack(temporary, staging)
            staging.replace(unpacked)
            return str(unpacked)
        temporary.replace(target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return str(target)
