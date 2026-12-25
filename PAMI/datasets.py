"""datasets: download the benchmark databases of the PAMI dataset catalog.

As ``sklearn.datasets`` and ``tensorflow_datasets`` do for machine learning, this module gives the benchmark
databases of pattern mining (Retail, Mushroom, T10I4D100K, Kosarak, air pollution, ...) by name. A database is
downloaded once into ``~/.cache/pami/datasets/<kind>/`` and its local path is returned, so that it can be passed as
``iFile`` to any miner of the matching family. :func:`available` lists the names of the databases and
:func:`load` downloads one and returns the path of its local file.
"""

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
    """List the names of the benchmark databases of the catalog.

    Parameters
    ----------
    kind : str or None, default=None
        Kind of database: ``'transactional'``, ``'temporal'``, ``'utility'``, ``'fuzzy'``, ``'spatiotemporal'`` or
        ``'uncertain'``. None lists the names of all kinds; a name available in several kinds is listed once.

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
    ValueError: Unknown dataset kind 'graph'. Choose from transactional, temporal, utility, fuzzy, spatiotemporal, uncertain.
    """
    if kind is None:
        return sorted({name for variants in CATALOG.values() for name in variants})
    return sorted(_variants(kind))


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
        Kind of database: ``'transactional'``, ``'temporal'``, ``'utility'``, ``'fuzzy'``, ``'spatiotemporal'`` or
        ``'uncertain'``.

    Returns
    -------
    str
        Path of the local file.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, or if ``name`` is not available in ``kind`` (the message lists the kinds that have it).
    OSError
        If the download fails or is incomplete (the received size differs from ``Content-Length``).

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
