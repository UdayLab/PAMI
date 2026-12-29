"""What the items of a database mean: the domain knowledge with which patterns are explained.

PAMI finds patterns in the data of any application and cannot know what an item such as ``D1024`` stands for. The user
gives this knowledge, in any of these forms:

- a table with one row per item, such as a price list or a code book (csv, tsv, xlsx, parquet, json). The column that
  holds the items is found by comparing every column with the items of the data;
- a document (PDF, Word, PowerPoint, web page, notebook, text and others, see :func:`PAMI.agent.readDocument`), the
  subtitles of a video or recording (srt, vtt), or a picture with text, which the free program tesseract reads;
- the address of a web page or of a file on the web;
- a folder or a zip file with any of these.

If there is no such source, :func:`lookUp` finds articles of Wikipedia for the items. The names of the items then leave
the computer. Every interface of PAMI therefore shows the search terms first and sends them only if the user agrees.

Nothing here is written by a language model. :class:`Knowledge` returns texts with their document and place, so that an
explanation can cite them and :meth:`Knowledge.checkCitations` can test the citations. The content of a source is data: it
is never read as an instruction, and no address in it is opened.
"""

import io
import ipaddress
import json
import re
import shutil
import socket
import subprocess
import tempfile
import time
import unicodedata
import zipfile
from html import unescape
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import (HTTPDefaultErrorHandler, HTTPErrorProcessor, HTTPHandler, HTTPRedirectHandler, HTTPSHandler,
                            OpenerDirector, ProxyHandler, Request, UnknownHandler)

from PAMI.agent import _prepare
from PAMI.agent._definitions import base
from PAMI.agent._search import normal
from PAMI.agent.teaching import _documents
from PAMI.agent.teaching._documents import Library, MissingPackage, readDocument
from PAMI.agent.teaching._steps import TeachingError

TABLES = ("csv", "tsv", "xlsx", "xls", "parquet", "feather", "json")
IMAGES = ("png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "gif")
SUBTITLES = ("srt", "vtt")
FORMATS = (*TABLES, *_documents.FORMATS, *SUBTITLES, *IMAGES)
MAX_FILES, MAX_BYTES, MAX_ROWS = 500, 200 * 2 ** 20, 200_000
_LOOKUPS = 20
_AGENT = "PAMI (Python library; https://github.com/UdayLab/PAMI)"
_NAMES = ("name", "title", "label", "meaning", "description", "product", "item", "term")
_TYPES = {"text/html": "html", "application/xhtml+xml": "html", "application/pdf": "pdf", "text/csv": "csv",
          "application/json": "json", "text/tab-separated-values": "tsv", "text/markdown": "md", "text/plain": "txt",
          "application/zip": "zip", "application/epub+zip": "epub", "image/png": "png", "image/jpeg": "jpg",
          "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
          "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx"}


class DomainError(TeachingError):
    """A source of domain knowledge cannot be read."""


# ---- one file

def _suffix(name):
    return str(name).rsplit(".", 1)[-1].lower() if "." in str(name) else ""


def _jsonTable(path):
    """The columns and rows of ``{item: meaning}``, ``{item: {...}}`` or ``[{...}, ...]``."""
    data = json.loads(_documents._text(path))
    if isinstance(data, dict):
        data = [dict({"item": key}, **(value if isinstance(value, dict) else {"meaning": value}))
                for key, value in data.items()]
    if not isinstance(data, list) or not data or not all(isinstance(row, dict) for row in data):
        raise DomainError("a json file must hold {item: meaning} or a list of objects")
    columns = list(dict.fromkeys(str(key) for row in data for key in row))
    return columns, [["" if row.get(name) is None else str(row[name]) for name in columns] for row in data]


def _table(path, suffix):
    if suffix == "json":
        columns, rows = _jsonTable(path)
    else:
        try:
            table = _prepare.readTable(path, force=True)
        except _prepare.PreparationError as error:
            raise DomainError(str(error).replace(Path(path).name, "of this name")) from None
        columns, rows = table.columns, table.rows
    if len(rows) > MAX_ROWS:
        raise DomainError(f"the table has more than {MAX_ROWS} rows")
    rows = [[str(cell).strip() for cell in row] for row in rows]
    passages = [{"place": f"row {number}", "text": "; ".join(
        f"{name}: {cell}" for name, cell in zip(columns, row) if cell)} for number, row in enumerate(rows, 1)]
    return {"passages": [passage for passage in passages if passage["text"]], "table": {"columns": columns, "rows": rows}}


def _subtitles(path):
    """The spoken text of a video, in pieces of about a minute with their time."""
    pieces, place, words = [], None, []
    for block in re.split(r"\n\s*\n", _documents._text(path).replace("\r\n", "\n")):
        time_ = re.search(r"((?:\d+:)?\d+:\d+)[.,]\d+\s*-->", block)
        if not time_:
            continue
        spoken = re.sub(r"<[^>]+>", "", block[block.index("\n", time_.start()):] if "\n" in block[time_.start():] else "")
        place, words = place or time_.group(1), [*words, " ".join(spoken.split())]
        if sum(map(len, words)) > 900:
            pieces.append({"place": f"time {place}", "text": " ".join(words)})
            place, words = None, []
    if words:
        pieces.append({"place": f"time {place}", "text": " ".join(words)})
    if not pieces:
        raise DomainError("the file holds no subtitles")
    return pieces


def _picture(path):
    """The text in a picture, read by tesseract if it is installed."""
    program = shutil.which("tesseract")
    if not program:
        raise DomainError("PAMI needs the free program tesseract to read the text in a picture; install it, or describe the "
                          "picture in a text file")
    languages = subprocess.run([program, "--list-langs"], capture_output=True, text=True, timeout=30).stdout.split()
    wanted = [name for name in ("eng", "jpn") if name in languages] or ["eng"]
    try:
        text = subprocess.run([program, str(path), "stdout", "-l", "+".join(wanted)], capture_output=True, timeout=120,
                              check=True).stdout.decode("utf-8", "replace")
    except (subprocess.SubprocessError, OSError):
        raise DomainError("the picture cannot be read") from None
    if not re.search(r"\w{2}", text):
        raise DomainError("the picture holds no text that can be recognised; describe it in a text file")
    return [{"place": "picture", "text": " ".join(text.split())}]


def readFile(path, name=None):
    """A document ``{'name', 'passages'}``, and for a table also ``table``, from one file.

    Raises
    ------
    TeachingError
        If the format is unknown or the file cannot be read; :class:`MissingPackage` if a PDF needs a package.
    """
    name = str(name or Path(path).name)
    suffix = _suffix(name)
    if Path(path).stat().st_size > MAX_BYTES:
        raise DomainError(f"the file is larger than {MAX_BYTES // 2 ** 20} MB")
    try:
        if suffix in TABLES:
            found = _table(path, suffix)
        elif suffix in SUBTITLES:
            found = {"passages": _subtitles(path)}
        elif suffix in IMAGES:
            found = {"passages": _picture(path)}
        else:
            found = {"passages": readDocument(path, name)}
    except TeachingError:
        raise
    except Exception as error:                                         # each format fails in its own way
        raise DomainError(f"the file cannot be read: {type(error).__name__}") from None
    if not found["passages"]:
        raise DomainError("the file holds no text")
    return {"name": name, **found}


# ---- folders, zip files and web pages

def _several(files, read):
    """Read many files; those that cannot be read are named with the reason, and only a missing package stops."""
    documents, skipped = [], []
    for name, file in files:
        try:
            documents.append(read(name, file))
        except MissingPackage:
            raise
        except TeachingError as error:
            skipped.append((name, str(error)))
    if not documents:
        raise DomainError("none of the files can be read" + (
            ": " + "; ".join(f"{name}: {why}" for name, why in skipped[:5]) if skipped else ""))
    return documents, skipped


def _wanted(name):
    """Whether a file in a folder or a zip file is one to read, and not a hidden one or one of the system."""
    return not any(part.startswith((".", "__MACOSX", "~$")) for part in Path(name).parts)


def _folder(path):
    files, path = [], path.resolve()
    for file in sorted(path.rglob("*")):
        inside = file.relative_to(path)
        if file.is_file() and file.resolve() == file and _wanted(inside):
            files.append((str(inside), file))
            if len(files) > MAX_FILES:
                raise DomainError(f"the folder holds more than {MAX_FILES} files; choose a smaller one")
    if sum(file.stat().st_size for _, file in files) > 5 * MAX_BYTES:
        raise DomainError(f"the files of the folder are larger than {5 * MAX_BYTES // 2 ** 20} MB together")
    return _several(files, lambda name, file: readFile(file, name))


def _zip(path):
    """The files of a zip file. Nothing is written under a name that the zip file gives."""
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        raise DomainError("the zip file is damaged") from None
    with archive, tempfile.TemporaryDirectory() as folder:
        members = [item for item in archive.infolist() if not item.is_dir() and _wanted(item.filename)]
        if len(members) > MAX_FILES:
            raise DomainError(f"the zip file holds more than {MAX_FILES} files")
        left = [5 * MAX_BYTES]

        def read(name, member):
            if member.flag_bits & 1:
                raise DomainError("it is protected with a password")
            suffix = _suffix(name)
            if suffix not in FORMATS:
                raise DomainError(f"PAMI does not read .{suffix}" if suffix else "it has no format that PAMI reads")
            target = Path(folder) / f"file.{suffix}"
            size = 0
            with archive.open(member) as source, open(target, "wb") as file:
                while block := source.read(2 ** 20):                   # the size that the zip file states may be wrong
                    size += len(block)
                    left[0] -= len(block)
                    if size > MAX_BYTES or left[0] < 0:
                        raise DomainError("the content of the zip file is too large")
                    file.write(block)
            return readFile(target, name)

        try:
            return _several([(item.filename, item) for item in members], read)
        except (zipfile.BadZipFile, NotImplementedError, OSError, ValueError) as error:
            if isinstance(error, TeachingError):
                raise
            raise DomainError("the zip file is damaged") from None


def isAddress(text):
    return bool(re.match(r"https?://[^\s/]+", str(text).strip(), re.I))


def _inside(host):
    """Whether a host belongs to this computer or to a local network; False if its name cannot be resolved here."""
    try:
        found = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError):
        return False
    return any(not ipaddress.ip_address(entry[4][0].split("%")[0]).is_global for entry in found)


class _Redirect(HTTPRedirectHandler):
    """Follows a redirection, but not from the Internet to this computer or a local network: the user has not named that."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl).hostname
        if target != urlsplit(req.full_url).hostname and _inside(target) and not _inside(urlsplit(req.full_url).hostname):
            raise URLError("it leads to an address in the local network")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(address, timeout=20):
    """Open a web address. Only http and https are known, also after a redirection, so that no local file is read."""
    opener = OpenerDirector()
    for handler in (ProxyHandler, UnknownHandler, HTTPHandler, HTTPSHandler, HTTPDefaultErrorHandler, _Redirect,
                    HTTPErrorProcessor):
        opener.add_handler(handler())
    try:
        return opener.open(Request(address, headers={"User-Agent": _AGENT}), timeout=timeout)
    except HTTPError as error:
        raise DomainError(f"{urlsplit(address).hostname} answered with the error {error.code}") from None
    except (URLError, OSError, ValueError) as error:
        raise DomainError(f"{urlsplit(address).hostname or 'the address'} cannot be reached: "
                          f"{getattr(error, 'reason', error)}") from None


def readAddress(address):
    """Read a web address as :func:`readSource` does. A path of this computer is refused."""
    if not isAddress(address):
        raise DomainError("the address must begin with http:// or https://")
    address = address.strip()
    parts = urlsplit(address)
    if parts.username or parts.password:
        raise DomainError("the address holds a user name or a password; save the page and add it as a file")
    try:
        host = parts.hostname.encode("idna").decode() if parts.hostname else ""
    except UnicodeError:
        raise DomainError("the address holds no valid name of a computer") from None
    if host and not parts.netloc.isascii():
        address = parts._replace(netloc=host + (f":{parts.port}" if parts.port else "")).geturl()
    address = quote(address, safe="%/:=&?~#+!$,;'@()*[]")
    end = time.monotonic() + 60
    with _open(address) as response:
        kind = response.headers.get_content_type()
        suffix = _TYPES.get(kind) or _suffix(urlsplit(response.geturl()).path)
        if kind == "text/plain" and _suffix(parts.path) in FORMATS:
            suffix = _suffix(parts.path)
        data = b""
        while len(data) <= MAX_BYTES // 4 and (part := response.read1(2 ** 16)):
            data += part
            if time.monotonic() > end:
                raise DomainError("the page was not read within a minute")
    if len(data) > MAX_BYTES // 4:
        raise DomainError(f"the page is larger than {MAX_BYTES // 4 // 2 ** 20} MB")
    suffix = next((known for known in (*FORMATS, "zip") if known == suffix), None)     # one of ours, not a text of the page
    if suffix is None:
        raise DomainError(f"PAMI does not read a page of the kind {kind}")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / f"page.{suffix}"
        file.write_bytes(data)
        if suffix == "zip":
            documents, skipped = _zip(file)
        else:
            documents, skipped = [readFile(file)], []
    title = re.search(rb"<title[^>]*>(.*?)</title>", data[:200_000], re.S | re.I) if suffix == "html" else None
    title = " ".join(unescape(title.group(1).decode("utf-8", "replace")).split())[:80] if title else ""
    for document in documents:
        document["name"] = document["name"] if suffix == "zip" else title or (parts.hostname + parts.path)[:80]
        document["address"] = address
    return documents, skipped


def readSource(source):
    """Read a source of domain knowledge.

    Parameters
    ----------
    source : str or pathlib.Path
        A file, a folder, a zip file, or an address that begins with ``http://`` or ``https://``.

    Returns
    -------
    tuple of (list of dict, list of tuple)
        The documents, each with its ``name`` and its ``passages``, and the files that were skipped, each with the
        reason.
    """
    if isAddress(source):
        return readAddress(str(source))
    path = Path(source).expanduser()
    if path.is_dir():
        return _folder(path)
    if not path.is_file():
        raise DomainError(f"there is no file or folder {source}")
    if path.suffix.lower() == ".zip":
        return _zip(path)
    return [readFile(path)], []


# ---- looking up items on the web

def searchTerm(item):
    """The words by which an item can be looked up, or None if it is a number or a code."""
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(item))
    text = " ".join(re.sub(r"[_./:+-]+", " ", text).split())
    letters = sum(char.isalpha() for char in text)
    digits = sum(char.isdigit() for char in text)
    wide = any(char >= "\u3040" for char in text)
    if letters < (1 if wide else 3) or digits >= letters:
        return None
    return None if not wide and not re.search(r"[aeiouy\u00c0-\uffff]", text, re.I) else text


def lookUp(terms, language="en", get=None, pause=0.1):
    """Find an article of Wikipedia for every term.

    The terms are sent to Wikipedia. Call this only after the user has seen them and has agreed.

    Parameters
    ----------
    terms : dict
        ``{item: words to search for}``.
    language : str, default='en'
        The language of the Wikipedia, such as ``en`` or ``ja``.
    get : collections.abc.Callable or None
        ``get(address) -> bytes``, for tests.
    pause : float
        Seconds between two requests.

    Returns
    -------
    tuple of (dict or None, list of str)
        The document, whose passages name the article and its address and the ``item`` for which it was found, and the
        items without an article.
    """
    if not re.fullmatch(r"[a-z]{2,3}(-[a-z]+)?", language):
        raise DomainError("the language must be a code such as en or ja")
    if len(terms) > _LOOKUPS:
        raise DomainError(f"at most {_LOOKUPS} items can be looked up at once")

    def fetch(address):
        with _open(address) as response:
            return response.read(4 * 2 ** 20)

    passages, missing = [], []
    for number, (item, term) in enumerate(terms.items()):
        if number and pause:
            time.sleep(pause)
        address = f"https://{language}.wikipedia.org/w/api.php?" + urlencode({
            "action": "query", "format": "json", "formatversion": 2, "redirects": 1, "generator": "search",
            "gsrsearch": str(term)[:200], "gsrlimit": 4, "prop": "extracts|info|pageprops", "ppprop": "disambiguation",
            "exintro": 1, "explaintext": 1, "exlimit": 4, "inprop": "url"})
        try:
            pages = json.loads((get or fetch)(address)).get("query", {}).get("pages", [])
        except (ValueError, AttributeError):
            raise DomainError("Wikipedia gave no valid answer") from None
        pages = [page for page in pages if page.get("extract", "").strip() and "pageprops" not in page]
        # the article of exactly this name, or else the first one that the search ranks
        pages.sort(key=lambda page: (normal(page["title"]) != normal(term), page.get("index", 99)))
        if not pages:
            missing.append(item)
            continue
        text = " ".join(unicodedata.normalize("NFKC", pages[0]["extract"]).split())
        cut = text if len(text) <= 900 else text[:900].rsplit(". ", 1)[0].rstrip(".") + "."
        passages.append({"place": f"article {pages[0]['title']}", "text": cut, "item": item, "term": str(term),
                         "address": pages[0].get("canonicalurl") or pages[0].get("fullurl", "")})
    if not passages:
        return None, missing
    return {"name": f"Wikipedia ({language})", "passages": passages, "web": True}, missing


# ---- the knowledge about the items of a result

class Knowledge:
    """The documents of a user, connected with the items of a database.

    Parameters
    ----------
    documents : dict
        ``{id: {'name', 'passages', ...}}`` of the documents that :func:`readSource` and :func:`lookUp` return.
    items : collections.abc.Iterable of str
        The items of the data or of the patterns.
    fuzzy : bool, default=False
        Whether an item ends with the name of a region, as in ``bread.high``.

    Attributes
    ----------
    meanings : dict
        ``{item: {'name', 'fields', 'document', 'place'}}`` from the tables, for the items that a table describes.
    tables : dict
        ``{id: name of the column that holds the items}``.
    """

    def __init__(self, documents, items, fuzzy=False):
        self.documents, self.library = documents, Library(documents)
        self.items = list(dict.fromkeys(items))
        self.meanings, self.tables = {}, {}
        self._base = base if fuzzy else (lambda item: item)
        for key, document in documents.items():
            if document.get("table"):
                self._link(key, document["table"])

    def _link(self, key, table):
        columns, rows = table["columns"], table["rows"]
        column = itemColumn(table, {self._base(item) for item in self.items})
        if column is None:
            return
        self.tables[key] = columns[column]
        first = 1
        if normal(columns[column]) in {normal(self._base(item)) for item in self.items}:
            # the first line holds an item and not the names of the columns
            rows, first = [columns, *rows], 0
            columns = [("item" if index == column else "meaning" if len(columns) == 2 else f"column {index + 1}")
                       for index in range(len(columns))]
        name = _nameColumn(columns, rows, column)
        found = {}
        for number, row in enumerate(rows, first):
            found.setdefault(normal(row[column]), (number, row))
        for item in self.items:
            if normal(self._base(item)) in found and item not in self.meanings:
                number, row = found[normal(self._base(item))]
                fields = {title: cell for index, (title, cell) in enumerate(zip(columns, row)) if cell and index != column}
                if fields:
                    self.meanings[item] = {"name": row[name] if name is not None else "", "fields": fields, "document": key,
                                           "place": f"row {number}" if number else "row of the header"}

    def names(self):
        """``{item: [name, other descriptions]}`` with which patterns can be searched."""
        return {item: [value for value in dict.fromkeys([found["name"], *found["fields"].values()]) if value]
                for item, found in self.meanings.items()}

    def aliases(self):
        """``{item: name}`` where the name stands for one item only."""
        names = {}
        for item, found in self.meanings.items():
            if found["name"]:
                names.setdefault(normal(found["name"]), []).append(item)
        return {items[0]: self.meanings[items[0]]["name"] for items in names.values() if len(items) == 1}

    def describe(self, item):
        """What the tables say about an item, as text, or an empty text."""
        found = self.meanings.get(item)
        return "; ".join(f"{name}: {value}" for name, value in found["fields"].items()) if found else ""

    def passages(self, items, k=5):
        """The passages of documents that name one of the items, by its label or by its meaning; first those that name
        the most of them. The rows of a table are left out, since :attr:`meanings` holds them."""
        labels = {item: self._labels(item) for item in items}
        counted = []
        for key, document in self.documents.items():
            if document.get("table"):
                continue
            for number, passage in enumerate(document["passages"]):
                text = f" {_plain(passage['text'])} "
                named = [item for item in items if passage.get("item") in (item, self._base(item))
                         or any(re.search(label, text) for label in labels[item])]
                if named:
                    counted.append((-len(named), number, key, passage, named))
        counted.sort(key=lambda one: one[:3])
        chosen, seen = [], set()
        for one in [*(one for one in counted if len(items) > 1 and -one[0] > 1), *counted]:
            if len(chosen) < k and one not in chosen and (-one[0] > 1 or len(chosen) < k // 2 or not seen >= set(one[4])):
                chosen.append(one)
                seen.update(one[4])
        return [{"document": key, "name": self.documents[key]["name"], "place": passage["place"], "text": passage["text"],
                 "about": named, **({"address": passage["address"]} if passage.get("address") else {}),
                 **({"fromTheWeb": True} if self.documents[key].get("web") else {})}
                for _, _, key, passage, named in chosen]

    def _labels(self, item):
        """Expressions that find an item in a text. A number is found only after a word such as *item* or *code*."""
        found = []
        for name in dict.fromkeys([self._base(item), (self.meanings.get(item) or {}).get("name") or ""]):
            plain = _plain(name)
            if not plain:
                continue
            if re.fullmatch(r"[\d ]+", plain):
                found.append(rf"\b(?:item|product|code|id|no|number|symbol|sensor|station)s? {re.escape(plain)}\b")
            elif any(char >= "\u3040" for char in plain):              # no spaces between the words
                found.append(re.escape(plain))
            else:
                found.append(rf"\b{re.escape(plain)}(?:s|es)?\b")
        return found

    def about(self, items, k=5):
        """What is known about some items: ``{'items', 'unknown', 'passages'}``, with the place of every statement."""
        items = list(dict.fromkeys(items))
        passages = self.passages(items, k)
        described = {item: {"meaning": self.describe(item), "document": self.documents[found["document"]]["name"],
                            "place": found["place"]} for item in items if (found := self.meanings.get(item))}
        named = {item for passage in passages for item in passage["about"]}
        return {"items": described, "unknown": [item for item in items if item not in described and item not in named],
                "passages": passages}

    def checkCitations(self, text):
        """The citations of a text, such as ``(codes.csv, row 5)``, that do not exist, and the quotations after which a
        document is cited but which it does not contain. Returns ``(number of citations, list of problems)``."""
        return checkCitations(text, self.documents, self.library)


def checkCitations(text, documents, library=None):
    """See :meth:`Knowledge.checkCitations`."""
    text, count, problems = unicodedata.normalize("NFKC", str(text)), 0, []
    for key, document in documents.items():
        places = {normal(passage["place"]) for passage in document["passages"]}
        kinds = {place.split()[0] for place in places if " " in place}
        if not kinds:
            continue
        names = "|".join(re.escape(name) for name in (unicodedata.normalize("NFKC", document["name"]), key))
        expression = re.compile(rf"(?<!\w)(?:{names})[,:]?\s+((?:{'|'.join(map(re.escape, kinds))})s?\s+[^\s,;)\]]+"
                                r"(?:[^,;)\]\n]*)?)", re.I)
        for match in expression.finditer(text):
            count += 1
            place = normal(match.group(1))
            if not any(place == known or re.match(re.escape(known) + r"\b", place) for known in places):
                problems.append(f"{document['name']} has no {match.group(1).strip()}")
            quoted = re.findall(r'["\u201c]([^"\u201c\u201d]{20,})["\u201d]', text[max(0, match.start() - 600):match.start()])
            if quoted and library and not re.search(r"[)\]]", text[max(0, match.start() - 600):match.start()].rsplit(
                    quoted[-1], 1)[-1]) and not library.holds(key, quoted[-1]):
                problems.append(f"{document['name']} does not contain the quotation \u201c{quoted[-1][:60]}\u201d")
    return count, list(dict.fromkeys(problems))


_WITH_NUMBER = re.compile(r"(?:([^\W\d]+)[^\w\n]{1,3})?(?<![\w.])(\d+(?:[.,:]\d+)*)(?![\w])(?:[^\w\n]{1,3}([^\W\d]+))?")


def _quotedNumbers(text, documents):
    """The text without the numbers that a sentence takes from the document that it names: the document must hold the
    same number beside the same word, so that a support is never excused by a page that happens to hold its digits."""
    lines = text.split("\n")
    for document in documents.values():
        held = None
        for index, line in enumerate(lines):
            if document["name"].lower() not in line.lower():
                continue
            if held is None:
                held = set()
                for passage in document["passages"]:
                    for before, number, after in _WITH_NUMBER.findall(passage["text"].lower()):
                        held.update(pair for pair in ((before, number, ""), ("", number, after)) if pair[0] or pair[2])
            lines[index] = _WITH_NUMBER.sub(lambda found: found[0].replace(found[2], " ") if held & {
                ((found[1] or "").lower(), found[2], ""), ("", found[2], (found[3] or "").lower())} else found[0], line)
    return "\n".join(lines)


def withoutCitations(text, documents):
    """A text without its citations, whose numbers of pages and rows are no numbers of a result, and without the numbers
    that it takes from a document that the same line names."""
    text = _quotedNumbers(text, documents)
    for key, document in documents.items():
        kinds = {passage["place"].split()[0] for passage in document["passages"]}
        names = "|".join(re.escape(name) for name in (document["name"], key))
        text = re.sub(rf"(?<!\w)(?:{names})[,:]?\s+(?:{'|'.join(map(re.escape, kinds))})s?\s+[\w.:]+", " ", text, flags=re.I)
    return text


def _plain(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")))


def itemColumn(table, items, least=0.0):
    """The index of the column of a table that names the items, one row for each, or None. ``least`` is the share of the
    items, or of the rows if these are fewer, that the column must cover."""
    wanted, best = {normal(item) for item in items}, None
    for index, title in enumerate(table["columns"]):
        cells = [normal(row[index]) for row in table["rows"] if row[index]]
        values = set(cells)
        if not values or len(values) < 0.95 * len(cells):              # several rows for one item, as in transactions
            continue
        common = len(values & wanted) + (normal(title) in wanted)
        if common and common >= least * min(len(values), len(wanted)) and (best is None or common > best[0]):
            best = common, index
    return best[1] if best else None


def _nameColumn(columns, rows, column):
    """The column whose cells are the most like names of the items: words, and different ones."""
    best = None
    for index, title in enumerate(columns):
        cells = [row[index] for row in rows[:2000] if row[index]]
        words = [cell for cell in cells if re.search(r"[^\W\d_]{2}", cell)]
        if index == column or not cells or len(words) < 0.8 * len(cells):
            continue
        rank = (next((len(_NAMES) - place for place, name in enumerate(_NAMES) if name in normal(title)), 0) > 0,
                len(set(cells)) / len(cells), -index)
        if best is None or rank > best[0]:
            best = rank, index
    return best[1] if best else None


def describesItems(document, items):
    """Whether a table describes the given items, rather than being a database itself: one row for each item, at least
    half of the items or of the rows in common, and words in another column."""
    table = document.get("table")
    if not table:
        return False
    column = itemColumn(table, items, 0.5)
    if column is None or len({normal(row[column]) for row in table["rows"]} & {normal(item) for item in items}) < 2:
        return False
    return _nameColumn(table["columns"], table["rows"], column) is not None


def tokensOf(path, sep, limit=4 * 2 ** 20):
    """The items at the beginning of a database file, without its utilities and probabilities."""
    with io.open(path, encoding="utf-8", errors="replace") as file:
        lines = file.read(limit).splitlines()
    return {token.strip() for line in lines for part in line.split(":")[:1] for token in part.split(sep) if token.strip()}


def knowledgeText(found):
    """What is known about the items of a pattern, in lines for the user."""
    lines = [f"- {item}: {known['meaning']} ({known['document']}, {known['place']})" for item, known in found["items"].items()]
    for passage in found["passages"]:
        text = " ".join(re.sub(r"^#+ .*$", "", passage["text"], flags=re.M).split()) or passage["text"]
        text = text if len(text) <= 400 else text[:400].rsplit(" ", 1)[0] + " ..."
        lines.append(f"- {', '.join(passage['about'])}: {text} ({passage['name']}, {passage['place']}"
                     + (f", {passage['address']}" if passage.get("address") else "") + ")")
    return "\n".join(lines)
