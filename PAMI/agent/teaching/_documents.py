"""Reading the user's teaching material: PDF, Word, PowerPoint, OpenDocument, EPUB, web pages, notebooks and text.

The text of a document is kept in short passages, each with its place, such as ``page 3``. A question finds its passages
by their words (BM25), so that a language model reads the few passages that matter and can name the page. The model is
not trained: it reads. Everything but PDF is read with the standard library; PDF needs the package ``pypdf``. Text that
is only a picture, such as a scanned page, is not recognised.
"""

import html
import json
import re
import subprocess
import sys
import unicodedata
import zipfile
from html.parser import HTMLParser
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree

from PAMI.agent.teaching._steps import TeachingError
from PAMI.assistant._knowledge import Index, Passage

PDF_PACKAGE = "pypdf"
_MAX_TEXT, _MAX_PART = 20_000_000, 200 * 2 ** 20
_PASSAGE = 1200


class MissingPackage(TeachingError):
    """A PDF needs a package that is not installed; ``package`` is its name."""

    def __init__(self):
        super().__init__(f"PAMI needs the free package {PDF_PACKAGE} to read a PDF: pip install {PDF_PACKAGE}")
        self.package = PDF_PACKAGE


# ---- formats

def _text(path):
    data = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "cp932", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue


def _part(archive, name):
    if archive.getinfo(name).file_size > _MAX_PART:
        raise TeachingError("a part of the document is too large")
    return archive.read(name)


def _xml(archive, name):
    data = _part(archive, name)
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:                    # Office writes none; it could expand without end
        raise TeachingError("the document contains declarations that PAMI does not read")
    return ElementTree.fromstring(data)


def _local(node):
    return node.tag.rsplit("}", 1)[-1] if isinstance(node.tag, str) else ""


def _attribute(node, name):
    return next((value for key, value in node.attrib.items() if key.rsplit("}", 1)[-1] == name), "")


def _runs(node):
    """The text of a paragraph of Word or PowerPoint, without deleted text and field codes."""
    parts = []
    for item in node.iter():
        kind = _local(item)
        if kind == "t":
            parts.append(item.text or "")
        elif kind in ("tab", "br", "cr"):
            parts.append(" ")
    return "".join(parts).strip()


def _word(path):
    sections, title, lines = [], "beginning", []
    with zipfile.ZipFile(path) as archive:
        body = next(iter(_xml(archive, "word/document.xml")))

        def walk(node):
            nonlocal title, lines
            for child in node:
                kind = _local(child)
                if kind == "p":
                    text = _runs(child)
                    style = next((_attribute(item, "val") for item in child.iter() if _local(item) == "pStyle"), "")
                    if text and re.match(r"(?i)(heading|title|berschrift|titre|\d$)", style):
                        sections.append((title, "\n".join(lines)))
                        title, lines = f"section {text[:80]}", [text]
                    elif text:
                        lines.append(text)
                elif kind == "tbl":
                    for row in child:
                        if _local(row) == "tr":
                            lines.append(" | ".join(_runs(cell) for cell in row if _local(cell) == "tc"))
                elif kind in ("sdt", "sdtContent"):
                    walk(child)

        walk(body)
    return [*sections, (title, "\n".join(lines))]


def _slides(path):
    with zipfile.ZipFile(path) as archive:
        names = sorted((name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)),
                       key=lambda name: int(re.search(r"\d+", name).group()))
        return [(f"slide {number}", "\n".join(filter(None, (_runs(p) for p in _xml(archive, name).iter()
                                                            if _local(p) == "p"))))
                for number, name in enumerate(names, 1)]


def _openDocument(path):
    sections, title, lines = [], "beginning", []
    with zipfile.ZipFile(path) as archive:
        for node in _xml(archive, "content.xml").iter():
            kind = _local(node)
            if kind in ("h", "p"):
                text = "".join(node.itertext()).strip()
                if kind == "h" and text:
                    sections.append((title, "\n".join(lines)))
                    title, lines = f"section {text[:80]}", []
                if text:
                    lines.append(text)
    return [*sections, (title, "\n".join(lines))]


_BLOCKS = frozenset(("p", "div", "li", "tr", "br", "section", "article", "table", "pre", "blockquote", "dt", "dd"))


class _Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections, self._title, self._parts, self._hidden, self._heading = [], "beginning", [], 0, None

    def handle_starttag(self, tag, attributes):
        if tag in ("script", "style", "nav"):
            self._hidden += 1
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading = []
        elif tag in _BLOCKS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav"):
            self._hidden = max(0, self._hidden - 1)
        elif re.fullmatch(r"h[1-6]", tag) and self._heading is not None:
            text = " ".join("".join(self._heading).split())
            self.sections.append((self._title, "".join(self._parts)))
            self._title, self._parts, self._heading = f"section {text[:80]}", [text, "\n"], None

    def handle_data(self, data):
        if not self._hidden:
            (self._parts if self._heading is None else self._heading).append(data)

    def result(self):
        return [*self.sections, (self._title, "".join(self._parts))]


def _html(text):
    page = _Page()
    page.feed(text)
    page.close()
    return page.result()


def _book(path):
    sections = []
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith((".xhtml", ".html", ".htm"))]
        for number, name in enumerate(names, 1):
            sections += [(f"part {number}, {place}", text) for place, text in
                         _html(_part(archive, name).decode("utf-8", "replace"))]
    return sections


def _markdown(text):
    sections, title, lines, code = [], "beginning", [], False
    for line in text.splitlines():
        code ^= line.lstrip().startswith("```")
        heading = None if code else re.match(r"#{1,6}\s+(.+)|\\(?:sub)*section\*?\{(.+?)\}", line)
        if heading:
            sections.append((title, "\n".join(lines)))
            title, lines = f"section {(heading[1] or heading[2]).strip()[:80]}", []
        lines.append(line)
    return [*sections, (title, "\n".join(lines))]


def _notebook(path):
    cells = json.loads(_text(path)).get("cells", [])
    return [(f"cell {number}", "".join(cell.get("source", []))) for number, cell in enumerate(cells, 1)]


def _rtf(text):
    text = re.sub(r"\{\\(?:\*|fonttbl|colortbl|stylesheet|info|pict)(?:[^{}]|\{[^{}]*\})*\}", "", text)
    text = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m[1]).decode("cp1252", "replace"), text)
    text = re.sub(r"\\u(-?\d+)\??", lambda m: chr(int(m[1]) % 65536), text)
    text = re.sub(r"\\(?:par|line)\b ?", "\n", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d* ?|[{}]", "", text)
    return [("text", text.encode("utf-16", "surrogatepass").decode("utf-16", "replace"))]     # an emoji is two \\u


def _pdf(path):
    """The pages, read in another process, so that a damaged file can neither block nor fill the memory of PAMI."""
    if find_spec(PDF_PACKAGE) is None:
        raise MissingPackage
    try:
        done = subprocess.run([sys.executable, "-m", "PAMI.agent.teaching._documents", str(path)], capture_output=True,
                              timeout=300, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise TeachingError("the PDF could not be read within five minutes") from None
    if done.returncode:
        reason = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise TeachingError("the PDF cannot be read" + (f": {reason[-1][:200]}" if reason else ""))
    return [(f"page {number}", text) for number, text in enumerate(json.loads(done.stdout), 1)]


_READERS = {"pdf": _pdf, "docx": _word, "pptx": _slides, "odt": _openDocument, "odp": _openDocument, "epub": _book,
            "html": lambda path: _html(_text(path)), "htm": lambda path: _html(_text(path)),
            "md": lambda path: _markdown(_text(path)), "tex": lambda path: _markdown(_text(path)),
            "rst": lambda path: [("text", _text(path))], "rtf": lambda path: _rtf(_text(path)), "ipynb": _notebook,
            "txt": lambda path: [("text", _text(path))]}
FORMATS = tuple(_READERS)


def isDocument(name, start=b""):
    """Whether a file is a text to read and not a dataset. The suffix decides, except for ``.txt``, which is a document
    if its beginning ``start`` looks like sentences."""
    suffix = str(name).rsplit(".", 1)[-1].lower() if "." in str(name) else ""
    if suffix != "txt":
        return suffix in _READERS
    lines = [line for line in start.decode("utf-8", "replace").splitlines() if line.strip()][:60]
    sentences = sum(bool(re.search(r"[^\W\d_]{2,}[.!?](\s|$)|[。！？]", line)) and "\t" not in line for line in lines)
    return bool(lines) and sentences >= max(1, len(lines) / 5)


# ---- passages

def _clean(text):
    text = unicodedata.normalize("NFKC", html.unescape(text or "")).replace("\x00", "")
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)                 # a word divided at the end of a line
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t\r\f\v]+", " ", text)).strip()


def _split(text):
    """Pieces of at most ``_PASSAGE`` characters that end with a paragraph or a sentence where possible."""
    pieces, current = [], ""
    for part in re.split(r"(?<=\n)|(?<=[.!?。！？])[^\S\n]", text):
        while len(part) > _PASSAGE:
            if current.strip():
                pieces.append(current)
            current = ""
            pieces.append(part[:_PASSAGE])
            part = part[_PASSAGE:]
        if len(current) + len(part) > _PASSAGE:
            pieces.append(current)
            current = ""
        current += part if part.endswith("\n") else part + " "
    return [piece.strip() for piece in [*pieces, current] if piece.strip()]


def readDocument(path, name=None):
    """Read a document as a list of passages.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.
    name : str or None, default=None
        Its name, whose suffix gives the format; None takes that of ``path``.

    Returns
    -------
    list of dict
        ``{'place': 'page 3', 'text': ...}`` in the order of the document.

    Raises
    ------
    TeachingError
        If the format is unknown, the file is damaged or holds no text. :class:`MissingPackage`, a subclass, names the
        package that a PDF needs.
    """
    suffix = str(name or path).rsplit(".", 1)[-1].lower()
    if suffix == "doc" or suffix == "ppt":
        raise TeachingError(f"PAMI does not read the old format .{suffix}; save the file as .{suffix}x")
    if suffix not in _READERS:
        raise TeachingError(f"PAMI does not read .{suffix} as a document; the formats are {', '.join(FORMATS)}")
    try:
        sections = _READERS[suffix](path)
    except TeachingError:
        raise
    except Exception as error:                                         # each format fails in its own way
        raise TeachingError(f"the document cannot be read: {type(error).__name__}") from None
    passages, size = [], 0
    for place, text in sections:
        for piece in _split(_clean(text)):
            size += len(piece)
            if size > _MAX_TEXT:
                raise TeachingError("the document is too long; add the chapters that you need")
            passages.append({"place": place, "text": piece})
    if not passages:
        raise TeachingError("the document holds no text. If it is scanned, recognise its text first (OCR), for example "
                            "with the program ocrmypdf")
    return passages


# ---- search

def words(text):
    """Lower-case words; of a text without spaces between words, such as Japanese, every pair of characters."""
    found = []
    for word in re.findall(r"\w+", unicodedata.normalize("NFKC", text).lower()):
        for part in re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+|[^\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+", word):
            if part[0] >= "\u3040" and len(part) > 1:
                found += [part[index:index + 2] for index in range(len(part) - 1)]
            else:
                found.append(part[:-1] if len(part) > 3 and part.endswith("s") and part.isascii() else part)
    return found


class Library:
    """The documents of a user, by their id: ``{'B1': {'name': ..., 'passages': [...]}}``."""

    def __init__(self, documents):
        self.documents = documents
        self._items = [Passage(key, passage["place"], passage["text"]) for key, document in documents.items()
                       for passage in document["passages"]]
        self._index = Index(self._items, split=words)

    def search(self, query, k=5, document=None):
        """The passages that best match the query, each with the document and the place that a reader can check."""
        return [{"document": item.source, "name": self.documents[item.source]["name"], "place": item.section,
                 "text": item.text} for item in self._index.search(query, k, document)]

    def holds(self, document, quote):
        """The place where a document contains ``quote``, apart from spaces, case and punctuation, or None."""
        wanted = _letters(quote)
        if document not in self.documents or len(wanted) < 12:
            return None
        passages = self.documents[document]["passages"]
        for index, passage in enumerate(passages):
            following = passages[index + 1]["text"] if index + 1 < len(passages) else ""
            text = _letters(passage["text"])
            if wanted in text + _letters(following)[:len(wanted)]:
                return passage["place"]
        return None


def _letters(text):
    return "".join(re.findall(r"\w+", unicodedata.normalize("NFKC", str(text)).lower()))


if __name__ == "__main__":                                             # the process that reads a PDF
    import logging

    from pypdf import PdfReader

    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (4 * 2 ** 30, 4 * 2 ** 30))
    except (ImportError, OSError, ValueError):                         # Windows, or a smaller limit is set
        pass
    logging.getLogger("pypdf").setLevel(logging.CRITICAL)
    reader = PdfReader(sys.argv[1])
    if reader.is_encrypted and not reader.decrypt(""):
        sys.exit("it is protected with a password")
    sys.stdout.buffer.write(json.dumps([page.extract_text() or "" for page in reader.pages]).encode())
