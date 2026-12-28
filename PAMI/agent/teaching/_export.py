"""Lessons and quizzes as files: Markdown, Word, HTML, a notebook, and the format GIFT of learning platforms."""

import html
import json
import re
import zipfile
from pathlib import Path

from PAMI.agent.teaching._steps import TeachingError

FORMATS = ("md", "docx", "html", "ipynb")


def blocks(text):
    """The Markdown of the lessons as ``(kind, content)``: heading (level, text), code, table (rows), list, paragraph."""
    lines, found, index = text.split("\n"), [], 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            code = []
            index += 1
            while index < len(lines) and not lines[index].startswith("```"):
                code.append(lines[index])
                index += 1
            found.append(("code", "\n".join(code)))
        elif re.match(r"#{1,6} ", line):
            marks, title = line.split(" ", 1)
            found.append(("heading", (len(marks), title)))
        elif line.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].startswith("|"):
                if not re.fullmatch(r"[|\s:-]+", lines[index]) or "-" not in lines[index]:
                    rows.append([cell.strip() for cell in lines[index].strip().strip("|").split("|")])
                index += 1
            index -= 1
            found.append(("table", rows))
        elif line.startswith("- "):
            items = []
            while index < len(lines) and lines[index].startswith("- "):
                items.append(lines[index][2:])
                index += 1
            index -= 1
            found.append(("list", items))
        elif line.strip():
            found.append(("paragraph", line))
        index += 1
    return found


def _spans(text):
    """Text as [(piece, style)], the style being '', 'bold', 'italic' or 'code'."""
    spans, last = [], 0
    for match in re.finditer(r"\*\*(.+?)\*\*|`([^`]+)`|(?<![\w*])\*([^*\s][^*]*)\*", text):
        spans += [(text[last:match.start()], ""),
                  (match[1] or match[2] or match[3], "bold" if match[1] else "code" if match[2] else "italic")]
        last = match.end()
    return [(piece, style) for piece, style in [*spans, (text[last:], "")] if piece]


def _html(text, title):
    def inline(value):
        tags = {"bold": "strong", "italic": "em", "code": "code"}
        return "".join(f"<{tags[style]}>{html.escape(piece)}</{tags[style]}>" if style else html.escape(piece)
                       for piece, style in _spans(value))

    body = []
    for kind, value in blocks(text):
        if kind == "heading":
            body.append(f"<h{value[0]}>{inline(value[1])}</h{value[0]}>")
        elif kind == "code":
            body.append(f"<pre>{html.escape(value)}</pre>")
        elif kind == "table":
            body.append("<table>" + "".join("<tr>" + "".join(f"<{tag}>{inline(cell)}</{tag}>" for cell in row) + "</tr>"
                                            for tag, row in zip(["th"] + ["td"] * len(value), value)) + "</table>")
        elif kind == "list":
            body.append("<ul>" + "".join(f"<li>{inline(item)}</li>" for item in value) + "</ul>")
        else:
            body.append(f"<p>{inline(value)}</p>")
    return (f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title><style>'
            "body{font:16px/1.55 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1d2329}"
            "table{border-collapse:collapse;margin:1rem 0}th,td{border:1px solid #c5ccd3;padding:.3rem .7rem;text-align:left}"
            "pre{background:#f3f5f7;padding:.8rem;overflow-x:auto}h2{break-after:avoid}table,pre{break-inside:avoid}"
            "</style></head><body>\n" + "\n".join(body) + "\n</body></html>\n")


_TYPES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/'
          '2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships'
          '+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType'
          '="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName='
          '"/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
_RELATION = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_RELATIONS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/'
              'package/2006/relationships"><Relationship Id="rId1" Type="' + _RELATION + '/{}" Target="{}"/></Relationships>')
_WORD = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_STYLES = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles xmlns:w="{_WORD}"><w:docDefaults><w:rPrDefault>' \
          '<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault>' \
          '<w:pPr><w:spacing w:after="120"/></w:pPr></w:pPrDefault></w:docDefaults>' + "".join(
              f'<w:style w:type="paragraph" w:styleId="Heading{level}"><w:name w:val="heading {level}"/><w:pPr><w:keepNext/>'
              f'<w:spacing w:before="240" w:after="80"/><w:outlineLvl w:val="{level - 1}"/></w:pPr><w:rPr><w:b/>'
              f'<w:color w:val="0B6E69"/><w:sz w:val="{size}"/></w:rPr></w:style>'
              for level, size in ((1, 36), (2, 28), (3, 24))) + "</w:styles>"


def _docx(text, path):
    escape = lambda value: html.escape(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value), quote=False)

    def run(piece, style=""):
        look = {"bold": "<w:b/>", "italic": "<w:i/>", "code": '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>'}.get(style, "")
        return f'<w:r>{f"<w:rPr>{look}</w:rPr>" if look else ""}<w:t xml:space="preserve">{escape(piece)}</w:t></w:r>'

    def paragraph(value, properties="", style=None):
        runs = run(value, style) if style else "".join(run(*span) for span in _spans(value))
        return f'<w:p>{f"<w:pPr>{properties}</w:pPr>" if properties else ""}{runs}</w:p>'

    body = []
    for kind, value in blocks(text):
        if kind == "heading":
            body.append(paragraph(value[1], f'<w:pStyle w:val="Heading{min(3, value[0])}"/>'))
        elif kind == "code":
            body += [paragraph(line or " ", '<w:spacing w:after="0"/>', "code") for line in value.split("\n")]
            body.append(paragraph(""))
        elif kind == "table":
            borders = "".join(f'<w:{side} w:val="single" w:sz="4" w:color="C5CCD3"/>'
                              for side in ("top", "left", "bottom", "right", "insideH", "insideV"))
            grid = "<w:gridCol/>" * max(map(len, value))
            rows = "".join('<w:tr><w:trPr><w:cantSplit/></w:trPr>' + "".join(
                f'<w:tc>{paragraph(cell, chr(60) + "w:spacing w:after=" + chr(34) + "0" + chr(34) + "/>", "bold" if not n and cell else None)}</w:tc>'
                for cell in row) + "</w:tr>" for n, row in enumerate(value))
            body.append(f"<w:tbl><w:tblPr><w:tblBorders>{borders}</w:tblBorders></w:tblPr><w:tblGrid>{grid}</w:tblGrid>"
                        f"{rows}</w:tbl>" + paragraph(""))
        elif kind == "list":
            body += [paragraph("• " + item, '<w:ind w:left="360" w:hanging="220"/>') for item in value]
        else:
            body.append(paragraph(value))
    document = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="{_WORD}"><w:body>' + \
        "".join(body) + "<w:sectPr/></w:body></w:document>"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _TYPES)
        archive.writestr("_rels/.rels", _RELATIONS.format("officeDocument", "word/document.xml"))
        archive.writestr("word/_rels/document.xml.rels", _RELATIONS.format("styles", "styles.xml"))
        archive.writestr("word/styles.xml", _STYLES)
        archive.writestr("word/document.xml", document)


def _notebook(text, code):
    cells, parts = [], text.split(f"```python\n{code}\n```") if code else [text]
    for number, part in enumerate(parts):
        if number:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code})
        if part.strip():
            cells.append({"cell_type": "markdown", "metadata": {}, "source": part.strip()})
    if code:
        cells.insert(0, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                         "source": "# Install PAMI, if it is not there yet\n%pip install -q pami"})
    for number, item in enumerate(cells):
        item["id"] = f"cell-{number}"
    return json.dumps({"cells": cells, "metadata": {"language_info": {"name": "python"}}, "nbformat": 4,
                       "nbformat_minor": 5}, ensure_ascii=False, indent=1)


def save(path, text, code=None, title="PAMI"):
    """Write Markdown to a file in the format of its suffix, and return the path."""
    path = Path(path).expanduser()
    suffix = path.suffix.lower().lstrip(".")
    if suffix not in FORMATS:
        raise TeachingError(f"the formats are {', '.join('.' + kind for kind in FORMATS)}, and .gift for a quiz")
    if suffix == "docx":
        _docx(text, path)
    else:
        path.write_text(text if suffix == "md" else _html(text, title) if suffix == "html" else _notebook(text, code),
                        encoding="utf-8")
    return path


def gift(quiz):
    """A quiz in the format GIFT, which Moodle and other learning platforms import."""
    def plain(value):
        return re.sub(r"([\\~=#{}:])", r"\\\1", str(value)).replace("\n", "\\n")

    lines = []
    for number, question in enumerate(quiz["questions"], 1):
        kind, answer, prompt = question["kind"], question["answer"], plain(question["prompt"])
        why = plain(question["explanation"])
        options = question.get("options") or []
        if kind == "choice":
            body = " ".join(("=" if i == answer else "~") + plain(option) for i, option in enumerate(options))
        elif kind == "choices":
            wrong = len(options) - len(answer)
            body = " ".join(f"~%{100 / len(answer):.5g}%{plain(option)}" if i in answer else
                            f"~%-{100 / wrong:.5g}%{plain(option)}" for i, option in enumerate(options))
        elif kind == "truefalse":
            body = "TRUE" if answer else "FALSE"
        elif kind == "match":
            body = " ".join(f"={plain(left)} -> {plain(question['right'][i])}" for left, i in zip(question["left"], answer))
        elif kind == "order":                                          # GIFT has no such format: match the positions
            body = " ".join(f"={position} -> {plain(options[i])}" for position, i in enumerate(answer, 1))
        elif kind == "number":
            body = f"#{answer}:{0 if float(answer).is_integer() else max(0.005, abs(answer) * 0.005):g}"
        elif kind in ("blank", "short"):
            body = " ".join("=" + plain(option) for option in answer)
        else:
            body = ""
            why = plain(question["answer"])
        feedback = f"####{why}" if why else ""
        place = "{" + body + feedback + "}"
        text = prompt.replace("___", place) if kind == "blank" else f"{prompt} {place}"
        lines.append(f"// {quiz['title']}, question {number}\n::Question {number}::[markdown]{text}")
    return "\n\n".join(lines) + "\n"
