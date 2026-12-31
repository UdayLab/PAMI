"""Collect the guides of the documentation for the chats, which look facts up in them: PAMI/assistant/guides.json.

    python tools/docs/assistant_guides.py            # write the file
    python tools/docs/assistant_guides.py --check    # fail if the file is not up to date
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "PAMI" / "assistant" / "guides.json"
GUIDES = [*(f"finalSphinxDocs/user_guide/{name}.rst" for name in ("databases", "choosing", "terminal", "miners", "patterns", "model")),
          "finalSphinxDocs/getting_started/install.rst", "docs/data/synthetic.md", "docs/data/datasets.md", "docs/data/rules.md",
          "docs/data/index.md", "docs/start/install.md", "docs/start/python.md", "docs/code/index.md", "docs/code/algorithm.md",
          "docs/about.md"]
LONGEST = 1400


def sections(text, rst):
    """``(heading, text)`` of every section of a guide."""
    if rst:
        parts = re.split(r"^(\S[^\n]*)\n([=\-~^\"*])\2{2,}\s*$\n", text, flags=re.M)
        return [(parts[k], parts[k + 2]) for k in range(1, len(parts) - 2, 3)]
    code, heading, lines, found = False, "", [], []
    for line in text.splitlines():
        code ^= line.lstrip().startswith("```")
        if not code and re.match(r"#{1,4} ", line):
            found.append((heading, "\n".join(lines)))
            heading, lines = line.lstrip("# ").strip(), []
        else:
            lines.append(line)
    return [*found, (heading, "\n".join(lines))]


def pieces(text):
    """The paragraphs of a section, joined up to a length that a model reads at once."""
    piece = ""
    for block in re.split(r"\n\s*\n", text.strip()):
        if piece and len(piece) + len(block) > LONGEST:
            yield piece
            piece = ""
        piece += ("\n\n" if piece else "") + block
    if piece.strip():
        yield piece


def collect():
    found = []
    for name in GUIDES:
        path = ROOT / name
        text = re.sub(r"\A---\n.*?\n---\n", "", path.read_text(encoding="utf-8"), flags=re.S)
        text = re.sub(r"<!-- video: .*?<!-- /video -->\n?", "", text, flags=re.S)                # the players
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)(\{[^}]*\})?|<[^>\n]{1,80} (?:class|id|markdown)[^>\n]*>|</div>", "", text)
        for heading, body in sections(text, path.suffix == ".rst"):
            found += [{"source": f"guide:{path.stem}", "section": heading or path.stem, "text": piece}
                      for piece in pieces(body)]
    return json.dumps(found, ensure_ascii=False, indent=0) + "\n"


if __name__ == "__main__":
    text = collect()
    if "--check" in sys.argv[1:]:
        if not TARGET.exists() or TARGET.read_text(encoding="utf-8") != text:
            raise SystemExit("PAMI/assistant/guides.json is not up to date: python tools/docs/assistant_guides.py")
    else:
        TARGET.write_text(text, encoding="utf-8")
        print(f"{len(json.loads(text))} passages, {len(text) // 1024} KB")
