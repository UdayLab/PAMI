"""Build the website https://udaylab.github.io/PAMI/ from docs/ and mkdocs.yml, and check its links.

    pip install -r docs/requirements.txt
    python tools/docs/build_site.py              # writes build/website/site
    python tools/docs/build_site.py --serve      # and shows it at http://127.0.0.1:8000/

The program copies docs/ to build/website and adds the files that the website shares with the README and the tutorial,
so that no image is kept twice: a page refers to them by the addresses in SHARED, such as ``../img/tutorial/setup.gif``.
Zensical then writes the pages. It reads the configuration of Material for MkDocs, which can build the same folder.
At the addresses that the website had before 2026-12-28, a page leads on to the one that replaced it.
"""

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import videos  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "build/website"
SITE = SOURCE / "site"
SHARED = {"img/readme": "images", "img/tutorial": "tutorial/images", "img/docs": "finalSphinxDocs/images",
          "img/learn": "finalSphinxDocs/images/learn", "img/patterns": "finalSphinxDocs/images/patterns",
          "files": "tutorial/data"}
MOVED = {"tutorials": "code/notebooks", "datasets": "data/datasets", "manual": "start/index", "examples": "patterns/index",
         "exercises": "start/index", "evaluation": "code/index", "createDatabases": "data/rules", "useAlgo": "start/python",
         "codersManual/index": "code/index", "codersManual/algorithmCoding": "code/algorithm", "manuals/aboutPAMI": "about",
         "manuals/installation": "start/install", "manuals/index": "start/index",
         "tutorials/periodicFrequentPattern": "examples/airPollution"}


def shared():
    """{address on the website: file in the repository} of the shared files that a page refers to."""
    text = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "docs").rglob("*.md"))
    found = {f"{address}/{name}" for address in SHARED for name in re.findall(rf"\b{address}/([\w.-]+)", text)}
    return {address: ROOT / SHARED[address.rsplit("/", 1)[0]] / address.rsplit("/", 1)[1] for address in sorted(found)}


def moved():
    """{old address: new address} without the ending .html."""
    return dict({path.stem: f"examples/{path.stem}" for path in (ROOT / "docs/examples").glob("*.md")}, **MOVED)


def prepare():
    """Write build/website."""
    shutil.rmtree(SOURCE, ignore_errors=True)
    shutil.copytree(ROOT / "docs", SOURCE / "docs", ignore=shutil.ignore_patterns("requirements.txt", ".ipynb_checkpoints"))
    for address, path in shared().items():
        (SOURCE / "docs" / address).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, SOURCE / "docs" / address)
    text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    (SOURCE / "mkdocs.yml").write_text(text, encoding="utf-8")


def redirects():
    """Write the pages at the old addresses."""
    for old, new in moved().items():
        page, target = SITE / f"{old}.html", "../" * old.count("/") + f"{new}.html"
        if not page.exists():
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>This page has moved</title>'
                            f'<meta http-equiv="refresh" content="0; url={target}"><meta name="robots" content="noindex">'
                            f'</head><body><p>This page has moved to <a href="{target}">{target}</a>.</p></body></html>\n',
                            encoding="utf-8")


def problems():
    """The links and images of the built website that lead nowhere."""
    pages = {path: path.read_text(encoding="utf-8") for path in SITE.rglob("*.html") if path.name != "404.html"}
    names = {path: set(re.findall(r'\bid="?([^"\s>]+)', text)) for path, text in pages.items()}
    found = set()
    for path, text in pages.items():
        for target in re.findall(r'\b(?:href|src)=(?:"([^"]*)"|([^"\s>]+))', text):
            address = html.unescape("".join(target))
            if re.match(r"[a-z]+:|//", address):
                continue
            name, _, anchor = address.partition("#")
            file = (path.parent / unquote(name.split("?")[0])).resolve() if name else path
            file = file / "index.html" if file.is_dir() else file
            if not file.exists() or anchor and file in names and unquote(anchor) not in names[file] | {"__top", "__skip"}:
                found.add(f"{path.relative_to(SITE)}: {address}")
    return sorted(found)


def main():
    prepare()
    shutil.rmtree(SITE, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "zensical", "build", "--clean"], cwd=SOURCE, check=True)
    videos.fetch()
    shutil.copytree(ROOT / "multimedia/videos", SITE / "videos", dirs_exist_ok=True)
    redirects()
    wrong = problems()
    if wrong or not (SITE / "index.html").exists():
        raise SystemExit("links that lead nowhere:\n" + "\n".join(wrong))
    print(f"{len(list(SITE.rglob('*.html')))} pages in {SITE.relative_to(ROOT)}, all links within the website work")
    if "--serve" in sys.argv[1:]:
        subprocess.run([sys.executable, "-m", "http.server", "8000", "--bind", "127.0.0.1", "--directory", str(SITE)])


if __name__ == "__main__":
    main()
