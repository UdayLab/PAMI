"""Render images/pamiOverview.jpg from tools/docs/overview.html, with the numbers of the registry.

Usage: python tools/docs/overview.py    (needs the package playwright and Google Chrome)
"""

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

KINDS = {"transactional": ("Transactions", "frequent, correlated, coverage, maximal, top-k"),
         "temporal": ("Time", "periodic-frequent, partial periodic, recurring"),
         "geo": ("Places", "patterns among neighbouring locations"),
         "utility": ("Utility", "itemsets with a high profit or value"),
         "fuzzy": ("Fuzzy data", "patterns over degrees such as low or high"),
         "uncertain": ("Uncertain data", "patterns over items with a probability"),
         "sequence": ("Sequences", "ordered and contiguous patterns"),
         "graph": ("Graphs", "frequent subgraphs, coverage"),
         "rules": ("Association rules", "confidence, lift, leverage")}
BACKENDS = {"cpu": "on processors (CPU)", "cuda": "on NVIDIA GPUs (CUDA)", "spark": "on clusters (Apache Spark)"}


def page():
    """The page with the present numbers of algorithms."""
    from PAMI.agent import registry

    entries = registry().values()
    kinds = Counter(entry["database"] for entry in entries)
    backends = Counter(entry["backend"] for entry in entries)
    if set(kinds) != set(KINDS) or set(backends) != set(BACKENDS):
        raise SystemExit("a kind of database or a backend is missing in tools/docs/overview.py")
    html = (ROOT / "tools/docs/overview.html").read_text(encoding="utf-8")
    values = {"ALGORITHMS": len(entries), "FAMILIES": len({entry["family"] for entry in entries}),
              "KINDS": "\n".join(f'<div class="cell"><span class="n">{kinds[kind]}</span><b>{title}</b>{text}</div>'
                                 for kind, (title, text) in KINDS.items()),
              "BACKENDS": " &middot; ".join(f"<b style='display:inline'>{backends[name]}</b> {text}"
                                             for name, text in BACKENDS.items())}
    for name, value in values.items():
        html = html.replace(f"@{name}@", str(value))
    return html


def main():
    """Write the image."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        tab = browser.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1.5)
        tab.set_content(page())
        tab.screenshot(path=ROOT / "images/pamiOverview.jpg", type="jpeg", quality=90, full_page=True)
        browser.close()


if __name__ == "__main__":
    main()
