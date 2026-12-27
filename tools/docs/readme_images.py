"""Render the images of the README from the templates in tools/docs/readme.

* ``images/pamiBanner.jpg``: the banner; the screens of the robot show the patterns of the quick start, mined by PAMI;
* ``images/pamiAgent.gif``: a recorded run of PAMI.agent (``readme/demo.json``) on the database Retail;
* ``images/pamiSteps.png``: the steps of the agent, with the numbers of that run;
* ``images/pamiOverview.jpg``: the overview, with the numbers of the registry.

Usage: python tools/docs/readme_images.py    (needs the packages playwright and pillow, Google Chrome and the font Lato)
"""

import html
import io
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "tools/docs/readme"
sys.path.insert(0, str(ROOT))

RECEIPTS = [["bread", "milk", "butter"], ["bread", "milk"], ["bread", "butter", "jam"], ["milk", "cereal"],
            ["bread", "milk", "butter", "jam"]]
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


def fill(name, values):
    """A template with the common style and its values."""
    page = (TEMPLATES / f"{name}.html").read_text(encoding="utf-8")
    for key, value in values.items():
        page = page.replace(f"@{key}@", str(value))
    style = (TEMPLATES / "style.css").read_text(encoding="utf-8")
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><style>{style}</style></head><body>{page}</body></html>'


def numbers():
    """The present numbers of algorithms."""
    from PAMI.agent import registry

    entries = registry().values()
    kinds = Counter(entry["database"] for entry in entries)
    backends = Counter(entry["backend"] for entry in entries)
    if set(kinds) != set(KINDS) or set(backends) != set(BACKENDS):
        raise SystemExit("a kind of database or a backend is missing in tools/docs/readme_images.py")
    return {"ALGORITHMS": len(entries), "FAMILIES": len({entry["family"] for entry in entries}),
            "KINDS": "\n".join(f'<div class="card kind"><i>{kinds[kind]}</i><div><b>{title}</b>{text}</div></div>'
                               for kind, (title, text) in KINDS.items()),
            "BACKENDS": " &middot; ".join(f"<b>{backends[name]}</b> {text}" for name, text in BACKENDS.items())}


def robot():
    """The robot; its screens show the lattice of four products with the patterns of minSup=3, and their supports."""
    import pandas as pd

    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    miner = FPGrowth(pd.DataFrame({"Transactions": RECEIPTS}), minSup=3)
    miner.mine()
    frequent = {frozenset(row.Patterns.split()) if isinstance(row.Patterns, str) else frozenset(row.Patterns): row.Support
                for row in miner.getPatternsAsDataFrame().itertuples()}
    items = ["butter", "bread", "milk", "jam"]
    place = {}
    for size in range(5):
        level = [frozenset(chosen) for chosen in combinations(items, size)]
        for number, node in enumerate(level):
            place[node] = (95 + (number - (len(level) - 1) / 2) * (28 if size == 2 else 40), 174 - size * 38)
    lit = set(frequent) | {frozenset()}
    edges = [(low, high) for low in place for high in place if len(high) == len(low) + 1 and low < high]
    lines = "".join(f'<path d="M{place[low][0]} {place[low][1]}L{place[high][0]} {place[high][1]}" '
                    f'stroke="{"#7df3ff" if bright else "#a9b8ff"}" stroke-width="{3.5 if bright else 1}" '
                    f'stroke-opacity="{1 if bright else .55}"/>'
                    for bright, low, high in sorted(((low in lit and high in lit, low, high) for low, high in edges),
                                                    key=lambda edge: edge[0]))
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="{8 if node in lit else 5}" fill="{"#7df3ff" if node in lit else "#8c9be8"}"/>'
                   for node, (x, y) in place.items())
    ranked = sorted(frequent.items(), key=lambda pattern: -pattern[1])
    bars = "".join(f'<rect x="{20 + 29 * number}" y="{158 - 30 * support}" width="21" height="{30 * support}" rx="5" '
                   f'fill="{color}"/>' for number, ((_, support), color) in
                   enumerate(zip(ranked, ["#5ce1ff", "#6fb6ff", "#8f9bff", "#b98aff", "#f58cf0"])))
    drawing = (TEMPLATES / "robot.svg").read_text(encoding="utf-8")
    return drawing.replace("@LATTICE@", lines + dots).replace("@BARS@", bars + '<path d="M14 160h150" stroke="#fff" '
                                                              'stroke-width="2.5" stroke-linecap="round"/>')


def screens(demo):
    """The frames of the recording: (text, seconds)."""
    def mark(text):
        text = html.escape(text)
        text = re.sub(r"(Patterns: .*? s,|validated$|COMPLETED)", r"<b>\1</b>", text, flags=re.M)
        return text.replace("Approve? [y/N]", "<em>Approve? [y/N]</em>")

    typed = "$ " + demo["command"]
    for end in range(2, len(typed), 4):
        yield mark(typed[:end]) + "\u2588", 0.07
    yield mark(typed), 1.0
    text = f"{typed}\n\n{demo['plan']}"
    yield mark(text) + " \u2588", 4.5
    text += " y"
    yield mark(text), 1.0
    for line in demo["result"]:
        text += "\n" + line
        yield mark(text), 0.35
    yield mark(text) + "\n$ \u2588", 6.0


def main():
    """Write the images."""
    from PIL import Image
    from playwright.sync_api import sync_playwright

    demo = json.loads((TEMPLATES / "demo.json").read_text(encoding="utf-8"))
    run = re.search(r"Patterns: (\d+) in ([\d.]+) s", "\n".join(demo["result"]))
    size = int(re.search(r"\((\d+) transactions\)", demo["plan"]).group(1))
    values = numbers()
    pages = {"pamiBanner.jpg": fill("banner", {**values, "ROBOT": robot()}),
             "pamiSteps.png": fill("steps", {"PATTERNS": run.group(1), "SECONDS": f"{float(run.group(2)):.2f}",
                                             "TRANSACTIONS": f"{size:,}"}),
             "pamiOverview.jpg": fill("overview", values)}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        tab = browser.new_page(viewport={"width": 1280, "height": 100}, device_scale_factor=2)
        for name, page in pages.items():
            tab.set_content(page)
            options = {"type": "jpeg", "quality": 90} if name.endswith("jpg") else {}
            tab.screenshot(path=ROOT / "images" / name, full_page=True, **options)
        tab = browser.new_page(viewport={"width": 960, "height": 420}, device_scale_factor=1.5)
        frames, times = [], []
        for screen, seconds in screens(demo):
            tab.set_content(fill("demo", {"SCREEN": screen}))
            frames.append(Image.open(io.BytesIO(tab.screenshot())).convert("RGB"))
            times.append(round(seconds * 1000))
        browser.close()
    # the last two screens together hold every colour
    both = Image.new("RGB", (frames[-1].width, 2 * frames[-1].height))
    both.paste(frames[-1], (0, 0))
    both.paste(frames[-1].crop((0, 300, 420, 360)).resize(frames[-1].size, Image.Resampling.NEAREST), (0, frames[-1].height))
    palette = both.quantize(96)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(ROOT / "images/pamiAgent.gif", save_all=True, append_images=frames[1:], duration=times, loop=0,
                   optimize=True)


if __name__ == "__main__":
    main()
