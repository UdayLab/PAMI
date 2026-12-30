"""Render the images of the README from the templates in tools/docs/readme.

* ``pamiBanner.jpg``: the banner; the screens of the robot show the patterns of the quick start, mined by PAMI;
* ``pamiAgent.gif``: a recorded run of PAMI.agent (``readme/demo.json``) on the database Retail;
* ``pamiSteps.jpg``: the steps of the agent, with the numbers of that run;
* ``pamiArchitecture.jpg``: the layers of PAMI, from the interfaces to the data;
* ``pamiOverview.jpg``: the overview, with the numbers of the registry;
* ``pamiMining.gif``: pattern mining on the receipts of the quick start, compared with the result of PAMI;
* ``pamiQuickStart.gif``: the quick start of the README and its real output;
* ``pamiChat.gif``: PAMI.gui in a browser, running an algorithm on its example dataset;
* ``pamiQuestions.jpg``: the questions that the patterns answer.

Usage: python tools/docs/readme_images.py [name ...]    (all images without a name, such as pamiChat.gif)

It needs the packages playwright and pillow, Google Chrome and the font Lato.
"""

import base64
import html
import io
import json
import os
import re
import sys
import tempfile
import threading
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
COLORS = ["blue", "teal", "green", "orange", "pink", "violet", "teal", "violet", "blue"]
BACKENDS = {"cpu": "on processors (CPU)", "cuda": "on NVIDIA GPUs (CUDA)", "spark": "on clusters (Apache Spark)"}


def fill(name, values):
    """A template with the common style and its values."""
    page = (TEMPLATES / f"{name}.html").read_text(encoding="utf-8")
    for key, value in values.items():
        page = page.replace(f"@{key}@", str(value))
    return styled(page)


def styled(page):
    """A page with the common style."""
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
            "KINDS": "\n".join(f'<div class="card white kind"><i class="{color}">{kinds[kind]}</i><div><b>{title}</b>{text}'
                               '</div></div>' for (kind, (title, text)), color in zip(KINDS.items(), COLORS)),
            "BACKENDS": " &middot; ".join(f"<b>{backends[name]}</b> {text}" for name, text in BACKENDS.items())}


def families():
    """The number of families of every kind of database."""
    from PAMI._families import FAMILIES

    return Counter(kind for _, kind, _ in FAMILIES.values())


def supports():
    """The patterns of the receipts in the quick start with minSup=3, found by PAMI: {pattern: support}."""
    import pandas as pd

    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    miner = FPGrowth(pd.DataFrame({"Transactions": RECEIPTS}), minSup=3)
    miner.mine()
    return {frozenset(row.Patterns.split()) if isinstance(row.Patterns, str) else frozenset(row.Patterns): row.Support
            for row in miner.getPatternsAsDataFrame().itertuples()}


def robot():
    """The robot; its screens show the lattice of four products with the patterns of minSup=3, and their supports."""
    frequent = supports()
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


def agent():
    """The recorded run of the agent."""
    demo = json.loads((TEMPLATES / "demo.json").read_text(encoding="utf-8"))
    for screen, seconds in screens(demo):
        yield fill("demo", {"SCREEN": screen, "HEIGHT": 420, "TITLE": "PAMI.agent"}), seconds


def colored(text):
    """A Python program with the colours of its strings, comments and imports."""
    text = html.escape(text, quote=False)
    text = re.sub(r"(#.*)$", r"<u>\1</u>", text, flags=re.M)
    text = re.sub(r'("[^"\n]*")', r"<em>\1</em>", text)
    return re.sub(r"\b(import|from|as)\b(?![^<]*</)", r"<b>\1</b>", text)


def quickStart():
    """The program of the quick start, typed line by line, and its real output."""
    import contextlib

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    program = re.search(r"## A sample program.*?```python\n(.*?)```", readme, re.S).group(1).rstrip()
    output = io.StringIO()
    folder = os.getcwd()
    with tempfile.TemporaryDirectory() as empty, contextlib.redirect_stdout(output):
        os.chdir(empty)
        try:
            exec(program, {})    # the program printed in the README of this repository
        finally:
            os.chdir(folder)

    def page(text):
        return fill("demo", {"SCREEN": text, "HEIGHT": 668, "TITLE": "quickstart.py"})

    lines = program.split("\n")
    for end in range(1, len(lines) + 1):
        yield page(colored("\n".join(lines[:end])) + "\u2588"), 0.28
    yield page(colored(program)), 1.5
    yield page(colored(program) + "\n\n<b>" + html.escape(output.getvalue().strip()) + "</b>"), 7.0


def mining():
    """The search for the patterns of the receipts."""
    frequent = supports()
    candidates = [["bread"], ["milk"], ["butter"], ["jam"], ["bread", "butter"], ["bread", "milk"], ["butter", "milk"]]
    counts = [sum(set(candidate) <= set(receipt) for receipt in RECEIPTS) for candidate in candidates]
    if {frozenset(c): n for c, n in zip(candidates, counts) if n >= 3} != frequent:
        raise SystemExit("the animation differs from the result of PAMI")

    def page(number, counted):
        chosen = set(candidates[number]) if number < len(candidates) else set()
        receipts = "".join(
            f'<div class="receipt white{" hit" if chosen and chosen <= set(receipt) or not chosen else ""}"><em>{row}</em>'
            + "".join(f'<span class="item{" on" if item in chosen else ""}">{item}</span>' for item in receipt) + "</div>"
            for row, receipt in enumerate(RECEIPTS, 1))
        found = "".join(
            f'<div class="found white{"" if count >= 3 else " no"}">{" + ".join(candidate)}<u '
            f'style="width:{count * 20}%"></u><s>{count} {"&#10003;" if count >= 3 else "&#10007;"}</s></div>'
            for candidate, count in list(zip(candidates, counts))[:number + counted])
        return fill("mining", {"RECEIPTS": receipts, "FOUND": found})

    for number in range(len(candidates)):
        yield page(number, 0), 0.9
        yield page(number, 1), 1.1
    yield page(len(candidates), 0), 4.0


def session(browser):
    """A new session of PAMI.gui: (the tab, a function that takes a screenshot, a function that ends the session).

    ``shot(target)`` marks the element that is used next.
    """
    os.environ["PAMI_CACHE"] = tempfile.mkdtemp()
    from PAMI.gui._server import Server

    server = Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tab = browser.new_page(viewport={"width": 1100, "height": 679}, device_scale_factor=1.5)
    tab.set_default_timeout(30000)

    def shot(target=None):
        if target is None:
            return tab.screenshot()
        target.scroll_into_view_if_needed()
        target.evaluate("e => { e.style.outline = '4px solid #ff4fb8'; e.style.outlineOffset = '2px'; }")
        picture = tab.screenshot()
        target.evaluate("e => { e.style.outline = ''; e.style.outlineOffset = ''; }")
        return picture

    tab.goto(server.url)
    tab.click("text=I accept")
    return tab, shot, server.shutdown


def chat(browser):
    """A real session in the browser chat, without a language model: screenshots and seconds."""
    tab, shot, end = session(browser)
    example = tab.get_by_text("Try an example dataset")
    yield shot(), 1.2
    yield shot(example), 1.2
    example.click()
    tab.wait_for_selector("#datasets button")
    yield shot(tab.locator("#manual")), 1.6
    tab.click("#manual")
    tab.wait_for_selector("dialog >> text=Algorithm")
    yield shot(), 1.6
    tab.locator("dialog label", has_text="minSup").locator("input").fill("0.2")
    start = tab.locator("dialog button.primary")
    yield shot(start), 1.6
    start.click()
    tab.wait_for_selector(".card table")
    tab.wait_for_timeout(500)
    yield shot(), 2.6
    search = tab.locator(".card input[type=search]").first
    search.fill("bread")
    tab.wait_for_timeout(900)
    yield shot(search), 2.2
    save = tab.locator(".card").get_by_text("Save", exact=True).first
    yield shot(save), 3.0
    end()


def still(name, browser):
    """Write one of the pictures."""
    demo = json.loads((TEMPLATES / "demo.json").read_text(encoding="utf-8"))
    run = re.search(r"Patterns: (\d+) in ([\d.]+) s", "\n".join(demo["result"]))
    size = int(re.search(r"\((\d+) transactions\)", demo["plan"]).group(1))
    template, values = {
        "pamiBanner.jpg": ("banner", lambda: {**numbers(), "ROBOT": robot()}),
        "pamiSteps.jpg": ("steps", lambda: {"PATTERNS": run.group(1), "SECONDS": f"{float(run.group(2)):.2f}",
                                            "TRANSACTIONS": f"{size:,}"}),
        "pamiOverview.jpg": ("overview", numbers),
        "pamiArchitecture.jpg": ("architecture", lambda: {**numbers(), **families()}),
        "pamiQuestions.jpg": ("questions", dict)}[name]
    tab = browser.new_page(viewport={"width": 1600 if template == "architecture" else 1280, "height": 100}, device_scale_factor=2)
    tab.set_content(fill(template, values()))
    tab.screenshot(path=ROOT / "images" / name, full_page=True, type="jpeg", quality=90)


def animation(name, browser):
    """Write one of the animations."""
    def recorded():
        for picture, seconds in chat(browser):
            yield fill("chat", {"PICTURE": base64.b64encode(picture).decode()}), seconds

    pages = {"pamiAgent.gif": agent, "pamiQuickStart.gif": quickStart, "pamiMining.gif": mining, "pamiChat.gif": recorded}
    height = {"pamiAgent.gif": 420, "pamiQuickStart.gif": 668, "pamiMining.gif": 500, "pamiChat.gif": 640}[name]
    writeAnimation(browser, pages[name](), height, ROOT / "images" / name)


def writeAnimation(browser, pages, height, path):
    """Write a GIF from pages of HTML and the seconds that each is shown."""
    from PIL import Image

    tab = browser.new_page(viewport={"width": 960, "height": height}, device_scale_factor=1.5)
    shots = []
    for page, seconds in pages:
        tab.set_content(page)
        shots.append((tab.screenshot(), seconds))
    frames = [Image.open(io.BytesIO(picture)).convert("RGB") for picture, _ in shots]
    # one palette for all frames, from four of them, so that the colours do not flicker
    width, height = frames[0].size
    accents = ["#ff9bf0", "#6fe9ff", "#b9a0ff", "#ff4fb8", "#5562d8"]    # they cover few pixels, but matter
    sample = Image.new("RGB", (width, 4 * height + 100 * len(accents)))
    for number, accent in enumerate(accents):
        sample.paste(accent, (0, 4 * height + 100 * number, width, 4 * height + 100 * (number + 1)))
    for number in range(4):
        sample.paste(frames[(len(frames) - 1) * number // 3], (0, number * height))
    palette = sample.quantize(200)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                   duration=[round(1000 * seconds) for _, seconds in shots])


STILLS = ["pamiBanner.jpg", "pamiSteps.jpg", "pamiOverview.jpg", "pamiQuestions.jpg", "pamiArchitecture.jpg"]
ANIMATIONS = ["pamiAgent.gif", "pamiMining.gif", "pamiQuickStart.gif", "pamiChat.gif"]


def main():
    """Write the images named on the command line, or all."""
    from playwright.sync_api import sync_playwright

    names = sys.argv[1:] or STILLS + ANIMATIONS
    unknown = set(names) - set(STILLS + ANIMATIONS)
    if unknown:
        raise SystemExit(f"unknown image: {', '.join(sorted(unknown))}")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for name in names:
            (still if name in STILLS else animation)(name, browser)
        browser.close()


if __name__ == "__main__":
    main()
