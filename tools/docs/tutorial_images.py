"""Render the images of the tutorial (tutorial/images and tutorial/cheatsheet.pdf).

The numbers and the outputs are real: they are computed from ``tutorial/data``, taken from the present PAMI.gui, or
recorded in ``readme/tutorial.json``. The style and the helpers are those of ``readme_images.py``.

Usage: python tools/docs/tutorial_images.py [name ...]    (all images without a name, such as beginner.gif)
"""

import base64
import contextlib
import html
import io
import json
import re
import sys

from readme_images import ROOT, TEMPLATES, colored, fill, session, writeAnimation

TUTORIAL = ROOT / "tutorial"
DATA = TUTORIAL / "data"
RECORDED = json.loads((TEMPLATES / "tutorial.json").read_text(encoding="utf-8"))
ICONS = {
    "leaf": '<path d="M12 21v-9M12 12c0-5-3-7-8-7 0 5 3 7 8 7zM12 14c0-4 3-6 8-6 0 4-3 6-8 6z"/>',
    "code": '<path d="M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    "flask": '<path d="M9 3h6M10 3v6l-6 10a1.500 1.500 0 0 0 1 2h14a1.500 1.500 0 0 0 1-2l-6-10V3M7 15h10"/>',
    "download": '<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>',
    "terminal": '<rect x="3" y="4" width="18" height="16" rx="3"/><path d="M7 9l3 3-3 3M12 15h5"/>',
    "box": '<path d="M4 8l8-4 8 4v8l-8 4-8-4zM4 8l8 4 8-4M12 12v8"/>',
    "play": '<path d="M7 4l13 8-13 8z"/>',
    "basket": '<path d="M3 9h18l-2 11H5zM8 9l3-6M16 9l-3-6"/>',
    "link": '<path d="M10 14a4 4 0 0 0 6 0l3-3a4 4 0 0 0-6-6l-1 1M14 10a4 4 0 0 0-6 0l-3 3a4 4 0 0 0 6 6l1-1"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l4 2"/>',
    "coin": '<circle cx="12" cy="12" r="9"/><path d="M8.500 7l3.500 5 3.500-5M12 12v6M9 13h6M9 15.500h6"/>',
    "check": '<path d="M5 13l5 5L20 6"/>',
    "page": '<path d="M6 3h9l4 4v14H6zM9 11h7M9 15h7"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-4 8-8 9-4-1-8-4-8-9V6zM9 12l2 2 4-4"/>',
    "branch": '<circle cx="6" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="9" r="2"/><path d="M6 7v10M18 11c0 4-6 3-11 6"/>'}


def cards(title, entries, columns=None, arrows=False, note=""):
    """A page of cards: (colour, icon, words in the pill, heading, text, code)."""
    drawn = "".join(
        f'<div class="card white"><i class="badge {color}"><svg class="icon" viewBox="0 0 24 24">{ICONS[icon]}</svg></i>'
        f'{f"""<span class="pill {color}">{pill}</span>""" if pill else ""}<b>{heading}</b>{text}'
        f'{f"<code>{html.escape(code)}</code>" if code else ""}</div>'
        for color, icon, pill, heading, text, code in entries)
    return fill("cards", {"TITLE": title, "COLUMNS": columns or len(entries), "CLASS": "arrows" if arrows else "",
                          "CARDS": drawn, "NOTE": f'<p class="note">{note}</p>' if note else ""})


def mined(algorithm, *arguments, **options):
    """The patterns of an algorithm: {frozenset of items: measure}."""
    miner = algorithm(*arguments, **options)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return {frozenset(key.split() if isinstance(key, str) else key): value for key, value in miner.getPatterns().items()}


def levels():
    return cards("Which group <span>are you?</span>", [
        ("green", "leaf", "", "Beginner", "&ldquo;I have never programmed.&rdquo;<br>Click in your browser", "python -m PAMI.gui"),
        ("blue", "code", "", "Intermediate", "&ldquo;I know a little Python.&rdquo;<br>Mine your own files", "miner.mine()"),
        ("violet", "target", "", "Master", "&ldquo;I analyse data.&rdquo;<br>Ask the right question", "python -m PAMI.agent"),
        ("orange", "flask", "", "Expert", "&ldquo;I do research.&rdquo;<br>Build your own algorithm", "class MyMiner(...)")], arrows=True)


def setupSteps():
    return cards("Ready <span>in four steps</span>", [
        ("blue", "download", "1", "Install Python", "From python.org, version 3.10 or later", ""),
        ("teal", "terminal", "2", "Open a terminal", "The window in which you type commands", ""),
        ("violet", "box", "3", "Install PAMI", "Copy three lines from this page", ""),
        ("orange", "play", "4", "Start PAMI", "It opens in your browser", "python -m PAMI.gui")], arrows=True)


def fourQuestions():
    import pandas as pd

    from PAMI.correlatedPattern.basic.CoMine import CoMine
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    from PAMI.highUtilityPattern.basic.EFIM import EFIM
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth

    sales = pd.read_csv(DATA / "sales.csv")
    baskets = str(DATA / "baskets.csv")
    frequent = mined(FPGrowth, baskets, 12, sep=",")[frozenset(["bread", "butter"])]
    ratio = mined(CoMine, baskets, 6, 0.6, sep=",")[frozenset(["fish", "rice"])][1]
    perDay = sales.groupby("day")["product"].agg(lambda products: sorted(set(products)))
    times = mined(PFPGrowth, pd.DataFrame({"TS": perDay.index, "Transactions": perDay.values}), 4, 7)[frozenset(["newspaper"])]
    sales["value"] = sales["quantity"] * sales["price"]
    receipts = sales.groupby("receipt")
    values = mined(EFIM, pd.DataFrame({"Transactions": receipts["product"].apply(list), "UtilitySum": receipts["value"].sum(),
                                       "Utilities": receipts["value"].apply(list)}), 280)
    best, value = max(values.items(), key=lambda pattern: pattern[1])
    if best != {"coffee", "sugar"} or times[1] != 7:
        raise SystemExit("the practice data have changed: adapt fourQuestions()")
    return cards("One shop, <span>four questions</span>", [
        ("blue", "basket", "frequent", "What sells together often?", f"<br>bread + butter<br>on {frequent} of 60 receipts", "FPGrowth"),
        ("violet", "link", "correlated", "What belongs together?", f"<br>fish + rice<br>always as a pair ({ratio:.0%})", "CoMine"),
        ("green", "clock", "periodic", "What returns regularly?", f"<br>newspaper<br>at least every {times[1]} days", "PFPGrowth"),
        ("orange", "coin", "high-utility", "What earns the most?", f"<br>coffee + sugar<br>income {value}", "EFIM")])


def ownAlgorithm():
    return cards("From an idea <span>to a PAMI algorithm</span>", [
        ("blue", "code", "1", "Write", "Derive a class and implement mine()", ""),
        ("teal", "check", "2", "Compare", "The same patterns as a known algorithm?", ""),
        ("violet", "page", "3", "Document", "Definition, parameters and example", ""),
        ("green", "shield", "4", "Benchmark", "Run the tests of correctness", ""),
        ("orange", "branch", "5", "Share", "Open a pull request on GitHub", "")], arrows=True)


def thresholds():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    counts = {minSup: len(mined(FPGrowth, str(DATA / "baskets.csv"), minSup, sep=",")) for minSup in (30, 12, 6, 3, 1)}
    largest = max(counts.values())
    return fill("thresholds", {"ROWS": "".join(
        f'<div class="row"><b>minSup {minSup}</b><div class="track"><i style="width:{max(3, 880 * count / largest):.0f}px">'
        f'</i><span>{count:,}</span></div></div>' for minSup, count in counts.items())})


def cheatsheet():
    questions = (TEMPLATES / "questions.html").read_text(encoding="utf-8")
    rows = re.findall(r"<b>(.*?)</b><span class=\"pill \w+\">(.*?)</span><code>(.*?)</code>", questions)
    if len(rows) != 10:
        raise SystemExit("the questions are not recognised")
    return fill("cheatsheet", {"QUESTIONS": "".join(f"<tr><td>{question}</td><td>{kind}</td><td><code>{name}</code></td></tr>"
                                                    for question, kind, name in rows)})


def readTable(browser):
    """The table of patterns with numbered explanations."""
    tab, shot, end = session(browser)
    run(tab, lambda *_: None)
    tab.locator(".card input[type=number]").first.fill("2")
    tab.wait_for_timeout(900)
    tab.locator(".card h2").first.scroll_into_view_if_needed()
    row = tab.locator(".card tbody tr").first
    places = [tab.locator(".card .good").first, tab.locator(".card input[type=search]").first,
              row.locator("td").nth(2), row.locator("td").nth(3), row.locator("td").nth(4)]
    if [cell.inner_text() for cell in places[2:]] != ["bread, butter", "2", "32"]:
        raise SystemExit("the first pattern has changed: adapt readTable()")
    scale = 800 / 1100
    marks = ""
    for number, place in enumerate(places, 1):
        area = place.bounding_box()
        right = area["x"] + area["width"]
        x = {1: right + 32, 2: right - 22, 3: area["x"] + 135}.get(number, right - 62)
        marks += f'<i class="no" style="left:{x * scale:.0f}px;top:{(area["y"] + area["height"] / 2) * scale:.0f}px">{number}</i>'
    notes = [("The check", "PAMI has compared the result with the definition."),
             ("The search", "Type a product to see only its patterns."),
             ("The pattern", "Products that occur together."),
             ("The length", "The number of products."),
             ("The support", "32 of the 60 receipts contain bread and butter.")]
    picture = base64.b64encode(shot()).decode()
    end()
    return fill("table", {"PICTURE": picture, "MARKS": marks, "NOTES": "".join(
        f'<div class="note white"><i class="no">{number}</i><div><b>{title}</b>{text}</div></div>'
        for number, (title, text) in enumerate(notes, 1))})


def run(tab, show):
    """Add baskets.csv to the browser chat and run FPGrowth with minSup=12; ``show(target, seconds)`` after each step."""
    show(tab.locator("#attach"), 1.6)
    tab.set_input_files("#file", DATA / "baskets.csv")
    tab.wait_for_selector("#datasets button")
    show(tab.locator("#datasets button").first, 1.6)
    show(tab.locator("#manual"), 1.4)
    tab.click("#manual")
    tab.wait_for_selector("dialog >> text=Algorithm")
    algorithm = tab.locator("dialog label", has_text="Algorithm").locator("select")
    algorithm.select_option(label="FPGrowth")
    show(algorithm, 1.8)
    minSup = tab.locator("dialog label", has_text="minSup").locator("input")
    minSup.fill("12")
    show(minSup, 1.8)
    start = tab.locator("dialog button.primary")
    show(start, 1.2)
    start.click()
    tab.wait_for_selector(".card table")
    tab.wait_for_timeout(500)


def beginner(browser):
    """The first steps in the browser."""
    frames = []
    tab, shot, end = session(browser)

    def show(target=None, seconds=2.0):
        frames.append((shot(target), seconds))

    show(None, 1.0)
    run(tab, show)
    show(None, 3.0)
    search = tab.locator(".card input[type=search]").first
    search.fill("coffee")
    tab.wait_for_timeout(900)
    show(search, 2.6)
    show(tab.locator(".card").get_by_text("Save", exact=True).first, 3.2)
    end()
    return frames


def prepare(browser):
    """A table is turned into a database, step by step."""
    frames = []
    tab, shot, end = session(browser)

    def show(target=None, seconds=2.0):
        frames.append((shot(target), seconds))

    show(tab.locator("#attach"), 1.4)
    tab.set_input_files("#file", DATA / "sales.csv")
    table = tab.locator("#datasets button", has_text="sales.csv").first
    show(table, 1.6)
    table.click()
    button = tab.locator("dialog").get_by_role("button", name="Prepare", exact=True)
    show(button, 2.6)
    button.click()
    tab.wait_for_selector("dialog >> text=Kind of database")
    show(button, 2.2)
    button.click()
    for step in (1, 2):
        tab.wait_for_selector(f".card.step >> text=Step {step},")
        approve = tab.locator(".card.step").get_by_role("button", name="Approve")
        show(approve, 3.6)
        approve.click()
    tab.wait_for_selector("#datasets button >> text=transactional")
    show(tab.locator("#datasets button").last, 3.6)
    end()
    return frames


def typed(command, lines, title, height, waits=()):
    """A command typed in a terminal, and its recorded output; the program waits after the lines in ``waits``."""
    def page(text):
        text = html.escape(text)
        text = re.sub(r"(Patterns: .*? s,|validated$|COMPLETED|PAMI is ready|12/12|\b3 of 51\b|Successfully installed)", r"<b>\1</b>", text,
                      flags=re.M).replace("Approve? [y/N]", "<em>Approve? [y/N]</em>")
        return fill("demo", {"SCREEN": text, "HEIGHT": height, "TITLE": title})

    text = "$ " + command
    for end in range(2, len(text), 5):
        yield page(text[:end] + "\u2588"), 0.07
    yield page(text), 0.9
    for line in lines:
        text += "\n" + line
        yield page(text), 3.2 if line.endswith(waits or ("\0",)) else 0.3
    yield page(text + "\n$ \u2588"), 5.0


def setup():
    """The three commands of the installation, with the shortened output."""
    def page(text):
        text = html.escape(text)
        return fill("demo", {"SCREEN": re.sub(r"(PAMI is ready|Successfully installed)$", r"<b>\1</b>", text, flags=re.M),
                             "HEIGHT": 400, "TITLE": "Terminal"})

    text = ""
    for prompt, command, output in RECORDED["setup"]:
        text += prompt
        for end in range(0, len(command), 5):
            yield page(text + command[:end] + "\u2588"), 0.07
        text += command + "\n"
        yield page(text), 0.8
        for line in output:
            text += line + "\n"
            yield page(text), 0.7
    yield page(text + "(pami-env) $ \u2588"), 5.0


def intermediate():
    """The program of step 2 of the intermediate tutorial, and its output on the page."""
    text = (TUTORIAL / "intermediate.md").read_text(encoding="utf-8")
    program, output = re.search(r"## Step 2.*?```python\n(.*?)```\n\n```text\n(.*?)```", text, re.S).groups()

    def page(shown):
        return fill("demo", {"SCREEN": shown, "HEIGHT": 630, "TITLE": "first.py"})

    lines = program.rstrip().split("\n")
    for end in range(1, len(lines) + 1):
        yield page(colored("\n".join(lines[:end])) + "\u2588"), 0.6
    yield page(colored(program.rstrip())), 1.2
    yield page(colored(program.rstrip()) + "\n\n<b>" + html.escape(output.rstrip()) + "</b>"), 7.0


def master():
    return typed(RECORDED["agent"]["command"], RECORDED["agent"]["output"], "PAMI.agent", 760, ("[y/N] y",))


def expert():
    return typed(RECORDED["benchmark"]["command"], RECORDED["benchmark"]["output"], "PAMI.benchmark", 520)


def framed(pictures):
    """Screenshots in the browser window of pamiChat.gif."""
    return [(fill("chat", {"PICTURE": base64.b64encode(picture).decode()}), seconds) for picture, seconds in pictures]


STILLS = {"levels": levels, "setupSteps": setupSteps, "fourQuestions": fourQuestions, "ownAlgorithm": ownAlgorithm,
          "thresholds": thresholds, "readTable": readTable, "cheatsheet": cheatsheet}
ANIMATIONS = {"setup": (setup, 400), "beginner": (beginner, 640), "prepare": (prepare, 640),
              "intermediate": (intermediate, 630), "master": (master, 760), "expert": (expert, 520)}


def main():
    """Write the images named on the command line, or all."""
    from playwright.sync_api import sync_playwright

    names = [name.split(".")[0] for name in sys.argv[1:]] or [*STILLS, *ANIMATIONS]
    (TUTORIAL / "images").mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for name in names:
            if name in ANIMATIONS:
                pages, height = ANIMATIONS[name]
                shown = framed(pages(browser)) if pages in (beginner, prepare) else pages()
                writeAnimation(browser, shown, height, TUTORIAL / "images" / f"{name}.gif")
                continue
            size = {"width": 1240, "height": 1754} if name == "cheatsheet" else {"width": 1280, "height": 100}
            tab = browser.new_page(viewport=size, device_scale_factor=1 if name == "cheatsheet" else 2)
            tab.set_content(STILLS[name](browser) if name == "readTable" else STILLS[name]())
            tab.screenshot(path=TUTORIAL / "images" / f"{name}.jpg", full_page=True, type="jpeg", quality=88)
            if name == "cheatsheet":
                tab.pdf(path=TUTORIAL / "cheatsheet.pdf", prefer_css_page_size=True, print_background=True)
        browser.close()


if __name__ == "__main__":
    main()
