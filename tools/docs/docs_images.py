"""Render the images of the Sphinx documentation (finalSphinxDocs/images) in the style of the README.

* ``patterns/<family>.jpg``: one image for each pattern type, drawn from the tested example of one of its algorithms by
  ``_ext/pami_drawing.py``, which also draws the pictures of the algorithm pages;
* ``apriori.gif``, ``eclat.gif``, ``fpgrowth.gif``, ``periodicity.gif``: the steps of an algorithm on a small database;
* ``workflow.jpg`` and ``databases.jpg``: the use of a miner, and the kinds of database.

The steps are computed here and compared with the result of PAMI.

Usage: python tools/docs/docs_images.py [name ...]    (all images without a name; names such as eclat.gif, coveragePattern)

It needs the packages playwright and pillow, Google Chrome and the font Lato.
"""

import html
import re
import sys
from itertools import combinations

from families import DATABASES, FAMILIES, algorithms, modules
from readme_images import RECEIPTS, ROOT, fill, styled, supports, writeAnimation
from tutorial_images import cards, mined

sys.path.insert(0, str(ROOT / "finalSphinxDocs" / "_ext"))
from pami_drawing import picture  # noqa: E402

OUT = ROOT / "finalSphinxDocs" / "images"
MINSUP = 3


def frame(title, text, content):
    return fill("steps_frame", {"TITLE": title, "TEXT": text, "CONTENT": content})


def receipts(items=(), rows=()):
    """The five receipts; the given items are marked in the given rows."""
    return "<div>" + "".join(
        f'<div class="row white{" on" if row in rows else ""}"><em>{row}</em>' + "".join(
            f'<span class="chip{" hit" if row in rows and item in items else ""}">{item}</span>' for item in receipt) + "</div>"
        for row, receipt in enumerate(RECEIPTS, 1)) + "</div>"


def tids(items):
    return [row for row, receipt in enumerate(RECEIPTS, 1) if set(items) <= set(receipt)]


def order():
    """The items by descending support, as FP-growth sorts them."""
    items = sorted({item for receipt in RECEIPTS for item in receipt})
    return sorted(items, key=lambda item: (-len(tids([item])), item))


def verify(found):
    if {frozenset(pattern): count for pattern, count in found.items()} != supports():
        raise SystemExit("the animation differs from the result of PAMI")


def apriori():
    """Counting the candidates of one length after another."""
    title = "How <span>Apriori</span> works"
    levels, counted, found = [], {}, {}
    candidates = [(item,) for item in order()]

    def content(now=None):
        rows = "".join(f'<div><b class="name">{size} item{"s" if size > 1 else ""}</b><div>' + "".join(
            f'<span class="node{" open" if c not in counted else "" if counted[c] >= MINSUP else " no"}{" now" if c == now else ""}">'
            f'{" + ".join(c)}<s>{counted.get(c, "?")}</s></span>' for c in level) + "</div></div>"
            for size, level in enumerate(levels, 1))
        return f'<div class="both">{receipts(now or (), tids(now) if now else ())}<div class="levels">{rows}</div></div>'

    size = 1
    while candidates:
        levels.append(candidates)
        words = "Every item is a candidate." if size == 1 else \
            "Join two frequent patterns that differ in one item. All smaller parts must be frequent, too."
        yield frame(title, f"Length {size}: {words}", content()), 2.6
        for candidate in candidates:
            counted[candidate] = len(tids(candidate))
            verdict = "frequent" if counted[candidate] >= MINSUP else "not frequent: no larger pattern can contain it"
            yield frame(title, f"Count the receipts with {' + '.join(candidate)}: {counted[candidate]}, {verdict} "
                               f"(minSup = {MINSUP})", content(candidate)), 1.5
        frequent = [c for c in candidates if counted[c] >= MINSUP]
        found.update({c: counted[c] for c in frequent})
        size += 1
        joined = [a + b[-1:] for a, b in combinations(frequent, 2) if a[:-1] == b[:-1]]
        candidates = [c for c in joined if all(part in found for part in combinations(c, size - 1))]
    verify(found)
    yield frame(title, f"No candidate is left. Apriori has found {len(found)} frequent patterns.", content()), 5.0


def eclat():
    """Intersecting the sets of the numbers of the receipts."""
    title = "How <span>ECLAT</span> works"
    found, shown = {}, []

    def content(items=(), rows=(), now=None):
        nodes = "".join(f'<div style="grid-template-columns:1fr"><div><span class="node{"" if len(t) >= MINSUP else " no"}{" now" if p == now else ""}">'
                        f'{" + ".join(p)}<s>{{{", ".join(map(str, t))}}}</s></span></div></div>' for p, t in shown)
        return f'<div class="both">{receipts(items, rows)}<div class="levels">{nodes}</div></div>'

    yield frame(title, "Read the receipts once, and note for every item the numbers of its receipts.", content()), 2.6
    items = [item for item in order() if len(tids([item])) >= MINSUP]
    for item in items:
        shown.append(((item,), tids([item])))
        found[(item,)] = len(tids([item]))
        yield frame(title, f"{item} is on the receipts {', '.join(map(str, tids([item])))}: support {found[(item,)]}.",
                    content([item], tids([item]), (item,))), 1.6
    level = [(item,) for item in items]
    while level:
        extended = []
        for a, b in combinations(level, 2):
            if a[:-1] != b[:-1]:
                continue
            both = a + b[-1:]
            common = sorted(set(tids(a)) & set(tids(b)))
            shown.append((both, common))
            if len(common) >= MINSUP:
                found[both] = len(common)
                extended.append(both)
            yield frame(title, f"Intersect {{{', '.join(map(str, tids(a)))}}} and {{{', '.join(map(str, tids(b)))}}}: "
                               f"{len(common)} receipts in common, {'frequent' if len(common) >= MINSUP else 'not frequent'}. "
                               "The database is not read again.", content(both, common, both)), 2.8
        level = extended
    verify(found)
    yield frame(title, f"ECLAT has found {len(found)} frequent patterns with minSup = {MINSUP}.", content()), 5.0


def fpgrowth():
    """Inserting the receipts into the prefix tree."""
    title = "How <span>FP-growth</span> works"
    frequent = [item for item in order() if len(tids([item])) >= MINSUP]
    tree = {}                                                      # path of items -> count

    def content(now=(), items=(), rows=()):
        place, width = {(): (300, 28)}, {}
        leaves = [path for path in sorted(tree) if not any(other[:-1] == path for other in tree)]
        for number, path in enumerate(leaves):
            width[path] = 600 * (number + .5) / len(leaves)
        for path in sorted(tree, key=len, reverse=True):
            below = [width[other] for other in tree if other[:-1] == path]
            width.setdefault(path, sum(below) / max(1, len(below)))
            place[path] = (width[path], 28 + 88 * len(path))
        lines = "".join(f'<line x1="{place[path[:-1]][0]:.0f}" y1="{place[path[:-1]][1]}" x2="{place[path][0]:.0f}" y2="{place[path][1]}"/>'
                        for path in tree)
        boxes = "".join(f'<rect class="{"now" if path in now else ""}" x="{x - 62:.0f}" y="{y - 20}" width="124" height="40" rx="13"/>'
                        f'<text x="{x:.0f}" y="{y + 6}">{f"{path[-1]}: {tree[path]}" if path else "root"}</text>'
                        for path, (x, y) in place.items())
        return f'<div class="both">{receipts(items, rows)}<svg class="tree" viewBox="0 0 600 380">{lines}{boxes}</svg></div>'

    supports_ = ", ".join(f"{item} {len(tids([item]))}" for item in frequent)
    yield frame(title, f"First pass: count the items and keep the frequent ones, the most frequent first: {supports_}.", content()), 3.2
    for row, receipt in enumerate(RECEIPTS, 1):
        kept = [item for item in frequent if item in receipt]
        new = [tuple(kept[:end]) for end in range(1, len(kept) + 1)]
        for path in new:
            tree[path] = tree.get(path, 0) + 1
        yield frame(title, f"Second pass, receipt {row}: insert {', '.join(kept)}. Receipts with the same beginning share their nodes.",
                    content(new, kept, [row])), 2.4
    found = {(item,): len(tids([item])) for item in frequent}
    for item in reversed(frequent[1:]):
        paths = {path[:-1]: count for path, count in tree.items() if path[-1] == item}
        counts = {other: sum(count for path, count in paths.items() if other in path) for other in frequent}
        partners = [other for other, count in counts.items() if count >= MINSUP]
        found.update({(other, item): counts[other] for other in partners})
        base = ", ".join(f"({' '.join(path)}): {count}" for path, count in paths.items() if path)
        words = " and ".join(f"{other} + {item} ({counts[other]})" for other in partners) or "nothing"
        yield frame(title, f"Mine {item}: the paths above its nodes are {base}. Frequent with {item}: {words}.",
                    content([path for path in tree if path[-1] == item])), 3.4
    verify(found)
    yield frame(title, f"FP-growth has found {len(found)} frequent patterns with minSup = {MINSUP} and has read the database only twice.",
                content()), 5.0


def periodicity():
    """The gaps between the occurrences of a pattern."""
    import pandas as pd

    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth

    title, end = "What is the <span>periodicity</span> of a pattern?", 14
    for name, days in (("newspaper", [2, 5, 8, 11, 14]), ("jam", [1, 2, 3, 12, 14])):
        points = [0] + days + ([end] if days[-1] < end else [])
        gaps = [(a, b, b - a) for a, b in zip(points, points[1:])]
        largest = max(gap for _, _, gap in gaps)

        def content(number, final=False):
            def x(day):
                return f"{100 * day / end:.2f}%"
            marks = "".join(f'<i class="tick" style="left:{x(day)}">{day}</i>' for day in range(end + 1))
            dots = "".join(f'<i class="dot" style="left:{x(day)}"></i>' for day in days if day <= points[min(number, len(points) - 1)])
            spans = "".join(f'<div class="gap{" max" if final and gap == largest else ""}" style="left:calc({x(a)} + 4px);width:calc({x(b - a)} - 8px)">{gap}</div>'
                            for a, b, gap in gaps[:number])
            return f'<div class="line"><div class="axis"></div>{marks}{dots}{spans}</div>'

        yield frame(title, f"The days on which {name} is sold, from day 0 to day {end}", content(0)), 1.8
        for number in range(1, len(gaps) + 1):
            yield frame(title, f"{name}: the time from day {gaps[number - 1][0]} to day {gaps[number - 1][1]} is {gaps[number - 1][2]}",
                        content(number)), 1.1
        db = pd.DataFrame({"TS": range(1, end + 1), "Transactions": [[name] if day in days else ["other"] for day in range(1, end + 1)]})
        if mined(PFPGrowth, db, 1, end)[frozenset([name])] != [len(days), largest]:
            raise SystemExit("the animation differs from the result of PAMI")
        verdict = "periodic" if largest <= 3 else "not periodic, although it is sold as often"
        yield frame(title, f"The longest time without {name} is its periodicity: {largest}. With maxPer = 3, {name} is {verdict}.",
                    content(len(gaps), True)), 4.5


def workflow():
    return cards("Every algorithm <span>works the same way</span>", [
        ("blue", "page", "1", "Give the data", "A file, an address or a pandas data frame", 'iFile="baskets.csv"\nsep=","'),
        ("violet", "target", "2", "Set thresholds", "What counts as interesting?", "miner = FPGrowth(\n  iFile, minSup=12)"),
        ("green", "play", "3", "Mine", "PAMI finds the complete set of patterns", "miner.mine()"),
        ("orange", "download", "4", "Read and save", "A table, a file, and the time and memory used", "miner.getPatterns()\nminer.save(outFile)")],
        arrows=True)


def databases():
    return cards("Which <span>kind of data</span> do you have?", [
        ("blue", "basket", "", "Transactional", "Sets of items", "bread milk jam"),
        ("teal", "clock", "", "Temporal", "Items with a time first", "3 bread milk"),
        ("orange", "coin", "", "Utility", "Items, total, and the value of each", "bread milk:5:3 2"),
        ("violet", "flask", "", "Fuzzy", "Items and degrees from 0 to 1", "heat.High:0.8"),
        ("pink", "shield", "", "Uncertain", "Items and probabilities", "rain wind:0.9 0.4"),
        ("green", "target", "", "Georeferenced", "Places, and a file of neighbours", "Point(0 0) Point(0 1)"),
        ("blue", "play", "", "Sequence", "Sets of items in order", "login -1 search -1 buy"),
        ("teal", "branch", "", "Graph", "Vertices v and edges e", "t # 0\nv 0 A\nv 1 B\ne 0 1 x")], columns=4,
        note="One line of each kind. The items are separated by a tab unless you set sep.")


def example(family):
    """The algorithm that represents a family: a well-known one, or the first basic one whose picture has patterns to choose."""
    names = [".".join(file.relative_to(ROOT).with_suffix("").parts) + "." + name
             for file in modules(ROOT / "PAMI" / family, recursive=True) for name in algorithms(file)]
    names.sort(key=lambda name: (name.rpartition(".")[2] not in ("FPGrowth", "PFPGrowth"), ".basic." not in name, any(word in name for word in ("cuda", "pyspark", "parallel")), "<button" not in (picture(name) or "")))
    return names[0]


def pattern(family):
    """The image of a pattern type: its definition and the example of one algorithm."""
    title, kind, definition = FAMILIES[family]
    drawn = re.sub(r'<section class="pami-rules">.*?</section>', "", picture(example(family)), flags=re.S)
    drawn = drawn.replace("Choose a pattern: the marked rows contain", "The marked rows contain")
    css = (ROOT / "finalSphinxDocs/_static/pami.css").read_text(encoding="utf-8")
    script = (ROOT / "finalSphinxDocs/_static/pami-pictures.js").read_text(encoding="utf-8")
    definition = definition.replace(":math:`X \\Rightarrow Y`", "X \u2192 Y")
    definition = re.sub(r"\*(\w+)\*", r"<i>\1</i>", html.escape(definition.split(" The variants")[0]))
    return styled(f'''<style>{css}
        body {{ padding: 34px 38px 38px; }} h1 {{ font-size: 44px; }} header {{ display: flex; justify-content: space-between; align-items: center; gap: 20px; }}
        .words {{ font-size: 21px; margin: 10px 0 6px; color: #eef1ff; }} .pill {{ white-space: nowrap; }} .pami-play {{ display: none; }}
        .pami-picture {{ font-size: 20px; margin: 14px 0 0; padding: 0; background: none; gap: 34px; }} .pami-picture section {{ padding: 16px 18px; border-radius: 18px; }}
        .pami-picture h4 {{ font-size: 22px; margin-bottom: 9px; }} .pami-picture h5, .pami-picture th, .pami-found p, .pami-graphs figcaption {{ font-size: 16px; }}
        .pami-call strong {{ font-size: 23px; }} .pami-call code {{ font-size: 17px; padding: 3px 7px; border-radius: 7px; }} .pami-found li > * {{ font: 18px/1.5 Lato; }}</style>
        <header><h1 class="title">{title}</h1><span class="pill blue">{DATABASES[kind][0]}</span></header>
        <p class="words">{definition}</p>{drawn}<script>{script}</script>''')


STILLS = {"workflow": workflow, "databases": databases}
ANIMATIONS = {"apriori": (apriori, 420), "eclat": (eclat, 500), "fpgrowth": (fpgrowth, 500), "periodicity": (periodicity, 330)}


def main():
    """Write the images named on the command line, or all."""
    from playwright.sync_api import sync_playwright

    names = [name.split(".")[0] for name in sys.argv[1:]] or [*STILLS, *ANIMATIONS, *FAMILIES]
    (OUT / "patterns").mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for name in names:
            if name in ANIMATIONS:
                pages, height = ANIMATIONS[name]
                writeAnimation(browser, pages(), height, OUT / f"{name}.gif")
                continue
            tab = browser.new_page(viewport={"width": 1280, "height": 100}, device_scale_factor=1.25, reduced_motion="reduce")
            tab.set_content(STILLS[name]() if name in STILLS else pattern(name))
            path = OUT / f"{name}.jpg" if name in STILLS else OUT / "patterns" / f"{name}.jpg"
            tab.screenshot(path=path, full_page=True, type="jpeg", quality=80)
            tab.close()
        browser.close()


if __name__ == "__main__":
    main()
