"""Render the images of the chapter "Learn in pictures" of the documentation (finalSphinxDocs/images/learn).

* ideas: ``searchspace.gif``, ``minsup.gif``, ``condensed.gif``;
* algorithms: ``utility.gif``, ``sequences.gif``, ``fuzzy.gif``, ``uncertain.gif``, ``neighbours.gif``;
* synthetic data: ``generator.gif``, ``timestamps.gif``, ``fuzzyGenerators.gif``, ``generators.jpg``, ``randomReal.jpg``;
* statistics: ``statistics.gif``, ``longtail.gif``.

Every number is computed by PAMI, or computed here and compared with the result of PAMI.

Usage: python tools/docs/learn_images.py [name ...]    (all images without a name)

It needs the packages playwright and pillow, Google Chrome and the font Lato, and downloads the database Retail.
"""

import contextlib
import html
import io
import os
import shutil
import sys
import tempfile
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from docs_images import OUT, frame, receipts, tids
from readme_images import RECEIPTS, writeAnimation
from tutorial_images import cards, mined

FOLDER = OUT / "learn"
STYLE = """<style>
h2 { min-height: 56px; margin-bottom: 12px; }
svg.draw { display: block; width: 908px; } svg.draw text { font: 700 17px Lato; fill: #17145e; text-anchor: middle; }
svg.draw .soft { fill: #c3cbf7; } svg.draw .light { fill: #f6f7ff; } svg.draw .left { text-anchor: start; } svg.draw .right { text-anchor: end; } svg.draw .big { font: 900 30px Lato; }
.box { fill: #fff; } .box.no { fill: #ffd3e6; } .box.dim { opacity: .28; } .box.now { stroke: #6fe9ff; stroke-width: 5; } .box.closed { fill: #bdf3d4; } .box.max { fill: #ffd894; }
svg.draw .dim:not(.box) { fill: #d5dcff; opacity: .75; } .edge { stroke: #8fa0f5; stroke-width: 2; } .edge.cut { stroke: #ff9bf0; stroke-dasharray: 5 5; }
.grid { border-collapse: separate; border-spacing: 6px; font-size: 19px; } .grid th { color: #c3cbf7; font-weight: 700; padding: 3px 10px; text-align: center; }
.grid td { background: #fff; color: #17145e; border-radius: 10px; padding: 7px 13px; text-align: center; min-width: 44px; } .grid td.hit { background: #1557e6; color: #fff; font-weight: 700; }
.grid td.sum { background: #6fe9ff; font-weight: 900; } .grid td.no { background: #ffd3e6; } .grid td.empty { background: #ffffff22; color: #c3cbf7; } .grid td.wide { text-align: left; }
.side { display: grid; grid-template-columns: auto 1fr; gap: 26px; align-items: start; } .facts { display: grid; gap: 9px; font-size: 19px; }
.facts div { background: #fff; color: #17145e; border-radius: 12px; padding: 7px 14px; } .facts div.off { visibility: hidden; } .facts b { float: right; margin-left: 18px; color: #1557e6; }
.facts div.now { box-shadow: 0 0 0 4px #6fe9ff; } .facts div.no { background: #ffd3e6; } .facts div.no b { color: #b0155f; }
</style>"""


def page(title, text, content):
    return frame(title, text, STYLE + content)


def same(ours, theirs, what):
    if ours != theirs:
        raise SystemExit(f"{what}: the picture differs from the result of PAMI: {ours} {theirs}")


def quiet(call):
    with contextlib.redirect_stdout(io.StringIO()):
        return call()


def svg(height, content):
    return f'<svg class="draw" viewBox="0 0 908 {height}">{content}</svg>'


def box(x, y, words, kind="", width=128):
    """A white box with one or two lines of words."""
    first, _, second = words.partition("|")
    lower = f'<text x="{x}" y="{y + 19}" class="{"dim" if "dim" in kind else ""}" style="font-size:15px">{second}</text>' if second else ""
    return (f'<rect class="box {kind}" x="{x - width / 2}" y="{y - 25}" width="{width}" height="50" rx="13"/>'
            f'<text class="{"dim" if "dim" in kind else ""}" x="{x}" y="{y + (0 if second else 6)}">{first}</text>{lower}')


# ---------------------------------------------------------------- the ideas

ITEMS = ("bread", "milk", "butter", "jam")


def lattice(kinds, words, cuts=()):
    """All combinations of the four items; `kinds` and `words` give the class and the second line of each."""
    place = {}
    for size in range(1, 5):
        level = list(combinations(ITEMS, size))
        for number, items in enumerate(level):
            place[items] = (908 * (number + .5) / len(level), 34 + 88 * (size - 1))
    lines = "".join(
        f'<line class="edge{" cut" if b in cuts else ""}" x1="{place[a][0]}" y1="{place[a][1] + 25}" x2="{place[b][0]}" y2="{place[b][1] - 25}"/>'
        for a in place for b in place if len(b) == len(a) + 1 and set(a) < set(b))
    short = {"bread": "bread", "milk": "milk", "butter": "butter", "jam": "jam"}
    width = {1: 128, 2: 142, 3: 200, 4: 270}
    return svg(330, lines + "".join(
        box(x, y, " ".join(short[i] for i in items) + "|" + words.get(items, ""), kinds.get(items, ""), width[len(items)])
        for items, (x, y) in place.items()))


def searchspace():
    title, minSup = "Why is mining <span>hard</span>, and how is it made fast?", 3
    everything = [c for size in range(1, 5) for c in combinations(ITEMS, size)]
    yield page(title, "Four items can be combined in 15 ways. Each box is a possible pattern.", lattice({}, {})), 3.5
    yield page(title, f"10 items: {2 ** 10 - 1:,} combinations. 20 items: {2 ** 20 - 1:,}. 100 items: a number with "
                      f"{len(str(2 ** 100 - 1))} digits. Counting all of them is impossible.", lattice({}, {})), 5
    kinds, words, cut, counted = {}, {}, set(), 0
    for items in everything:
        if items in cut:
            continue
        support = len(tids(items))
        counted += 1
        words[items] = f"on {support} receipts"
        above = [c for c in everything if set(items) < set(c) and c not in cut]
        if support >= minSup:
            kinds[items] = ""
            yield page(title, f"Count {' + '.join(items)}: {support} of the 5 receipts. That is enough (minSup = {minSup}).",
                       lattice({**kinds, items: "now"}, words, cut)), 1.6
            continue
        kinds[items] = "no"
        for larger in above:
            cut.add(larger)
            kinds[larger] = "dim"
        lost = f"The {len(above)} larger combinations with it" if len(above) > 1 else "The larger combination with it" if above else "It"
        yield page(title, f"Count {' + '.join(items)}: only {support} receipts. {lost} cannot be on more receipts, so "
                          f"{'they need' if len(above) > 1 else 'it needs'} no counting.",
                   lattice({**kinds, items: "no now"}, words, cut)), 4
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    db = pd.DataFrame({"Transactions": RECEIPTS})
    same({frozenset(i) for i in everything if kinds[i] == ""}, set(mined(FPGrowth, db, minSup)), "searchspace")
    yield page(title, f"Only {counted} of 15 combinations were counted. This shortcut is the <b>Apriori property</b>: "
                      "a pattern is never more frequent than its parts.", lattice(kinds, words, cut)), 6


def minsup():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    title = "What does <span>minSup</span> do?"
    db = pd.DataFrame({"Transactions": RECEIPTS})
    order = sorted(mined(FPGrowth, db, 1).items(), key=lambda x: (-x[1][0] if isinstance(x[1], list) else -x[1], len(x[0]), sorted(x[0])))
    value = [(p, s[0] if isinstance(s, list) else s) for p, s in order]
    width = 860 / len(value)

    def chart(limit):
        y = 250 - 45 * limit + 2
        bars = "".join(
            f'<rect x="{40 + k * width + 4:.1f}" y="{250 - 45 * s}" width="{width - 8:.1f}" height="{45 * s}" rx="5" fill="{"#6fe9ff" if s >= limit else "#ffffff3a"}"/>'
            f'<text class="{"light" if s >= limit else "soft"}" style="font-size:16px;text-anchor:end" transform="translate({40 + k * width + width / 2 + 5:.1f} 262) rotate(-55)">{" + ".join(sorted(p))}</text>'
            for k, (p, s) in enumerate(value))
        axis = "".join(f'<text class="soft" x="22" y="{256 - 45 * k}">{k}</text>' for k in range(1, 6))
        return svg(445, axis + bars + f'<line x1="36" x2="900" y1="{y}" y2="{y}" stroke="#ff9bf0" stroke-width="4"/>')

    yield page(title, f"The {len(value)} combinations that occur on the five receipts, and the number of receipts of each (its support).", chart(1)), 4
    for limit in (5, 4, 3, 2, 1):
        kept = [p for p, s in value if s >= limit]
        same(set(kept), set(mined(FPGrowth, db, limit)), "minsup")
        words = {5: "Too strict: nothing is left.", 1: "Too loose: everything is a pattern, also what happened once."}.get(limit, "")
        yield page(title, f"minSup = {limit}: {len(kept)} pattern{'' if len(kept) == 1 else 's'} reach the pink line. {words}", chart(limit)), 3.2 if limit in (5, 1) else 2.4


def condensed():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    from PAMI.frequentPattern.closed.CHARM import CHARM
    from PAMI.frequentPattern.maximal.MaxFPGrowth import MaxFPGrowth

    title, minSup = "All, closed and maximal <span>patterns</span>", 2
    rows = [[i for i in r if i in ITEMS] for r in RECEIPTS]
    db = pd.DataFrame({"Transactions": rows})
    everything = [c for size in range(1, 5) for c in combinations(ITEMS, size)]
    support = {c: len(tids(c)) for c in everything}
    words = {c: f"on {support[c]} receipts" if support[c] > 1 else "on 1 receipt" for c in everything}
    frequent = [c for c in everything if support[c] >= minSup]
    larger = {c: [d for d in everything if len(d) == len(c) + 1 and set(c) < set(d)] for c in frequent}
    closed = [c for c in frequent if all(support[d] < support[c] for d in larger[c])]
    maximal = [c for c in frequent if all(support[d] < minSup for d in larger[c])]
    for ours, miner in ((frequent, FPGrowth), (closed, CHARM), (maximal, MaxFPGrowth)):
        same({frozenset(c) for c in ours}, set(mined(miner, db, minSup)), "condensed")
    base = {c: "" if c in frequent else "dim" for c in everything}
    yield page(title, f"With minSup = {minSup}, {len(frequent)} combinations are frequent. That is a long list for four items.", lattice(base, words)), 4
    lost = next(c for c in frequent if c not in closed)
    twin = next(d for d in larger[lost] if support[d] == support[lost])
    yield page(title, f"{' + '.join(lost)} is on {support[lost]} receipts, and so is {' + '.join(twin)}: they are the same receipts, "
                      "so the shorter pattern says nothing new.", lattice({**base, lost: "now", twin: "now"}, words)), 5
    kinds = {c: "closed" if c in closed else "dim" for c in everything}
    yield page(title, f"<b>Closed</b> patterns (green) have no larger pattern with the same support: {len(closed)} instead of "
                      f"{len(frequent)}, and no information is lost.", lattice(kinds, words)), 5
    kinds = {c: "max" if c in maximal else "dim" for c in everything}
    yield page(title, f"<b>Maximal</b> patterns (orange) have no larger frequent pattern at all: {len(maximal)}. They give the shortest list, but the "
                      "supports of the smaller patterns are lost.", lattice(kinds, words)), 6


# ---------------------------------------------------------------- the algorithms

def table(head, rows, marked=()):
    """A table; a cell is a value or (value, class)."""
    def cell(value):
        value, kind = value if isinstance(value, tuple) else (value, "")
        return f'<td class="{kind}">{value}</td>'
    return '<table class="grid"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join(
        "<tr>" + "".join(cell(c) for c in row) + "</tr>" for row in rows) + "</table>"


def facts(entries):
    """Lines of (words, number, class)."""
    return '<div class="facts">' + "".join(f'<div class="{kind}">{words}<b>{number}</b></div>' for words, number, kind in entries) + "</div>"


def utility():
    from PAMI.highUtilityPattern.basic.EFIM import EFIM

    title, minUtil = "High-utility patterns: <span>value</span> instead of frequency", 20
    items = ["bread", "butter", "milk", "jam"]
    sales = [{"bread": 3, "milk": 2}, {"bread": 1, "butter": 8, "milk": 4}, {"bread": 2, "butter": 4}, {"bread": 1, "milk": 2, "jam": 10},
             {"bread": 2, "butter": 4, "milk": 6}]

    def worth(pattern):
        return [sum(sale[i] for i in pattern) if all(i in sale for i in pattern) else 0 for sale in sales]

    def content(pattern=(), lines=(), total=False):
        rows = []
        for number, sale in enumerate(sales, 1):
            inside = pattern and all(i in sale for i in pattern)
            rows.append([number, *((sale[i], "hit" if inside and i in pattern else "") if i in sale else ("", "empty") for i in items),
                         (sum(sale.values()), "sum" if total and inside else "")])
        return f'<div class="side">{table(["receipt", *items, "total"], rows)}{facts(lines)}</div>'

    lines = []
    yield page(title, "Each number is the money earned with an item on a receipt. Which combinations earn at least 20 (minUtil)?", content()), 4
    for pattern in (("butter",), ("butter", "milk"), ("bread", "butter", "milk")):
        value = sum(worth(pattern))
        lines.append((" + ".join(pattern), value, "" if value >= minUtil else "no"))
        extra = {1: f"below {minUtil}, so it is not a high-utility pattern.", 2: "more than butter alone! A larger pattern can be worth more, so the "
                 "shortcut of frequent patterns does not work here.", 3: "even more."}[len(pattern)]
        yield page(title, f"{' + '.join(pattern)}: {' + '.join(str(v) for v in worth(pattern) if v)} = {value}, {extra}",
                   content(pattern, [*lines[:-1], (*lines[-1][:2], lines[-1][2] + " now")])), 5
    for item in ("butter", "jam"):
        bound = sum(sum(s.values()) for s in sales if item in s)
        lines.append((f"{item}: at most", bound, "" if bound >= minUtil else "no"))
        yield page(title, f"The way out is a limit: no pattern with {item} can earn more than the total of the receipts with {item}, {bound}. "
                          + ("It may be extended." if bound >= minUtil else f"That is below {minUtil}, so every pattern with {item} is skipped."),
                   content((item,), [*lines[:-1], (*lines[-1][:2], lines[-1][2] + " now")], True)), 5
    found = {frozenset(c): sum(worth(c)) for size in range(1, 5) for c in combinations(items, size) if sum(worth(c)) >= minUtil}
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as file:
        file.write("\n".join(f"{' '.join(s)}:{sum(s.values())}:{' '.join(map(str, s.values()))}" for s in sales) + "\n")
    same(found, mined(EFIM, file.name, minUtil=minUtil, sep=" "), "utility")
    os.unlink(file.name)
    best = sorted(found.items(), key=lambda x: -x[1])
    yield page(title, f"The {len(found)} high-utility patterns. EFIM, HMiner and UPGrowth use tighter limits of the same kind.",
               content((), [(" + ".join(sorted(p)), v, "") for p, v in best])), 6


def sequences():
    from PAMI.sequentialPattern.basic.PrefixSpan import PrefixSpan

    title, minSup = "How <span>PrefixSpan</span> finds patterns in sequences", 3
    visits = [["search", "view", "buy"], ["search", "help", "view", "buy"], ["view", "search", "buy"], ["search", "view", "leave"]]

    def after(prefix):
        """The position after the first match of the prefix in each visit, or None."""
        places = []
        for visit in visits:
            place = 0
            for page_ in prefix:
                place = visit.index(page_, place) + 1 if page_ in visit[place:] else None
                if place is None:
                    break
            places.append(place)
        return places

    def content(prefix=(), entries=()):
        places, rows = after(prefix), []
        for number, (visit, place) in enumerate(zip(visits, places), 1):
            cells = []
            for k in range(4):
                if k >= len(visit):
                    cells.append(("", "empty"))
                else:
                    cells.append((visit[k], "empty" if place is None or k < place and prefix else ""))
            if prefix and place is not None:
                position, rest = 0, iter(prefix)
                for wanted in rest:
                    position = visit.index(wanted, position)
                    cells[position] = (visit[position], "hit")
                    position += 1
            rows.append([f"visitor {number}", *cells])
        return f'<div class="side">{table(["", "1st", "2nd", "3rd", "4th"], rows)}{facts(entries)}</div>'

    found = {}

    def grow(prefix):
        counts = Counter(p for visit, place in zip(visits, after(prefix)) if place is not None for p in set(visit[place:]))
        names = sorted(counts, key=lambda p: (-counts[p], p))
        arrow = " → ".join(prefix)
        lines = [(f"{arrow + ' → ' if prefix else ''}{p}", counts[p], "" if counts[p] >= minSup else "no") for p in names]
        words = "Count in how many visits each page occurs." if not prefix else \
            f"After {arrow} (blue), only the rest of each visit matters. Count the pages in the rests."
        if prefix and not any(counts[p] >= minSup for p in names):
            words = f"After {arrow} (blue), no page occurs often enough in the rests, so the pattern does not grow."
        yield page(title, f"{words} minSup = {minSup}.", content(prefix, lines)), 5
        for name in names:
            if counts[name] >= minSup:
                found[prefix + (name,)] = counts[name]
                yield from grow(prefix + (name,))

    yield page(title, "Four visitors of a shop on the web, and the pages that they opened one after another.", content()), 3.5
    yield from grow(())
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as file:
        file.write("\n".join(":".join(v) for v in visits) + "\n")
    miner = PrefixSpan(file.name, minSup=minSup)
    quiet(miner.mine)
    os.unlink(file.name)
    import ast
    same(found, {tuple(x for x in (ast.literal_eval(k) if isinstance(k, str) else k) if x != ":"): v for k, v in miner.getPatterns().items()}, "sequences")
    yield page(title, f"{len(found)} sequential patterns. The order counts: search → buy is one, buy → search is not.",
               content((), [(" → ".join(p), s, "") for p, s in found.items()])), 6


def fuzzy():
    from PAMI.fuzzyFrequentPattern.basic.FFIMiner import FFIMiner

    title = "Fuzzy patterns: from <span>numbers</span> to words"
    corners = {"cool": (0, 10, 20), "warm": (10, 20, 30), "hot": (20, 30, 40)}
    colors = {"cool": "#6fe9ff", "warm": "#ffd894", "hot": "#ff9bf0"}

    def degree(name, value):
        low, top, high = corners[name]
        if name == "cool" and value <= top or name == "hot" and value >= top:
            return 1.0
        return round(max(0.0, min((value - low) / (top - low), (high - value) / (high - top))), 2)

    def plot(value=None):
        def x(t):
            return 70 + (t - 5) * 26

        def y(d):
            return 250 - 190 * d
        lines = "".join(f'<polyline fill="none" stroke="{colors[n]}" stroke-width="5" points="' + " ".join(f"{x(t)},{y(degree(n, t))}" for t in (5, 10, 20, 30, 35))
                        + f'"/><text class="light" x="{x({"cool": 7.2, "warm": 20, "hot": 33}[n])}" y="{y(1) - 14}">{n}</text>' for n in corners)
        axis = f'<line x1="{x(5)}" x2="{x(35)}" y1="250" y2="250" stroke="#aebcff" stroke-width="3"/>' + "".join(
            f'<text class="soft" x="{x(t)}" y="276">{t}°</text>' for t in range(5, 36, 5)) + '<text class="soft right" x="58" y="256">0</text><text class="soft right" x="58" y="66">1</text>'
        now = ""
        if value is not None:
            now = f'<line x1="{x(value)}" x2="{x(value)}" y1="250" y2="50" stroke="#fff" stroke-width="3" stroke-dasharray="6 5"/>' + "".join(
                f'<circle cx="{x(value)}" cy="{y(degree(n, value))}" r="10" fill="{colors[n]}"/>' for n in corners if degree(n, value))
        return f'<svg class="draw" style="width:870px" viewBox="0 0 880 290">{axis}{lines}{now}</svg>'

    yield page(title, "Is 24° warm or hot? A sharp limit is unfair: 24.9° would be warm and 25.1° hot.", plot()), 4
    for value in (12, 24, 28):
        words = " and ".join(f"{n} to degree {degree(n, value):g}" for n in corners if degree(n, value))
        yield page(title, f"{value}° is {words}. The degrees come from the lines.", plot(value)), 4
    days = [(28, 5), (24, 4), (26, 6), (12, 1)]
    names, rows, lists = ["warm", "hot", "ice cream"], [], []
    for number, (heat, sold) in enumerate(days, 1):
        lists.append({"warm": degree("warm", heat), "hot": degree("hot", heat), "ice cream": round(sold / 6, 2)})
        rows.append([number, f"{heat}°", *(f"{lists[-1][n]:g}" if lists[-1][n] else ("0", "empty") for n in names), (f"{min(lists[-1]['hot'], lists[-1]['ice cream']):g}", "sum")])
    total = round(sum(min(d["hot"], d["ice cream"]) for d in lists), 2)
    db = pd.DataFrame({"Transactions": [[n.replace(" ", "_") + (".H" if n != "ice cream" else ".M") for n in ("hot", "ice cream") if d[n]] for d in lists],
                       "fuzzyValues": [[d[n] for n in ("hot", "ice cream") if d[n]] for d in lists]})
    patterns = {k: round(float(v[0] if isinstance(v, (list, tuple)) else v), 2) for k, v in mined(FFIMiner, db, 1).items()}
    same(patterns[frozenset(["hot.H", "ice_cream.M"])], total, "fuzzy")
    yield page(title, "Four days: the degree of a pattern on a day is the smallest degree of its items, here of hot and of many ice creams.",
               table(["day", "heat", *names, "hot + ice cream"], rows)), 6
    yield page(title, f"The support of hot + ice cream is the sum: {' + '.join(r[-1][0] for r in rows)} = {total:g} days.",
               table(["day", "heat", *names, "hot + ice cream"], rows)), 5


def uncertain():
    from PAMI.uncertainFrequentPattern.basic.PUFGrowth import PUFGrowth

    title = "Uncertain data: patterns with <span>probabilities</span>"
    days = [{"rain": .9, "delay": .8}, {"rain": .5, "delay": .4}, {"rain": 1.0}, {"rain": .8, "delay": 1.0}]
    products = [round(d.get("rain", 0) * d.get("delay", 0), 2) for d in days]

    def content(until, final=False):
        rows = [[k, *(f"{d[i]:.0%}" if i in d else ("", "empty") for i in ("rain", "delay")),
                 ((f"{p:g}", "sum") if k <= until else ("?", "empty"))] for k, (d, p) in enumerate(zip(days, products), 1)]
        lines = [("expected number of days", f"{sum(products):g}", "now")] if final else []
        return f'<div class="side">{table(["day", "rain", "delay", "both"], rows)}{facts(lines)}</div>'

    yield page(title, "A forecast or a weak sensor is not sure. Each number is the probability that the event took place.", content(0)), 4
    for number, (day, product) in enumerate(zip(days, products), 1):
        words = f"{day['rain']:g} × {day['delay']:g} = {product:g}" if "delay" in day else "no delay is reported, so it is 0"
        yield page(title, f"Day {number}: the probability of rain and delay together is {words}.", content(number)), 2.6
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as file:
        file.write("\n".join("\t".join(d) + ":" + "\t".join(map(str, d.values())) for d in days) + "\n")
    result = {frozenset(k.split()): round(float(v), 2) for k, v in ((" ".join(k), v) for k, v in mined(PUFGrowth, file.name, 1).items())}
    os.unlink(file.name)
    same(result[frozenset(["rain", "delay"])], round(sum(products), 2), "uncertain")
    yield page(title, f"The sum is the <b>expected support</b>: rain and delay are expected together on {sum(products):g} of the 4 days.", content(4, True)), 6


def neighbours():
    from PAMI.extras.neighbours.FindNeighboursUsingEuclidean import FindNeighboursUsingEuclidean
    from PAMI.georeferencedFrequentPattern.basic.SpatialECLAT import SpatialECLAT

    title, maxDist, minSup = "Patterns of <span>places</span>", 3, 3
    places = {"A": (2, 2), "B": (4, 3), "C": (5, 1), "D": (13, 4), "E": (15, 3)}
    days = ["ABD", "ABCD", "ABCDE", "AD", "BCE"]

    def near(a, b):
        return sum((u - v) ** 2 for u, v in zip(places[a], places[b])) ** .5 <= maxDist

    def content(center=None, day="", pairs=(), entries=()):
        def x(p):
            return 20 + 33 * places[p][0]

        def y(p):
            return 280 - 52 * places[p][1]
        circle = f'<ellipse cx="{x(center)}" cy="{y(center)}" rx="{33 * maxDist}" ry="{52 * maxDist}" fill="#6fe9ff22" stroke="#6fe9ff" stroke-width="3" stroke-dasharray="8 6"/>' if center else ""
        lines = "".join(f'<line x1="{x(a)}" y1="{y(a)}" x2="{x(b)}" y2="{y(b)}" stroke="#ff9bf0" stroke-width="6"/>' for a, b in pairs)
        dots = "".join(f'<circle cx="{x(p)}" cy="{y(p)}" r="21" fill="{"#ff9bf0" if p in day else "#fff"}"/><text x="{x(p)}" y="{y(p) + 6}">{p}</text>' for p in places)
        plot = f'<svg class="draw" style="width:560px;background:#ffffff14;border-radius:18px" viewBox="0 0 560 310">{circle}{lines}{dots}</svg>'
        return f'<div class="side">{plot}{facts(entries)}</div>'

    pairs = [p for p in combinations(places, 2) if near(*p)]
    yield page(title, "Five measuring stations on a map. Which of them report high pollution together, and are close to each other?", content()), 4
    for center in "BD":
        close = [p for p in places if p != center and near(center, p)]
        yield page(title, f"Neighbours are at most maxDist = {maxDist} apart. The neighbours of {center} are {' and '.join(close)}.", content(center)), 3
    lines = []
    for number, day in enumerate(days, 1):
        lines.append((f"day {number}", " ".join(day), ""))
        yield page(title, f"Day {number}: high pollution at {', '.join(day)}.", content(None, day, pairs, lines)), 1.7
    count = {c: sum(set(c) <= set(d) for d in days) for size in (1, 2, 3) for c in combinations(places, size)}
    lines = [("A + D", f"{count['A', 'D']} days, but far apart", "no"), ("A + B", f"{count['A', 'B']} days, neighbours", ""), ("B + C", f"{count['B', 'C']} days, neighbours", "")]
    yield page(title, f"A and D are often polluted together (minSup = {minSup}), but they are not neighbours, so the pattern is not reported.",
               content(None, "AD", pairs, lines)), 6
    name = {p: f"Point({places[p][0]} {places[p][1]})" for p in places}
    with tempfile.TemporaryDirectory() as folder:
        file, nearby = os.path.join(folder, "db.txt"), os.path.join(folder, "nb.txt")
        with open(file, "w") as handle:
            handle.write("\n".join("\t".join([str(k), *(name[p] for p in d)]) for k, d in enumerate(days, 1)) + "\n")
        finder = FindNeighboursUsingEuclidean(file, maxDist=maxDist)
        quiet(finder.create)
        quiet(lambda: finder.save(nearby))
        listed = {line.split("\t")[0]: set(line.rstrip("\n").split("\t")[1:]) - {""} for line in open(nearby)}
        same({name[p]: {name[q] for q in places if q != p and near(p, q)} for p in places}, listed, "neighbours")
        db = pd.DataFrame({"Transactions": [[name[p] for p in d] for d in days]})
        miner = SpatialECLAT(db, nearby, minSup)
        quiet(miner.mine)
        result = {frozenset(k.split("\t") if isinstance(k, str) else k) for k in miner.getPatterns()}
    found = {c for c in count if count[c] >= minSup and all(near(*p) for p in combinations(c, 2))}
    same({frozenset(name[p] for p in c) for c in found}, result, "neighbours")
    larger = [c for c in found if len(c) > 1]
    yield page(title, "The georeferenced frequent patterns with more than one place.",
               content(None, "", [p for p in larger if len(p) == 2], [(" + ".join(c), f"{count[c]} days", "") for c in sorted(larger)])), 6


# ---------------------------------------------------------------- synthetic data

def generator():
    from PAMI.extras.syntheticDataGenerator.TransactionalDatabase import TransactionalDatabase

    title, size, average, items = "How a <span>synthetic database</span> is made", 5, 3, 8
    np.random.seed(0)
    maker = TransactionalDatabase(size, average, items)
    maker.create()
    np.random.seed(0)
    drawn = np.random.rand(size)
    lengths = np.clip(np.where((wanted := np.round(drawn / drawn.sum() * average * size)) == 0, 1, wanted), 1, items).astype(int)
    same([int(n) for n in lengths], [len(t) for t in maker.db], "generator")

    def content(step, until=0):
        rows = []
        for number in range(size):
            chosen = [int(i) for i in maker.db[number]]
            row = [number + 1, f"{drawn[number]:.2f}" if step > 0 else ("", "empty"), (int(lengths[number]), "sum") if step > 1 else ("", "empty")]
            row += [(i, "hit") if number < until and i in chosen else ("", "empty") for i in range(1, items + 1)]
            rows.append(row)
        return table(["row", "random", "length", *[f"item {i}" for i in range(1, items + 1)]], rows)

    code = f"TransactionalDatabase(databaseSize={size}, avgItemsPerTransaction={average}, numItems={items})"
    yield page(title, f"You choose three numbers: {size} transactions, {average} items in each on average, and {items} different items.", content(0)), 4
    yield page(title, "Step 1: draw one random number between 0 and 1 for every transaction.", content(1)), 3
    yield page(title, f"Step 2: scale the numbers to lengths that add up to about {size} × {average} = {size * average}. Here the sum is {lengths.sum()}.", content(2)), 4.5
    for number in range(size):
        yield page(title, f"Step 3: transaction {number + 1} draws {lengths[number]} different item{'s' if lengths[number] > 1 else ''} at random: "
                          f"{', '.join(map(str, maker.db[number]))}.", content(2, number + 1)), 1.8
    yield page(title, f"Ready. <code>{code}</code> makes it, and larger numbers make millions of rows.", content(2, size)), 6


def timestamps():
    from PAMI.extras.syntheticDataGenerator.TemporalDatabase import TemporalDatabase

    title, size, same_, skip = "Synthetic data <span>with time</span>", 9, .25, .25
    np.random.seed(5)
    maker = TemporalDatabase(size, 3, 9, occurrenceProbabilityOfSameTimestamp=same_, occurrenceProbabilityToSkipSubsequentTimestamp=skip)
    maker.create()
    times = [int(row[0]) for row in maker.db]
    steps = [b - a for a, b in zip([0, *times], times)]
    if set(steps) != {0, 1, 2}:
        raise SystemExit("choose a seed that shows all three cases")
    last = max(times)

    def content(until):
        def x(t):
            return 60 + 800 * t / last
        axis = f'<line x1="{x(0)}" x2="{x(last)}" y1="220" y2="220" stroke="#aebcff" stroke-width="4"/>' + "".join(
            f'<text class="soft" x="{x(t)}" y="256">{t}</text><circle cx="{x(t)}" cy="220" r="6" fill="#aebcff"/>' for t in range(last + 1))
        seen, drawn = Counter(), ""
        for number in range(until):
            t = times[number]
            seen[t] += 1
            drawn += box(x(t), 235 - 58 * seen[t] - 8, f"row {number + 1}", "now" if number == until - 1 and until < size else "", 66)
        return svg(280, axis + drawn)

    yield page(title, "Every transaction gets a time. Two probabilities decide how regular the times are.", content(0)), 3.5
    for number, step in enumerate(steps, 1):
        words = {0: f"the same time as the row before (probability {same_:g})", 1: "one step later", 2: f"one time is skipped (probability {skip:g})"}[step]
        yield page(title, f"Row {number} at time {times[number - 1]}: {words}.", content(number)), 1.7
    yield page(title, "Several rows at one time and gaps in time are common in real data. A good test database has both.", content(size)), 5


def fuzzyGenerators():
    from PAMI.extras.syntheticDataGenerator.fuzzyDatabase import FuzzyDatabase
    from PAMI.extras.syntheticDataGenerator.fuzzyGeoReferentialTemporalDatabase import FuzzyGeoReferentialTemporalDatabase

    title, size, distance = "Synthetic <span>fuzzy data</span>", 6, 3
    plain = FuzzyDatabase(size, 4, 3, seed=105).create()
    maker = FuzzyGeoReferentialTemporalDatabase(size, 4, 3, 0, 0, 5, 5, seed=105)
    full, points = maker.create(), maker.itemPoint
    same([[str(points[item]) for item in row] for row in plain["Transactions"]], full["Transactions"].tolist(), "fuzzyGenerators")
    same(plain["fuzzyValues"].tolist(), full["fuzzyValues"].tolist(), "fuzzyGenerators")
    near = {frozenset((item, other)) for item, row in maker.createNeighbours(distance).itertuples(index=False) for other in row}
    colors = dict(zip(points, ("#6fe9ff", "#ffd894", "#ff9bf0", "#bdf3d4")))

    def content(degrees=False, times=False, places=False, chosen=None, links=False):
        rows = ""
        for number, (items, values, time) in enumerate(zip(plain["Transactions"], plain["fuzzyValues"], full["TS"])):
            y = 46 + 58 * number
            rows += (box(52, y, f"time {time}", "now" if chosen == time else "", 90) if times else f'<text class="soft" x="52" y="{y + 6}">row {number + 1}</text>')
            for k, (item, value) in enumerate(zip(items, values)):
                x = 170 + 142 * k
                name = str(points[item]) if places else f"item {item}"
                rows += (f'<rect x="{x - 66}" y="{y - 24}" width="132" height="48" rx="12" fill="{colors[item]}"/>'
                         f'<text x="{x}" y="{y - 1 if degrees else y + 6}">{name}</text>' + (f'<text x="{x}" y="{y + 18}" style="font-size:15px;font-weight:400">{value:g}</text>' if degrees else ""))
        if places:
            def at(p):
                return 600 + 62 * p[0], 306 - 60 * p[1]
            rows += '<rect x="560" y="14" width="330" height="340" rx="18" fill="#ffffff14"/>'
            rows += "".join('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#fff" stroke-width="4"/>'.format(*at(p), *at(q))
                            for (a, p), (b, q) in combinations(points.items(), 2) if links and frozenset((str(p), str(q))) in near)
            rows += "".join(f'<circle cx="{at(p)[0]}" cy="{at(p)[1]}" r="17" fill="{colors[a]}"/><text class="light" x="{at(p)[0]}" y="{at(p)[1] + (-26 if p[1] > 2 else 36)}" style="font-size:15px">{p}</text>' for a, p in points.items())
        return svg(370, rows)

    yield page(title, "Six rows of random items: this is an ordinary transactional database.", content()), 4
    yield page(title, "Every item gets a degree above 0 and up to 1. This is what <code>FuzzyDatabase</code> makes.", content(True)), 5
    steps = [b - a for a, b in zip(full["TS"], full["TS"][1:])]
    if set(steps) != {0, 1, 2}:
        raise SystemExit("choose a seed that shows all three cases")
    yield page(title, "Every row gets a time: <code>FuzzyTemporalDatabase</code>.", content(True, True)), 4.5
    yield page(title, f"One time, {full['TS'][steps.index(2)] + 1}, is skipped, and two rows share the time {full['TS'][steps.index(0)]}, as in real data.", content(True, True, chosen=full["TS"][steps.index(0)])), 4.5
    yield page(title, "The items become places on a map: <code>FuzzyGeoReferentialTransactionalDatabase</code>.", content(True, False, True)), 5.5
    yield page(title, "Times and places together: <code>FuzzyGeoReferentialTemporalDatabase</code>.", content(True, True, True)), 5
    yield page(title, f"<code>saveNeighbours</code> writes which places are at most maxDist = {distance} apart. The miners of places need this file.", content(True, True, True, links=True)), 6


def generators():
    entries = [("blue", "basket", "Transactions", "Sets of items", "TransactionalDatabase(\n  1000, 10, 100)"),
               ("teal", "clock", "With time", "Repeated times and gaps", "TemporalDatabase(\n  1000, 10, 100)"),
               ("orange", "coin", "With values", "Quantities and prices", "UtilityDatabase(\n  1000, 100, 10,\n  1, 9, 1, 50)"),
               ("violet", "flask", "Fuzzy", "Degrees from 0 to 1", "FuzzyDatabase(\n  1000, 100, 10)"),
               ("violet", "clock", "Fuzzy with time", "Degrees and times", "FuzzyTemporal...(\n  1000, 100, 10)"),
               ("violet", "target", "Fuzzy places", "Degrees at points on a map", "FuzzyGeoReferential\n  Transactional...(\n  1000, 100, 10,\n  0, 0, 50, 50)"),
               ("violet", "link", "Fuzzy places with time", "Degrees, points and times", "FuzzyGeoReferential\n  Temporal...(\n  1000, 100, 10,\n  0, 0, 50, 50)"),
               ("pink", "shield", "Uncertain", "Items with probabilities", "Uncertain...Database(\n  1000, 10, 100)"),
               ("green", "target", "Places", "Points on a map", "geoReferential...(\n  1000, 10, 100,\n  0, 0, 50, 50)"),
               ("blue", "play", "Sequences", "Sets of items in order", "SequentialDatabase(\n  1000, 100, 2, 5)"),
               ("teal", "branch", "Graphs", "Vertices and edges", 'certainGraph...(\n  100, 8, 10, 4, 2,\n  "graphs.txt")')]
    return cards("Which <span>synthetic data</span> do you need?", [(c, icon, "", *rest) for c, icon, *rest in entries], columns=4,
                 note="Every generator is a class of PAMI.extras.syntheticDataGenerator; long names are shortened here.")


def frequencies(database):
    from PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase

    stats = TransactionalDatabase(database)
    stats.run()
    return stats, list(stats.getSortedListOfItemFrequencies().values())


def retail():
    from PAMI import datasets

    file = quiet(lambda: datasets.load("Retail"))
    stats, counts = frequencies(str(file))
    return file, stats, counts


def curve(counts, size, width, height, limit=None):
    """The support of the items by rank, in percent of the transactions, both axes logarithmic."""
    ranks = sorted({min(len(counts), round(10 ** (k / 40))) for k in range(40 * 5)})
    top, right = 100, 5

    def x(rank):
        return 78 + (width - 100) * np.log10(rank) / np.log10(20000)

    def y(share):
        return 20 + (height - 70) * (2 - np.log10(max(share, .001))) / right
    grid = "".join(f'<line x1="78" x2="{width - 22}" y1="{y(s):.1f}" y2="{y(s):.1f}" stroke="#dfe5fb"/><text class="right" style="font-size:14px;font-weight:400" x="70" y="{y(s) + 5:.1f}">{s:g}%</text>'
                   for s in (100, 10, 1, .1, .01, .001)) + "".join(
        f'<text style="font-size:14px;font-weight:400" x="{x(r):.1f}" y="{height - 28}">{r:,}</text>' for r in (1, 10, 100, 1000, 10000)) + \
        f'<text style="font-size:14px;font-weight:400" x="{(width + 56) / 2}" y="{height - 6}">items, the most frequent first</text>'
    points = " ".join(f"{x(r):.1f},{y(top * counts[r - 1] / size):.1f}" for r in ranks)
    line = f'<polyline points="{points}" fill="none" stroke="#1557e6" stroke-width="4" stroke-linejoin="round"/>'
    if limit is None:
        return grid + line
    kept = sum(c / size * 100 >= limit for c in counts)
    return grid + (f'<rect x="78" y="20" width="{x(max(kept, 1)) - 78:.1f}" height="{y(limit) - 20:.1f}" fill="#6fe9ff44"/>' if kept else "") + line + \
        f'<line x1="78" x2="{width - 22}" y1="{y(limit):.1f}" y2="{y(limit):.1f}" stroke="#d42a92" stroke-width="3"/><text class="right" style="fill:#b0155f" x="{width - 26}" y="{y(limit) - 8:.1f}">minSup = {limit:g}%</text>'


def randomReal():
    from readme_images import styled
    from PAMI.extras.syntheticDataGenerator.TransactionalDatabase import TransactionalDatabase
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    whole, _, _ = retail()
    size = 10_000                                                  # the first receipts; the random choice is slow
    folder = tempfile.mkdtemp()
    file, path = os.path.join(folder, "real.txt"), os.path.join(folder, "random.txt")
    with open(whole) as source, open(file, "w") as target:
        target.writelines(line for _, line in zip(range(size), source))
    stats, real = frequencies(file)
    size, items, average = stats.getDatabaseSize(), stats.getTotalNumberOfItems(), stats.getAverageTransactionLength()
    np.random.seed(0)
    maker = TransactionalDatabase(size, average, items)
    maker.create()
    maker.save(path)
    _, made = frequencies(path)
    pairs = []
    for source in (file, path):
        patterns = mined(FPGrowth, source, .01)
        pairs.append((len(patterns), sum(len(p) > 1 for p in patterns)))
    shutil.rmtree(folder)
    print("randomReal", size, items, round(average, 2), pairs)
    panels = "".join(
        f'<div class="white" style="padding:20px 22px"><b style="font-size:25px">{name}</b><p style="font-size:18px;margin:4px 0 8px">{words}</p>'
        f'<svg class="draw" style="width:100%" viewBox="0 0 560 330">{curve(counts, size, 560, 330)}</svg>'
        f'<p style="font-size:19px"><b>{found:,}</b> pattern{"" if found == 1 else "s"} in at least 1% of the transactions, <b>{more:,}</b> with two or more items</p></div>'
        for name, words, counts, (found, more) in (
            ("Real: receipts of the shop Retail", "A few items are sold every day, most items hardly ever.", real, pairs[0]),
            ("Synthetic: random items", "Every item is about equally frequent, so nothing belongs together.", made, pairs[1])))
    return styled(STYLE + f'<style>body{{padding:32px 36px}}h1{{font-size:42px;text-align:center}}.note{{text-align:center;color:#c3cbf7;margin:8px 0 20px}}</style>'
                  f'<h1 class="title">Same size, <span>different data</span></h1><p class="note">Both have {size:,} transactions, {items:,} different items, and about {average:.1f} items in a '
                  f'transaction. The line shows the support of every item; both axes grow in steps of ten.</p><div style="display:grid;grid-template-columns:repeat(2, minmax(0, 1fr));gap:26px">{panels}</div>')


# ---------------------------------------------------------------- statistics

def statistics():
    from PAMI.extras.dbStats.TransactionalDatabase import TransactionalDatabase

    title = "Know your data: the <span>statistics</span>"
    stats = TransactionalDatabase(pd.DataFrame({"tid": range(1, 6), "Transactions": RECEIPTS}))
    stats.run()
    support = stats.getSortedListOfItemFrequencies()
    items, lengths = list(support), [len(r) for r in RECEIPTS]
    cells = len(RECEIPTS) * len(items)
    same((5, 5, sum(lengths) / 5, round(sum(lengths) / cells, 6)),
         (stats.getDatabaseSize(), stats.getTotalNumberOfItems(), stats.getAverageTransactionLength(), round(stats.getDensity(), 6)), "statistics")
    lines = [("transactions", stats.getDatabaseSize()), ("different items", stats.getTotalNumberOfItems()),
             ("items per transaction", f"{min(lengths)} to {max(lengths)}, average {stats.getAverageTransactionLength():g}"),
             ("density", f"{stats.getDensity():.0%}"), ("most frequent item", f"{items[0]}, {support[items[0]]} of 5")]

    def content(step):
        rows = [[number, *((("✓", "hit") if item in receipt else ("", "empty")) for item in items),
                 (len(receipt), "sum") if step >= 3 else ("", "empty")] for number, receipt in enumerate(RECEIPTS, 1)]
        rows.append(["<b>support</b>", *((support[i], "sum") if step >= 5 else ("", "empty") for i in items), ("", "empty")])
        return f'<div class="side">{table(["receipt", *items, "length"], rows)}' + facts(
            [(w, n, "now" if k == step else "" if k < step else "off") for k, (w, n) in enumerate(lines, 1)]) + "</div>"

    for step, words in enumerate([
            "The five receipts as a table: a mark means that the item is on the receipt.",
            "How many rows are there? This is the size of the database.", "How many columns? Every different item is one.",
            "How long is a row? Long transactions have many combinations and make mining slow.",
            f"How full is the table? {sum(lengths)} of {cells} cells are marked: {stats.getDensity():.0%}. An almost empty table is sparse, a full one is dense.",
            "How often does each item occur? No pattern can be more frequent than its rarest item, so these numbers guide minSup."]):
        yield page(title, words, content(step)), 4.2


def longtail():
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    title = "Choose minSup with the <span>item frequencies</span>"
    file, stats, counts = retail()
    size = stats.getDatabaseSize()

    def content(limit=None, lines=()):
        return f'<div class="side"><div class="white" style="padding:10px"><svg class="draw" style="width:600px" viewBox="0 0 600 330">{curve(counts, size, 600, 330, limit)}</svg></div>{facts(lines)}</div>'

    yield page(title, f"Retail: {size:,} receipts of a real shop and {len(counts):,} different items. A few items are sold often, thousands almost never.", content()), 5
    for limit in (10, 1, .1):
        kept = sum(c >= limit / 100 * size for c in counts)
        found = len(mined(FPGrowth, str(file), limit / 100))
        print("longtail", limit, kept, found)
        words = {10: "Only the best-known items are left.", 1: "A good start: a list that a person can read.", .1: "Now rare combinations appear, but nobody can read them all."}[limit]
        yield page(title, f"minSup = {limit:g}% ({np.ceil(round(limit / 100 * size, 6)):,.0f} receipts). {words}", content(limit, [("items left", f"{kept:,}", ""), ("patterns", f"{found:,}", "now")])), 5


STILLS = {"generators": generators, "randomReal": randomReal}
ANIMATIONS = {"searchspace": (searchspace, 480), "minsup": (minsup, 570), "condensed": (condensed, 480), "utility": (utility, 450),
              "sequences": (sequences, 450), "fuzzy": (fuzzy, 440), "uncertain": (uncertain, 400), "neighbours": (neighbours, 460),
              "generator": (generator, 420), "timestamps": (timestamps, 420), "fuzzyGenerators": (fuzzyGenerators, 540), "statistics": (statistics, 480), "longtail": (longtail, 510)}


def main():
    """Write the images named on the command line, or all."""
    from playwright.sync_api import sync_playwright

    names = [name.split(".")[0] for name in sys.argv[1:]] or [*STILLS, *ANIMATIONS]
    FOLDER.mkdir(exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for name in names:
            if name in ANIMATIONS:
                pages, height = ANIMATIONS[name]
                writeAnimation(browser, pages(), height, FOLDER / f"{name}.gif")
                continue
            tab = browser.new_page(viewport={"width": 1280, "height": 100}, device_scale_factor=1.25)
            tab.set_content(STILLS[name]())
            tab.screenshot(path=FOLDER / f"{name}.jpg", full_page=True, type="jpeg", quality=80)
            tab.close()
        browser.close()


if __name__ == "__main__":
    main()
