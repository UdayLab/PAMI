#!/usr/bin/env python3
"""Draw the figures of the PAMI documentation into ``finalSphinxDocs/images``.

    python tools/docs/make_images.py

The figures use one accent colour and neutral greys, so that they stay legible in print and for colour-blind readers;
identity is always carried by text, never by colour alone.
"""
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, str(Path(__file__).parent))
from families import DATABASES, FAMILIES  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "finalSphinxDocs" / "images"
ACCENT, ACCENT_LIGHT, INK, MUTED, LINE, FILL = "#1f5fbf", "#dce8f8", "#1d232b", "#5b6573", "#aab2bd", "#f3f5f8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})


def box(ax, x, y, w, h, text, fc=FILL, ec=LINE, color=INK, size=10, weight="normal", lw=1.2, family=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, weight=weight,
            family=family or plt.rcParams["font.family"])


def arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.4))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def taxonomy():
    groups = {}
    for name, (title, db, _) in FAMILIES.items():
        groups.setdefault(db, []).append(title)
    order = [k for k in DATABASES if k in groups]
    cols, w, gap = 3, 7.4, 0.5
    rows = [order[i:i + cols] for i in range(0, len(order), cols)]
    heights = [max(len(groups[k]) for k in r) for r in rows]
    total = sum(h * 0.42 + 1.6 for h in heights) + 1.6
    fig, ax = plt.subplots(figsize=(cols * (w + gap) / 1.55, total / 1.55))
    ax.set_xlim(0, cols * (w + gap)); ax.set_ylim(0, total); ax.axis("off")
    box(ax, 0, total - 1.1, cols * (w + gap) - gap, 0.9, "PAMI: pattern mining, organised by the kind of database",
        fc=ACCENT, ec=ACCENT, color="white", size=13, weight="bold")
    y = total - 1.6
    for r, h in zip(rows, heights):
        for c, k in enumerate(r):
            x = c * (w + gap)
            box(ax, x, y - 0.8, w, 0.8, DATABASES[k][0], fc=ACCENT_LIGHT, ec=ACCENT, size=11, weight="bold")
            for i, t in enumerate(sorted(groups[k])):
                ax.text(x + 0.25, y - 1.15 - i * 0.42, "\u2022  " + t, va="center", fontsize=9.2, color=INK)
        y -= h * 0.42 + 1.6
    save(fig, "pamiTaxonomy.png")


def workflow():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 22); ax.set_ylim(0, 6.6); ax.axis("off")
    box(ax, 0.2, 2.2, 4.4, 2.2, "Database\n\nfile, URL or\npandas.DataFrame", size=10)
    box(ax, 6.2, 1.6, 6.4, 3.4, "", fc=ACCENT_LIGHT, ec=ACCENT, lw=1.6)
    ax.text(9.4, 4.45, "Miner", ha="center", fontsize=12, weight="bold", color=ACCENT)
    ax.text(9.4, 3.35, "miner = FPGrowth(iFile,\n                 minSup=3)", ha="center", va="center",
            family="DejaVu Sans Mono", fontsize=9.5)
    ax.text(9.4, 2.2, "miner.mine()", ha="center", va="center", family="DejaVu Sans Mono", fontsize=10.5,
            weight="bold")
    outs = [("getPatterns()", "dict: pattern \u2192 measures"), ("getPatternsAsDataFrame()", "pandas.DataFrame"),
            ("save(oFile)", "csv, parquet, json, xlsx, ..."),
            ("getRuntime(), getMemoryUSS()", "seconds, bytes")]
    for i, (m, d) in enumerate(outs):
        yy = 5.0 - i * 1.35
        box(ax, 14.4, yy, 7.4, 1.05, "", fc="white", ec=LINE)
        ax.text(14.65, yy + 0.66, m, family="DejaVu Sans Mono", fontsize=9.2, va="center", color=INK)
        ax.text(14.65, yy + 0.3, d, fontsize=8.8, va="center", color=MUTED)
        arrow(ax, (12.6, 3.3), (14.4, yy + 0.52))
    arrow(ax, (4.6, 3.3), (6.2, 3.3))
    ax.text(5.4, 3.55, "iFile", ha="center", fontsize=8.8, color=MUTED)
    ax.text(9.4, 0.75, "user-specified thresholds (minSup, maxPer, minUtil, ...)\nand the limits timeout and memoryLimitMB",
            ha="center", va="top", fontsize=8.8, color=MUTED)
    save(fig, "pamiWorkflow.png")


def transactionalExample():
    db = [["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"], ["bread", "milk", "jam"],
          ["bread", "butter", "milk"]]
    items = ["bread", "milk", "butter", "jam"]
    sup = lambda p: sum(all(i in t for i in p) for t in db)  # noqa: E731
    fig = plt.figure(figsize=(12, 4.6))
    axT = fig.add_axes([0.0, 0.05, 0.25, 0.9]); axT.axis("off"); axT.set_xlim(0, 5); axT.set_ylim(0, 7.5)
    axT.text(0.1, 7.0, "Transactional database (5 transactions)", fontsize=11, weight="bold")
    axT.text(0.2, 6.2, "TID", weight="bold", color=MUTED); axT.text(1.2, 6.2, "Items", weight="bold", color=MUTED)
    for i, t in enumerate(db):
        y = 5.4 - i * 0.95
        axT.add_patch(FancyBboxPatch((0.05, y - 0.35), 4.8, 0.7, boxstyle="round,pad=0,rounding_size=0.08",
                                     fc=FILL if i % 2 == 0 else "white", ec="none"))
        axT.text(0.3, y, str(i + 1), va="center"); axT.text(1.2, y, ", ".join(t), va="center")
    ax = fig.add_axes([0.27, 0.0, 0.73, 1.0]); ax.axis("off")
    levels = [[c for c in combinations(items, k)] for k in range(1, 4)]
    pos = {}
    for k, lv in enumerate(levels):
        span = 18.0
        for j, p in enumerate(lv):
            pos[p] = ((j + 0.5) * span / len(lv), 1.0 + k * 2.2)
    ax.set_xlim(-0.2, 18.2); ax.set_ylim(0.2, 6.6)
    for p, (x, y) in pos.items():
        for q in pos:
            if len(q) == len(p) + 1 and set(p) <= set(q):
                x2, y2 = pos[q]
                frequent = sup(q) >= 3
                ax.plot([x, x2], [y + 0.38, y2 - 0.38], color=ACCENT if frequent else "#d5dae0",
                        lw=1.6 if frequent else 0.8, zorder=0)
    for p, (x, y) in pos.items():
        s = sup(p); frequent = s >= 3
        w = 2.15 if len(p) == 1 else (2.75 if len(p) == 2 else 3.6)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.38), w, 0.76, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=ACCENT if frequent else "white", ec=ACCENT if frequent else LINE, lw=1.2))
        ax.text(x, y, "{" + ", ".join(p) + "} : " + str(s), ha="center", va="center",
                fontsize=8.0 if len(p) > 1 else 9, color="white" if frequent else MUTED,
                weight="bold" if frequent else "normal")
    ax.text(9.0, 6.15, "Itemset lattice, {pattern} : support; filled = frequent at minSup = 3 (5 patterns)",
            ha="center", fontsize=11, weight="bold")
    save(fig, "transactionalDatabaseExample.png")


def databaseTypes():
    rows = [
        ("Transactional", "bread\tmilk\tbutter", "items"),
        ("Temporal", "3\tbread\tmilk", "timestamp, items"),
        ("Utility", "bread\tmilk:30:10\t20", "items : utility sum : item utilities"),
        ("Fuzzy", "bread.High\tmilk.Low:0.6\t0.8", "fuzzy items : membership degrees"),
        ("Uncertain", "bread\tmilk:0.9\t0.4", "items : existential probabilities"),
        ("Sequence", "bread\tmilk : butter : jam", "itemsets of a sequence (separator depends on the miner)"),
        ("Georeferenced", "Point(0 0)\tPoint(0 1)", "items are locations; neighbours in a separate file"),
        ("Neighbourhood file", "Point(0 0)\tPoint(0 1)\tPoint(1 0)", "an item followed by its neighbours"),
    ]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.set_xlim(0, 22); ax.set_ylim(0, len(rows) + 1.2); ax.axis("off")
    ax.text(0.1, len(rows) + 0.6, "One line of each kind of database (\u21e5 is the separator, a tab by default)",
            fontsize=11, weight="bold")
    for i, (k, line, meaning) in enumerate(rows):
        y = len(rows) - 0.5 - i
        ax.add_patch(FancyBboxPatch((0, y - 0.42), 22, 0.84, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=FILL if i % 2 == 0 else "white", ec="none"))
        ax.text(0.3, y, k, va="center", weight="bold")
        ax.text(4.6, y, line.replace("\t", "  \u21e5  "), va="center", family="DejaVu Sans Mono", fontsize=9.6,
                color=ACCENT)
        ax.text(13.8, y, meaning, va="center", color=MUTED, fontsize=9.2)
    save(fig, "databaseTypes.png")


def logo():
    """A small itemset lattice: three items, three pairs and their union, with the frequent ones filled."""
    fig, ax = plt.subplots(figsize=(1.6, 1.6))
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.axis("off")
    pts = {"a": (-0.9, -0.8), "b": (0, -0.8), "c": (0.9, -0.8), "ab": (-0.45, 0.05), "bc": (0.45, 0.05),
           "ac": (0, 0.05), "abc": (0, 0.85)}
    pts["ab"], pts["ac"], pts["bc"] = (-0.9, 0.05), (0, 0.05), (0.9, 0.05)
    for p, (x, y) in pts.items():
        for q, (x2, y2) in pts.items():
            if len(q) == len(p) + 1 and set(p) <= set(q):
                ax.plot([x, x2], [y, y2], color=ACCENT if q != "abc" else LINE, lw=3, zorder=0,
                        solid_capstyle="round")
    for p, (x, y) in pts.items():
        ax.add_patch(plt.Circle((x, y), 0.25, fc=ACCENT if p != "abc" else "white", ec=ACCENT, lw=3))
    fig.savefig(OUT / "pamiLogo.png", dpi=200, bbox_inches="tight", transparent=True, pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / "pamiLogo.png")


if __name__ == "__main__":
    logo(); taxonomy(); workflow(); transactionalExample(); databaseTypes()
