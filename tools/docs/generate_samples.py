#!/usr/bin/env python3
"""Generate the worked examples of the website (``docs/<page>.md``) and their databases (``docs/samples/``).

    python tools/docs/generate_samples.py            # write the pages
    python tools/docs/generate_samples.py --check    # exit with status 1 if a page is out of date

GitHub Pages publishes ``docs/`` as https://udaylab.github.io/PAMI/. Every page defines one kind of pattern, shows a
small database, mines it and prints the patterns. The program runs the algorithm to obtain the patterns, so that a page
never shows a result that PAMI does not return; ``tests/test_docs_website.py`` also compares the patterns with the
independent definitions of ``PAMI/agent/_definitions.py``. Edit the texts below, never the pages.
"""
import argparse
import contextlib
import importlib
import io
import re
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DOCS = ROOT / "docs"
API = "https://pami-1.readthedocs.io/en/latest"

TRANSACTIONS = ("a b c g", "b c d e", "a b c d", "a c d f", "a b c d g", "c d e f", "a b c d", "a e f", "a b c d",
                "b c d e")
QUANTITIES = ("2 3 1 1", "3 2 3 2", "2 1 3 4", "3 2 1 2", "3 1 2 1 2", "2 2 3 1", "2 1 1 2", "1 2 2", "2 2 4 2",
              "3 2 2 2")
PROBABILITIES = ("0.4 0.5 0.2 0.1", "0.2 0.3 0.4 0.2", "0.3 0.1 0.3 0.4", "0.2 0.6 0.2 0.1", "0.3 0.2 0.4 0.5 0.3",
                 "0.2 0.7 0.34 0.2", "0.6 0.4 0.3 0.2", "0.2 0.2 0.2", "0.1 0.3 0.2 0.4", "0.3 0.2 0.1 0.6")
FUZZY = ("a.L b.M c.H g.M:0.2 0.3 0.1 0.1", "b.M c.H d.L e.H:0.3 0.2 0.3 0.2", "a.L b.M c.H d.L:0.2 0.1 0.3 0.4",
         "a.L c.H d.L f.M:0.3 0.2 0.1 0.2", "a.L b.M c.H d.L g.M:0.3 0.1 0.2 0.1 0.2",
         "c.H d.L e.H f.M:0.2 0.2 0.3 0.1", "a.L b.M c.H d.L:0.2 0.1 0.1 0.2", "a.L e.H f.M:0.1 0.2 0.2",
         "a.L b.M c.H d.L:0.2 0.2 0.4 0.2", "b.M c.H d.L e.H:0.3 0.2 0.2 0.2")


def _timed(lines):
    return tuple(f"{i} {line}" for i, line in enumerate(lines, 1))


# name of the file in docs/samples: (lines, with spaces for the tabs; what a line holds)
DATABASES = {
    "transactional.txt": (TRANSACTIONS, "Every line is a transaction: its items, separated by a tab."),
    "temporal.txt": (_timed(TRANSACTIONS), "Every line is a transaction: its timestamp and its items, separated by a "
                                           "tab."),
    "utility.txt": (tuple(f"{t}:{sum(map(int, q.split()))}:{q}" for t, q in zip(TRANSACTIONS, QUANTITIES)),
                    "Every line is a transaction: its items, the sum of their utilities, and the utility of every item, "
                    "in the same order. Colons separate the three parts, and tabs the values of a part."),
    "quantities.txt": (tuple(f"{t}:{q}" for t, q in zip(TRANSACTIONS, QUANTITIES)),
                       "Every line is a transaction: its items, a colon, and the quantity of every item, in the same "
                       "order. Tabs separate the items and the quantities."),
    "fuzzy.txt": (FUZZY, "Every line is a transaction: its fuzzy items, a colon, and their membership degrees in [0, 1], "
                         "in the same order. A fuzzy item is an item and a region of its quantity, such as `a.L` for a "
                         "low quantity of `a` (`M` stands for medium and `H` for high)."),
    "fuzzyTemporal.txt": (_timed(FUZZY), "Every line is a transaction: its timestamp, its fuzzy items, a colon, and "
                                         "their membership degrees in [0, 1], in the same order. A fuzzy item is an item "
                                         "and a region of its quantity, such as `a.L` for a low quantity of `a` (`M` "
                                         "stands for medium and `H` for high)."),
    "uncertain.txt": (tuple(f"{t}:{p}" for t, p in zip(TRANSACTIONS, PROBABILITIES)),
                      "Every line is a transaction: its items, a colon, and the probability that each item occurs in "
                      "it, in the same order."),
    "uncertainTemporal.txt": (_timed(f"{t}:{p}" for t, p in zip(TRANSACTIONS, PROBABILITIES)),
                              "Every line is a transaction: its timestamp, its items, a colon, and the probability that "
                              "each item occurs in it, in the same order."),
    "weighted.txt": (("a b f g:20 15 20 20", "a c f g:5 30 20 10", "d f g:30 20 15", "b c d:60 80 10",
                      "b c d e:60 40 20 5", "a b c e g:10 20 45 10 25"),
                     "Every line is a transaction: its items, a colon, and the weight of every item in this "
                     "transaction, in the same order."),
    "neighbours.txt": (("a b c d", "b a e g", "c a d", "d a c", "e b f", "f e g", "g b f"),
                       "The second file lists the neighbours: every line holds an item, followed by the items that lie "
                       "within the maximum distance of it."),
    "weightedNeighbours.txt": (("a b c e", "b a d e", "c a d e", "d b c e f", "e a b c d", "f d g", "g f"),
                               "The second file lists the neighbours: every line holds an item, followed by the items "
                               "that lie within the maximum distance of it."),
    "weights.txt": (("a 0.6", "b 0.5", "c 0.35", "d 0.45", "e 0.45", "f 0.3", "g 0.4"),
                    "The second file gives the weights: every line holds an item and its weight."),
    "minimumSupports.txt": (("a 5", "b 5", "c 6", "d 6", "e 3", "f 3", "g 2"),
                            "The second file gives the minimum item supports (MIS): every line holds an item and its "
                            "MIS."),
}

Page = namedtuple("Page", "name title text algorithm files arguments")

RARE = ("A single minimum support for all items leads to the *rare item problem*: if it is high, the patterns with rare "
        "items are lost, and if it is low, the frequent items combine in a very large number of patterns. ")
SUPPORT = "The *support* of a pattern is the number of transactions that contain it"
PERIODICITY = ("The *periodicity* of a pattern is the longest time without it: between two consecutive occurrences, "
               "before the first and after the last")
NEIGHBOURS = "whose items are all neighbours of one another, i.e., no farther apart than a maximum distance"
FUZZYSUPPORT = ("The degree of a pattern in a transaction is the smallest degree of its fuzzy items, and its *fuzzy "
                "support* is the sum of its degrees over the transactions")
EXPECTED = ("The *expected support* of a pattern is the sum, over the transactions, of the product of the probabilities "
            "of its items")

PAGES = [
    Page("frequentPatternMining", "Frequent patterns in a transactional database",
         f"{SUPPORT}. A pattern is *frequent* if its support is at least the minimum support *minSup*.",
         "frequentPattern.basic.Apriori", ["transactional.txt"], {"minSup": 5}),
    Page("relativeFrequentPatternMining", "Frequent patterns with relative support",
         f"{RARE}The relative support model therefore adds a second condition, the *relative support*, which compares "
         "the support of a pattern with the support of its least frequent item. A pattern is reported if its support is "
         "at least *minSup* and its relative support is at least *minRS*.",
         "relativeFrequentPattern.basic.RSFPGrowth", ["transactional.txt"], {"minSup": 4, "minRS": 0.7}),
    Page("multipleMinSupFrequentPatternMining", "Frequent patterns with multiple minimum supports",
         f"{RARE}In this model every item therefore has its own *minimum item support* (MIS). A pattern is frequent if "
         "its support is at least the smallest MIS of its items.",
         "multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth", ["transactional.txt", "minimumSupports.txt"], {}),
    Page("correlatePatternMining", "Correlated patterns in a transactional database",
         f"{RARE}Correlated pattern mining therefore also asks that the items of a pattern occur together often, "
         "relative to how often they occur at all. The *all-confidence* of a pattern is its support divided by the "
         "support of its most frequent item. A pattern is correlated if its support is at least *minSup* and its "
         "all-confidence is at least *minAllConf*.",
         "correlatedPattern.basic.CoMine", ["transactional.txt"], {"minSup": 3, "minAllConf": 0.6}),
    Page("weightedFrequentPattern", "Weighted frequent patterns in a transactional database",
         "Every item has a weight that expresses its importance, such as its price. The *weighted support* of a pattern "
         "is its support multiplied by the average weight of its items. The patterns whose weighted support is at least "
         "*minSup* are reported. WFIM also rejects a pattern if both its support is below *minSup* and the average weight of "
         "its items is below *minWeight*.",
         "weightedFrequentPattern.basic.WFIM", ["transactional.txt", "weights.txt"], {"minSup": 2, "minWeight": 0.3}),
    Page("periodicFrequentPatternMining", "Periodic-frequent patterns in a temporal database",
         f"{SUPPORT}. {PERIODICITY}. A pattern is *periodic-frequent* if its support is at least *minSup* and its "
         "periodicity is at most the maximum periodicity *maxPer*, so that it occurs regularly in the whole database.",
         "periodicFrequentPattern.basic.PFPGrowth", ["temporal.txt"], {"minSup": 5, "maxPer": 3}),
    Page("localPeriodicPatternMining", "Local periodic patterns in a temporal database",
         "A pattern may occur regularly in a part of the time only. Local periodic pattern mining finds the patterns "
         "that are periodic in at least one time-interval, together with these intervals. An interval grows as long as "
         "the periods of the pattern are at most *maxPer*; longer periods are tolerated until their accumulated excess "
         "over *maxPer* is larger than *maxSoPer*. The interval must last at least *minDur*.",
         "localPeriodicPattern.basic.LPPGrowth", ["temporal.txt"], {"maxPer": 1, "maxSoPer": 1, "minDur": 4}),
    Page("partialPeriodicFrequentPattern", "Partial periodic-frequent patterns in a temporal database",
         "Real data are seldom perfectly periodic. A *partial periodic-frequent* pattern has a support of at least "
         "*minSup*, and at least the ratio *minPR* of its periods are at most *maxPer*; the other periods may be longer. The "
         "periods are the times between consecutive occurrences, before the first and after the last one.",
         "partialPeriodicFrequentPattern.basic.PPF_DFS", ["temporal.txt"], {"minSup": 5, "maxPer": 1, "minPR": 0.6}),
    Page("partialPeriodicPatternMining", "Partial periodic patterns in a temporal database",
         "The *periodic support* of a pattern is the number of times that it occurs again within *maxPer* of its "
         "previous occurrence. A pattern is *partial periodic* if its periodic support is at least *minPS*, however "
         "irregular its other occurrences are.",
         "partialPeriodicPattern.basic.PPPGrowth", ["temporal.txt"], {"minPS": 4, "maxPer": 2}),
    Page("periodicCorrelatedPatternMining", "Periodic-correlated patterns in a temporal database",
         f"{PERIODICITY}. A *periodic-correlated* pattern is periodic-frequent (support at least *minSup*, periodicity "
         "at most *maxPer*) and its items are correlated in two ways: its all-confidence, the support of the pattern "
         "divided by that of its most frequent item, is at least *minAllConf*, and its periodic-all-confidence, the "
         "periodicity of the pattern divided by the smallest periodicity of its items, is at most *maxPerAllConf*.",
         "periodicCorrelatedPattern.basic.EPCPGrowth", ["temporal.txt"],
         {"minSup": 4, "minAllConf": 0.6, "maxPer": 4, "maxPerAllConf": 1.5}),
    Page("stablePeriodicPatterns", "Stable periodic-frequent patterns in a temporal database",
         "The periodic-frequent model rejects a pattern as soon as one of its periods is longer than *maxPer*. The "
         "stable model accumulates the excess of the periods over *maxPer*, the *lability* of the pattern, which "
         "shorter periods reduce again (never below 0). A pattern is *stable* if its support is at least *minSup* and "
         "its lability never exceeds *maxLa*.",
         "stablePeriodicFrequentPattern.basic.SPPGrowth", ["temporal.txt"], {"minSup": 5, "maxPer": 1, "maxLa": 2}),
    Page("RecurringPatterns", "Recurring patterns in a temporal database",
         "Some patterns are periodic in certain seasons only. A *periodic-interval* of a pattern is a sequence of "
         "occurrences in which each one follows the previous one within *maxPer*; it is interesting if it holds at least "
         "*minPS* occurrences. A pattern is *recurring* if it has at least *minRec* interesting periodic-intervals.",
         "recurringPattern.basic.RPGrowth", ["temporal.txt"], {"maxPer": 1, "minPS": 2, "minRec": 2}),
    Page("weightedFrequentRegularPatterns", "Weighted frequent regular patterns in a temporal database",
         "Every item has a weight. The *weighted support* of a pattern is its support multiplied by the average weight "
         f"of its items. {PERIODICITY}. The patterns whose weighted support is at least *minWS* and whose periodicity "
         "(called regularity in this model) is at most *maxPer* are reported.",
         "weightedFrequentRegularPattern.basic.WFRIMiner", ["temporal.txt", "weights.txt"], {"minWS": 2, "maxPer": 3}),
    Page("frequentSpatialPatternMining", "Geo-referenced frequent patterns in a transactional database",
         f"The items are places, such as sensors. {SUPPORT}. The patterns whose support is at least *minSup* and "
         f"{NEIGHBOURS}, are reported.",
         "georeferencedFrequentPattern.basic.FSPGrowth", ["transactional.txt", "neighbours.txt"], {"minSup": 4}),
    Page("periodicFrequentSpatial", "Geo-referenced periodic-frequent patterns in a temporal database",
         f"The items are places, such as sensors. {PERIODICITY}. The patterns with a support of at least *minSup* and a "
         f"periodicity of at most *maxPer*, {NEIGHBOURS}, are reported.",
         "geoReferencedPeriodicFrequentPattern.basic.GPFPMiner", ["temporal.txt", "neighbours.txt"],
         {"minSup": 5, "maxPer": 3}),
    Page("partialPeriodicSpatialPatternMining", "Geo-referenced partial periodic patterns in a temporal database",
         "The items are places, such as sensors. The *periodic support* of a pattern is the number of times that it "
         "occurs again within *maxPer* of its previous occurrence. The patterns with a periodic support of at least "
         f"*minPS*, {NEIGHBOURS}, are reported.",
         "georeferencedPartialPeriodicPattern.basic.STEclat", ["temporal.txt", "neighbours.txt"],
         {"minPS": 4, "maxPer": 2}),
    Page("weightedSpatialFrequentPattern", "Weighted frequent neighbourhood patterns",
         "The items are places, and every item has a weight in every transaction, such as the amount of rain measured "
         "by a sensor. The *weighted sum* of a pattern is the total weight of its items over the transactions that "
         f"contain it. The patterns with a weighted sum of at least *minWS*, {NEIGHBOURS}, are reported.",
         "weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth", ["weighted.txt", "weightedNeighbours.txt"],
         {"minWS": 150}),
    Page("highUtilityPatternMining", "High utility patterns in a utility database",
         "Frequent patterns ignore how much of an item is bought and what it earns. In a utility database every item of "
         "a transaction has a *utility*, such as its profit. The utility of a pattern is the sum of the utilities of "
         "its items over the transactions that contain it, and the pattern is a *high utility pattern* if its utility "
         "is at least *minUtil*.",
         "highUtilityPattern.basic.EFIM", ["utility.txt"], {"minUtil": 35}),
    Page("highUtiltiyFrequentPatternMining", "High utility-frequent patterns in a utility database",
         "A pattern of high utility may occur in very few transactions. The *utility* of a pattern is the sum of the "
         "utilities of its items over the transactions that contain it, and its *support* is the number of these "
         "transactions. A pattern is reported if its utility is at least *minUtil* and its support is at least *minSup*.",
         "highUtilityFrequentPattern.basic.HUFIM", ["utility.txt"], {"minUtil": 25, "minSup": 5}),
    Page("highUtilitySpatialPatternMining", "Spatial high utility patterns in a utility database",
         "The items are places, and every item of a transaction has a *utility*. The utility of a pattern is the sum of "
         "the utilities of its items over the transactions that contain it. The patterns with a utility of at least "
         f"*minUtil*, {NEIGHBOURS}, are reported.",
         "highUtilitySpatialPattern.basic.HDSHUIM", ["utility.txt", "neighbours.txt"], {"minUtil": 20}),
    Page("fuzzyFrequentPatternMining", "Fuzzy frequent patterns in a fuzzy database",
         "Quantities can be described by words such as *low*, *medium* and *high*. Membership functions turn a quantity "
         f"into a degree in [0, 1] for each word, and the database then holds fuzzy items. {FUZZYSUPPORT}. The patterns "
         "with a fuzzy support of at least *minSup* are reported. FFIMiner keeps the strongest region of every item; "
         "[MFFIMiner](https://pami-1.readthedocs.io/en/latest/api/fuzzyFrequentPattern.html) keeps all regions.",
         "fuzzyFrequentPattern.basic.FFIMiner", ["fuzzy.txt"], {"minSup": 1}),
    Page("fuzzyCorrelatedPatternMining", "Correlated fuzzy patterns in a quantitative database",
         "FCPGrowth reads quantities and turns them into the fuzzy regions low (`L`), middle (`M`) and high (`H`) "
         f"itself. {FUZZYSUPPORT}. A pattern is reported if its fuzzy support is at least *minSup* and its "
         "all-confidence, the fuzzy support of the pattern divided by the largest fuzzy support of its items, is at "
         "least *minAllConf*.",
         "fuzzyCorrelatedPattern.basic.FCPGrowth", ["quantities.txt"], {"minSup": 2, "minAllConf": 0.5}),
    Page("fuzzyFrequentSpatialPatternMining", "Geo-referenced fuzzy frequent patterns",
         f"The items are places, and their measurements are fuzzy. {FUZZYSUPPORT}. The patterns with a fuzzy support of "
         f"at least *minSup*, {NEIGHBOURS}, are reported.",
         "fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner", ["fuzzy.txt", "neighbours.txt"], {"minSup": 1}),
    Page("fuzzyPeriodicFrequentPatternMining", "Fuzzy periodic-frequent patterns in a fuzzy temporal database",
         f"{FUZZYSUPPORT}. {PERIODICITY}. The patterns with a fuzzy support of at least *minSup* and a periodicity of at "
         "most *maxPer* are reported.",
         "fuzzyPeriodicFrequentPattern.basic.FPFPMiner", ["fuzzyTemporal.txt"], {"minSup": 1, "maxPer": 3}),
    Page("fuzzySpatialPeriodicFrequentPatternMining", "Geo-referenced fuzzy periodic-frequent patterns",
         f"The items are places, and their measurements are fuzzy. {FUZZYSUPPORT}. {PERIODICITY}. The patterns with a "
         f"fuzzy support of at least *minSup* and a periodicity of at most *maxPer*, {NEIGHBOURS}, are reported.",
         "fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner", ["fuzzyTemporal.txt", "neighbours.txt"],
         {"minSup": 1, "maxPer": 3}),
    Page("uncertainFrequentPatternMining", "Frequent patterns in an uncertain database",
         "In an uncertain database every item of a transaction occurs with a probability, as in the readings of an "
         f"unreliable sensor. {EXPECTED}. The patterns with an expected support of at least *minSup* are reported.",
         "uncertainFrequentPattern.basic.PUFGrowth", ["uncertain.txt"], {"minSup": 0.05}),
    Page("uncertainPeriodicFrequentPatternMining", "Periodic-frequent patterns in an uncertain temporal database",
         f"Every item of a transaction occurs with a probability. {EXPECTED}. {PERIODICITY}. The patterns with an "
         "expected support of at least *minSup* and a periodicity of at most *maxPer* are reported.",
         "uncertainPeriodicFrequentPattern.basic.UPFPGrowth", ["uncertainTemporal.txt"], {"minSup": 0.05, "maxPer": 4}),
    Page("weightedUncertainFrequentPatterns", "Weighted frequent patterns in an uncertain database",
         "Every item of a transaction occurs with a probability, and every item has a weight that expresses its "
         f"importance. {EXPECTED}, and its *weighted expected support* is this value multiplied by the average weight of "
         "its items. A pattern is reported if the first is at least *expSup* and the second at least *expWSup*.",
         "weightedUncertainFrequentPattern.basic.WUFIM", ["uncertain.txt", "weights.txt"],
         {"expSup": 0.05, "expWSup": 0.02}),
]


def algorithm(page):
    """The class of the algorithm of a page."""
    module = importlib.import_module(f"PAMI.{page.algorithm}")
    return getattr(module, page.algorithm.rsplit(".", 1)[1])


def database(name):
    """The text of a file of docs/samples."""
    return "\n".join(DATABASES[name][0]).replace(" ", "\t") + "\n"


def mine(page, folder):
    """The miner of a page after it has run on the files in ``folder``."""
    miner = algorithm(page)(*(str(folder / name) for name in page.files), **page.arguments)
    with contextlib.redirect_stdout(io.StringIO()):
        miner.mine()
    return miner


def _reference(cls):
    """The first reference of the docstring of an algorithm, as Markdown."""
    found = re.search(r"\.\. \[1\] (.*?)(?=\n\s*\n|\n\s*\.\. \[|\Z)", cls.__doc__, re.S)
    text = " ".join(found.group(1).split())
    return re.sub(r"(https?://\S+)", r"<\1>", text)


def _cell(value):
    if isinstance(value, float):
        return f"{value:.4g}"
    text = str(value).replace("\t", " ").strip()
    return re.sub(r"\d+\.\d{5,}", lambda number: f"{float(number.group()):.4g}", text)


def render(page, folder):
    """The Markdown text of a page."""
    from PAMI import constraints

    cls, name = algorithm(page), page.algorithm.rsplit(".", 1)[1]
    family = page.algorithm.split(".", 1)[0]
    frame = mine(page, folder).getPatternsAsDataFrame()
    # the longer patterns are the interesting ones, but the order of the algorithm must not decide what is shown
    rows = sorted(([_cell(v) for v in row] for row in frame.itertuples(index=False)),
                  key=lambda row: (len(row[0].split()), sorted(row[0].split())))
    for row in rows:
        row[0] = " ".join(sorted(row[0].split()))
    inputs = [f'"{name}"' for name in page.files]
    # by position, since some parameters had other names before the release 2026.12.26.1
    thresholds = [str(value) for value in page.arguments.values()]
    meaning = ", ".join(f"{key}={value}" for key, value in page.arguments.items())
    described = constraints.describe(f"PAMI.{page.algorithm}.{name}").splitlines()
    chosen = [line for line in described if any(line.startswith(f"- ``{key}``") for key in page.arguments)]
    lines = ["<!-- Generated by tools/docs/generate_samples.py: do not edit this page. -->",
             f"# {page.title}", "", "[Home](index.md) · [Tutorials](tutorials.md) · "
             f"[Documentation]({API}/)", "", page.text, "", f"Reference: {_reference(cls)}", "",
             "## Example database", ""]
    for file in page.files:
        lines += [f"{DATABASES[file][1]} File: [{file}](samples/{file}).", "", "```text", *database(file).splitlines(), "```",
                  ""]
    lines += ["## Mining the patterns", "", "Install PAMI with `pip install pami`, save the files above, and run:", "",
              "```python", f"from PAMI.{page.algorithm} import {name}", "",
              f"miner = {name}({', '.join(inputs + thresholds)})" + (f"    # {meaning}" if meaning else ""),
              "miner.mine()", "print(miner.getPatternsAsDataFrame())",
              'miner.save("patterns.txt")', "```", "",
              f"PAMI finds {len(rows)} patterns (long decimals are rounded here):", "", "| " + " | ".join(map(str, frame.columns)) + " |",
              "|" + "---|" * len(frame.columns), *("| " + " | ".join(row) + " |" for row in rows), "",
              "The same run from a terminal:", "", "```console",
              " ".join([f"$ python -m PAMI.{page.algorithm}", page.files[0], "patterns.txt", *page.files[1:],
                        *map(str, page.arguments.values())]), "```", ""]
    if chosen:
        lines += ["## Thresholds", "", *(line.replace("``", "`") for line in chosen), ""]
    lines += ["## More", "",
              f"- [All algorithms for these patterns]({API}/api/{family}.html), with their parameters and references",
              f"- [Formats of the databases]({API}/user_guide/databases.html), also xlsx, parquet, json and data frames",
              "- [Tutorials with notebooks](tutorials.md)"]
    text = "\n".join(lines) + "\n"
    # GitHub Pages would read the braces of recurring patterns, as in {{[3, 5] : 3}}, as a Liquid template
    return f"<!-- {{% raw %}} -->\n{text}<!-- {{% endraw %}} -->\n" if "{{" in text else text


def files():
    """{path: text} of every generated file."""
    out = {DOCS / "samples" / name: database(name) for name in DATABASES}
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for name in DATABASES:
            (folder / name).write_text(database(name), encoding="utf-8")
        for page in PAGES:
            out[DOCS / f"{page.name}.md"] = render(page, folder)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only compare the pages with the files")
    check = parser.parse_args().check
    stale = []
    for path, text in files().items():
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(str(path.relative_to(ROOT)))
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8")
    if stale:
        sys.exit("Out of date, run python tools/docs/generate_samples.py:\n" + "\n".join(stale))
    print(f"{len(PAGES)} worked examples {'are up to date' if check else 'written'}.")


if __name__ == "__main__":
    main()
