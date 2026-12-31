# Learn in pictures

<!-- video: choosePattern -->
??? example "Watch the video: Which pattern do I need? (0:45)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/007_choosePattern.jpg" aria-label="Video: Which pattern do I need?"><source src="../videos/007_choosePattern.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/007_choosePattern.vtt" default></video>

<!-- /video -->

Each animation explains one idea. All numbers in them were computed by PAMI.

## The search

**Minimum support.** The higher it is, the fewer patterns remain.

![Animation: the number of patterns falls as the minimum support rises](../img/learn/minsup.gif)

**The search space.** A set can only be frequent if all its parts are. An algorithm therefore skips whole branches without losing a pattern.

![Animation: infrequent sets are cut from the search space together with everything that contains them](../img/learn/searchspace.gif)

**Apriori** counts level by level: single items, pairs, triples.

![Animation: Apriori counts candidates level by level](../img/docs/apriori.gif)

**FP-growth** compresses the data into a tree and grows the patterns from it.

![Animation: FP-growth builds a tree and mines it](../img/docs/fpgrowth.gif)

**ECLAT** keeps for each item the list of its transactions, and intersects the lists.

![Animation: ECLAT intersects lists of transactions](../img/docs/eclat.gif)

## The measures

**Closed and maximal patterns** say the same with fewer patterns.

![Animation: closed and maximal patterns among the frequent ones](../img/learn/condensed.gif)

**Periodicity** is the longest time without the pattern.

![Animation: the longest time without a product is its periodicity](../img/docs/periodicity.gif)

**Utility** adds up what a pattern is worth.

![Animation: the utility of a pattern is computed from the receipts](../img/learn/utility.gif)

**Sequences** respect the order.

![Animation: a sequential pattern grows item by item](../img/learn/sequences.gif)

**Neighbours**: in maps, only items at nearby places form a pattern.

![Animation: patterns among neighbouring places](../img/learn/neighbours.gif)

**Fuzzy** items belong to *low*, *middle* or *high* by a degree.

![Animation: a quantity belongs to fuzzy regions by a degree](../img/learn/fuzzy.gif)

**Uncertain** items occur with a probability, so that the support is an expected value.

![Animation: the expected support is computed from probabilities](../img/learn/uncertain.gif)

How to make your own test data is on [Make synthetic data](../data/synthetic.md). More on synthetic data and statistics is in [Learn in pictures](https://pami-1.readthedocs.io/en/latest/learn/index.html) of the documentation.
