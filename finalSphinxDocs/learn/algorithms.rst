How the algorithms work
=======================

The first three animations find the same patterns, in the same five receipts, in three different ways. The others show
what changes when the data has an order, a time, a value, a place, a degree or a probability.

Apriori: one length after another
---------------------------------

Count single items first, then pairs of frequent items, then triples. Easy to understand, but the data is read again
for every length.

.. figure:: ../images/apriori.gif
   :width: 100%
   :alt: Animation: Apriori counts candidates of one, two and three items

ECLAT: lists of receipt numbers
-------------------------------

Turn the table around: note for every item on which receipts it is. The receipts of a pair are the numbers that both
lists share.

.. figure:: ../images/eclat.gif
   :width: 100%
   :alt: Animation: ECLAT intersects the lists of the receipts

FP-growth: a tree
-----------------

Put the receipts into a tree in which equal beginnings share a branch. The tree is often much smaller than the data,
and the patterns are read from it.

.. figure:: ../images/fpgrowth.gif
   :width: 100%
   :alt: Animation: FP-growth inserts the receipts in a prefix tree

Which one should I use? FPGrowth and ECLAT are good first choices; :doc:`../user_guide/choosing` and
``python -m PAMI.agent`` compare them on your data.

PrefixSpan: order matters
-------------------------

In a **sequence**, such as the pages of a visit, first *search* and then *buy* is not the same as the reverse.
PrefixSpan extends a pattern step by step and looks only at what comes after it.

.. figure:: ../images/learn/sequences.gif
   :width: 100%
   :alt: Animation: PrefixSpan extends a pattern with the pages that follow it in the visits

See :doc:`../api/sequentialPattern`.

Periodic patterns: regular in time
----------------------------------

Two products can be sold equally often, one every few days and the other only in one week. The **periodicity** is the
longest time without the pattern; ``maxPer`` sets the longest time that you accept.

.. figure:: ../images/periodicity.gif
   :width: 100%
   :alt: Animation: the gaps between the days on which a product is sold

See :doc:`../api/periodicFrequentPattern`.

High-utility patterns: value matters
------------------------------------

A rare product can earn more than a frequent one. The **utility** of a pattern is the value that it brings, and
``minUtil`` is the least value that you are interested in.

.. figure:: ../images/learn/utility.gif
   :width: 100%
   :alt: Animation: the money earned with combinations of products, and a limit that skips the hopeless ones

See :doc:`../api/highUtilityPattern`.

Georeferenced patterns: places matter
-------------------------------------

When the items are places, a pattern is most useful if the places are close to each other. ``maxDist`` says what close
means.

.. figure:: ../images/learn/neighbours.gif
   :width: 100%
   :alt: Animation: five stations on a map; only frequent combinations of neighbours are reported

See :doc:`../api/georeferencedFrequentPattern`.

Fuzzy patterns: words instead of numbers
----------------------------------------

Measurements such as 24.3 degrees rarely repeat, so they make poor items. A fuzzy database turns them into words, such as
*warm*, each with a degree from 0 to 1.

.. figure:: ../images/learn/fuzzy.gif
   :width: 100%
   :alt: Animation: a temperature gets a degree of cool, warm and hot; the support of a pattern is a sum of degrees

See :doc:`../api/fuzzyFrequentPattern`.

Uncertain patterns: probabilities
---------------------------------

A sensor or a forecast is not always right. The **expected support** adds up the probabilities that all items of the
pattern took place. The probabilities are multiplied, which assumes that the items are independent within a transaction.

.. figure:: ../images/learn/uncertain.gif
   :width: 100%
   :alt: Animation: probabilities of rain and delay are multiplied for each day and added up

See :doc:`../api/uncertainFrequentPattern`.

All pattern types with a picture of each are in :doc:`../user_guide/patterns`. Next: :doc:`synthetic`
