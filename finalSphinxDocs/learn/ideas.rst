The ideas
=========

What is a pattern?
------------------

A shop keeps its receipts. Each receipt is a **transaction**, and each product on it is an **item**. A **pattern** is a
set of items, such as bread and butter, and its **support** is the number of receipts that contain all of them.

.. figure:: ../../images/pamiMining.gif
   :width: 100%
   :alt: Animation: five receipts, and the items and pairs that are on at least three of them

The same idea works far beyond shops:

=====================  ===========================  ==============================
Data                   A transaction is             A pattern may tell
=====================  ===========================  ==============================
Receipts               one purchase                 what is bought together
Air pollution          one hour                     which stations are polluted together
Traffic                five minutes                 which roads are congested together
Hospital               one patient                  which symptoms occur together
Web site               one visit                    which pages are read together
=====================  ===========================  ==============================

What does minSup do?
--------------------

You decide how often a pattern must occur to be interesting. This limit is the **minimum support**, ``minSup``.

.. figure:: ../images/learn/minsup.gif
   :width: 100%
   :alt: Animation: a line moves down over the bars of all combinations; the lower the line, the more patterns reach it

Try it yourself
---------------

Move the slider, or click on the products to change the receipts. The patterns change at once.

.. raw:: html

   <div class="pami-try" id="pami-try"><noscript>This exercise needs JavaScript.</noscript></div>

The same in Python:

.. code-block:: python

   >>> import pandas as pd
   >>> from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
   >>> receipts = pd.DataFrame({"Transactions": [
   ...     ["bread", "milk", "butter"], ["bread", "milk"], ["bread", "butter", "jam"], ["milk", "cereal"],
   ...     ["bread", "milk", "butter", "jam"]]})
   >>> miner = FPGrowth(receipts, minSup=3)
   >>> miner.mine()                                              # doctest: +ELLIPSIS
   Frequent patterns were generated successfully...
   >>> len(miner.getPatterns())
   5

Why is it hard?
---------------

The number of combinations doubles with every item. An algorithm must therefore avoid looking at most of them, and the
**Apriori property** makes this possible: if jam is rare, then jam with anything else is at least as rare.

.. figure:: ../images/learn/searchspace.gif
   :width: 100%
   :alt: Animation: the fifteen combinations of four items; whole branches are crossed out after one count

Which patterns should I keep?
-----------------------------

Many frequent patterns repeat each other. Two shorter lists are common: the **closed** patterns, from which all others
can be recovered with their supports, and the **maximal** patterns, the largest ones only.

.. figure:: ../images/learn/condensed.gif
   :width: 100%
   :alt: Animation: all frequent patterns, then the closed ones in green, then the maximal ones in orange

In PAMI, :doc:`PAMI.frequentPattern <../api/frequentPattern>` has algorithms for all of them, such as FPGrowth (all),
CHARM (closed) and MaxFPGrowth (maximal).

Next: :doc:`algorithms`
