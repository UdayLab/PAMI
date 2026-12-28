The words of pattern mining
===========================

.. glossary::
   :sorted:

   item
      One thing that can occur, such as a product, a station or a web page.

   transaction
      The items that occur together once: one receipt, one hour, one visit.

   database
      The list of all transactions.

   pattern
      A set of items, also called an *itemset*. In sequences and graphs, it is a sequence or a graph.

   support
      The number of transactions that contain a pattern, or their share of the database.

   minSup
      The smallest support that a frequent pattern may have. An ``int`` is a number of transactions, and a ``float`` a
      share: ``minSup=100`` or ``minSup=0.01``.

   frequent pattern
      A pattern whose support is at least :term:`minSup`.

   candidate
      A pattern that an algorithm has to examine. Fewer candidates usually mean a faster run.

   search space
      All patterns that could exist. With *n* items, there are 2\ :sup:`n` - 1.

   pruning
      Skipping a part of the search space in which no wanted pattern can be.

   Apriori property
      A larger pattern is never more frequent than its parts. It is the basis of most pruning.

   closed pattern
      A frequent pattern without a larger pattern of the same support.

   maximal pattern
      A frequent pattern without a larger frequent pattern.

   timestamp
      The time of a transaction, as a whole number.

   periodicity
      The longest time between two occurrences of a pattern, including the time before the first and after the last one.

   maxPer
      The longest periodicity that a periodic pattern may have.

   utility
      The value of a pattern, such as the money earned with it.

   minUtil
      The smallest utility that a high-utility pattern may have.

   membership degree
      How well a word such as *warm* fits a value, from 0 (not at all) to 1 (fully).

   expected support
      The sum, over the transactions, of the probability that they contain the pattern.

   neighbours
      Two places whose distance is at most ``maxDist``.

   density
      The share of the cells that are filled when the database is written as a table of transactions and items. The rest is
      the *sparsity*.

   association rule
      A statement such as *who buys bread also buys butter*, with the share of cases in which it holds (its confidence).
