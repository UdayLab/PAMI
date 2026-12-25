Choosing an algorithm
=====================

An algorithm is chosen in two steps. First, the kind of database and the kind of pattern determine the *family*, i.e.,
the subpackage of PAMI; second, the size and the density of the database determine the algorithm within the family.

.. figure:: ../images/pamiTaxonomy.png
   :width: 100%
   :alt: The pattern families of PAMI, grouped by the kind of database they mine

   The families of PAMI, grouped by the kind of database they mine. Each family is documented in the
   :doc:`../api/index`.

Within a family, the variants answer different questions:

==================  ==============================================================================================
Variant             Output
==================  ==============================================================================================
``basic``           the complete set of patterns that satisfy the thresholds
``closed``          the closed patterns: those without a superset of the same support, a lossless summary
``maximal``         the maximal patterns: those without a frequent superset, the smallest summary
``topk``            the *k* patterns with the largest measure, so that *k* replaces the threshold
``cuda``            the complete set, computed on an NVIDIA GPU (needs ``pip install pami[gpu]``)
``pyspark``         the complete set, computed on a Spark cluster (needs ``pip install pami[spark]``)
==================  ==============================================================================================

Among the basic algorithms, the search strategy matters most:

* **Breadth-first, candidate generation** (Apriori and its variants) is simple and bounded in depth, but tests many
  candidates when the patterns are long.
* **Pattern growth** (FP-growth and the ``-growth`` algorithms) compresses the database into a prefix tree and
  generates no candidates; it is usually the fastest on sparse databases.
* **Vertical depth-first search** (ECLAT and the ``-ECLAT`` or ``-DFS`` algorithms) intersects tid-sets, bit vectors
  or diffsets; bit vectors and diffsets are compact on dense databases.

Since the miners of a family return the same patterns, the choice can be made empirically: run two or three of them on
a sample and compare :meth:`getRuntime` and :meth:`getMemoryUSS`.
