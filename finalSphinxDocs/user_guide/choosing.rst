Choosing an algorithm
=====================

An algorithm is chosen in two steps. First, the kind of database and the kind of pattern determine the *family*, i.e.,
the subpackage of PAMI; second, the size and the density of the database may favour one algorithm of the family,
which is best determined empirically.

.. figure:: ../../images/pamiQuestions.jpg
   :width: 100%
   :alt: Ten questions and the patterns that answer them

   Begin with the question. The page :doc:`patterns` shows an example of every pattern type.

.. figure:: ../images/pamiTaxonomy.png
   :width: 100%
   :alt: The pattern families of PAMI, grouped by the kind of database they mine

   The families of PAMI, grouped by the kind of database they mine. Each family is documented in the
   :doc:`../api/index`.

Within a family, the *variants*, which are the subfolders of the family (see :ref:`miners-anatomy`), either answer
different questions or compute the same answer on a different platform:

==================  ==============================================================================================
Variant             Output
==================  ==============================================================================================
``basic``           the complete set of patterns that satisfy the thresholds
``closed``          the closed patterns, i.e., those without a superset of the same support, from which every
                    pattern and its support can be recovered
``maximal``         the maximal patterns, i.e., those without a frequent superset, a subset of the closed patterns
                    from which every pattern, but not its support, can be recovered
``topk``, ``topK``  the *k* patterns with the largest measure, so that *k* replaces the threshold (``topK`` is the
                    spelling of the folders of TSPIN and TKG)
``binary``          the complete set of frequent patterns of a binary database, a 0/1 matrix whose rows are
                    transactions and whose columns are items (BinaryApriori, BinaryECLAT, BinaryFPGrowth)
``parallel``        the complete set of high utility or relative high utility patterns, computed by several worker
                    processes (efimParallel) or on an NVIDIA GPU (GPUEFIM)
``cuda``            the complete set, computed on an NVIDIA GPU (needs ``pip install pami[gpu]``)
``pyspark``         the complete set, computed on a Spark cluster (needs ``pip install pami[spark]``)
``muse``            the frequent subgraphs of a database of uncertain graphs, found by MUSE (Mining Uncertain
                    Subgraph pattErns), which encloses the expected support of each subgraph in an interval
==================  ==============================================================================================

The basic algorithms differ mainly in their search strategy. Two of the strategies below rely on the *tid-set* of a
pattern, the set of the transaction identifiers (tids) of the transactions that contain it, so that the support of a
pattern is the size of its tid-set.

* **Breadth-first search with candidate generation** (Apriori and its variants) generates the candidate
  :math:`(k+1)`-patterns by joining the frequent :math:`k`-patterns and then counts their supports in a pass over
  the database, so that it makes one pass for every length of candidate.

  .. figure:: ../images/apriori.gif
     :width: 100%
     :alt: Animation: Apriori counts the candidates of one item, then of two, and drops the infrequent ones

* **Pattern growth** (FP-growth and the ``-growth`` algorithms) compresses the database into a prefix tree and
  extends a pattern only by the items of its conditional pattern base. It therefore does not generate candidates by
  joining the patterns of the previous level, as Apriori does, although it still computes the support of every
  extension that it considers, which PAMI counts as a candidate (Definition 6 of :doc:`model`).

  .. figure:: ../images/fpgrowth.gif
     :width: 100%
     :alt: Animation: FP-growth inserts five receipts into a prefix tree and reads the frequent patterns from it

* **Vertical depth-first search** (ECLAT and the ``-ECLAT`` or ``-DFS`` algorithms) stores the tid-set of every
  pattern as a list, as a bit vector or as a diffset, which holds the tids by which the tid-set of a pattern differs
  from that of its prefix, and it obtains the tid-set of an extension by intersecting the tid-sets of two patterns. A
  diffset is smaller than the tid-set when most transactions that contain the prefix also contain the extension, as
  on dense databases.

  .. figure:: ../images/eclat.gif
     :width: 100%
     :alt: Animation: ECLAT intersects the sets of the numbers of the receipts

On the running example of :doc:`model` at :math:`minSup = 4`, for example, Apriori, FPGrowth, ECLAT, ECLATbitset and
ECLATDiffset all return the seven frequent patterns of Example 3 and all report 13 candidates through
``getNumberOfCandidates()``, so that on this small database the strategies differ in the data structures that they
maintain rather than in the part of the search space that they visit. In the vertical strategy, the tid-set of
:math:`\{a\}` is :math:`\{1, 2, 3, 5, 6, 8, 10\}` and that of :math:`\{b\}` is :math:`\{1, 2, 4, 5, 7, 8, 10\}`,
whose intersection :math:`\{1, 2, 5, 8, 10\}` gives :math:`sup(\{a, b\}) = 5`.

Since the miners of one variant of a family, such as the basic frequent pattern miners above, return the same
patterns, the choice among them can be made empirically: run two or three of them on a sample of the database and
compare ``getRuntime()``, ``getMemoryUSS()`` and ``getNumberOfCandidates()``.
