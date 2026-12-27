.. _model:

The pattern model
=================

Pattern mining is the task of discovering, in a database, every pattern whose value of an interestingness measure
satisfies a user-specified threshold. Frequent pattern mining, the most studied instance, finds the sets of items
(or itemsets) that occur together in at least a user-specified number of transactions of a transactional database.
Its two classical algorithms are Apriori [AS94]_, which generates the candidates of each length from the patterns of
the preceding length, and frequent-pattern growth (FP-growth) [HPY00]_, which compresses the database into a prefix
tree and grows the patterns from it without generating candidates. The generalisations of frequent pattern mining attach timestamps, utilities (or profits),
fuzzy memberships, existential probabilities, spatial neighbourhoods or a sequential order to the data, replacing
the support by the measure that the application requires. This page defines the terms that the rest of the user
guide uses, in the notation of frequent pattern mining, and introduces the running example database on which every
definition is illustrated. The pages :doc:`parameters`, :doc:`miners` and :doc:`terminal` reuse the same example, so
that the numbers they report can be checked by hand against the definitions below.

.. contents:: On this page
   :local:
   :depth: 1

Items, transactions and the running example
-------------------------------------------

.. _model-def-database:

**Definition 1 (Item, pattern and transactional database).** Let :math:`I = \{i_1, i_2, \ldots, i_n\}`,
:math:`n \geq 1`, be a set of items. A pattern (or itemset) :math:`X` is a non-empty subset of :math:`I`, and a
pattern of :math:`k` items is a :math:`k`-pattern. A transaction :math:`t_{tid} = (tid, Y)` is a pair of a
transaction identifier :math:`tid` and a pattern :math:`Y \subseteq I`, and a transactional database :math:`TDB` is a
set of transactions whose number is denoted by :math:`|TDB|`. That is, :math:`TDB = \{t_1, t_2, \ldots, t_m\}` with
:math:`m = |TDB|`.

**Example 1.** Let :math:`I = \{a, b, c, d, e, f\}`. The table below is the running example, a transactional
database of :math:`m = 10` transactions whose lengths range from two to four items, with an average of 2.9 items. The
pattern :math:`\{a, b\}` is a 2-pattern, and the transaction :math:`t_1` contains, among others, the patterns
:math:`\{a\}`, :math:`\{a, b\}` and :math:`\{a, b, c\}`. The timestamp column is used only by the temporal
database of Example 5.

.. list-table:: The running example: ten transactions over :math:`I = \{a, b, c, d, e, f\}`
   :header-rows: 1
   :widths: 15 20 65

   * - tid
     - timestamp
     - items
   * - 1
     - 1
     - a, b, c
   * - 2
     - 2
     - a, b
   * - 3
     - 3
     - a, c, d
   * - 4
     - 4
     - b, c, e
   * - 5
     - 5
     - a, b, c, e
   * - 6
     - 6
     - a, d
   * - 7
     - 7
     - b, c
   * - 8
     - 8
     - a, b, c, d
   * - 9
     - 9
     - c, e, f
   * - 10
     - 10
     - a, b, e

In a PAMI text file every transaction is one line whose items are separated by a separator, the tab character by
default (see :doc:`databases`). Since the identifier of a transaction is its line number, it is not stored, and the
running example is therefore the following file, here called ``sample.txt``:

.. code-block:: text

   a	b	c
   a	b
   a	c	d
   b	c	e
   a	b	c	e
   a	d
   b	c
   a	b	c	d
   c	e	f
   a	b	e

Support and frequent patterns
-----------------------------

.. _model-def-support:

**Definition 2 (Support of a pattern).** The support of a pattern :math:`X` in :math:`TDB`, denoted by
:math:`sup(X)`, is the number of transactions of :math:`TDB` that contain :math:`X`. That is,
:math:`sup(X) = |\{(tid, Y) \in TDB : X \subseteq Y\}|`.

**Example 2.** In the running example the item :math:`a` occurs in :math:`t_1`, :math:`t_2`, :math:`t_3`,
:math:`t_5`, :math:`t_6`, :math:`t_8` and :math:`t_{10}`, so that :math:`sup(\{a\}) = 7`; likewise
:math:`sup(\{b\}) = sup(\{c\}) = 7`, :math:`sup(\{e\}) = 4`, :math:`sup(\{d\}) = 3` and :math:`sup(\{f\}) = 1`. The
pattern :math:`\{a, b\}` occurs in :math:`t_1`, :math:`t_2`, :math:`t_5`, :math:`t_8` and :math:`t_{10}`, so that
:math:`sup(\{a, b\}) = 5`, whereas :math:`sup(\{a, b, c\}) = 3`.

.. _model-def-frequent:

**Definition 3 (Frequent pattern).** Given a user-specified minimum support (*minSup*), a pattern :math:`X` is a
frequent pattern if :math:`sup(X) \geq minSup`. That is, the set of frequent patterns of :math:`TDB` is
:math:`FP = \{X \subseteq I : X \neq \emptyset,\ sup(X) \geq minSup\}`.

**Example 3.** At :math:`minSup = 4` the running example has seven frequent patterns: :math:`\{a\}`, :math:`\{b\}`
and :math:`\{c\}` with support 7, :math:`\{e\}` with support 4, :math:`\{a, b\}` and :math:`\{b, c\}` with support 5,
and :math:`\{a, c\}` with support 4. The pattern :math:`\{a, b, c\}` is not frequent, since
:math:`sup(\{a, b, c\}) = 3 < 4`, and neither is any pattern that contains :math:`d` or :math:`f`.

Since every transaction that contains a pattern also contains each of its subsets, the support is anti-monotone, and
the algorithms of the frequent-pattern family rely on the following property to prune their search space.

**Property 1 (Downward closure).** If :math:`X \subseteq X'`, then :math:`sup(X) \geq sup(X')`; hence, if
:math:`X` is not frequent, no superset of :math:`X` is frequent.

.. figure:: ../../images/pamiMining.gif
   :width: 100%
   :alt: Animation: candidates are counted in five receipts, and those on at least three receipts are kept

   Support in motion: five receipts, and the patterns that reach minSup = 3.

The threshold convention
------------------------

The thresholds of PAMI are given in the units in which a user thinks of them, which are not always counts, so that a
threshold is converted into a count when ``mine()`` starts, after the database has been read. The following
definition states this convention, which every algorithm follows for its support thresholds; :doc:`parameters`
states it for every other kind of parameter.

.. _model-def-convert:

**Definition 4 (Internal value of a threshold).** Let :math:`v` be the value given for a support threshold. Its
internal value :math:`\hat{v}`, the count with which supports are compared, is :math:`\hat{v} = v` if :math:`v` is an
``int``, and :math:`\hat{v} = v \times |TDB|` if :math:`v` is a ``float``. A ``str`` is first read as a ``float`` if
it contains a decimal point and as an ``int`` otherwise. That is, :math:`minSup = 0.4` and :math:`minSup = 4` denote
the same threshold on a database of ten transactions.

**Example 4.** On the running example, ``minSup=4``, ``minSup=0.4``, ``minSup="4"`` and ``minSup="0.4"`` all yield
the internal value 4 (as the ``int`` 4 or the ``float`` 4.0), and each of them returns the seven patterns of Example
3. By contrast, ``minSup=1`` is a count of one transaction, whereas ``minSup=1.0`` is a proportion of 100% of the
transactions; although the two are equal as Python numbers, their internal values differ by a factor of
:math:`|TDB|`.

.. important::

   The type of a threshold, and not only its value, determines its meaning. Write an ``int`` for a count and a
   ``float`` for a proportion, and write a string threshold with a decimal point (``"0.1"``), since a string without
   one, such as ``"1e-1"``, is read with ``int()`` and rejected.

Temporal databases and durations
--------------------------------

.. _model-def-period:

**Definition 5 (Temporal database and periodicity).** A temporal database is a transactional database in which every
transaction :math:`(tid, ts, Y)` also carries a timestamp :math:`ts`, and the timestamps do not decrease from one
transaction to the next. Let :math:`ts_1 \leq ts_2 \leq \cdots \leq ts_k` be the timestamps of the
:math:`k = sup(X)` transactions that contain a pattern :math:`X`, listed with repetition, so that two transactions
with one timestamp contribute that timestamp twice, and let :math:`ts_{max}` be the largest timestamp of the database.
The periods of :math:`X` are :math:`ts_1 - 0`, where 0 is taken as the start of the database,
:math:`ts_{j+1} - ts_j` for :math:`1 \leq j < k`, and :math:`ts_{max} - ts_k`, so that a repeated timestamp yields a
period of 0. The periodicity :math:`per(X)` of :math:`X` is the largest of its periods. Given a user-specified maximum
periodicity (*maxPer*), a frequent pattern :math:`X` is a periodic-frequent pattern if :math:`per(X) \leq maxPer`
[TAJL09]_.

A duration threshold such as *maxPer* is converted as in Definition 4, except that the size by which a ``float`` is
multiplied depends on the family of the algorithm. The miners of periodic-frequent, partial periodic and uncertain
periodic-frequent patterns, among them periodic-frequent pattern growth (PFP-growth) [TAJL09]_, multiply it by
:math:`ts_{max}`, whereas the miners of most other temporal families, such as those of partial periodic-frequent,
local periodic, recurring and stable periodic-frequent patterns, multiply it by :math:`|TDB|`. The fuzzy partial
periodic-frequent miners, in contrast, read a ``float`` *maxPer* (their maximum inter-arrival time) as a duration in the unit of the timestamps. Since
the *Validity constraints* section of every algorithm states the base of each duration that accepts a proportion,
which :func:`PAMI.constraints.durationBase` returns (``None`` for the *maxPer* of these miners), the base need not be inferred from
the family. The two sizes coincide on the running example, whose
timestamps are 1, 2, ..., 10, but differ whenever the timestamps are not the line numbers.

**Example 5.** With the timestamps of the running example, the item :math:`e` occurs at the timestamps 4, 5, 9 and
10, so that its periods are 4, 1, 4, 1 and 0 and :math:`per(\{e\}) = 4`. At :math:`minSup = 4` and
:math:`maxPer = 3`, or equivalently :math:`maxPer = 0.3`, which is :math:`0.3 \times ts_{max} = 3`, PFP-growth,
implemented by the class :class:`~PAMI.periodicFrequentPattern.basic.PFPGrowth.PFPGrowth`,
returns six periodic-frequent patterns, namely :math:`\{a\}`, :math:`\{b\}` and :math:`\{c\}` with periodicity 2 and
:math:`\{a, b\}`, :math:`\{a, c\}` and :math:`\{b, c\}` with periodicity 3, and it excludes :math:`\{e\}`. In a
file, the timestamp is the first value of a line (``1<tab>a<tab>b<tab>c``).

.. figure:: ../images/periodicity.gif
   :width: 100%
   :alt: Animation: the gaps between the sales of two products; the largest gap is the periodicity

   The periodicity of two products that are sold equally often. Only one of them is periodic at maxPer = 3.

Candidates
----------

.. _model-def-candidate:

**Definition 6 (Candidate pattern).** A candidate pattern is a pattern whose support, or other interestingness
measure, an algorithm computes and compares with a threshold, whether the pattern is then accepted or rejected. The
number of candidates of a run therefore measures the part of the search space that the algorithm visits, independently
of the speed of the machine.

**Example 6.** On the running example at :math:`minSup = 4`, FP-growth counts the support of the six items and, in
the conditional pattern bases of the frequent items, computes the local supports of the six 2-patterns of the four
frequent items and of the 3-pattern :math:`\{a, b, c\}`, so that ``getNumberOfCandidates()`` returns 13 for a result
of seven frequent patterns. Apriori also tests 13 candidates on this database, since it generates
:math:`\{a, b, c\}` from the frequent 2-patterns :math:`\{a, b\}`, :math:`\{a, c\}` and :math:`\{b, c\}`, so
that, on this database, the two algorithms test the same candidates, although they traverse the search space
differently. Constructed with ``keepCandidates=True``, a miner returns the candidates themselves through
``getCandidatePatterns()``.

Problem definition
------------------

Given a transactional database :math:`TDB` and a user-specified minimum support *minSup*, given as a count or as a
proportion of :math:`|TDB|`, frequent pattern mining is the task of finding the complete set :math:`FP` of frequent
patterns, each with its support. Every algorithm of the variant ``basic`` of :doc:`../api/frequentPattern` solves this
problem; the variants ``closed``, ``maximal`` and ``topk`` return a defined subset of :math:`FP`, and the other
families replace the database and the measure, as the definition at the top of each page of the
:doc:`../api/index` states. The page :doc:`miners` describes the classes that implement these algorithms, and
:doc:`parameters` describes the valid values of their thresholds.

References
----------

.. [AS94] R. Agrawal and R. Srikant, "Fast algorithms for mining association rules," in *Proceedings of the 20th
   International Conference on Very Large Data Bases (VLDB)*, 1994, pp. 487-499.
.. [HPY00] J. Han, J. Pei and Y. Yin, "Mining frequent patterns without candidate generation," in *Proceedings of
   the ACM SIGMOD International Conference on Management of Data*, 2000, pp. 1-12.
.. [TAJL09] S. K. Tanbeer, C. F. Ahmed, B.-S. Jeong and Y.-K. Lee, "Discovering periodic-frequent patterns in
   transactional databases," in *Advances in Knowledge Discovery and Data Mining (PAKDD 2009)*, Lecture Notes in
   Computer Science, vol. 5476, Springer, 2009, pp. 242-253.
