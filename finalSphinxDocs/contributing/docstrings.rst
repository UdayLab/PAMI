.. _docstring-template:

The PAMI docstring template
===========================

Every public module, class and method of PAMI is documented with the same template, so that all algorithms read alike
in ``help()``, in an IDE and on this site. The template follows the `NumPy docstring standard
<https://numpydoc.readthedocs.io/en/latest/format.html>`_, which NumPy, SciPy, pandas and scikit-learn use; Sphinx
renders it with ``sphinx.ext.napoleon``. Every algorithm carries an example whose printed output is part of the
docstring, so that a change of the output is detected by the tests.

Principles
----------

* **One summary line.** The first line says what the class computes, in the form "<Patterns> mining with the <name>
  algorithm." It is shown in the summary tables of the :doc:`../api/index`.
* **Definitions before use.** Every measure (support, periodicity, utility, ...) and every threshold is defined in
  *Notes* before the examples rely on it. Thresholds keep their names from the literature (minSup, maxPer, minUtil)
  and are called *user-specified*.
* **Exact types.** *Parameters* and *Returns* give the exact Python types, including the key and value types of
  ``getPatterns()``, which differ between families.
* **Runnable examples.** *Examples* builds a small database in memory, so that it needs no file, and shows the real
  output. The running example of a family is the same in all its algorithms.
* **No claims without evidence.** A docstring states what the code does. Statements of speed are made only with a
  reference that measured them.
* **Credit.** The authors of the implementation are named in *Notes*.

Sections of a class
-------------------

The sections appear in this order, which is also the order of the right panel of the page of the algorithm; the
required ones are marked. *How it works* is a PAMI section, rendered by Napoleon as a generic section
(``napoleon_custom_sections`` in ``conf.py``).

========================  ==========  ==================================================================================
Section                   Required    Content
========================  ==========  ==================================================================================
summary line              yes         one sentence, ending with a full stop
extended summary          yes         the problem, the idea of the algorithm, and what distinguishes it from the other
                                      members of the family; cite the original paper as ``[1]_``
``Parameters``            yes         every argument of the constructor, including ``verbose`` where the constructor
                                      takes it, ``timeout``, ``memoryLimitMB`` and ``keepCandidates``; the format of the
                                      input database
``Attributes``            if any      the public attributes of an instance, which are ``timeout`` and
                                      ``memoryLimitMB``; every other variable of an algorithm is private and is read
                                      through a public method such as ``getParameters()``
``Validity constraints``  yes         the valid values of every parameter, in an ``important`` box; generated from
                                      ``PAMI/constraints.py`` by ``python tools/docs/constraints.py``, never written by
                                      hand
``See Also``              yes         the closest algorithms of the family, one line each
``Notes``                 yes         the formal definitions of the measures, the thresholds and the pattern; optionally
                                      a figure; the credits
``How it works``          yes         the steps of the algorithm as a numbered list, with their data structures; the
                                      pruning conditions and why they lose no desired pattern; the invariants; when the
                                      search stops; a short trace on the running example of *Examples*
``References``            yes         the publication(s) of the algorithm, with a DOI or a stable URL
``Examples``              yes         a doctest on a small in-memory database, then the command line
========================  ==========  ==================================================================================

The *Validity constraints* section is generated: add or change a rule in ``PAMI/constraints.py`` (``RULES`` for a
parameter name, ``OVERRIDES`` for one algorithm that reads a parameter differently, and ``MINE_ARGUMENTS`` for the
arguments of ``mine()`` other than ``timeout`` and ``memoryLimitMB``, such as the thresholds of Muse, which a test
requires to be catalogued) and run ``python tools/docs/constraints.py``. The CI fails when a section is out of date.
The same rules are checked by ``PAMI.constraints.check`` before every run of PAMI.agent and PAMI.assistant, and
PAMI.assistant states them when it explains how to run an algorithm, so a rule must say exactly what the algorithm
accepts.

Template of a class
-------------------

.. code-block:: python

   class FPGrowth(FrequentPatternMiner):
       r"""Frequent pattern mining with the frequent-pattern growth (FP-growth) algorithm.

       FP-growth [1]_ discovers the complete set of frequent patterns in a transactional database
       without generating candidate patterns. ...

       Parameters
       ----------
       iFile : str, os.PathLike or pandas.DataFrame
           Input transactional database: the name or URL of a file, or a data frame. ...
       minSup : int, float or str
           Minimum support (minSup). An int is a number of transactions, and a float in (0, 1] is
           a proportion of the number of transactions. ...
       sep : str, default='\t'
           Separator of the items in a line of a text file, and of the items of a pattern in the output.
       verbose : bool, default=True
           Print a message when mining ends; False mines silently.
       timeout : float or None, default=2700
           Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. ...
       memoryLimitMB : float or None, default=None
           Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.
       keepCandidates : bool or None, default=None
           True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return
           them, and False does not keep them; None, the default, takes the default of the class,
           which is False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

       Validity constraints
       --------------------
       .. important::

          Check these constraints before calling ``mine()``, with ``PAMI.constraints.check("FPGrowth", ...)``, ...

          - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
          - ...

       See Also
       --------
       Apriori : Level-wise candidate generation and test.
       ECLAT : Depth-first search over tid-sets.

       Notes
       -----
       Let :math:`I` be a set of items ... :math:`X` is a frequent pattern if :math:`sup(X) \geq minSup`.

       The first scan counts the support of every item; the second inserts ...

       .. figure:: /images/transactionalDatabaseExample.png
          :width: 560px
          :alt: ...

       The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of
       Professor Rage Uday Kiran.

       References
       ----------
       .. [1] J. Han, J. Pei, Y. Yin and R. Mao, "Mining frequent patterns without candidate generation:
          a frequent-pattern tree approach," *Data Mining and Knowledge Discovery*, vol. 8, pp. 53-87,
          2004. https://doi.org/10.1023/B:DAMI.0000005258.31418.83

       Examples
       --------
       >>> import pandas as pd
       >>> db = pd.DataFrame({"Transactions": [
       ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
       ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
       >>> from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
       >>> miner = FPGrowth(db, minSup=3)
       >>> miner.mine()
       Frequent patterns were generated successfully using frequentPatternGrowth algorithm
       >>> for pattern, support in sorted(miner.getPatterns().items()):
       ...     print(pattern, support)
       ('bread',) 5
       ...

       From a terminal:

       .. code-block:: console

          $ python -m PAMI.frequentPattern.basic.FPGrowth inputFile outputFile minSup [sep]
       """

The complete docstring is on the page of :class:`~PAMI.frequentPattern.basic.FPGrowth.FPGrowth`. A docstring that
contains a backslash, such as ``'\t'`` or a LaTeX command, is a raw string (``r"""``).

Shared parameters
-----------------

The parameters that many miners share are described with the same words everywhere. ``tools/docstrings/common.py``
holds these descriptions (``CLASS_PARAMS``); ``{db}`` and ``{unit}`` are replaced by the kind of database and the unit
of support:

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Parameter
     - Type
     - Description
   * - ``iFile``
     - str, os.PathLike or pandas.DataFrame
     - Input {db}: the name or URL of a file, or a data frame. The format of a file (csv, tsv, txt, parquet, feather,
       json, jsonl or xlsx) is detected from its extension; any other extension is read as text.
   * - ``minSup``
     - int, float or str
     - Minimum support (minSup). An int is a number of {unit}, and a float in (0, 1] is a proportion of the number
       of {unit}. A str is read as a float if it contains a decimal point and as an int otherwise.
   * - ``sep``
     - str, default='\\t'
     - Separator of the items in a line of a text file, and of the items of a pattern in the output.
   * - ``timeout``
     - float or None, default=2700
     - Maximum wall-clock time of one call of ``mine``, in seconds; None disables the limit. When the environment
       variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
   * - ``memoryLimitMB``
     - float or None, default=None
     - Maximum resident memory of the process during ``mine``, in mebibytes; None disables the limit.

Methods
-------

The methods that an algorithm inherits from ``PAMI._minerBase`` are documented there, and the types of the keys and
values of ``getPatterns()`` and the columns of the data frame are stated in the *Notes* of the algorithm, in a paragraph
that begins with the word *Output*. The methods that an algorithm defines itself (``mine``, and, where its output differs
in structure, ``getPatterns``, ``getPatternsAsDataFrame``, ``save``, ``getRuntime``,
``getMemoryUSS``, ``getMemoryRSS``, ``printResults``) have standard docstrings that differ only in the name of the
patterns and their measures. ``tools/docstrings/common.py`` generates them from the signature of each method, so that a
renamed parameter cannot go undocumented. Each has a summary line and, where they apply, *Parameters*, *Returns* and
*Raises*:

.. code-block:: python

   def getPatterns(self):
       """Return the frequent patterns found by the last call of :meth:`mine`.

       Returns
       -------
       dict
           Maps each pattern (tuple of str, the items of the pattern) to the support of the
           pattern (int).
       """

Private methods (names starting with ``_``) need only a summary line.

Modules
-------

A module starts with a short docstring that names the algorithm and the class, followed by the copyright notice:

.. code-block:: python

   """FPGrowth: frequent pattern mining in transactional databases.

   The algorithm is implemented by the class :class:`FPGrowth`.
   """
