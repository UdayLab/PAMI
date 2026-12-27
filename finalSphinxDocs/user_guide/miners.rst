.. _miners:

The miner interface
===================

Every algorithm of PAMI is a class that implements one interface: the constructor takes the database and the
user-specified thresholds, ``mine()`` discovers the complete set of patterns, and the patterns and the cost of mining
are then read from the miner. Since the interface is
shared, replacing one algorithm by another, for example frequent-pattern growth (FP-growth) by equivalence class
transformation (ECLAT), changes only the import and the name of the class. This page first
describes the use of a miner and then the anatomy of the file that defines it, that is, the layout of the package, the
base classes from which an algorithm class derives, and the members of the class and of its module. The examples use
the running example of :doc:`model`, a database of ten transactions stored in the file ``sample.txt``.

.. figure:: ../images/pamiWorkflow.png
   :width: 100%
   :alt: A database and the thresholds go into a miner; mine() produces patterns, a data frame, a file and statistics

   The life cycle of a miner.

.. contents:: On this page
   :local:
   :depth: 1

Constructing a miner
--------------------

The first argument, ``iFile``, is the database: a file name, a URL, or a :class:`pandas.DataFrame` (see
:doc:`databases`); GSpan, TKG and Muse accept only the name of a file, and PositionMining that of a file or a URL. The thresholds follow, in the order of the definition of the patterns and with the names used in
the literature: ``minSup`` (minimum support), ``maxPer`` (maximum periodicity), ``minUtil`` (minimum utility), and so
on. A support-like threshold given as an ``int`` is a count, whereas one given as a ``float`` in (0, 1] is a
proportion of the size of the database (Definition 4 of :doc:`model`). ``sep`` is the separator of the items in a
text file. The parameters that every miner accepts are listed in :ref:`miners-constructor`, and the valid values of
every parameter in :doc:`parameters`.

.. code-block:: python

   from PAMI.frequentPattern.basic.ECLAT import ECLAT

   miner = ECLAT("retail.txt", minSup=0.01, sep="\t", timeout=600, memoryLimitMB=4096)

Mining and reading the results
------------------------------

After ``mine()`` has returned, the patterns and the statistics of the run are read with the methods below, each of
which refers to the last call of ``mine()``.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Method
     - Returns
   * - ``mine()``
     - ``None``; discovers the complete set of patterns, replacing the results of any earlier call
   * - ``getPatterns()``
     - ``dict`` mapping each pattern to its measures in most miners; GTCP returns a ``list`` of (graphs, coverage)
       pairs (see :ref:`miners-keys`)
   * - ``getPatternsAsDataFrame()``
     - :class:`pandas.DataFrame` with a column ``Patterns`` and one column per measure, such as ``Support``
   * - ``save(outFile)``
     - writes the patterns to csv, tsv, txt, parquet, feather, json, jsonl or xlsx
   * - ``getRuntime()``
     - wall-clock runtime of the last call of ``mine()``, in seconds
   * - ``getMemoryUSS()``
     - unique set size (USS) memory of the process after the run, in bytes
   * - ``getMemoryRSS()``
     - resident set size (RSS) memory of the process after the run, in bytes
   * - ``getNumberOfCandidates()``
     - number of candidates tested by the last run (Definition 6 of :doc:`model`); 0 before mining
   * - ``getCandidatePatterns()``
     - the distinct candidates of the last run, rejected ones included, if the miner was built with
       ``keepCandidates=True``; otherwise a warning is issued and the list is empty
   * - ``getParameters()``
     - new dict of the parameters given to the constructor, by canonical name (:ref:`parameters-names`)
   * - ``getEnergyConsumed()``
     - energy of the last run in joules, or ``None`` before mining
   * - ``getEnergyMethod()``
     - ``'measured'`` (from the Running Average Power Limit (RAPL) energy counters of the
       processor), ``'estimated'`` (from the processor time) or ``None``
   * - ``printResults()``
     - prints the number of patterns, the memory and the runtime

The values of ``getPatterns()`` differ between families, because the measures differ: a frequent pattern has a
support, a periodic-frequent pattern a support and a periodicity, and a high-utility pattern a utility, so that a
value is either a number or a list of measures, as in ``{'a\tb': [5, 3]}`` of PFP-growth. The keys differ in form as
well, and not only between families: the basic and binary miners of :doc:`../api/frequentPattern` use tuples of
items, as in ``{('a', 'b'): 5}``, whereas its closed, maximal and top-k miners, like most other families, use a string
of items. Such a string joins the items by a tab or by a space, and some miners append the separator after the last
item as well, which ``key.split()`` removes but ``key.split('\t')`` returns as an empty item. The sequential miners,
in contrast, mostly use the ``str`` of a Python list or tuple that holds the items together with the separator of the
itemsets, which ``ast.literal_eval`` turns back into the list or tuple. The table below lists the forms, as measured
on the example database of every CPU miner of the registry with ``sep='\t'``. The paragraph *Output* in the *Notes*
of an algorithm, or the *Returns* section of its own ``getPatterns``, states the exact types, and
``getPatternsAsDataFrame()`` is the representation that is uniform across the library.

.. _miners-keys:

.. list-table:: Keys of ``getPatterns()``
   :header-rows: 1
   :widths: 22 18 60

   * - Form
     - Example
     - Miners
   * - tuple of items
     - ``('a', 'b')``, ``('a',)``
     - Apriori, Aprioribitset, ECLAT, ECLATDiffset, ECLATbitset, FPGrowth, BinaryApriori, BinaryECLAT,
       BinaryFPGrowth, CoMine, CoMinePlus, CorrelatedECLAT, FTApriori, FTECLAT, FTFPGrowth, FuzzyCMine, FFIMiner,
       MFFIMiner, GPFPMiner, SpatialECLAT, STEclat and VBFTMine
   * - tuple of items, but a plain string for a pattern of one item
     - ``('b', 'd')``, ``'b'``
     - LPPGrowth, LPPMBreadth and LPPMDepth, and GSP, whose tuples hold the separator ``'-1'`` between
       consecutive itemsets, as in ``('e', '-1', 'd')``
   * - items joined by a tab
     - ``'a\tb'``
     - GenMax, MaxMiner and FAE of frequentPattern, and the miners of the other families that this table does not
       name, such as PFPGrowth, EFIM, UFGrowth and the georeferenced miners, but not PositionMining, whose key
       is the contiguous subsequence itself, such as ``'CG'``
   * - items joined by a tab, with a trailing tab
     - ``'a\tb\t'``, ``'a\t'``
     - CHARM, MaxFPGrowth, CFPGrowth, CFPGrowthPlus, RSFPGrowth, WFIM, UPGrowth, PFPGrowthPlus, PSGrowth, RPGrowth,
       EPCPGrowth, PPPClose, Max3PGrowth, PPGrowth, and SPPGrowth of ``stablePeriodicFrequentPattern.basic.SPPGrowth``
   * - items and separators joined by a tab
     - ``'e\t-1\td\t-1\t-2'``, ``'e\t-2'``
     - SPAM, which writes ``-1`` after every itemset and ``-2`` at the end of the sequence
   * - items joined by a space
     - ``'a b'``
     - CPPG, TUFP and UPFPGrowthPlus
   * - items joined by a space, with a trailing space
     - ``'a b '``, ``'a '``
     - CPFPMiner, MaxPFGrowth, GThreePGrowth, TSPIN, and SPPGrowth of
       ``stablePeriodicFrequentPattern.basic.SPPGrowthDump``; TopkPFPGrowth and kPFPMiner append the space to the
       patterns of two or more items only (``'a b '``, but ``'a'``)
   * - ``str`` of a Python list
     - ``"['a', ':', 'd', ':']"``
     - PrefixSpan, whose separator is ``':'``; PrefixSpanPlus, as in ``"['a', '-1', 'd', '-1']"``; and
       MMSBprefixSpan and spatialPrefixSpan, whose separator is the integer ``-1``, as in ``"['a', -1, 'd', -1]"``
   * - ``str`` of a Python tuple
     - ``"('e', '-1', 'd', '-1')"``, ``'e'``
     - SPADE, SPADEPlus and bitSPADE, which give the plain item for a sequence of one item; and GFSPminer, whose
       separator is the integer ``-1`` and whose keys are tuples for one item as well, as in ``"('a', -1)"``
   * - window, a tuple ``(start, end)`` of transaction indices
     - ``(0, 15)``
     - HUPMS and SHUGrowth, which map each window to a list of ``[items, utility]`` pairs, such as
       ``[['h', 'd'], 55.0]``, instead of mapping a pattern to its measures

The miners of graphs differ further: GSpan and TKG map the tuple of the lines of a subgraph to its support, and return
all subgraphs as one text through ``getFrequentSubgraphs()`` and ``getKSubgraphs()`` respectively, whereas GTCP returns
a list of pairs of a list of graph identifiers and its coverage, such as ``[([0, 2], 1.0)]``. Muse maps the tuple of
the edges of the minimum depth-first search (DFS) code of a subgraph, which is the canonical code of the subgraph, such
as ``((0, 1, 1, 2, 1),)``, to its estimated expected support.

On the running example the interface is exercised as follows.

.. code-block:: python

   from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

   miner = FPGrowth("sample.txt", minSup=4)
   miner.mine()
   print(miner.getPatterns())
   print(miner.getNumberOfCandidates())
   miner.save("frequentPatterns.txt")
   miner.printResults()

.. code-block:: text

   Frequent patterns were generated successfully using frequentPatternGrowth algorithm
   {('a',): 7, ('b',): 7, ('c',): 7, ('e',): 4, ('a', 'b'): 5, ('a', 'c'): 4, ('b', 'c'): 5}
   13
   Total number of Frequent Patterns: 7
   Total Memory in USS: 51978240
   Total Memory in RSS 106528768
   Total ExecutionTime in seconds: 0.0005142688751220703

The seven patterns and the 13 candidates are those of Examples 3 and 6 of :doc:`model`, whereas the memory and the
runtime depend on the machine. The file ``frequentPatterns.txt`` holds one pattern per line, its items separated by
tabs and followed by ``:`` and the support (``a:7``, ..., ``b<tab>c:5``).

.. note::

   ``startMine()`` is a deprecated alias of ``mine()``; use ``mine()`` in new code. It issues a
   :class:`DeprecationWarning` that is attributed to the line of the caller, so that Python shows it by default in a
   script and in a notebook, but in an imported module only when such warnings are enabled, for example with
   ``python -W default::DeprecationWarning``.

.. _miners-anatomy:

Anatomy of an algorithm
-----------------------

Package layout
~~~~~~~~~~~~~~

Almost every algorithm is a class in a module of the form ``PAMI/<family>/<variant>/<Algorithm>.py``, so that
FP-growth is the class ``FPGrowth`` of the module ``PAMI.frequentPattern.basic.FPGrowth``. Six of the 159 algorithm
classes lie elsewhere. The modules of HUPMS and SHUGrowth (``highUtilityPatternsInStreams``), of PPGrowth
(``partialPeriodicPatternInMultipleTimeSeries``) and of VBFTMine (``uncertainFaultTolerantFrequentPattern``) lie
directly in the folder of their family, which has no variant folder and which the registry of :doc:`agent` treats as
the variant ``basic``, whereas TopkPFPGrowth and kPFPMiner lie one level deeper, in
``periodicFrequentPattern/topk/TopkPFP/TopkPFP.py`` and ``periodicFrequentPattern/topk/kPFPMiner/kPFPMiner.py``.

A class usually bears the name of its module; the exceptions include ``GSpan`` in ``subgraphMining/basic/gspan.py``,
``TKG`` in ``subgraphMining/topK/tkg.py``, ``UVEclat`` in ``uncertainFrequentPattern/basic/UVECLAT.py``,
``TopkPFPGrowth`` in ``TopkPFP.py`` and the second classes of a module, such as ``SpatialFPGrowth`` in
``georeferencedFrequentPattern/basic/FSPGrowth.py``. The *family* (for example ``frequentPattern``,
``periodicFrequentPattern`` or ``highUtilityPattern``) names the kind of pattern, whereas the *variant* names either
the subset of the patterns that is returned or the platform on which the algorithm runs, namely ``basic`` (the
complete set), ``closed``, ``maximal``, ``topk`` or ``topK`` (the *k* patterns with the largest measure), ``cuda``
(GPUs), ``pyspark`` (Apache Spark clusters), ``parallel``, ``binary`` and ``muse``.

A variant folder usually holds a module ``abstract.py`` with the abstract base class of that folder. The folders
``frequentPattern/binary``, ``partialPeriodicFrequentPattern/cuda`` and ``relativeHighUtilityPattern/parallel`` have
none, since their algorithms derive from ``FrequentPatternMiner`` or from the abstract base class of the variant
``basic`` of their family, or directly from ``TabularPatternMiner``, whereas the two subfolders of
``periodicFrequentPattern/topk`` hold one ``abstract.py`` each.

The module ``PAMI/_families.py`` is the registry of the families, from which the API reference, the test groups of
the continuous integration, the validity constraints and the registry of :doc:`agent` are built. Its variable
``DATABASES`` describes the nine kinds of input database, ``FAMILIES`` maps each of the 47 family names to its title,
its kind of database and its definition, and ``VARIANTS`` maps each variant folder to its title. The function
``algorithms(path)`` takes a source file as a :class:`pathlib.Path` and returns the names of its public algorithm
classes, which it finds by parsing the file without importing it; a public class is an algorithm if it, or one of its
base classes, defines a mining entry point (``mine``, ``startMine``, ``Mine`` or ``run``). In this version the registry
of :doc:`agent`, which applies this function to every family, finds 159 algorithm classes, of which 108 belong to the
variant ``basic``, 22 to ``cuda`` and 6 to ``pyspark``.

Base classes and mixins
~~~~~~~~~~~~~~~~~~~~~~~

An algorithm class derives from the abstract base class of its folder, as in
``class PFPGrowth(_ab._periodicFrequentPatterns)``, or, in a folder without such a class, directly from
``PatternMiner`` or ``TabularPatternMiner``.

* ``PatternMiner`` (``PAMI/_minerBase.py``) is the base class of all algorithms. It declares the abstract method
  ``mine`` and implements ``getPatterns``, ``getRuntime``, ``getMemoryUSS``, ``getMemoryRSS``, ``printResults`` and the
  deprecated ``startMine`` once. Only ``ADFPGrowth``, whose module runs without the rest of PAMI, does not derive
  from it.
* ``TabularPatternMiner`` (``PAMI/_minerBase.py``) derives from ``PatternMiner`` and adds ``getPatternsAsDataFrame`` and
  ``save`` for the algorithms whose patterns form a table. The class attributes ``_frameColumns`` (the names of the
  columns), ``_frameStyle`` and ``_textStyle`` (the form of a pattern in the data frame and in a text file, a key of
  ``PATTERN_STYLES``), ``_lineEnd``, ``_resultsTitle`` and ``_runtimeTitle`` (the words of ``printResults``) describe
  the output of an algorithm, which overrides a method only where its output differs in structure.
* The abstract base class of a folder, for example ``_frequentPatterns`` in
  ``PAMI/frequentPattern/basic/abstract.py``, derives from one of these two classes. Its constructor stores the input
  and the thresholds. The abstract module also imports the modules that the algorithms use under private aliases
  (``_time``, ``_pd``, ``_psutil``, ``_sys``, ...), so that an older algorithm module imports it as ``_ab`` and
  writes, for example, ``_ab._sys.argv``.
* ``MiningTimeoutMixin`` (``PAMI/_miningTimeout.py``) wraps the constructor of every subclass that defines a mining
  entry point, so that it accepts the keyword-only parameters ``timeout`` and ``memoryLimitMB`` and checks every
  threshold before any data is read (see :doc:`parameters`), and it wraps the entry points, so that a run that
  exceeds a limit raises :class:`TimeoutError` or :class:`MemoryError`. It also records the energy of the last run,
  which ``getEnergyConsumed()`` and ``getEnergyMethod()`` return.
* ``CandidatePatternsMixin`` (``PAMI/_candidatePatterns.py``), a subclass of the former and the base of
  ``PatternMiner``, adds the keyword-only
  parameter ``keepCandidates`` and the methods ``getNumberOfCandidates()`` and ``getCandidatePatterns()``.
* ``FrequentPatternMiner`` (``PAMI/frequentPattern/_miner.py``) is the shared base class of the 14 CPU miners of
  :doc:`../api/frequentPattern` (the variants ``basic``, ``binary``, ``closed``, ``maximal`` and ``topk``), whereas
  its CUDA and Spark miners derive from the classes above. It adds to them reading the database, converting
  ``minSup``, timing and measuring the memory, so that an algorithm such as
  ``FPGrowth`` implements only its search, in a method ``_search(database, minSup)`` on a database whose items are
  encoded as integers. The older families implement these steps in every algorithm module instead.

.. _miners-constructor:

The constructor and its parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The constructor takes the input database first, then the thresholds of the model, then the separator, and finally
the keyword-only options that the mixins add. The signatures of FP-growth and PFP-growth are

.. code-block:: python

   FPGrowth(iFile, minSup, sep='\t', *, verbose=True, timeout=2700, memoryLimitMB=None, keepCandidates=None)
   PFPGrowth(iFile, minSup, maxPer, sep='\t', *, timeout=2700, memoryLimitMB=None, keepCandidates=None)

and the parameters that are shared by the algorithm classes have the following meaning.

.. list-table::
   :header-rows: 1
   :widths: 20 16 64

   * - Parameter
     - Default
     - Meaning
   * - ``iFile``
     - required
     - the input database: a file name, an :class:`os.PathLike`, a URL or a :class:`pandas.DataFrame`; the format of
       a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is detected from its extension, and any other
       extension is read as text
   * - thresholds
     - required
     - ``minSup``, ``maxPer``, ``minUtil``, ...; see :doc:`parameters`
   * - ``sep``
     - ``'\t'``
     - separator of the items in a line of a text file, and of the items of a pattern in the output
   * - ``verbose``
     - ``True``
     - print a message when mining ends (the miners of :doc:`../api/frequentPattern`)
   * - ``timeout``
     - 2700
     - maximum wall-clock time of one call of ``mine()``, in seconds (45 minutes); ``None`` disables the limit, and the
       environment variable ``PAMI_MINING_TIMEOUT`` (a number of seconds, or ``none``) replaces the default
   * - ``memoryLimitMB``
     - ``None``
     - maximum resident memory of the process during ``mine()``, in mebibytes, sampled every 50 ms; ``None``
       disables the limit
   * - ``keepCandidates``
     - ``None``
     - keep the tested candidates, so that ``getCandidatePatterns()`` can return them; their number is counted in
       either case. ``None`` keeps the default of the class, which is ``False``

The limits can also be given to a single call, as in ``miner.mine(timeout=60)``, in which case they override the
values of the constructor for that call.

Attributes
~~~~~~~~~~

The public attributes are ``timeout`` and ``memoryLimitMB``, which hold the limits of ``mine()`` and can be assigned.
All parameters of the constructor are returned by ``getParameters()`` (:ref:`parameters-names`). The state of a run is
held in protected attributes, which a caller should read only through the methods above: ``_iFile``, ``_sep``,
``_minSupInput`` (the value given by the user, kept so that repeated runs use the same threshold), ``_minSup`` (the
internal value after ``mine()``), ``_finalPatterns``, ``_oFile``, ``_startTime``, ``_endTime``, ``_memoryUSS`` and
``_memoryRSS``. Algorithms with further thresholds hold them likewise, as ``_maxPer`` and ``_maxPerInput`` in
PFP-growth.

The methods ``save`` and ``getPatterns``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two methods have signatures that differ between families. The miners of ``frequentPattern/basic`` accept
``save(outFile, sep='\t', fileFormat='csv')``, whereas most other classes accept
``save(outFile, fileFormat='csv')``; in either case the formats csv, tsv and txt write one line per pattern, the items
followed by ``:`` and the measures, and parquet, feather, json, jsonl and xlsx write a table. The types of the keys of
``getPatterns()`` differ as described in the previous section.

Module-level variables and helper functions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An algorithm module contains, besides its algorithm class, the following elements:

#. a module docstring and a variable ``__copyright__`` with the notice of the GNU Affero General Public License;
#. private helper classes for the data structures of the algorithm, such as ``_Tree``, an FP-tree stored in parallel
   lists of items, counts and parents, in ``FPGrowth.py``, ``_Node`` in ``PFPGrowth.py``, or ``_Transaction`` and
   ``_Dataset`` in ``EFIM.py``;
#. in some older modules, module-level variables that hold the internal thresholds during a run, such as ``_minSup``,
   ``_maxPer`` and ``_lno`` (the largest timestamp) in ``PFPGrowth.py``, which ``mine()`` sets through a ``global``
   statement; since these variables are shared by all objects of the class, two objects of such a class should not
   mine concurrently in threads of one process;
#. in ``PAMI.frequentPattern._miner``, the type alias ``Pattern`` (a tuple of encoded items), the function
   ``convertMinSup(value, numberOfTransactions)``, which implements Definition 4 of :doc:`model`, the class
   ``EncodedDatabase``, in which item 0 is the most frequent item and infrequent items are removed, the mixin
   ``TextSaveMixin`` (the ``save`` of the closed, maximal and top-*k* miners) and the function
   ``runFromCommandLine(cls, module, threshold='minSup')``, which implements the terminal interface;
#. a main block, ``if __name__ == "__main__":``, which runs the algorithm from a terminal.

The main block
~~~~~~~~~~~~~~

The main block reads the input file, the output file, the thresholds in the order of the constructor and an optional
separator from ``sys.argv``, passes the thresholds as strings, which are converted as in Definition 4 of
:doc:`model`, mines, saves the patterns and prints the statistics; with a wrong number of arguments it prints the
usage of the module and exits with status 1. In the frequent-pattern miners the block is a single call,

.. code-block:: python

   if __name__ == "__main__":
       runFromCommandLine(FPGrowth, 'PAMI.frequentPattern.basic.FPGrowth')

whereas the older modules write the same steps out, with one more argument per threshold. :doc:`terminal` shows the
command lines, their outputs and the usage messages, together with ``python -m PAMI``, which runs any miner under a
time and memory limit enforced by a separate process.
