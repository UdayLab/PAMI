.. _parameters:

Input parameters, validity constraints and errors
=================================================

The thresholds of an algorithm determine which patterns it returns, so that a threshold outside its valid range
yields a result that answers a question other than the one asked, or no result at all. This page therefore describes,
in this order, (i) the input parameters of the algorithms and the convention by which their values are read, (ii) the
names of the parameters, which are the same for a concept in every algorithm, (iii) the validity constraints that
state the valid values of every parameter and the module :mod:`PAMI.constraints` that checks them, and (iv) the
errors that an algorithm class raises, or does not raise, when it receives an invalid value. The examples use the running example of :doc:`model`, the ten transactions of ``sample.txt`` and their
temporal form ``temporal.txt``, whose first value on every line is the timestamp 1, 2, ..., 10.

.. contents:: On this page
   :local:
   :depth: 1

.. figure:: ../../tutorial/images/thresholds.jpg
   :width: 100%
   :alt: Bar chart: the number of patterns grows from 3 at minSup 30 to 1,199 at minSup 1

   The effect of one threshold: the number of frequent patterns in a database of 60 receipts.

.. _parameters-kinds:

Input parameters and the threshold convention
---------------------------------------------

The thresholds of PAMI are user-specified values whose names follow the measures of the model in camel case:
``minSup`` (minimum support), ``maxPer`` (maximum periodicity), ``minPS`` (minimum periodic support),
``minUtil`` (minimum utility), ``minAllConf`` (minimum all-confidence), ``maxOR`` (maximum overlap ratio), ``k``
(the number of top patterns), and so on; :ref:`parameters-names` lists the name of every concept. Each threshold belongs to one of the following kinds, and the conversion of
Definition 4 of :doc:`model` is made by a private method of the class (``_convert`` in the older families,
``_convertThreshold`` and ``convertMinSup`` in :doc:`../api/frequentPattern`) when ``mine()`` starts, after the
database has been read.

#. **Counts** (``minSup``, ``minPS``, ``itemSup``, ``expSup``, ...). An ``int`` is a number of transactions (or of
   sequences or graphs), and a ``float`` is a proportion of the number of transactions, so that its internal value is
   :math:`v \times |TDB|`. A ``str`` is read as a ``float`` if it contains a decimal point and as an ``int``
   otherwise. The method ``_convert`` of PFP-growth (Example 5 of :doc:`model`), for example, is

   .. code-block:: python

      if type(value) is int:   value = int(value)
      if type(value) is float: value = size * value
      if type(value) is str:
          value = size * float(value) if '.' in value else int(value)

   where ``size`` is the number of transactions.
#. **Durations** (``maxPer``, ``maxSoPer``, ``minDur``, ``maxLa``, ...). An ``int`` is in the unit of
   the timestamps, whereas a ``float`` is a proportion of a size of the database that depends on the algorithm. That
   size is either the largest timestamp :math:`ts_{max}`, which PFP-growth and the other miners of periodic-frequent,
   partial periodic and uncertain periodic-frequent patterns pass to ``_convert`` as ``size``, or the number of
   transactions :math:`|TDB|`, which most other temporal miners use, among them the partial periodic-frequent
   pattern miner GPF-growth (class GPFgrowth) and the local periodic, recurring and stable periodic-frequent miners.
   On the running example, whose timestamps are the line numbers, both sizes are 10, so that ``maxPer=0.3`` is
   :math:`0.3 \times 10 = 3` timestamps (Example 5 of :doc:`model`). On a database with the timestamps 2, 4, ..., 20,
   however, the same value is 6 timestamps for PFP-growth and 3 for GPF-growth. The fuzzy partial periodic-frequent
   pattern miner FPPFP-Miner (class FPPFPMiner) and its two-phase baseline FPPFPTwoPhase, in contrast, read
   ``maxPer`` (the maximum inter-arrival time, formerly ``maxIAT``) as a duration in the unit of the timestamps even
   when it is a ``float``. Accordingly, :func:`PAMI.constraints.durationBase` returns the base of every duration that
   accepts a proportion, and ``None`` for the ``maxPer`` of these two miners.
#. **Ratios** (``minAllConf``, ``minRS``, ``minPR``, ``maxOR``, ``minConf``, ...), which are numbers in (0, 1] by
   definition and are not converted.
#. **Absolute measures** (``minUtil``, ``minWeight``, and ``minWS`` of SWFPGrowth). A minimum utility is a utility, for example a
   profit, and not a proportion of the database; EFIM, for example, truncates it with ``int(minUtil)``.
#. **Integers and options**, such as ``k``, ``numRegions``, ``minLength``, ``maxGap`` and ``faultTolerance``, and the
   options ``sep``,
   ``verbose``, ``timeout``, ``memoryLimitMB`` and ``keepCandidates`` of :ref:`miners-constructor`.

Since the conversion depends on the type of a value, the following consequences of the convention deserve attention.

* ``1`` is a count of one transaction, whereas ``1.0`` is 100% of the transactions (Example 4 of :doc:`model`).
* A string without a decimal point is read with ``int()``, so that ``"1e-1"`` is rejected, both by
  :func:`PAMI.constraints.check` and by the constructor, as neither an int nor a number with a decimal point; write
  ``"0.1"`` instead.
* The constructor converts a NumPy number into the Python number it stands for, so that ``numpy.float64(0.4)`` and
  ``numpy.float32(0.4)`` are both the proportion 0.4 and return the seven patterns of Example 3, whereas
  ``numpy.int64(4)`` is the count 4.

.. _parameters-names:

Names of parameters
-------------------

Every algorithm names a concept of the model with the same parameter, written in camel case, so that a user who has
learnt the parameters of one algorithm can call any other algorithm of the same kind without consulting its page, and
so that a language model that calls the library through ``PAMI.agent`` or ``PAMI.assistant`` (:doc:`agent`) needs to learn a single
vocabulary. The input database is always ``iFile``, the minimum support ``minSup``, the maximum periodicity
``maxPer``, the minimum periodic support ``minPS``, and the file that ``save()`` writes ``outFile``. Several
algorithms, however, used other names for these concepts, such as ``inputFile`` for the database of SPPGrowth,
``period`` for the maximum periodicity of 3P-growth (class PPPGrowth) and of the other partial periodic miners, and
``maxIAT`` for the maximum inter-arrival time of STEclat and FPPFPMiner, which is a maximum periodicity as well. These
names have been replaced by the canonical ones, which the following table lists by concept together with the
algorithms that used each deprecated name.

.. list-table:: Canonical names of the parameters and their deprecated aliases (``PAMI._parameterNames.CONCEPTS``)
   :header-rows: 1
   :widths: 18 13 31 38

   * - Concept
     - Name
     - Deprecated names (algorithms that used them)
     - Meaning
   * - Input database
     - ``iFile``
     - ``inputFile`` (GPUEFIM, SPPGrowth); ``filePath`` (cudaAprioriGCT, cudaEclatGCT, gPFMinerBit, gPPMiner); ``iFile1`` (HMiner); ``datapath`` (PositionMining); ``file_path`` (Muse)
     - The input database: a file name, a URL or a pandas DataFrame
   * - Neighbourhood file
     - ``nFile``
     - none
     - The file that lists the neighbours of every item
   * - Weight file
     - ``wFile``
     - ``_wFile`` (WFRIMiner)
     - The file that holds the weight of every item
   * - Item separator
     - ``sep``
     - ``seperator`` (Apriori, Aprioribitset, BinaryApriori, BinaryECLAT, BinaryFPGrowth, ECLAT, ECLATbitset, ECLATDiffset, FPGrowth)
     - The separator of the items of a line, and in ``save()`` of the items of a pattern (a tab by default)
   * - Sequence separator
     - ``sepSeq``
     - none
     - The separator of the itemsets of a sequence
   * - Output file
     - ``outFile``
     - ``oFile`` (ADFPGrowth, Apriori, FSPGrowth, FuzzyCMine, GeoBitGrowth, GeoBitGrowthNoMerge, GFPBitDFS, GFPBitDFSPlus, GFPCBitDFS, GFPCBitDFSPlus, GFPGrowthLocal, GFPTidDFS, GFPTidDFSPlus, GSpan, HUPMS, Muse, PGeoBitGrowth, PGeoBitGrowth1, SHUGrowth, SpatialFPGrowth, TKG, UVEclat); ``outputFile`` (GPUEFIM)
     - The file that ``save()`` writes, and that HUPMS and SHUGrowth write while they mine
   * - Minimum support
     - ``minSup``
     - ``minsup`` (GTCP, Muse, PositionMining); ``minSupport`` (GSpan)
     - The minimum support (a count or a proportion)
   * - Minimum periodic support
     - ``minPS``
     - ``periodicSupport`` (cpucuGPPMiner, cuGPPMiner, gdscuGPPMiner, gPPMiner, Max3PGrowth, PPGrowth, PPPClose)
     - The minimum periodic support
   * - Maximum periodicity
     - ``maxPer``
     - ``period`` (cpucuGPPMiner, cuGPPMiner, FPFPMiner, gdscuGPPMiner, GThreePGrowth, k3PMiner, Max3PGrowth, parallel3PGrowth, PPGrowth, PPP_ECLAT, PPPClose, PPPGrowth); ``maxPeriod`` (gPFMinerBit, gPPMiner); ``regularity`` (WFRIMiner); ``maxIAT`` (FPPFPMiner, FPPFPTwoPhase, STEclat)
     - The largest inter-arrival time of a periodic occurrence
   * - Maximum lability
     - ``maxLa``
     - ``maxLA`` (SPPEclat)
     - The maximum lability of a stable periodic-frequent pattern
   * - Minimum utility
     - ``minUtil``
     - none
     - The minimum utility of a high utility pattern
   * - Minimum weighted support
     - ``minWS``
     - ``WS`` (WFRIMiner)
     - The minimum weighted support
   * - Maximum length
     - ``maxLength``
     - ``maxlen`` (MMSBprefixSpan, PrefixSpanPlus, SPADEPlus, spatialPrefixSpan); ``maxlength`` (PositionMining)
     - The largest length of a pattern
   * - Number of patterns
     - ``k``
     - none
     - The number of patterns that a top-k miner finds
   * - Number of fuzzy regions
     - ``numRegions``
     - ``k`` (cuFGPFPMiner, F3PMiner, FCPGrowth, FFIMiner, FFSPMiner, FGPFPMiner, FPFPMiner)
     - The number of fuzzy regions kept per item of a fuzzy miner
   * - Number of Spark workers
     - ``numWorkers``
     - ``numWorker`` (parallelPFPGrowth)
     - The number of Spark executors
   * - Number of threads
     - ``threads``
     - none
     - The number of threads of a multi-threaded miner
   * - Fast reader
     - ``fastIO``
     - ``fastio`` (PGeoBitGrowth)
     - Whether PGeoBitGrowth reads the files with its fast reader

A deprecated name is still accepted, so that existing code keeps working. A call that gives a value by a deprecated
name passes it to the canonical parameter and emits one :class:`DeprecationWarning`, which names both parameters,
whereas a call that gives both names raises :class:`TypeError`:

.. code-block:: pycon

   >>> import warnings
   >>> from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth
   >>> with warnings.catch_warnings(record=True) as caught:
   ...     warnings.simplefilter("always")
   ...     miner = PPPGrowth("temporal.txt", minPS=2, period=3)
   >>> print(caught[0].category.__name__, caught[0].message)
   DeprecationWarning PPPGrowth: the parameter 'period' is deprecated and will be removed in a future version; use 'maxPer' instead.
   >>> PPPGrowth("temporal.txt", minPS=2, period=3, maxPer=3)
   Traceback (most recent call last):
     ...
   TypeError: PPPGrowth got the parameter 'maxPer' and its deprecated name 'period'; give only 'maxPer'

The positions of the parameters are unchanged, so that a call that passes the values by position, such as
``PPPGrowth("temporal.txt", 2, 3)``, is not affected, whereas :func:`inspect.signature` and :func:`help` show only the
canonical names. The functions of :mod:`PAMI.constraints` that take a parameter name, namely
:func:`~PAMI.constraints.check`, :func:`~PAMI.constraints.describe`, :func:`~PAMI.constraints.rule` and
:func:`~PAMI.constraints.durationBase`, also accept a deprecated name: they apply the rule of its canonical name and
say so with a :class:`DeprecationWarning`, and ``check`` returns the arguments under their canonical names.
``PAMI.agent`` and ``PAMI.assistant`` (:doc:`agent`) replace a deprecated name by its canonical name before they check and run an
algorithm, and ``python -m PAMI.agent`` accepts, for example, ``--period 3`` with a note that ``--maxPer`` replaces
it. The *Validity constraints* section of the page of every algorithm whose parameters were renamed ends with the line
*Deprecated parameter names*, which lists them.

Three consequences of the renaming deserve attention.

* The parameter ``k`` is the number of patterns of a top-*k* miner (FAE, kPFPMiner, TopkPFPGrowth, k3PMiner, TSPIN,
  TKSHUIM and TKG), whereas the fuzzy miners FFIMiner, FCPGrowth, FPFPMiner, F3PMiner, FFSPMiner, FGPFPMiner and
  cuFGPFPMiner used it for the number of fuzzy regions kept per item. Since the two meanings differ, the latter
  parameter is now called ``numRegions``, and ``k`` remains a deprecated alias of ``numRegions`` only in these seven
  classes, so that ``k`` always means the number of patterns.
* A renamed threshold is now examined by the constructor, which checks every parameter whose name starts with
  ``min`` or ``max`` (:ref:`parameters-errors`). The constructor of 3P-growth therefore rejects ``maxPer=0``, a
  negative value and a non-number with :class:`~PAMI.InvalidThresholdError`, as the constructor of PFP-growth always
  did, whereas ``period=0`` was accepted before and returned no pattern. The same holds for ``minPS`` (formerly
  ``periodicSupport``), for ``minWS`` (formerly ``WS``) of WFRIMiner and for ``maxPer`` (formerly ``regularity`` or
  ``maxIAT``), also when the value is given by the deprecated name.
* The constructor of cudaAprioriGCT was ``cudaAprioriGCT(filePath, minSup, iFile=None, sep='\t')``, whose third
  argument was never used. It is now ``cudaAprioriGCT(iFile, minSup, *legacy, sep='\t')``: a call that passes three
  or four values by position keeps its former result, since the third value is still ignored, now with a
  :class:`DeprecationWarning`, and the fourth is the separator; the separator should therefore be given by keyword.

The public methods whose names were not in camel case have been renamed in the same way, and each former name remains
a deprecated alias that calls the new method with a :class:`DeprecationWarning`. ``getNumberOfPatterns`` replaces
``get_numberOfPatterns`` of cudaAprioriGCT, cudaAprioriTID and cudaEclatGCT; ``mine`` replaces ``Mine`` of
parallelPFPGrowth (pyspark), which had no ``mine``, and ``Mine`` of cuGPPMiner, cuGPFMiner, gPFMinerBit, cuREFIM
(GPUEFIM), parallelRHUIM (efimParallel) and parallelPFPGrowth (basic) is deprecated likewise; ``printStats`` replaces
``PrintStats`` of UPGrowth; ``getPatternPositions`` and ``getKLengthPatterns`` replace ``getPattern_positions`` and
``get_Klength_patterns`` of PositionMining; and ``coverage``, ``overlapRatio``, ``getFIDBasedFlatTransactions`` and
``cMine`` replace ``Coverage``, ``OverlapRatio``, ``GetFIDBasedFlatTransactions`` and ``Cmine`` of GTCP. The helper
methods that are not part of the interface of a miner, such as ``sort_transaction`` of EFIM, RHUIM and TKSHUIM, have
become private (``_sortTransaction``), again with a deprecated public alias. Two parameter names keep the symbols of
their papers although they are not in camel case, namely ``MIS``, the file of the minimum item supports of CFPGrowth,
CFPGrowthPlus and MSECLAT, and ``X``, the scaling factor of MMSBprefixSpan.

The method ``getParameters()`` of every algorithm returns the parameters of its constructor as a new dict, which maps
each canonical name to the value given by the user, before any conversion, or to the default value. A value given by a
deprecated name is listed under the canonical name, and a data frame is not copied. The variables of an algorithm,
in contrast, are private: a former public attribute, such as ``minSup`` of GSpan or ``Patterns`` of gPPMiner, can still
be read, with a :class:`DeprecationWarning` that names the method to use instead, but it can no longer be assigned.
Only ``timeout`` and ``memoryLimitMB`` remain public attributes, which can be assigned after construction and are then
checked as in the constructor.

.. code-block:: python

   >>> from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
   >>> parameters = PFPGrowth('temporal.txt', minSup=0.5, maxPer=3, timeout=60).getParameters()
   >>> parameters['minSup'], parameters['maxPer'], parameters['timeout'], parameters['memoryLimitMB']
   (0.5, 3, 60, None)

.. _parameters-constraints:

Validity constraints
--------------------

The valid values of every parameter follow from the definitions of the patterns: a minimum support is a count of at
least one or a proportion in (0, 1], a membership lies in [0, 1], and a maximum periodicity is a positive duration. The module
:mod:`PAMI.constraints` records these constraints for every parameter of every algorithm and checks a set of
arguments against them. It is the single source of the constraints, since the *Validity constraints* section of every
algorithm's page, and the page :doc:`../api/constraints` that lists them for all algorithms, are generated from it.

.. important::

   The constructor rejects only a parameter named ``min...`` or ``max...`` that is 0, negative, not a number or a
   ratio above 1, such as ``minAllConf=1.5`` (:class:`PAMI.InvalidThresholdError`, see :ref:`parameters-errors`).
   Every other threshold, such as ``k`` or ``numRegions``, and any other value outside these constraints can make the
   result empty or wrong without an error: the top-*k* periodic-frequent miner TopkPFPGrowth accepts ``k=0`` and
   returns no pattern, FP-growth accepts ``minSup=1.5`` and returns no pattern, and PFP-growth reads ``maxPer=1.5``
   as 1.5 times the largest timestamp of the database, so that it returns a pattern whose periodicity exceeds the one
   intended. Check the values with :func:`PAMI.constraints.check` before calling ``mine()``, as :doc:`agent` does
   before every run:

   .. code-block:: python

      from PAMI import constraints

      constraints.check("FPGrowth", minSup=0.4)      # returns {'minSup': 0.4}
      constraints.check("FPGrowth", minSup=1.5)      # raises InvalidParameterError:
      # FPGrowth: minSup=1.5 is invalid: it must be an int of at least 1 (a count) or a float in (0, 1] (a proportion).

The module defines the following names, which :doc:`../api/agent` documents together with :mod:`PAMI.agent`.

* :class:`~PAMI.constraints.InvalidParameterError`, a subclass of :class:`ValueError`, is raised when an argument
  violates its constraint or when the algorithm has no parameter of the given name. Its attribute ``algorithm`` holds
  the name of the algorithm and its attribute ``problems`` a list with one message per invalid argument, so that all
  problems are reported at once.
* ``Rule`` is a frozen data class that holds the constraint of one parameter, namely its ``kind``, an optional
  ``unit``, the bounds ``low`` and ``high`` with the flags ``lowOpen`` and ``highOpen``, the ``choices`` of a
  parameter of kind ``choice``, a ``note`` and, for a
  duration, the ``base`` of a ``float`` value (``"timestamp"`` or ``"transactions"``). Its method
  ``text()`` states the constraint in words, and ``problem(value)`` returns ``None`` for a valid value and the reason
  otherwise.
* ``RULES`` maps a canonical parameter name (:ref:`parameters-names`) to its rule for every algorithm that has the
  parameter, whereas ``OVERRIDES`` maps a pair (algorithm, parameter) to a rule where an algorithm reads a parameter
  differently from the others; for example, ``minSup`` of PositionMining is a count of start positions and not a
  proportion, ``minSup`` of GTCP is a count of graphs or a proportion, and ``maxPer`` of GPFgrowth is a duration
  whose ``float`` value is a proportion of the number of transactions.
* ``rule(algorithm, parameter)`` returns the rule that applies, and ``Rule("free")`` if none is catalogued; the
  algorithm is given, as in ``check``, by its class, its name or its class path, so that
  ``rule(GPFgrowth, "maxPer").base`` is ``"transactions"``.
* ``durationBase(algorithm, name)`` returns ``"timestamp"`` if the algorithm multiplies a ``float`` value of the
  duration ``name`` by the largest timestamp, ``"transactions"`` if it multiplies it by the number of transactions,
  and ``None`` if the algorithm has no parameter ``name`` or that parameter is not a duration; the algorithm is
  resolved as in ``check``, so that ``durationBase("FPGrowth", "maxPer")`` is ``None``.
* ``constraints(algorithm)`` returns, for every constructor parameter, a dictionary with the keys ``parameter``,
  ``kind`` and ``constraint``; the constraint of the input file also states the invariant of its lines, for example
  that every line of a temporal database starts with an integer timestamp.
* ``check(algorithm, *, mine=None, **arguments)`` checks the arguments and returns them, a deprecated name replaced
  by its canonical name, or raises :class:`~PAMI.constraints.InvalidParameterError`. The algorithm is given by its class, its name
  (``"FPGrowth"``) or its full class path; a name shared by several families, such as cuGPPMiner, must be given as a
  class path, whereas a name shared by several variants of one family resolves to the variant ``basic``.
* ``MINE_ARGUMENTS`` maps the name of an algorithm whose ``mine()`` takes arguments, other than the limits
  ``timeout`` and ``memoryLimitMB`` that every ``mine()`` accepts, to the rules of these arguments. The thresholds of
  the uncertain-graph miner Muse (``minSup``, ``epsilon``, ``delta``, ``mode`` and ``seed``) are such arguments, and
  so is the option ``memorySaver`` of Apriori, Aprioribitset, ECLAT and ECLATbitset. Since the constructor does not
  take them, ``check`` examines them only when they are passed as ``mine={...}``, as in
  ``check("Muse", mine={"minSup": 0.5})``, and ``mineArguments(algorithm)`` lists them in the form of
  ``constraints(algorithm)``. Given ``mine=``, ``check`` also reports a required argument of ``mine()`` that the dict
  lacks, so that ``check("Muse", mine={})`` raises, whereas without ``mine=`` it does not examine the arguments of
  ``mine()`` and ``check("Muse")`` returns ``{}``.
* ``describe(algorithm, parameters=None)`` returns the constraints as a bullet list, ``deprecatedNames(algorithm)``
  the sentence that lists the deprecated parameter names of an algorithm, and ``docstringSection(algorithm)`` the
  *Validity constraints* section of a docstring.

Every rule has one of the following kinds.

.. list-table:: Kinds of rules (``Rule.kind``)
   :header-rows: 1
   :widths: 28 72

   * - Kind
     - Valid values
   * - ``countOrFraction``
     - an ``int`` of at least 1 (a count) or a ``float`` in (0, 1] (a proportion); a ``str`` is read as a number
   * - ``duration``
     - an ``int`` of at least 1, in the unit of the timestamps, or a ``float`` in (0, 1], a proportion of the largest
       timestamp or of the number of transactions, as ``Rule.base`` states
   * - ``proportion``, ``range``
     - a number in the interval given by ``low``, ``high``, ``lowOpen`` and ``highOpen``
   * - ``positiveInt``, ``nonNegativeInt``
     - an ``int`` of at least 1, respectively of at least 0; a ``float`` is rejected even when it is whole, since the
       top-*k* miners read ``k=3.0`` as a proportion of the database
   * - ``optionalPositiveInt``, ``optionalNonNegativeInt``
     - ``None`` or an ``int`` of at least 1, respectively of at least 0
   * - ``positiveIntOrInf``
     - an ``int`` of at least 1, or ``inf`` (no limit)
   * - ``localFile``, ``fileOrUrl``
     - the name of an existing file (``iFile`` of GSpan, TKG and Muse), respectively of a file or a URL (PositionMining);
       a data frame is not accepted
   * - ``positive``
     - a number greater than 0
   * - ``limit``
     - ``None`` (no limit) or a number greater than 0
   * - ``file``
     - the name of an existing file, given as a ``str`` or an :class:`os.PathLike`, a URL (a string containing
       ``://``), or a :class:`pandas.DataFrame`
   * - ``separator``
     - a non-empty ``str``
   * - ``flag``
     - ``True`` or ``False``, or the numbers 0 and 1
   * - ``optionalFlag``
     - ``True``, ``False`` or ``None``, where ``None`` takes the default of the class; the numbers 0 and 1 are also
       accepted
   * - ``free``
     - not checked; the valid values are given under *Parameters* on the page of the algorithm

The main parameters have the following valid ranges, which :doc:`../api/constraints` gives for every parameter of
every algorithm.

.. list-table:: Valid ranges of the main parameters (``PAMI.constraints.RULES``)
   :header-rows: 1
   :widths: 45 55

   * - Parameters
     - Valid values
   * - ``iFile``, ``nFile``, ``wFile``, ``MIS``
     - an existing file, a URL or a :class:`pandas.DataFrame`; GSpan, TKG and Muse accept only a file, and
       PositionMining a file or a URL
   * - ``sep``, ``sepSeq``
     - a non-empty ``str`` that does not occur inside an item
   * - ``minSup``, ``minPS``, ``itemSup``, ``expSup``, ``expWSup``, ``minRF``, ``minCS``, and ``minWS`` of WFRIMiner
     - an ``int`` of at least 1 (a count) or a ``float`` in (0, 1] (a proportion); for TUFP, ``minSup`` is the number
       of patterns, an ``int`` of at least 1
   * - ``maxPer``, ``maxSoPer``, ``minDur``, ``maxLa``
     - an ``int`` of at least 1 (in the unit of the timestamps) or a ``float`` in (0, 1], a proportion of
       :math:`ts_{max}` or, for the algorithms listed in ``OVERRIDES``, of :math:`|TDB|`; these include GPFgrowth,
       the local periodic pattern miner LPP-Growth (LPPGrowth), the recurring pattern miner RP-growth (RPGrowth) and
       the stable periodic-frequent pattern miner SPP-growth (SPPGrowth). ``maxPer`` of FPPFPMiner and
       FPPFPTwoPhase is any number greater than 0, in the unit of the timestamps
   * - ``minAllConf``, ``minRS``, ``minPR``, ``maxOR``, ``relativePS``, ``minConf``, ``minGTC``, ``minGTPC``,
       ``ratio`` (efimParallel, GPUEFIM); ``minRF`` and ``minCS`` of FuzzyCMine
     - a number in (0, 1]
   * - ``minUtil``, ``minWeight``, ``minWS`` (SWFPGrowth), ``X``, ``minLift``
     - a number greater than 0
   * - ``minUR``
     - a number in (0, 100] (a percentage)
   * - ``minLev``
     - a number in [-0.25, 0.25]
   * - ``minRec``
     - a number of at least 1 (periodic intervals; not a proportion)
   * - ``maxPerAllConf``
     - a number of at least 1
   * - ``k``, ``minLength``, ``maxLength`` of PositionMining, ``numWorkers``, ``batchSize``, and ``windowSize`` and
       ``paneSize`` (HUPMS, SHUGrowth)
     - an integer of at least 1
   * - ``maxLength`` and ``maxGap`` (PrefixSpanPlus, SPADEPlus, MMSBprefixSpan, spatialPrefixSpan)
     - an integer of at least 1, or ``inf``, the default (no limit)
   * - ``numRegions`` of the fuzzy miners FFIMiner, FCPGrowth, FPFPMiner, F3PMiner, FFSPMiner, FGPFPMiner and
       cuFGPFPMiner
     - an integer of at least 0, the number of fuzzy regions kept per item, where 0 keeps every region (and, for
       cuFGPFPMiner, also ``None``, which is its default)
   * - ``maxNumberOfEdges`` (GSpan, TKG)
     - an integer of at least 1, the largest number of edges of a reported subgraph, or ``inf``, the default (no
       limit)
   * - ``minSup`` of PositionMining (contiguous frequent patterns)
     - an integer of at least 1 (start positions; no proportion is accepted)
   * - ``minSup`` of GTCP
     - an ``int`` of at least 1 (a count of graphs) or a ``float`` in (0, 1] (a proportion)
   * - ``faultTolerance``
     - an integer of at least 0
   * - ``threads``, ``dbLen``, ``numGroups``
     - ``None`` or an integer of at least 1
   * - ``timeout``, ``memoryLimitMB``
     - ``None`` or a number greater than 0 (seconds, mebibytes)
   * - ``verbose``, ``fastIO``, ``outputSingleVertices``, ``outputGraphIds``
     - ``True`` or ``False``
   * - ``keepCandidates``
     - ``True``, ``False`` or ``None`` (the class default)
   * - ``outFile`` (HUPMS, SHUGrowth), ``dbFile``, ``termOrder`` and the tuning options of the Spark miners
     - not checked (kind ``free``)

**Definition 7 (Validity constraint).** The validity constraint of a parameter :math:`p` of an algorithm
:math:`A` is the set :math:`V(A, p)` of the values that the rule ``PAMI.constraints.rule(A, p)`` admits, that is, of
the values for which the definition of the patterns of :math:`A` is meaningful, such as the counts of at least 1 and
the proportions in (0, 1] for a minimum support. A set of arguments of :math:`A` is valid if every argument
:math:`v` of a parameter :math:`p` satisfies :math:`v \in V(A, p)`, which :func:`PAMI.constraints.check` verifies
for each argument independently.

**Example 7.** For the running example, ``check("FPGrowth", iFile="sample.txt", minSup=4)`` and
``check("FPGrowth", minSup="0.4")`` return their arguments, whereas each of the other calls below raises
:class:`~PAMI.constraints.InvalidParameterError`, whose message the function ``show`` prints.

.. code-block:: pycon

   >>> from PAMI.constraints import check, InvalidParameterError
   >>> def show(algorithm, **arguments):
   ...     try:
   ...         return check(algorithm, **arguments)
   ...     except InvalidParameterError as error:
   ...         print(error)
   >>> show("FPGrowth", minSup="0.4")
   {'minSup': '0.4'}
   >>> show("FPGrowth", minSup=0)
   FPGrowth: minSup=0 is invalid: it must be an int of at least 1 (a count) or a float in (0, 1] (a proportion).
   >>> show("FPGrowth", minSup=1.5)
   FPGrowth: minSup=1.5 is invalid: it must be an int of at least 1 (a count) or a float in (0, 1] (a proportion).
   >>> show("FPGrowth", minSup="abc")
   FPGrowth: minSup='abc' is invalid: it must be an int or a number with a decimal point.
   >>> show("FPGrowth", minSup=None)
   FPGrowth: minSup=None is invalid: it is not a number.
   >>> show("FPGrowth", minSup="1e-1")
   FPGrowth: minSup='1e-1' is invalid: it must be an int or a number with a decimal point.
   >>> show("FPGrowth", iFile="nofile.txt", minSup=4)
   FPGrowth: iFile='nofile.txt' is invalid: the file 'nofile.txt' does not exist.
   >>> show("FPGrowth", minsup=4)
   FPGrowth: it has no parameter 'minsup' (its parameters are iFile, minSup, sep, verbose, timeout, memoryLimitMB, keepCandidates).
   >>> show("PFPGrowth", maxPer=1.5)
   PFPGrowth: maxPer=1.5 is invalid: it must be an int of at least 1 (a duration in the unit of the timestamps) or a float in (0, 1] (a proportion of the largest timestamp).

The function :func:`~PAMI.constraints.check` verifies the range of each value independently of the others and of the
data. It does not verify (i) relations that depend on the database, for example that a ``minSup`` given as a count
does not exceed :math:`|TDB|`, since the database is not read; (ii) the format of the lines of the input file beyond
its existence; and (iii) the parameters of kind ``free``, such as the tuning options of the Spark miners. A value
that passes the check can therefore still return no pattern, as ``minSup=100`` does on the running example.

Every rule is at least as strict as the check of the constructor described in :ref:`parameters-errors`, so that a
value that passes :func:`~PAMI.constraints.check` is not rejected by the constructor, with one exception: the
parameters of kind ``free`` are not examined by :func:`~PAMI.constraints.check`, whereas the constructor rejects a
value of 0 or less for those among them whose names start with ``min`` or ``max``, namely the Spark tuning options
``maxRetries``, ``maxSubSplits``, ``maxUnitNodes`` and ``maxRefinements`` of ADFPGrowth, parallelECLAT and
parallelFPGrowth and ``maxPairItems`` of ADFPGrowth.

.. _parameters-errors:

Errors raised on invalid input
------------------------------

Since the constraints are checked only when :func:`~PAMI.constraints.check` is called, a user who calls the
constructor directly relies on the checks of the algorithm class. The constructor wrapper of ``MiningTimeoutMixin``
(:ref:`miners-anatomy`) calls ``PAMI._thresholds.checkingThresholds``, which examines every parameter whose name
starts with ``min`` or ``max`` before any data is read, and raises :class:`~PAMI.InvalidThresholdError`, a subclass of
:class:`~PAMI.constraints.InvalidParameterError` and therefore of :class:`ValueError`, when the value is

#. not a number, including a ``bool`` and a NaN; a string is read as a :class:`float` if it contains a decimal point
   and with :class:`int` otherwise, as the algorithms read it, so that ``"1e-1"`` is rejected;
#. 0 or negative, in which case the message ends with advice that follows the rule of the parameter, so that a
   proportion such as ``minRF`` of FuzzyCMine is advised to lie in (0, 1], whereas a support such as ``minSup`` of
   FP-growth is advised to be a count of at least 1 or a proportion; or
#. for a ratio (``minAllConf``, ``minPR``, ``minConf``, ``minRS``, ``maxOR``, ``minGTC``, ``minGTPC``), outside the
   range (0, 1].

The wrapper does not examine a threshold whose name does not start with ``min`` or ``max``, such as ``k`` or
``numRegions``, so that the top-*k* periodic-frequent miner TopkPFPGrowth accepts ``k=0`` and returns no pattern;
only :func:`~PAMI.constraints.check` rejects such a value. Since the maximum periodicity of 3P-growth and of the
other partial periodic miners is now called ``maxPer`` (formerly ``period``), and their minimum periodic support
``minPS`` (formerly ``periodicSupport``), the wrapper examines both, so that ``PPPGrowth("temporal.txt", 2, 0)``
raises ``InvalidThresholdError: PPPGrowth: maxPer must be greater than 0, but 0 was given.`` followed by its advice,
whereas it returned no pattern before (:ref:`parameters-names`). Conversely, a percentage string such as ``"40%"`` passes the wrapper, which reads it as 0.4,
although :func:`~PAMI.constraints.check` rejects it and most algorithms then fail in ``mine()``; FP-growth, for
example, raises ``ValueError: invalid literal for int() with base 10: '40%'``.

The wrapper makes two exceptions to its rule. The minimum leverage ``minLev`` may be 0 or negative, since a leverage
lies in [-0.25, 0.25] and 0 means independence, and ``None`` is accepted for a threshold that has a default value, so
that an algorithm may leave such a threshold optional, whereas ``None`` for a required threshold raises
``InvalidThresholdError: FPGrowth: minSup is required, but None was given.``

The wrapper, finally, does not compare a value with the size of the database, which it has not read, and it
therefore accepts a support given as a proportion above 1. The table below lists what FP-growth and PFP-growth do
for each kind of invalid input; every
entry was measured on the running example with the library of this version, and the messages are quoted as Python
prints them.

.. list-table:: Behaviour of FP-growth (FPG) and PFP-growth (PFP) on invalid input, and of ``constraints.check``
   :header-rows: 1
   :widths: 22 56 22

   * - Input
     - What the algorithm class does
     - ``constraints.check``
   * - ``minSup=0``, ``-1`` or ``-0.2`` (FPG and PFP); ``maxPer=0`` or ``-1`` (PFP)
     - the constructor raises ``InvalidThresholdError: FPGrowth: minSup must be greater than 0, but 0 was given. Use
       a value of at least 1, or, where FPGrowth reads minSup as a proportion, a decimal number
       between 0 and 1.``
     - rejected
   * - ``minSup="abc"``, ``True`` or ``nan``
     - the constructor raises ``InvalidThresholdError: FPGrowth: minSup must be an int or a number with a decimal
       point, but 'abc' was given.``, and ``minSup must be a number, but True was given.`` for ``True``, and
       likewise for ``nan``
     - rejected
   * - ``minSup=1.5`` (a float above 1)
     - accepted silently; the internal value is :math:`1.5 \times |TDB|`, so that no pattern is returned
     - rejected
   * - ``maxPer=1.5`` (PFP)
     - accepted silently and read as :math:`1.5 \times ts_{max} = 15` timestamps, so that seven patterns are returned
       instead of six, including :math:`\{e\}` with periodicity 4
     - rejected
   * - ``minSup=100`` (a count above :math:`|TDB|`)
     - accepted silently, 0 patterns
     - accepted
   * - ``minSup="1e-1"``
     - the constructor raises ``InvalidThresholdError: FPGrowth: minSup must be an int or a number with a decimal
       point, but '1e-1' was given.``
     - rejected
   * - ``minSup=None`` (FPG and PFP); ``maxPer=None`` (PFP)
     - the constructor raises ``InvalidThresholdError: FPGrowth: minSup is required, but None was given.``
       (``PFPGrowth: maxPer is required, but None was given.``)
     - rejected
   * - a missing input file
     - ``mine()`` of FPG and of PFP raises ``FileNotFoundError: File Not Found: nofile.txt``; the 102 algorithm
       modules that printed ``File Not Found`` and called ``quit()``, which raised :class:`SystemExit` and ended the
       script or notebook of the user, now raise :class:`FileNotFoundError` likewise
     - rejected
   * - a DataFrame that lacks a column that the miner reads (:ref:`databases-columns`), here the PFP database
       with the column ``Transactions`` named ``Items``
     - ``mine()`` of PFP raises ``ValueError: PFPGrowth: the DataFrame has no column 'Transactions'; it has ['TS',
       'Items']; a temporal database needs the columns 'TS' (or 'Timestamp' or 'Timestamps', in any case) and
       'Transactions'``, whereas about 45 miners of the previous release returned no pattern. Every miner raises such
       an error when a column that it looks up by name is missing and the DataFrame fits none of the other layouts
       that the miner reads. The first of these layouts is a DataFrame of a single column whatever its name, which
       FPG reads as the items and PFP as whole lines or lists, so that FPG finds the same patterns as from
       ``Transactions``. The second is a DataFrame of one item in every cell, which FPG and PFP accept unless a cell
       holds a list, a tuple or an array, whereas PFP also rejects a DataFrame of several columns that has
       ``Transactions`` but no timestamp column. Since PFP reads the first value of every line of these two layouts
       as its timestamp, a single column ``Transactions`` of lines without timestamps makes it raise a ``ValueError``
       that asks for a timestamp at the start of every line or for a column ``TS``. In the third, efimParallel,
       GPUEFIM, cuREFIM, HDSHUIM, SHUIM, TKSHUIM, FPPFPMiner and FPPFPTwoPhase read a column that they do not find
       by name by its position, provided that the DataFrame has as many columns as the miner reads (three, four for
       SHUIM, and three or four for HDSHUIM and TKSHUIM) and that the column at that position matches none of the
       names (:ref:`databases-columns`)
     - accepted
   * - a wrong number of constructor arguments
     - Python raises :class:`TypeError`, for example ``FrequentPatternMiner.__init__() missing 1 required positional
       argument: 'minSup'``, ``FrequentPatternMiner.__init__() takes from 3 to 4 positional arguments but 5 were
       given`` or, for PFP, ``PFPGrowth.__init__() missing 1 required positional argument:
       'maxPer'``; a misspelt keyword gives ``... got an unexpected keyword argument 'minsup'``
     - reports a misspelt name; a missing argument is not checked
   * - ``timeout=-1`` or ``memoryLimitMB=0``
     - the constructor raises ``ValueError: timeout must be positive and finite, or None to disable`` (likewise for
       ``memoryLimitMB``); ``timeout='10'`` raises ``TypeError: timeout must be a number of seconds or None``
     - rejected
   * - a wrong number of terminal arguments
     - the usage message of the module and exit status 1 (see :doc:`terminal`)
     - not applicable

Other families implement their own conversions and checks, which differ in detail; their behaviour can be measured
with the program ``tools/docs/probe_errors.py`` of the repository, which runs the smallest benchmark case of every
registered algorithm with each threshold replaced by an invalid value.

A valid threshold can still make a run expensive, since a low support on a dense database yields a number of patterns
that grows exponentially with the length of the transactions, and the limits ``timeout`` and ``memoryLimitMB`` bound
such a run. On a synthetic database of 60 transactions with 25 of 40 items each, FP-growth with ``minSup=1`` raised

.. code-block:: text

   TimeoutError: FPGrowth exceeded its 5-second timeout              # timeout=5
   MemoryError: FPGrowth exceeded its 200 MiB RSS limit              # timeout=None, memoryLimitMB=200

Since the default ``timeout`` is 2700 seconds, an unbounded run may occupy the processor for 45 minutes before it is
stopped, and it is therefore advisable to pass a smaller limit when the size of the result is not known in advance.
The next page, :doc:`terminal`, shows how the same checks and limits apply to the command-line interfaces.
