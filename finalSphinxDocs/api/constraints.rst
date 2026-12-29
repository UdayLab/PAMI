Validity constraints of all algorithms
======================================

.. important::

   The constructor rejects only a parameter named ``min...`` or ``max...`` that is 0, negative, not a number
   or a ratio above 1 (``PAMI.InvalidThresholdError``). Every other threshold, such as ``k`` or ``numRegions``,
   and any other value outside these constraints can make the result empty or wrong without an error;
   ``minSup=1.5``, for example, makes the result of FPGrowth empty. Check the values with
   ``PAMI.constraints.check`` before calling ``mine()``, as PAMI.agent and PAMI.assistant do before every run:

   .. code-block:: python

      from PAMI import constraints
      constraints.check("FPGrowth", minSup=0.2)      # returns {'minSup': 0.2}
      constraints.check("FPGrowth", minSup=1.5)      # raises PAMI.constraints.InvalidParameterError:
      # FPGrowth: minSup=1.5 is invalid: it must be an int of at least 1 (a count) or a float in (0, 1] ...

The rules are those of ``PAMI/constraints.py``; the same text is the *Validity constraints* section of the page of
each algorithm. A support threshold (``minSup``, ``minPS``, ...) is read as a count when it is an int and as a
proportion of the database when it is a float; a duration (``maxPer``, ``maxLa``, ...) is in the unit of the
timestamps when it is an int, whereas a float is a proportion of the largest timestamp for some algorithms,
such as PFPGrowth, and of the number of transactions for others, such as GPFgrowth, as the constraint of each
duration below states and ``PAMI.constraints.durationBase`` returns. The parameters have the canonical names
of the user guide (``iFile``, ``minSup``, ``maxPer``, ...); the deprecated names that an algorithm still
accepts are listed after its constraints.

The lists below omit the following parameters, which most algorithms share: every algorithm accepts
``keepCandidates`` (True, False or None, where None takes the default of the class); every algorithm except
GFPBitDFSPlus, GFPCBitDFSPlus, GFPTidDFSPlus, PGeoBitGrowth1, parallelECLAT and parallelFPGrowth accepts ``timeout``
and ``memoryLimitMB`` (None or a number greater than 0); every algorithm except GSpan, GTCP, Muse, PositionMining
and TKG accepts ``sep`` (a non-empty str that does not occur inside an item); and the algorithms whose Parameters
section lists it accept the flag ``verbose``. An argument marked *(mine(), required)* or *(mine(), default <value>)*
is an argument of ``mine()`` rather than of the constructor, which ``mine()`` needs or which takes that default when
it is omitted, and ``PAMI.constraints.check`` examines it when it is passed as ``mine={...}``, reporting a required
argument that the dict lacks; without ``mine=``, ``check`` leaves the arguments of ``mine()`` unchecked.

Frequent patterns
-----------------

Apriori (basic)
~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.basic.Apriori.Apriori`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``memorySaver`` *(mine(), default True)*: True or False; kept for compatibility; it has no effect.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``) and ``seperator`` of save() (use ``sep``). They
are still accepted, with a DeprecationWarning, and will be removed in a future version.

Aprioribitset (basic)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.basic.Aprioribitset.Aprioribitset`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``memorySaver`` *(mine(), default True)*: True or False; True keeps fewer intermediate vectors or tid-sets; both settings give the same patterns.

Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

ECLAT (basic)
~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.basic.ECLAT.ECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``memorySaver`` *(mine(), default True)*: True or False; True keeps fewer intermediate vectors or tid-sets; both settings give the same patterns.

Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

ECLATDiffset (basic)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.basic.ECLATDiffset.ECLATDiffset`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

ECLATbitset (basic)
~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.basic.ECLATbitset.ECLATbitset`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``memorySaver`` *(mine(), default True)*: True or False; True keeps fewer intermediate vectors or tid-sets; both settings give the same patterns.

Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

FPGrowth (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.basic.FPGrowth.FPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

BinaryApriori (binary)
~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.binary.BinaryApriori.BinaryApriori`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

BinaryECLAT (binary)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.binary.BinaryECLAT.BinaryECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

BinaryFPGrowth (binary)
~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.binary.BinaryFPGrowth.BinaryFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``seperator`` of save() (use ``sep``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

CHARM (closed)
~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.closed.CHARM.CHARM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

cuApriori (cuda)
~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.cuda.cuApriori.cuApriori`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

cuAprioriBit (cuda)
~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.cuda.cuAprioriBit.cuAprioriBit`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

cuEclat (cuda)
~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.cuda.cuEclat.cuEclat`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

cuEclatBit (cuda)
~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.cuda.cuEclatBit.cuEclatBit`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

cudaAprioriGCT (cuda)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.cuda.cudaAprioriGCT.cudaAprioriGCT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``filePath`` (use ``iFile``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

cudaAprioriTID (cuda)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.cuda.cudaAprioriTID.cudaAprioriTID`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

cudaEclatGCT (cuda)
~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.cuda.cudaEclatGCT.cudaEclatGCT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``filePath`` (use ``iFile``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

GenMax (maximal)
~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.maximal.GenMax.GenMax`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

MaxFPGrowth (maximal)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.maximal.MaxFPGrowth.MaxFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

MaxMiner (maximal)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.maximal.MaxMiner.MaxMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

ADFPGrowth (pyspark)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.pyspark.ADFPGrowth.ADFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``numWorkers``: an int of at least 1 (workers).
- ``distribution``: see Parameters.
- ``numGroups``: None or an int of at least 1 (item groups; None means numWorkers).
- ``heavyFactor``: see Parameters.
- ``maxSubSplits``: see Parameters.
- ``costSampleFraction``: see Parameters.
- ``scheduling``: see Parameters.
- ``numPartitions``: see Parameters.
- ``seed``: see Parameters.
- ``aggregatePrefixes``: see Parameters.
- ``costFeedback``: see Parameters.
- ``pilotFraction``: see Parameters.
- ``pilotBudget``: see Parameters.
- ``graphSample``: see Parameters.
- ``graphBalance``: see Parameters.
- ``outputDir``: see Parameters.
- ``unitVolumeBudget``: see Parameters.
- ``maxUnitNodes``: see Parameters.
- ``maxRetries``: see Parameters.
- ``maxRefinements``: see Parameters.
- ``costModel``: see Parameters.
- ``outputWeight``: see Parameters.
- ``pairPruning``: see Parameters.
- ``fpArray``: see Parameters.
- ``pairBuckets``: see Parameters.
- ``maxPairItems``: see Parameters.
- ``arrayFactor``: see Parameters.
- ``arrayMinWork``: see Parameters.
- ``arrayMaxItems``: see Parameters.
- ``arrayProbe``: see Parameters.
- ``arrayKeepLimit``: see Parameters.
- ``pairPruneGain``: see Parameters.
- ``sqlItemScan``: see Parameters.
- ``arrowScans``: see Parameters.
- ``arrowShuffle``: see Parameters.
- ``adaptiveExecution``: see Parameters.
- ``arrowBatchSize``: see Parameters.
- ``arrowBatchCells``: see Parameters.
- ``dynamicAllocation``: see Parameters.
- ``retryResources``: see Parameters.
- ``escalation``: see Parameters.
- ``recordPath``: see Parameters.
- ``bytesPerItem``: see Parameters.
- ``arrowVolumeFactor``: see Parameters.
- ``splitIdle``: see Parameters.
- ``splitPatience``: see Parameters.
- ``splitMinSeconds``: see Parameters.
- ``splitInterval``: see Parameters.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

parallelApriori (pyspark)
~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.pyspark.parallelApriori.parallelApriori`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``numWorkers``: an int of at least 1 (workers).

parallelECLAT (pyspark)
~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.pyspark.parallelECLAT.parallelECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``numWorkers``: an int of at least 1 (workers).
- ``distribution``: see Parameters.
- ``numGroups``: None or an int of at least 1 (item groups; None means numWorkers).
- ``heavyFactor``: see Parameters.
- ``maxSubSplits``: see Parameters.
- ``costSampleFraction``: see Parameters.
- ``scheduling``: see Parameters.
- ``numPartitions``: see Parameters.
- ``seed``: see Parameters.
- ``aggregatePrefixes``: see Parameters.
- ``costFeedback``: see Parameters.
- ``pilotFraction``: see Parameters.
- ``pilotBudget``: see Parameters.
- ``graphSample``: see Parameters.
- ``graphBalance``: see Parameters.
- ``outputDir``: see Parameters.
- ``unitVolumeBudget``: see Parameters.
- ``maxUnitNodes``: see Parameters.
- ``maxRetries``: see Parameters.
- ``maxRefinements``: see Parameters.
- ``stopContext``: see Parameters.
- ``sparkConf``: see Parameters.

parallelFPGrowth (pyspark)
~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.frequentPattern.pyspark.parallelFPGrowth.parallelFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``numWorkers``: an int of at least 1 (workers).
- ``distribution``: see Parameters.
- ``numGroups``: None or an int of at least 1 (item groups; None means numWorkers).
- ``heavyFactor``: see Parameters.
- ``maxSubSplits``: see Parameters.
- ``costSampleFraction``: see Parameters.
- ``scheduling``: see Parameters.
- ``numPartitions``: see Parameters.
- ``seed``: see Parameters.
- ``aggregatePrefixes``: see Parameters.
- ``costFeedback``: see Parameters.
- ``pilotFraction``: see Parameters.
- ``pilotBudget``: see Parameters.
- ``graphSample``: see Parameters.
- ``graphBalance``: see Parameters.
- ``outputDir``: see Parameters.
- ``unitVolumeBudget``: see Parameters.
- ``maxUnitNodes``: see Parameters.
- ``maxRetries``: see Parameters.
- ``maxRefinements``: see Parameters.
- ``stopContext``: see Parameters.
- ``sparkConf``: see Parameters.

FAE (topk)
~~~~~~~~~~

:class:`PAMI.frequentPattern.topk.FAE.FAE`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``k``: an int of at least 1 (the number of patterns to find).

Correlated patterns
-------------------

CoMine (basic)
~~~~~~~~~~~~~~

:class:`PAMI.correlatedPattern.basic.CoMine.CoMine`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minAllConf``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

CoMinePlus (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.correlatedPattern.basic.CoMinePlus.CoMinePlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minAllConf``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

CorrelatedECLAT (basic)
~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.correlatedPattern.basic.CorrelatedECLAT.CorrelatedECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minAllConf``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Fault-tolerant frequent patterns
--------------------------------

FTApriori (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.faultTolerantFrequentPattern.basic.FTApriori.FTApriori`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``itemSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minLength``: an int of at least 1 (items).
- ``faultTolerance``: an int of at least 0 (items that a transaction may miss).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

FTECLAT (basic)
~~~~~~~~~~~~~~~

:class:`PAMI.faultTolerantFrequentPattern.basic.FTECLAT.FTECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``itemSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minLength``: an int of at least 1 (items).
- ``faultTolerance``: an int of at least 0 (items that a transaction may miss).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

FTFPGrowth (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.faultTolerantFrequentPattern.basic.FTFPGrowth.FTFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``itemSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minLength``: an int of at least 1 (items).
- ``faultTolerance``: an int of at least 0 (items that a transaction may miss).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Frequent patterns with multiple minimum supports
------------------------------------------------

CFPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth.CFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``MIS``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

CFPGrowthPlus (basic)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowthPlus.CFPGrowthPlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``MIS``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

MSECLAT (basic)
~~~~~~~~~~~~~~~

:class:`PAMI.multipleMinimumSupportBasedFrequentPattern.basic.MSECLAT.MSECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``MIS``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Relative frequent patterns
--------------------------

RSFPGrowth (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.relativeFrequentPattern.basic.RSFPGrowth.RSFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minRS``: a number in (0, 1].

Coverage patterns
-----------------

CMine (basic)
~~~~~~~~~~~~~

:class:`PAMI.coveragePattern.basic.CMine.CMine`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minRF``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minCS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxOR``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

CPPG (basic)
~~~~~~~~~~~~

:class:`PAMI.coveragePattern.basic.CPPG.CPPG`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minRF``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minCS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxOR``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

FuzzyCMine (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.coveragePattern.basic.FuzzyCMine.FuzzyCMine`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minRF``: a number in (0, 1]; the sum of the memberships of an item is compared with minRF times the transactions.
- ``minCS``: a number in (0, 1].
- ``maxOR``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

cuCMine (cuda)
~~~~~~~~~~~~~~

:class:`PAMI.coveragePattern.cuda.cuCMine.cuCMine`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minRF``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minCS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxOR``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Weighted frequent patterns
--------------------------

WFIM (basic)
~~~~~~~~~~~~

:class:`PAMI.weightedFrequentPattern.basic.WFIM.WFIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``wFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minWeight``: a number greater than 0.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Periodic-frequent patterns
--------------------------

PFECLAT (basic)
~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.basic.PFECLAT.PFECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

PFPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.basic.PFPGrowth.PFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

PFPGrowthPlus (basic)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.basic.PFPGrowthPlus.PFPGrowthPlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

PFPMC (basic)
~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.basic.PFPMC.PFPMC`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

PSGrowth (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.basic.PSGrowth.PSGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

parallelPFPGrowth (basic)
~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.basic.parallelPFPGrowth.parallelPFPGrowth`

- ``iFile``: the name of an existing file (a str or os.PathLike) or a URL, in the format described under Parameters; a pandas DataFrame is not accepted; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.
- ``numWorkers``: an int of at least 1 (workers).

CPFPMiner (closed)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.closed.CPFPMiner.CPFPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

cuGPFMiner (cuda)
~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.cuda.cuGPFMiner.cuGPFMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

gPFMinerBit (cuda)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.cuda.gPFMinerBit.gPFMinerBit`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``filePath`` (use ``iFile``) and ``maxPeriod`` (use ``maxPer``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

MaxPFGrowth (maximal)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.maximal.MaxPFGrowth.MaxPFGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

parallelPFPGrowth (pyspark)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.pyspark.parallelPFPGrowth.parallelPFPGrowth`

- ``iFile``: the name of an existing file (a str or os.PathLike) or a URL, in the format described under Parameters; a pandas DataFrame is not accepted; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.
- ``numWorkers``: an int of at least 1 (workers).

Deprecated parameter names: ``numWorker`` (use ``numWorkers``). They are still accepted, with a DeprecationWarning,
and will be removed in a future version.

TopkPFPGrowth (topk)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.topk.TopkPFP.TopkPFP.TopkPFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``k``: an int of at least 1 (the number of patterns to find).
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

kPFPMiner (topk)
~~~~~~~~~~~~~~~~

:class:`PAMI.periodicFrequentPattern.topk.kPFPMiner.kPFPMiner.kPFPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``k``: an int of at least 1 (the number of patterns to find).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Partial periodic patterns
-------------------------

GThreePGrowth (basic)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.basic.GThreePGrowth.GThreePGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.
- ``relativePS``: a number in (0, 1].

Deprecated parameter names: ``period`` (use ``maxPer``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

PPPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.basic.PPPGrowth.PPPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``period`` (use ``maxPer``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

PPP_ECLAT (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.basic.PPP_ECLAT.PPP_ECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``period`` (use ``maxPer``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

PPPClose (closed)
~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.closed.PPPClose.PPPClose`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``periodicSupport`` (use ``minPS``), ``period`` (use ``maxPer``) and ``oFile`` of save()
(use ``outFile``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

cpucuGPPMiner (cuda)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.cuda.cpucuGPPMiner.cpucuGPPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``periodicSupport`` (use ``minPS``), ``period`` (use ``maxPer``) and ``oFile`` of save()
(use ``outFile``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

cuGPPMiner (cuda)
~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.cuda.cuGPPMiner.cuGPPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``periodicSupport`` (use ``minPS``), ``period`` (use ``maxPer``) and ``oFile`` of save()
(use ``outFile``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

gPPMiner (cuda)
~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.cuda.gPPMiner.gPPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``filePath`` (use ``iFile``), ``periodicSupport`` (use ``minPS``) and ``maxPeriod`` (use
``maxPer``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

gdscuGPPMiner (cuda)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.cuda.gdscuGPPMiner.gdscuGPPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``periodicSupport`` (use ``minPS``), ``period`` (use ``maxPer``) and ``oFile`` of save()
(use ``outFile``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

Max3PGrowth (maximal)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.maximal.Max3PGrowth.Max3PGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``periodicSupport`` (use ``minPS``), ``period`` (use ``maxPer``) and ``oFile`` of save()
(use ``outFile``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

parallel3PGrowth (pyspark)
~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.pyspark.parallel3PGrowth.parallel3PGrowth`

- ``iFile``: the name of an existing file (a str or os.PathLike) or a URL, in the format described under Parameters; a pandas DataFrame is not accepted; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.
- ``numWorkers``: an int of at least 1 (workers).

Deprecated parameter names: ``period`` (use ``maxPer``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

k3PMiner (topk)
~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPattern.topk.k3PMiner.k3PMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``k``: an int of at least 1 (the number of patterns to find).
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``period`` (use ``maxPer``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

Partial periodic-frequent patterns
----------------------------------

GPFgrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicFrequentPattern.basic.GPFgrowth.GPFgrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``minPR``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GPPF_DFS (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicFrequentPattern.basic.GPPF_DFS.GPPF_DFS`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``minPR``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

PPF_DFS (basic)
~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicFrequentPattern.basic.PPF_DFS.PPF_DFS`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``minPR``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

cuGPPMiner (cuda)
~~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner.cuGPPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``minPR``: a number in (0, 1].

Local periodic patterns
-----------------------

LPPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.localPeriodicPattern.basic.LPPGrowth.LPPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``maxSoPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``minDur``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

LPPMBreadth (basic)
~~~~~~~~~~~~~~~~~~~

:class:`PAMI.localPeriodicPattern.basic.LPPMBreadth.LPPMBreadth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``maxSoPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``minDur``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

LPPMDepth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.localPeriodicPattern.basic.LPPMDepth.LPPMDepth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``maxSoPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``minDur``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Recurring patterns
------------------

RPGrowth (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.recurringPattern.basic.RPGrowth.RPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minRec``: a number in [1, inf) (periodic-intervals; it is not a proportion).

Stable periodic-frequent patterns
---------------------------------

SPPEclat (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.stablePeriodicFrequentPattern.basic.SPPEclat.SPPEclat`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``maxLa``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Deprecated parameter names: ``maxLA`` (use ``maxLa``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

SPPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.stablePeriodicFrequentPattern.basic.SPPGrowth.SPPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``maxLa``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Deprecated parameter names: ``inputFile`` (use ``iFile``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

SPPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.stablePeriodicFrequentPattern.basic.SPPGrowthDump.SPPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``maxLa``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Deprecated parameter names: ``inputFile`` (use ``iFile``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

TSPIN (topK)
~~~~~~~~~~~~

:class:`PAMI.stablePeriodicFrequentPattern.topK.TSPIN.TSPIN`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``maxLa``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``k``: an int of at least 1 (the number of patterns to find).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Periodic-correlated patterns
----------------------------

EPCPGrowth (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.periodicCorrelatedPattern.basic.EPCPGrowth.EPCPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minAllConf``: a number in (0, 1].
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``maxPerAllConf``: a number in [1, inf).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Weighted frequent regular patterns
----------------------------------

WFRIMiner (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.weightedFrequentRegularPattern.basic.WFRIMiner.WFRIMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``wFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minWS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Deprecated parameter names: ``_wFile`` (use ``wFile``), ``WS`` (use ``minWS``) and ``regularity`` (use ``maxPer``).
They are still accepted, with a DeprecationWarning, and will be removed in a future version.

Partial periodic patterns in multiple time series
-------------------------------------------------

PPGrowth (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.partialPeriodicPatternInMultipleTimeSeries.PPGrowth.PPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Deprecated parameter names: ``periodicSupport`` (use ``minPS``), ``period`` (use ``maxPer``) and ``oFile`` of save()
(use ``outFile``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

Georeferenced frequent patterns
-------------------------------

FSPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.FSPGrowth.FSPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GFPBitDFS (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GFPBitDFS.GFPBitDFS`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GFPBitDFSPlus (basic)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GFPBitDFSPlus.GFPBitDFSPlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GFPCBitDFS (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GFPCBitDFS.GFPCBitDFS`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GFPCBitDFSPlus (basic)
~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GFPCBitDFSPlus.GFPCBitDFSPlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GFPGrowthLocal (basic)
~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GFPGrowthLocal.GFPGrowthLocal`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GFPTidDFS (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GFPTidDFS.GFPTidDFS`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GFPTidDFSPlus (basic)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GFPTidDFSPlus.GFPTidDFSPlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GeoBitGrowth (basic)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GeoBitGrowth.GeoBitGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GeoBitGrowthNoMerge (basic)
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.GeoBitGrowth.GeoBitGrowthNoMerge`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

PGeoBitGrowth (basic)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.PGeoBitGrowth.PGeoBitGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).
- ``fastIO``: True or False.

Deprecated parameter names: ``fastio`` (use ``fastIO``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

PGeoBitGrowth1 (basic)
~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.PGeoBitGrowth.PGeoBitGrowth1`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

SpatialECLAT (basic)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.SpatialECLAT.SpatialECLAT`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

SpatialFPGrowth (basic)
~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentPattern.basic.FSPGrowth.SpatialFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Georeferenced periodic-frequent patterns
----------------------------------------

GPFPMiner (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner.GPFPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Georeferenced partial periodic patterns
---------------------------------------

STEclat (basic)
~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedPartialPeriodicPattern.basic.STEclat.STEclat`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Deprecated parameter names: ``maxIAT`` (use ``maxPer``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

Georeferenced frequent sequential patterns
------------------------------------------

GFSP_Miner (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentSequencePattern.basic.GFSP_Miner.GFSP_Miner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GFSPminer (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.georeferencedFrequentSequencePattern.basic.GFSPminer.GFSPminer`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Weighted frequent neighbourhood patterns
----------------------------------------

SWFPGrowth (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth.SWFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minWS``: a number greater than 0.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Spatial sequential patterns
---------------------------

spatialPrefixSpan (basic)
~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.sequentialSpatialPattern.basic.spatialPrefixSpan.spatialPrefixSpan`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxLength``: an int of at least 1, or inf (itemsets; inf, the default, sets no limit).
- ``maxGap``: an int of at least 1, or inf (itemsets; 1 admits no extension by a new itemset; inf, the default, sets no limit).

Deprecated parameter names: ``maxlen`` (use ``maxLength``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

High-utility patterns
---------------------

EFIM (basic)
~~~~~~~~~~~~

:class:`PAMI.highUtilityPattern.basic.EFIM.EFIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

HMiner (basic)
~~~~~~~~~~~~~~

:class:`PAMI.highUtilityPattern.basic.HMiner.HMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).

Deprecated parameter names: ``iFile1`` (use ``iFile``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

UPGrowth (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.highUtilityPattern.basic.UPGrowth.UPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).

efimParallel (basic)
~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.highUtilityPattern.basic.efimParallel.efimParallel`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).
- ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GPUEFIM (parallel)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.highUtilityPattern.parallel.GPUEFIM.GPUEFIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).

Deprecated parameter names: ``inputFile`` (use ``iFile``) and ``outputFile`` of save() (use ``outFile``). They are
still accepted, with a DeprecationWarning, and will be removed in a future version.

efimParallel (parallel)
~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.highUtilityPattern.parallel.efimparallel.efimParallel`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).
- ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

High-utility frequent patterns
------------------------------

HUFIM (basic)
~~~~~~~~~~~~~

:class:`PAMI.highUtilityFrequentPattern.basic.HUFIM.HUFIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

High-utility spatial patterns
-----------------------------

HDSHUIM (basic)
~~~~~~~~~~~~~~~

:class:`PAMI.highUtilitySpatialPattern.basic.HDSHUIM.HDSHUIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minUtil``: a number greater than 0 (a utility).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

SHUIM (basic)
~~~~~~~~~~~~~

:class:`PAMI.highUtilitySpatialPattern.basic.SHUIM.SHUIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minUtil``: a number greater than 0 (a utility).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

TKSHUIM (topk)
~~~~~~~~~~~~~~

:class:`PAMI.highUtilitySpatialPattern.topk.TKSHUIM.TKSHUIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``k``: an int of at least 1 (the number of patterns to find).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

High-utility georeferenced frequent patterns
--------------------------------------------

SHUFIM (basic)
~~~~~~~~~~~~~~

:class:`PAMI.highUtilityGeoreferencedFrequentPattern.basic.SHUFIM.SHUFIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minUtil``: a number greater than 0 (a utility).
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Relative high-utility patterns
------------------------------

RHUIM (basic)
~~~~~~~~~~~~~

:class:`PAMI.relativeHighUtilityPattern.basic.RHUIM.RHUIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).
- ``minUR``: a number in (0, 100] (percent).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

GPUEFIM (parallel)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.relativeHighUtilityPattern.parallel.cuREFIM.GPUEFIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).
- ``ratio``: a number in (0, 1]; a fraction, unlike the percentage minUR of RHUIM.

Deprecated parameter names: ``inputFile`` (use ``iFile``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

efimParallel (parallel)
~~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.relativeHighUtilityPattern.parallel.parallelRHUIM.efimParallel`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``minUtil``: a number greater than 0 (a utility).
- ``ratio``: a number in (0, 1]; a fraction, unlike the percentage minUR of RHUIM.
- ``threads``: None or an int of at least 1 (threads; None reads the environment variable GFP_THREADS).

High-utility patterns in data streams
-------------------------------------

HUPMS (basic)
~~~~~~~~~~~~~

:class:`PAMI.highUtilityPatternsInStreams.HUPMS.HUPMS`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``outFile``: the output file, written by save().
- ``minUtil``: a number greater than 0 (a utility).
- ``windowSize``: an int of at least 1 (panes per window).
- ``paneSize``: an int of at least 1 (transactions per pane).

Deprecated parameter names: ``oFile`` (use ``outFile``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

SHUGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.highUtilityPatternsInStreams.SHUGrowth.SHUGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``items:transactionUtility:utilities``, with one non-negative utility per item.
- ``outFile``: the output file, written by save().
- ``minUtil``: a number greater than 0 (a utility).
- ``windowSize``: an int of at least 1 (panes per window).
- ``paneSize``: an int of at least 1 (transactions per pane).

Deprecated parameter names: ``oFile`` (use ``outFile``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

Fuzzy frequent patterns
-----------------------

FFIMiner (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyFrequentPattern.basic.FFIMiner.FFIMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).

Deprecated parameter names: ``k`` (use ``numRegions``). They are still accepted, with a DeprecationWarning, and will
be removed in a future version.

MFFIMiner (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyFrequentPattern.basic.MFFIMiner.MFFIMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

cuFFIMiner (cuda)
~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyFrequentPattern.cuda.cuFFIMiner.cuFFIMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

cuMFFIMiner (cuda)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyFrequentPattern.cuda.cuMFFIMiner.cuMFFIMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``batchSize``: an int of at least 1 (candidate patterns per kernel launch).

Fuzzy correlated patterns
-------------------------

FCPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyCorrelatedPattern.basic.FCPGrowth.FCPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minAllConf``: a number in (0, 1].
- ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).

Deprecated parameter names: ``k`` (use ``numRegions``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

cuFCPGrowth (cuda)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyCorrelatedPattern.cuda.cuFCPGrowth.cuFCPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minAllConf``: a number in (0, 1].

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Fuzzy periodic-frequent patterns
--------------------------------

FPFPMiner (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyPeriodicFrequentPattern.basic.FPFPMiner.FPFPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).

Deprecated parameter names: ``period`` (use ``maxPer``), ``k`` (use ``numRegions``) and ``oFile`` of save() (use
``outFile``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

cuFPFPMiner (cuda)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyPeriodicFrequentPattern.cuda.cuFPFPMiner.cuFPFPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Fuzzy partial periodic patterns
-------------------------------

F3PMiner (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner.F3PMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).

Deprecated parameter names: ``k`` (use ``numRegions``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

cuF3PMiner (cuda)
~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyPartialPeriodicPatterns.cuda.cuF3PMiner.cuF3PMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Fuzzy partial periodic-frequent patterns
----------------------------------------

FPPFPMiner (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPMiner.FPPFPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: a number greater than 0 (a duration in the unit of the timestamps; a float is not a proportion).
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``termOrder``: a list of linguistic terms from the lowest to the highest.

Deprecated parameter names: ``maxIAT`` (use ``maxPer``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

FPPFPTwoPhase (basic)
~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyPartialPeriodicFrequentPattern.basic.FPPFPTwoPhase.FPPFPTwoPhase`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: a number greater than 0 (a duration in the unit of the timestamps; a float is not a proportion).
- ``minPS``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``termOrder``: a list of linguistic terms from the lowest to the highest.

Deprecated parameter names: ``maxIAT`` (use ``maxPer``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

Fuzzy georeferenced frequent patterns
-------------------------------------

FFSPMiner (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner.FFSPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).

Deprecated parameter names: ``k`` (use ``numRegions``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

cuFFSPMiner (cuda)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyGeoreferencedFrequentPattern.cuda.cuFFSPMiner.cuFFSPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1].
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Fuzzy georeferenced periodic-frequent patterns
----------------------------------------------

FGPFPMiner (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner.FGPFPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``numRegions``: an int of at least 0 (fuzzy regions kept per item; 0 keeps every region).

Deprecated parameter names: ``k`` (use ``numRegions``). They are still accepted, with a DeprecationWarning, and will
be removed in a future version.

cuFGPFPMiner (cuda)
~~~~~~~~~~~~~~~~~~~

:class:`PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.cuda.cuFGPFPMiner.cuFGPFPMiner`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries a membership in [0, 1]; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the number of transactions); a str is read as a number.
- ``numRegions``: None or an int of at least 0 (fuzzy regions kept per item; None or 0, the default, keeps every region).

Deprecated parameter names: ``k`` (use ``numRegions``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

Uncertain frequent patterns
---------------------------

CUFPTree (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.uncertainFrequentPattern.basic.CUFPTree.CUFPTree`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

PUFGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.uncertainFrequentPattern.basic.PUFGrowth.PUFGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

TUFP (basic)
~~~~~~~~~~~~

:class:`PAMI.uncertainFrequentPattern.basic.TUFP.TUFP`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``minSup``: an int of at least 1 (the number k of patterns to keep; no proportion is accepted).

Deprecated parameter names: ``k`` (use ``minSup``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

TubeP (basic)
~~~~~~~~~~~~~

:class:`PAMI.uncertainFrequentPattern.basic.TubeP.TubeP`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

TubeS (basic)
~~~~~~~~~~~~~

:class:`PAMI.uncertainFrequentPattern.basic.TubeS.TubeS`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

UFGrowth (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.uncertainFrequentPattern.basic.UFGrowth.UFGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

UVEclat (basic)
~~~~~~~~~~~~~~~

:class:`PAMI.uncertainFrequentPattern.basic.UVECLAT.UVEclat`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Uncertain periodic-frequent patterns
------------------------------------

UPFPGrowth (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowth.UPFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next; a DataFrame may omit the timestamp column, whose rows are then numbered 1, 2, 3 and so on.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

UPFPGrowthPlus (basic)
~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus.UPFPGrowthPlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur; every line starts with an int timestamp, and the timestamps should not decrease from one line to the next; a DataFrame may omit the timestamp column, whose rows are then numbered 1, 2, 3 and so on.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

Uncertain georeferenced frequent patterns
-----------------------------------------

GFPGrowth (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.uncertainGeoreferencedFrequentPattern.basic.GFPGrowth.GFPGrowth`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``nFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every line is ``item<sep>neighbour<sep>...``.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Uncertain fault-tolerant frequent patterns
------------------------------------------

VBFTMine (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.uncertainFaultTolerantFrequentPattern.VBFTMine.VBFTMine`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``itemSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minLength``: an int of at least 1 (items).
- ``faultTolerance``: an int of at least 0 (items that a transaction may miss).

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Weighted uncertain frequent patterns
------------------------------------

WUFIM (basic)
~~~~~~~~~~~~~

:class:`PAMI.weightedUncertainFrequentPattern.basic.WUFIM.WUFIM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters; every item carries an existential probability in [0, 1], and an item of probability 0 does not occur.
- ``wFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``expSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``expWSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Sequential patterns
-------------------

GSP (basic)
~~~~~~~~~~~

:class:`PAMI.sequentialPattern.basic.GSP.GSP`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``sepSeq``: a non-empty str that does not occur inside an item.

PrefixSpan (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.sequentialPattern.basic.PrefixSpan.PrefixSpan`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``sepSeq``: a non-empty str that does not occur inside an item.

PrefixSpanPlus (basic)
~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.sequentialPattern.basic.PrefixSpanPlus.PrefixSpanPlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxLength``: an int of at least 1, or inf (itemsets; inf, the default, sets no limit).
- ``maxGap``: an int of at least 1, or inf (itemsets; with 1 the itemsets of a pattern match consecutive itemsets; inf, the default, sets no limit).
- ``sepSeq``: a non-empty str that does not occur inside an item.

Deprecated parameter names: ``maxlen`` (use ``maxLength``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

SPADE (basic)
~~~~~~~~~~~~~

:class:`PAMI.sequentialPattern.basic.SPADE.SPADE`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``sepSeq``: a non-empty str that does not occur inside an item.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

SPADEPlus (basic)
~~~~~~~~~~~~~~~~~

:class:`PAMI.sequentialPattern.basic.SPADEPlus.SPADEPlus`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``maxLength``: an int of at least 1, or inf (itemsets; inf, the default, sets no limit).
- ``maxGap``: an int of at least 1, or inf (itemsets; with 1 the itemsets of a pattern match consecutive itemsets; inf, the default, sets no limit).
- ``sepSeq``: a non-empty str that does not occur inside an item.

Deprecated parameter names: ``maxlen`` (use ``maxLength``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

SPAM (basic)
~~~~~~~~~~~~

:class:`PAMI.sequentialPattern.basic.SPAM.SPAM`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``sepSeq``: a non-empty str that does not occur inside an item.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

bitSPADE (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.sequentialPattern.basic.bitSPADE.bitSPADE`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``sepSeq``: a non-empty str that does not occur inside an item.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Sequential patterns with multiple minimum supports
--------------------------------------------------

MMSBprefixSpan (basic)
~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan.MMSBprefixSpan`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``X``: a number in [0, inf).
- ``maxLength``: an int of at least 1, or inf (itemsets; inf, the default, sets no limit).
- ``maxGap``: an int of at least 1, or inf (itemsets; with 1 the itemsets of a pattern match consecutive itemsets; inf, the default, sets no limit).

Deprecated parameter names: ``maxlen`` (use ``maxLength``) and ``oFile`` of save() (use ``outFile``). They are still
accepted, with a DeprecationWarning, and will be removed in a future version.

Contiguous frequent patterns
----------------------------

PositionMining (basic)
~~~~~~~~~~~~~~~~~~~~~~

:class:`PAMI.contiguousFrequentPattern.basic.PositionMining.PositionMining`

- ``minSup``: an int of at least 1 (start positions; no proportion is accepted).
- ``iFile``: the name of an existing file (a str or os.PathLike) or a URL, in the format described under Parameters; a pandas DataFrame is not accepted.
- ``maxLength``: an int of at least 1 (items).

Deprecated parameter names: ``minsup`` (use ``minSup``), ``datapath`` (use ``iFile``) and ``maxlength`` (use
``maxLength``). They are still accepted, with a DeprecationWarning, and will be removed in a future version.

Frequent subgraphs
------------------

GSpan (basic)
~~~~~~~~~~~~~

:class:`PAMI.subgraphMining.basic.gspan.GSpan`

- ``iFile``: the name of an existing local file (a str or os.PathLike), in the format described under Parameters; a URL or a pandas DataFrame is not accepted.
- ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
- ``outputSingleVertices``: True or False.
- ``maxNumberOfEdges``: an int of at least 1, or inf (edges; inf, the default, sets no limit).
- ``outputGraphIds``: True or False.

Deprecated parameter names: ``minSupport`` (use ``minSup``) and ``oFile`` of save() (use ``outFile``). They are
still accepted, with a DeprecationWarning, and will be removed in a future version.

TKG (topK)
~~~~~~~~~~

:class:`PAMI.subgraphMining.topK.tkg.TKG`

- ``iFile``: the name of an existing local file (a str or os.PathLike), in the format described under Parameters; a URL or a pandas DataFrame is not accepted.
- ``k``: an int of at least 1 (the number of patterns to find).
- ``maxNumberOfEdges``: an int of at least 1, or inf (edges; inf, the default, sets no limit).
- ``outputSingleVertices``: True or False.
- ``outputGraphIds``: True or False.

Deprecated parameter names: ``oFile`` of save() (use ``outFile``). They are still accepted, with a
DeprecationWarning, and will be removed in a future version.

Frequent subgraphs in uncertain graphs
--------------------------------------

Muse (muse)
~~~~~~~~~~~

:class:`PAMI.uncertainGraphMining.muse.muse.Muse`

- ``iFile``: the name of an existing local file (a str or os.PathLike), in the format described under Parameters; a URL or a pandas DataFrame is not accepted; every edge carries an existential probability in [0, 1], and an edge of probability 0 is dropped.
- ``minSup`` *(mine(), required)*: a number in [0, 1] (the minimum expected support, a proportion of the graphs).
- ``epsilon`` *(mine(), default 0.1)*: a number in [0, 1] (the relative error tolerance).
- ``delta`` *(mine(), default 0.1)*: a number in [0, 1] (the probability that a Monte-Carlo interval misses the occurrence probability).
- ``mode`` *(mine(), default 'auto')*: one of 'auto', 'exact' or 'approximate'.
- ``seed`` *(mine(), default None)*: None or an int of at least 0; None draws a new seed in every call.

Deprecated parameter names: ``file_path`` (use ``iFile``), ``minsup`` of mine() (use ``minSup``) and ``oFile`` of
save() (use ``outFile``). They are still accepted, with a DeprecationWarning, and will be removed in a future
version.

Graph transactional coverage patterns
-------------------------------------

GTCP (basic)
~~~~~~~~~~~~

:class:`PAMI.graphTransactionalCoveragePattern.basic.GTCP.GTCP`

- ``iFile``: the name of an existing local file (a str or os.PathLike), in the format described under Parameters; a URL or a pandas DataFrame is not accepted.
- ``minSup``: an int of at least 1 (a count of graphs) or a float in (0, 1] (a proportion); a str is read as a number.
- ``minGTC``: a number in (0, 1].
- ``minGTPC``: a number in (0, 1].
- ``maxOR``: a number in (0, 1].

Deprecated parameter names: ``minsup`` (use ``minSup``). They are still accepted, with a DeprecationWarning, and
will be removed in a future version.

Association rules
-----------------

confidence (basic)
~~~~~~~~~~~~~~~~~~

:class:`PAMI.AssociationRules.basic.confidence.confidence`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minConf``: a number in (0, 1].

leverage (basic)
~~~~~~~~~~~~~~~~

:class:`PAMI.AssociationRules.basic.leverage.leverage`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minLev``: a number in [-0.25, 0.25].
- ``dbLen``: None or an int of at least 1 (transactions; None counts the lines of dbFile).
- ``dbFile``: a file name or URL, used only when dbLen is None.

lift (basic)
~~~~~~~~~~~~

:class:`PAMI.AssociationRules.basic.lift.lift`

- ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
- ``minLift``: a number in (0, inf).
- ``dbLen``: None or an int of at least 1 (transactions; None counts the lines of dbFile).
- ``dbFile``: a file name or URL, used only when dbLen is None.
