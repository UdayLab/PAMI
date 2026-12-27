.. _api-frequentPattern:

Frequent patterns
=================

``PAMI.frequentPattern`` -- transactional databases.

A frequent pattern is a set of items whose support, the number of transactions that contain it, is at least a user-specified minimum support (minSup). The variants mine all frequent patterns (basic), the closed or maximal ones, the *k* most frequent ones (top-k), or run on GPUs (CUDA) and Spark clusters (PySpark).

.. figure:: /images/patterns/frequentPattern.jpg
   :width: 100%
   :alt: An example of frequent patterns

Complete set
------------

.. currentmodule:: PAMI.frequentPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   Apriori.Apriori
   Aprioribitset.Aprioribitset
   ECLAT.ECLAT
   ECLATbitset.ECLATbitset
   ECLATDiffset.ECLATDiffset
   FPGrowth.FPGrowth

Closed patterns
---------------

.. currentmodule:: PAMI.frequentPattern.closed

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   CHARM.CHARM

Maximal patterns
----------------

.. currentmodule:: PAMI.frequentPattern.maximal

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   GenMax.GenMax
   MaxFPGrowth.MaxFPGrowth
   MaxMiner.MaxMiner

Top-k patterns
--------------

.. currentmodule:: PAMI.frequentPattern.topk

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   FAE.FAE

GPU (CUDA)
----------

.. currentmodule:: PAMI.frequentPattern.cuda

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   cuApriori.cuApriori
   cuAprioriBit.cuAprioriBit
   cudaAprioriGCT.cudaAprioriGCT
   cudaAprioriTID.cudaAprioriTID
   cudaEclatGCT.cudaEclatGCT
   cuEclat.cuEclat
   cuEclatBit.cuEclatBit

Distributed (PySpark)
---------------------

.. currentmodule:: PAMI.frequentPattern.pyspark

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   ADFPGrowth.ADFPGrowth
   parallelApriori.parallelApriori
   parallelECLAT.parallelECLAT
   parallelFPGrowth.parallelFPGrowth

Binary databases
----------------

.. currentmodule:: PAMI.frequentPattern.binary

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   BinaryApriori.BinaryApriori
   BinaryECLAT.BinaryECLAT
   BinaryFPGrowth.BinaryFPGrowth
