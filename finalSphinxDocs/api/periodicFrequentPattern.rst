.. _api-periodicFrequentPattern:

Periodic-frequent patterns
==========================

``PAMI.periodicFrequentPattern`` -- temporal databases.

A periodic-frequent pattern occurs frequently (support at least minSup) and regularly: its periodicity, the largest gap between consecutive occurrences, is at most a maximum periodicity (maxPer).

.. figure:: /images/patterns/periodicFrequentPattern.jpg
   :width: 100%
   :alt: An example of periodic-frequent patterns

Complete set
------------

.. currentmodule:: PAMI.periodicFrequentPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   parallelPFPGrowth.parallelPFPGrowth
   PFECLAT.PFECLAT
   PFPGrowth.PFPGrowth
   PFPGrowthPlus.PFPGrowthPlus
   PFPMC.PFPMC
   PSGrowth.PSGrowth

Closed patterns
---------------

.. currentmodule:: PAMI.periodicFrequentPattern.closed

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   CPFPMiner.CPFPMiner

Maximal patterns
----------------

.. currentmodule:: PAMI.periodicFrequentPattern.maximal

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   MaxPFGrowth.MaxPFGrowth

Top-k patterns
--------------

.. currentmodule:: PAMI.periodicFrequentPattern.topk

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   kPFPMiner.kPFPMiner.kPFPMiner
   TopkPFP.TopkPFP.TopkPFPGrowth

GPU (CUDA)
----------

.. currentmodule:: PAMI.periodicFrequentPattern.cuda

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   cuGPFMiner.cuGPFMiner
   gPFMinerBit.gPFMinerBit

Distributed (PySpark)
---------------------

.. currentmodule:: PAMI.periodicFrequentPattern.pyspark

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   parallelPFPGrowth.parallelPFPGrowth
