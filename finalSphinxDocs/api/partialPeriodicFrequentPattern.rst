.. _api-partialPeriodicFrequentPattern:

Partial periodic-frequent patterns
==================================

``PAMI.partialPeriodicFrequentPattern`` -- temporal databases.

A partial periodic-frequent pattern is frequent and most of its gaps, a fraction measured by periodic-ratio, are at most a maximum periodicity.

.. figure:: /images/patterns/partialPeriodicFrequentPattern.jpg
   :width: 100%
   :alt: An example of partial periodic-frequent patterns

Complete set
------------

.. currentmodule:: PAMI.partialPeriodicFrequentPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   GPFgrowth.GPFgrowth
   GPPF_DFS.GPPF_DFS
   PPF_DFS.PPF_DFS

GPU (CUDA)
----------

.. currentmodule:: PAMI.partialPeriodicFrequentPattern.cuda

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   cuGPPMiner.cuGPPMiner
