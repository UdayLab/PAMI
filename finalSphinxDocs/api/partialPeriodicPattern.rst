.. _api-partialPeriodicPattern:

Partial periodic patterns
=========================

``PAMI.partialPeriodicPattern`` -- temporal databases.

A partial periodic pattern has many periodic occurrences, i.e., gaps of at most a maximum period, even if it is not periodic over the whole database.

.. figure:: /images/patterns/partialPeriodicPattern.jpg
   :width: 100%
   :alt: An example of partial periodic patterns

Complete set
------------

.. currentmodule:: PAMI.partialPeriodicPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   GThreePGrowth.GThreePGrowth
   PPP_ECLAT.PPP_ECLAT
   PPPGrowth.PPPGrowth

Closed patterns
---------------

.. currentmodule:: PAMI.partialPeriodicPattern.closed

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   PPPClose.PPPClose

Maximal patterns
----------------

.. currentmodule:: PAMI.partialPeriodicPattern.maximal

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   Max3PGrowth.Max3PGrowth

Top-k patterns
--------------

.. currentmodule:: PAMI.partialPeriodicPattern.topk

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   k3PMiner.k3PMiner

GPU (CUDA)
----------

.. currentmodule:: PAMI.partialPeriodicPattern.cuda

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   cpucuGPPMiner.cpucuGPPMiner
   cuGPPMiner.cuGPPMiner
   gdscuGPPMiner.gdscuGPPMiner
   gPPMiner.gPPMiner

Distributed (PySpark)
---------------------

.. currentmodule:: PAMI.partialPeriodicPattern.pyspark

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   parallel3PGrowth.parallel3PGrowth
