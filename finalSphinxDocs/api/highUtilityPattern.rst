.. _api-highUtilityPattern:

High-utility patterns
=====================

``PAMI.highUtilityPattern`` -- utility databases.

The utility of a pattern in a transaction is the sum of the utilities of its items there, and a pattern is a high-utility pattern if its total utility reaches a minimum utility (minUtil). Utility is not anti-monotone, so these miners prune with upper bounds such as the transaction-weighted utility.

.. figure:: /images/patterns/highUtilityPattern.jpg
   :width: 100%
   :alt: An example of high-utility patterns

Complete set
------------

.. currentmodule:: PAMI.highUtilityPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   EFIM.EFIM
   efimParallel.efimParallel
   HMiner.HMiner
   UPGrowth.UPGrowth

Parallel
--------

.. currentmodule:: PAMI.highUtilityPattern.parallel

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   efimparallel.efimParallel
   GPUEFIM.GPUEFIM
