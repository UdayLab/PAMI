.. _api-multipleMinimumSupportBasedFrequentPattern:

Frequent patterns with multiple minimum supports
================================================

``PAMI.multipleMinimumSupportBasedFrequentPattern`` -- transactional databases.

Each item has its own minimum item support (MIS), and a pattern is frequent if its support reaches the lowest MIS value of its items, so that rare but important items are not lost to a single threshold.

.. figure:: /images/patterns/multipleMinimumSupportBasedFrequentPattern.jpg
   :width: 100%
   :alt: An example of frequent patterns with multiple minimum supports

Complete set
------------

.. currentmodule:: PAMI.multipleMinimumSupportBasedFrequentPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   CFPGrowth.CFPGrowth
   CFPGrowthPlus.CFPGrowthPlus
   MSECLAT.MSECLAT
