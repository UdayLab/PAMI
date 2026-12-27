.. _api-fuzzyFrequentPattern:

Fuzzy frequent patterns
=======================

``PAMI.fuzzyFrequentPattern`` -- fuzzy databases.

Each item of a transaction has a membership degree in a fuzzy region, such as *low* or *high*. The fuzzy support of a pattern is the sum over the transactions of the minimum membership of its items, and a pattern is fuzzy frequent if its fuzzy support reaches minSup.

.. figure:: /images/patterns/fuzzyFrequentPattern.jpg
   :width: 100%
   :alt: An example of fuzzy frequent patterns

Complete set
------------

.. currentmodule:: PAMI.fuzzyFrequentPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   FFIMiner.FFIMiner
   MFFIMiner.MFFIMiner

GPU (CUDA)
----------

.. currentmodule:: PAMI.fuzzyFrequentPattern.cuda

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   cuFFIMiner.cuFFIMiner
   cuMFFIMiner.cuMFFIMiner
