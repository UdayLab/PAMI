.. _api-coveragePattern:

Coverage patterns
=================

``PAMI.coveragePattern`` -- transactional databases.

A coverage pattern is a set of items that together cover many transactions with little overlap between the transactions of its items, measured by relative frequency, coverage support and overlap ratio.

.. figure:: /images/patterns/coveragePattern.jpg
   :width: 100%
   :alt: An example of coverage patterns

Complete set
------------

.. currentmodule:: PAMI.coveragePattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   CMine.CMine
   CPPG.CPPG
   FuzzyCMine.FuzzyCMine

GPU (CUDA)
----------

.. currentmodule:: PAMI.coveragePattern.cuda

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   cuCMine.cuCMine
