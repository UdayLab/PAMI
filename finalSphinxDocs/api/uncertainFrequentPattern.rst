.. _api-uncertainFrequentPattern:

Uncertain frequent patterns
===========================

``PAMI.uncertainFrequentPattern`` -- uncertain databases.

Each item of a transaction has an existential probability. The expected support of a pattern is the sum over the transactions of the product of the probabilities of its items, and a pattern is frequent if its expected support reaches minSup.

.. figure:: /images/patterns/uncertainFrequentPattern.jpg
   :width: 100%
   :alt: An example of uncertain frequent patterns

Complete set
------------

.. currentmodule:: PAMI.uncertainFrequentPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   CUFPTree.CUFPTree
   PUFGrowth.PUFGrowth
   TubeP.TubeP
   TubeS.TubeS
   TUFP.TUFP
   UFGrowth.UFGrowth
   UVECLAT.UVEclat
