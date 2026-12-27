.. _api-localPeriodicPattern:

Local periodic patterns
=======================

``PAMI.localPeriodicPattern`` -- temporal databases.

A local periodic pattern is periodic within time intervals that are not fixed in advance, with tolerated spill-overs (maxSoPer) and a minimum duration (minDur).

.. figure:: /images/patterns/localPeriodicPattern.jpg
   :width: 100%
   :alt: An example of local periodic patterns

Complete set
------------

.. currentmodule:: PAMI.localPeriodicPattern.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   LPPGrowth.LPPGrowth
   LPPMBreadth.LPPMBreadth
   LPPMDepth.LPPMDepth
