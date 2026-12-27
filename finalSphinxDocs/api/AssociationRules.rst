.. _api-AssociationRules:

Association rules
=================

``PAMI.AssociationRules`` -- association rules.

An association rule :math:`X \Rightarrow Y` relates two disjoint frequent patterns. These programs derive the rules from a set of frequent patterns and keep those whose confidence, lift or leverage reaches a bound.

.. figure:: /images/patterns/AssociationRules.jpg
   :width: 100%
   :alt: An example of association rules

Complete set
------------

.. currentmodule:: PAMI.AssociationRules.basic

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst
   :nosignatures:

   confidence.confidence
   leverage.leverage
   lift.lift
