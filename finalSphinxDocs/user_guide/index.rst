User guide
==========

The user guide explains the concepts behind PAMI and the conventions that all of its algorithms share, so that a
reader who knows one algorithm can use every other. Its pages build on one another, and they reuse one running
example database of ten transactions, on which every number they report can be checked by hand.

* :doc:`model` defines the pattern model (items, transactions, support, frequent and periodic-frequent patterns and
  candidates), the convention by which an ``int`` threshold is a count and a ``float`` threshold a proportion, and the
  mining problem.
* :doc:`patterns` shows every pattern type in a picture.
* :doc:`miners` describes the interface that all algorithms share and the anatomy of an algorithm: the package
  layout, the base classes and mixins, the constructor, the attributes, the methods and the main block of its module.
* :doc:`parameters` states the valid values of every parameter, how :mod:`PAMI.constraints` checks them before a run,
  and which errors an algorithm raises, or does not raise, for invalid input.
* :doc:`terminal` describes the command-line interfaces of the algorithms, of ``python -m PAMI`` and of
  ``PAMI.agent``, and the ways of obtaining help on an algorithm.
* :doc:`databases` gives the formats of the input databases, and :doc:`choosing` how to select an algorithm.
* :doc:`experiments` shows how to convert a table into a database, describe it, generate synthetic data, and compare
  algorithms.
* :doc:`chat` describes ``PAMI.chat`` and ``PAMI.gui``, the conversation with a language model in a terminal and in
  the browser, and how a package adds a language model to them.
* :doc:`agent` describes ``PAMI.agent``, which chooses, runs and validates an algorithm for a request, and
  ``PAMI.assistant``, and it closes with notes for language models and software agents that write PAMI code.

.. toctree::
   :maxdepth: 2

   model
   patterns
   miners
   parameters
   terminal
   databases
   choosing
   experiments
   chat
   agent
