Contributing
============

PAMI welcomes new algorithms, fixes and documentation. A contribution that adds an algorithm should

1. place the class in the family it belongs to (``PAMI/<family>/<variant>/<Algorithm>.py``), derive it from the
   abstract base class of the family, or from ``PatternMiner`` or ``TabularPatternMiner`` of ``PAMI/_minerBase.py``,
   implement ``mine()``, and override a method of the base class only where the output differs
   (:doc:`../user_guide/miners`);
2. document it with the template of :doc:`docstrings`, including a runnable example;
3. pass the checks of :doc:`documentation`.

.. toctree::
   :maxdepth: 2

   docstrings
   documentation
   releases
