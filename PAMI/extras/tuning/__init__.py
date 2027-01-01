"""Learn from many runs on synthetic databases which algorithm, with which options, is the fastest for a task.

- :mod:`~PAMI.extras.tuning.databases` creates random databases of several types;
- :mod:`~PAMI.extras.tuning.experiments` runs the algorithms on them at different thresholds and options, and records
  the runtime, the memory and the number of patterns;
- :mod:`~PAMI.extras.tuning.tuner` learns from these records, adapts to the runs of the user, and recommends.

>>> from PAMI.extras.tuning import Tuner                                                        # doctest: +SKIP
>>> Tuner().recommend("myDatabase.txt", "frequentPattern", {"minSup": 0.01})["ranking"][0]      # doctest: +SKIP
"""

from PAMI.extras.tuning.databases import generateDatabases
from PAMI.extras.tuning.experiments import runExperiments
from PAMI.extras.tuning.tuner import Tuner, evaluate

__all__ = ["generateDatabases", "runExperiments", "Tuner", "evaluate"]
