"""Test the installed package: every family of algorithms can be imported, and FPGrowth finds the right patterns.

    python tools/ci/smoke_package.py [VERSION]       # run it outside the repository, with the Python of the package
"""

import importlib
import importlib.metadata
import pkgutil
import sys

import pandas as pd

import PAMI
from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

families = [module.name for module in pkgutil.iter_modules(PAMI.__path__)
            if module.ispkg and module.name not in ("extras", "benchmark")]
for name in families:
    importlib.import_module("PAMI." + name)
miner = FPGrowth(pd.DataFrame({"Transactions": [["a", "b"], ["a", "c"], ["a", "b"]]}), minSup=2)
miner.mine()
assert miner.getPatterns() == {("a",): 3, ("b",): 2, ("a", "b"): 2}, miner.getPatterns()
version = importlib.metadata.version("pami")
assert version == PAMI.__version__, (version, PAMI.__version__)
assert len(sys.argv) < 2 or version == sys.argv[1], (version, sys.argv[1])
print(f"PAMI {version} in {PAMI.__path__[0]}: {len(families)} families import; FPGrowth mines")
