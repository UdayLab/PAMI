"""The registry of the pattern families, kept in PAMI/_families.py so that it is installed with PAMI.

It is loaded here by file path, without importing the PAMI package, so that the documentation and CI tools need
none of PAMI's dependencies.
"""

import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[2] / "PAMI" / "_families.py"
_spec = importlib.util.spec_from_file_location("_pamiFamilies", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

DATABASES = _module.DATABASES
FAMILIES = _module.FAMILIES
UNIMPORTABLE = _module.UNIMPORTABLE
VARIANTS = _module.VARIANTS
algorithms = _module.algorithms
modules = _module.modules
