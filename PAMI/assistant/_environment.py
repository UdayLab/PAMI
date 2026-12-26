"""The environment of the subprocesses of PAMI.assistant, which must import the same PAMI as the assistant."""

import os
import site
from pathlib import Path

import PAMI


def samePAMI():
    """A copy of the environment whose PYTHONPATH starts with the folder of the PAMI that is running.

    The subprocesses that run tools and graded code start in other folders, where a relative PYTHONPATH (such as
    ``.``) or another installed PAMI would otherwise be imported.
    """
    root = str(Path(PAMI.__file__).resolve().parents[1])
    paths = [str(Path(path).resolve()) for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path]
    installed = {str(Path(path).resolve()) for path in site.getsitepackages() + [site.getusersitepackages()]}
    # an installed PAMI is found without PYTHONPATH; putting site-packages first would let its packages shadow the
    # standard library
    first = [] if root in installed else [root]
    return dict(os.environ, PYTHONPATH=os.pathsep.join(first + [path for path in paths if path != root]))
