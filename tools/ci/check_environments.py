"""Check that the conda environments list the packages that setup.py declares.

- ``environment.yml`` (the development and "full" CI environment) must contain every package of ``install_requires``
  and of every extra except ``gpu``, ``rapids`` and ``dev``;
- ``ci/conda/minimal.yml`` must contain every package of ``install_requires`` and pytest, and no optional package;
- ``ci/conda/gpu.yml`` must contain every package of the ``gpu`` extra.

Run from the repository root: ``python tools/ci/check_environments.py``. It exits with status 1 and lists the
missing packages if an environment is out of step, so that adding a dependency to setup.py without adding it to the
environments fails continuous integration.
"""

import re
import runpy
import sys
from pathlib import Path
from unittest import mock

import setuptools
import yaml

ROOT = Path(__file__).resolve().parents[2]

# pip name -> conda-forge name, where they differ.
CONDA_NAMES = {"matplotlib": "matplotlib-base"}
# Extras whose packages are not in environment.yml: GPU packages need CUDA (ci/conda/gpu.yml), cuDF comes from the
# RAPIDS channel, and the packaging tools are not needed to develop or test.
NOT_IN_FULL = {"gpu", "rapids", "dev"}
# Tools needed to install and test PAMI, allowed in every environment.
INSTALL_TOOLS = {"pip", "setuptools", "pytest"}


def _name(requirement):
    """The package name of a requirement such as 'pyspark>=3.5,<4' or 'openjdk=11'."""
    return re.split(r"[<>=!~\[ ;]", requirement.strip(), maxsplit=1)[0].lower()


def setupMetadata():
    captured = {}
    with mock.patch.object(setuptools, "setup", lambda **kw: captured.update(kw)):
        runpy.run_path(str(ROOT / "setup.py"), run_name="__main__")
    return captured


def condaPackages(path):
    spec = yaml.safe_load(Path(path).read_text())
    names = set()
    for dep in spec.get("dependencies", []):
        if isinstance(dep, str):
            names.add(_name(dep))
        elif isinstance(dep, dict):
            names |= {_name(d) for d in dep.get("pip", [])}
    return names


def _conda(pipName):
    return CONDA_NAMES.get(_name(pipName), _name(pipName))


def main():
    meta = setupMetadata()
    core = {_conda(p) for p in meta["install_requires"]}
    extras = meta["extras_require"]
    problems = []

    full = condaPackages(ROOT / "environment.yml")
    wanted = core | {_conda(p) for name, pkgs in extras.items() if name not in NOT_IN_FULL and name != "all"
                     for p in pkgs}
    problems += [f"environment.yml lacks {p}" for p in sorted(wanted - full)]

    minimal = condaPackages(ROOT / "ci" / "conda" / "minimal.yml")
    problems += [f"ci/conda/minimal.yml lacks {p}" for p in sorted((core | {"pytest"}) - minimal)]
    optional = {_conda(p) for name, pkgs in extras.items() if name != "all" for p in pkgs} - core - INSTALL_TOOLS
    problems += [f"ci/conda/minimal.yml must not contain the optional package {p}"
                 for p in sorted(minimal & optional)]

    gpu = condaPackages(ROOT / "ci" / "conda" / "gpu.yml")
    problems += [f"ci/conda/gpu.yml lacks {p}" for p in sorted({_conda(p) for p in extras.get("gpu", [])} - gpu)]

    if problems:
        print("The conda environments are out of step with setup.py:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print(f"environments in step with setup.py: {len(core)} required packages, "
          f"{len(wanted - core)} optional packages in environment.yml")


if __name__ == "__main__":
    main()
