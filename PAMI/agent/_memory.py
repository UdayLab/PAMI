"""The memory of PAMI.agent: the experiments of earlier sessions, which the user can list, repeat and delete.

Every experiment has a folder on this computer (``~/.cache/pami/experiments`` by default), and the memory is nothing
but these folders: a finished experiment leaves the file ``memory.json`` with what is needed to repeat it. No second
copy exists, so that :meth:`Memory.delete` removes everything that the agent has kept of an experiment.
"""

import json
import re
import shutil
from pathlib import Path

from PAMI.agent._registry import compatible
from PAMI.agent._state import isAlive, now, sha256

_ID = re.compile(r"\d{8}T\d{6}-[0-9a-f]{6}")
FILE = "memory.json"
RUNNING = "running.json"                                               # exists while an experiment is run


def _read(path):
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


class Memory:
    """The experiments that PAMI.agent has kept in a folder.

    Parameters
    ----------
    folder : str or pathlib.Path or None
        The folder of the experiments; by default that of :class:`PAMI.agent.PAMIAgent`.

    Examples
    --------
    >>> from PAMI.agent import Memory
    >>> for entry in Memory().entries():                    # doctest: +SKIP
    ...     print(entry["id"], entry["request"], entry["patterns"])
    """

    def __init__(self, folder=None):
        self.folder = Path(folder).expanduser() if folder else defaultFolder()

    def _folders(self):
        if not self.folder.is_dir():
            return []
        found = [path for path in self.folder.iterdir() if _ID.fullmatch(path.name) and path.is_dir()
                 and not path.is_symlink() and (path / "state.json").is_file()]
        # the name holds the second in which an experiment was created, and its state the exact time
        return sorted(found, reverse=True, key=lambda path: (path.name[:15], (_read(path / "state.json") or {}).get(
            "created", 0), path.name))

    def entries(self):
        """The experiments, the newest first.

        Returns
        -------
        list of dict
            For every experiment its ``id``, ``time`` (JST), ``request``, ``state`` and ``folder``, and, if it has
            ended with a result, also the ``database``, the ``spec``, the ``parameters`` used, the ``algorithm`` and
            the number of ``patterns``. Only these experiments can be repeated (``repeatable``).
        """
        found = []
        for folder in self._folders():
            state, kept = _read(folder / "state.json") or {}, _read(folder / FILE)
            history = state.get("history") or [["", ""]]
            entry = {"id": folder.name, "time": history[0][1], "request": state.get("objective"),
                     "state": state.get("state"), "folder": str(folder), "repeatable": kept is not None}
            for key in ("database", "spec", "parameters", "algorithm", "patterns"):
                entry[key] = (kept or {}).get(key)
            found.append(entry)
        return found

    def recall(self, name=None):
        """What is needed to repeat the experiment ``name``, or the last one that has ended with a result; None if
        there is none."""
        for folder in self._folders():
            if name in (None, folder.name):
                kept = _read(folder / FILE)
                if kept is not None:
                    return dict(kept, id=folder.name)
        return None

    def delete(self, name):
        """Delete an experiment with all its files: the request, the ledger, the patterns, the report, and the
        database if the agent has made one. A file of the user, such as the database that was mined, is not touched.

        Raises
        ------
        KeyError
            If there is no such experiment.
        ValueError
            If it is still running: the run would write its files again.
        """
        folder = next((path for path in self._folders() if path.name == name), None)
        if folder is None:
            raise KeyError(f"there is no experiment {name!r}")
        if isRunning(folder):
            raise ValueError(f"the experiment {name} is still running; stop it before you delete it")
        shutil.rmtree(folder)

    def clear(self):
        """Delete all experiments, except those that are still running; returns the number of the deleted ones."""
        folders = [folder for folder in self._folders() if not isRunning(folder)]
        for folder in folders:
            shutil.rmtree(folder)
        return len(folders)


def isRunning(folder):
    """Whether a program is still running the experiment in ``folder``."""
    try:
        return isAlive(json.loads((folder / RUNNING).read_text()))
    except (OSError, ValueError):
        return False


def defaultFolder():
    """The folder of the experiments if the user names none."""
    from PAMI.assistant._download import cacheFolder

    return cacheFolder() / "experiments"


def remember(experiment, database, spec, sep, kind, preparation, parameters, algorithm, patterns, databaseScale=1):
    """Write ``memory.json`` of an experiment that has ended with a result. ``databaseScale`` is the number by which the
    utilities in the file ``database`` were multiplied when it was made from a DataFrame."""
    database = Path(database).resolve()
    absolute = lambda values: {name: str(Path(value).resolve()) if isinstance(value, str) and Path(value).is_file()
                               else value for name, value in values.items()}
    spec, parameters = dict(spec, parameters=absolute(spec["parameters"])), absolute(parameters)
    kept = {"time": now(), "request": experiment.objective, "database": str(database), "sha256": sha256(database),
            "sep": sep, "kind": kind, "preparation": preparation, "spec": spec, "parameters": parameters,
            "algorithm": algorithm, "patterns": patterns, "databaseScale": databaseScale}
    (experiment.folder / FILE).write_text(json.dumps(kept, indent=1, default=str), encoding="utf-8")


def merge(kept, changes, controls):
    """The specification of an earlier experiment with the changes of the user.

    Parameters
    ----------
    kept : dict
        What :meth:`Memory.recall` returns.
    changes : dict
        A specification with only what changes; ``parameters`` as a dict.
    controls : tuple of str
        The thresholds that a goal may determine. If one of them is given, the earlier goal no longer applies.
    """
    spec = dict(kept["spec"])
    spec.update({name: value for name, value in changes.items()
                 if name not in ("previous", "parameters", "missing") and value is not None})
    sameFamily = spec["family"] == kept["spec"]["family"]
    given = changes.get("parameters") or {}
    # a threshold that the agent has advised is kept, so that the experiment is really the same
    earlier = dict(kept["spec"]["parameters"], **({} if kept["spec"].get("goal") else kept["parameters"]))
    if spec["output"] != kept["spec"]["output"]:                       # such as k, which only a top-k miner has
        accepted = {item["name"] for entry in compatible(spec["family"], spec["output"], ("cpu", "cuda", "spark"))
                    for item in entry["parameters"] + entry.get("mineParameters", [])}
        earlier = {name: value for name, value in earlier.items() if name in accepted}
    spec["parameters"] = dict(earlier if sameFamily else {}, **given)
    if not changes.get("goal") and any(name in given for name in controls):
        spec["goal"] = None
    elif changes.get("goal"):                                          # the goal determines its threshold again
        spec["parameters"] = {name: value for name, value in spec["parameters"].items()
                              if name in given or name not in controls}
    spec["missing"] = []
    return spec
