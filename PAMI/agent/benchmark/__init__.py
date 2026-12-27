"""The benchmark of PAMI.agent: requests with known correct answers, graded by comparing the whole outcome.

A task is solved or not; there is no partial credit. The score is the share of solved tasks, given in total and for
each ability of :data:`PAMI.agent.benchmark._tasks.ABILITIES`. Without a language model the agent receives the
specification that a correct reading of the request gives, so that the score measures everything except the reading of
requests; with a model it receives the request in natural language.

The tasks were written together with the agent, and their databases are small. The score therefore shows whether a
change improves or breaks an ability, and not how the agent performs on the requests of other users.

Examples
--------
In a terminal::

    python -m PAMI.agent.benchmark                          # with given specifications, about a minute
    python -m PAMI.agent.benchmark --local                  # with the local model, which can take an hour on a CPU
    python -m PAMI.agent.benchmark --tasks goal significant-planted
"""

import tempfile
import time
from pathlib import Path

from PAMI.agent.benchmark._tasks import ABILITIES, TASKS, Task

__all__ = ["ABILITIES", "TASKS", "Task", "Runner", "evaluate", "table"]


class Runner:
    """Runs the agent for one task, in a folder of its own.

    Attributes
    ----------
    approvals : int
        The number of approvals of runs that the agent asked for in the last call of :meth:`mine`.
    preparationApprovals : int
        The number of approvals of preparation steps in that call.
    experiments : pathlib.Path
        The folder of the experiments of the agent.
    """

    def __init__(self, task, folder, provider=None):
        self._task, self._folder, self._provider = task, Path(folder), provider
        self._files = {}
        for name, text in task.files.items():
            path = self._folder / (name if "." in name else name + ".txt")
            path.write_text(text)
            self._files[name.partition(".")[0]] = str(path)
        self.experiments = self._folder / "experiments"
        self.approvals = self.preparationApprovals = 0

    def _approve(self, request):
        if (request.get("details") or {}).get("preparation"):
            self.preparationApprovals += 1
        else:
            self.approvals += 1
        return True

    def mine(self, request=None, spec=None, database="database", corrupt=None):
        """Run the task, or another request on the same files; ``corrupt`` changes the patterns of every run of an
        algorithm, as a defect of the algorithm would."""
        from PAMI.agent import PAMIAgent, Policy
        from PAMI.agent.benchmark._corrupt import corrupted

        self.approvals = self.preparationApprovals = 0
        agent = PAMIAgent(provider=self._provider, approve=self._approve, folder=self.experiments,
                          policy=Policy(targetPatterns=(5, 50)))
        parameters = {name: self._files[value] for name, value in self._task.parameters.items()}
        request, spec = request or self._task.request, spec or self._task.spec
        given = dict(objective=request) if self._provider is not None and request else dict(spec=spec)
        with corrupted(corrupt):
            return agent.run(database=self._files.get(database), parameters=parameters or None, **given)


def _solve(task, provider):
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pami-benchmark-") as folder:
        try:
            reason = task.check(Runner(task, folder, provider))
        except Exception as error:                                     # noqa: BLE001 - a crash is a task not solved
            reason = f"{type(error).__name__}: {error}"
    return {"task": task.id, "ability": task.ability, "solved": reason is None, "reason": reason,
            "seconds": round(time.perf_counter() - started, 1)}


def evaluate(provider=None, tasks=None, report=None):
    """Run the benchmark.

    Parameters
    ----------
    provider : ModelProvider or None
        The language model that reads the requests; None gives the agent the correct specifications.
    tasks : list of str or None
        Ids or abilities of the tasks; None runs all of them. A task without a request is run with its specification.
    report : collections.abc.Callable or None
        Called with the result of every task.

    Returns
    -------
    dict
        ``score`` (the share of solved tasks), ``abilities`` ({ability: [solved, tasks]}) and ``results``.
    """
    chosen = [task for task in TASKS if not tasks or task.id in tasks or task.ability in tasks]
    if not chosen:
        raise ValueError(f"no task has one of the names {tasks}")
    results = []
    for task in chosen:
        results.append(_solve(task, provider))
        if report:
            report(results[-1])
    abilities = {ability: [sum(r["solved"] for r in results if r["ability"] == ability),
                           sum(r["ability"] == ability for r in results)] for ability in ABILITIES}
    return {"score": sum(r["solved"] for r in results) / len(results),
            "model": provider.metadata() if provider else None,
            "abilities": {name: counts for name, counts in abilities.items() if counts[1]}, "results": results}


def table(outcome):
    """The scores of :func:`evaluate` as lines of text."""
    lines = [f"{name:<14}{solved:>3} of {total}" for name, (solved, total) in outcome["abilities"].items()]
    solved = sum(result["solved"] for result in outcome["results"])
    return "\n".join([*lines, f"{'total':<14}{solved:>3} of {len(outcome['results'])} ({outcome['score']:.0%})"])
