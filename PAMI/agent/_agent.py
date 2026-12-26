"""The Orchestrator of PAMI.agent: from a request to a validated, reproducible mining result.

An experiment moves through the states of :mod:`PAMI.agent._state`:

1. CREATED: the request becomes a typed mining specification, from the user (``spec=``) or, for a request in
   natural language, from the language model, whose answer is validated against a schema built from the registry;
2. PROFILED: the Data Profiling agent describes the database; a kind of database that the family cannot read, or a
   missing threshold that cannot be advised, moves the experiment to REQUIRES_USER_INPUT with the reason;
3. PLANNED: the thresholds are checked against the validity constraints (``PAMI.constraints``), a missing minSup is
   advised from a sample, and the candidate algorithms are measured on samples (successive halving);
4. AWAITING_APPROVAL: in semi-autonomous mode the user approves the plan (algorithm, parameters, limits) before the
   full run; a run beyond the policy's budget is never started without approval;
5. EXECUTING, EVALUATING and VALIDATING: the chosen algorithm runs on the whole database; the result is summarised
   and checked by the Validation agent, independently of the algorithm and of the language model;
6. COMPLETED, or VALIDATION_FAILED, FAILED or CANCELLED with the reason; nothing is reported as completed that was
   not validated or explicitly marked as only partly validated.

Every tool call is in the ledger of the experiment folder, and every number of the report cites its ledger entry.
"""

import json
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from PAMI import constraints
from PAMI._families import FAMILIES
from PAMI.agent import _execute, _profile, _report, _select, _validate
from PAMI.agent._registry import compatible, registry
from PAMI.agent._state import Experiment, Message, now
from PAMI.assistant._download import cacheFolder

# kind of database of a family -> kinds of the profile it can read
_READABLE = {
    "transactional": {"transactional", "transactional or temporal"},
    "temporal": {"temporal", "transactional or temporal"},
    "utility": {"utility", "temporalUtility"},
    "fuzzy": {"fuzzy or uncertain", "temporal fuzzy or uncertain"},
    "uncertain": {"fuzzy or uncertain", "temporal fuzzy or uncertain"},
}


@dataclass
class Policy:
    """What the agents may do without asking.

    Attributes
    ----------
    autonomy : str
        ``'semi'`` (default): the plan is approved before the full run; ``'full'``: runs within the budget start
        without approval; ``'manual'``: every run, trial runs included, needs approval.
    maxSeconds : float
        Time limit of one run without approval.
    maxMemoryMB : float
        Memory limit of one run without approval.
    backends : tuple of str
        Backends that may be used (cpu, cuda, spark); GPU and Spark runs need approval in every mode.
    targetPatterns : tuple of int
        The range of the number of patterns that the Parameter Advisor aims at when no minSup is given.
    validate : bool
        Run the Validation agent (always recommended).
    """

    autonomy: str = "semi"
    maxSeconds: float = 300
    maxMemoryMB: float = 4096
    backends: tuple = ("cpu",)
    targetPatterns: tuple = (100, 10000)
    validate: bool = True
    trialSeconds: float = 60


def terminalApproval(request):
    """Ask for approval in the terminal; refuse when no one can answer (no interactive input)."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    print("\n" + request["summary"])
    return input("Approve? [y/N] ").strip().lower() in ("y", "yes")


@dataclass
class Result:
    """The outcome of :meth:`PAMIAgent.run`."""

    experiment: Experiment
    state: str
    spec: dict = None
    algorithm: str = None
    patterns: str = None
    run: dict = None
    selection: dict = None
    validation: dict = None
    report: str = None
    reason: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def folder(self):
        return self.experiment.folder

    def getPatterns(self):
        """{tuple(items): [values]} of the result (empty if the experiment did not run)."""
        return _execute.readPatterns(self.patterns) if self.patterns else {}

    def summary(self):
        """A few lines on what happened."""
        lines = [f"Experiment {self.experiment.id}: {self.state}" + (f" ({self.reason})" if self.reason else "")]
        if self.algorithm:
            lines.append(f"Algorithm: {self.algorithm}")
        if self.run and self.run.get("status") == "ok":
            lines.append(f"Patterns: {self.run['patterns']} in {self.run['seconds']:.3f} s, peak memory "
                         f"{self.run['peakMemoryMB']} MB")
        if self.validation:
            lines.append(f"Validation: {self.validation['status']}"
                         + (f" ({self.validation['note']})" if self.validation.get("note") else ""))
        if self.report:
            lines.append(f"Report: {self.report}")
        return "\n".join(lines)


def specSchema():
    """The JSON Schema of a mining specification, with the families and outputs of the registry."""
    entries = registry()
    return {
        "type": "object",
        "properties": {
            "family": {"type": "string", "enum": sorted({e["family"] for e in entries.values()})},
            "output": {"type": "string", "enum": sorted({e["output"] for e in entries.values()})},
            "parameters": {"type": "object"},
            "primary": {"type": "string", "enum": ["runtime", "memory"]},
            "missing": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["family", "output", "parameters", "primary", "missing"],
        "additionalProperties": False,
    }


_SPEC_SYSTEM = """You turn a pattern-mining request into a mining specification for the PAMI library. Choose the \
family of patterns and the output (all, closed, maximal, topk) that the request asks for, from the lists given; \
put only the thresholds that the user states into "parameters", with PAMI's parameter names (minSup, maxPer, minPS, \
period, minUtil, ...); an int is a count and a float a proportion. Never invent a threshold: list a required \
threshold that the user did not state in "missing". "primary" is memory if the user asks to save memory, otherwise \
runtime."""


class PAMIAgent:
    """A semi-autonomous, multi-agent pattern miner on top of PAMI.

    Parameters
    ----------
    provider : ModelProvider or None
        The language model that reads requests in natural language; not needed when the specification is given.
    policy : Policy or None
        What may run without approval.
    approve : callable or None
        ``approve(request) -> bool`` for the approval gates; by default the terminal is asked, and without an
        interactive terminal every gated step is refused.
    folder : str or None
        Where experiments are stored; default ``<PAMI cache>/experiments``.

    Examples
    --------
    >>> from PAMI.agent import PAMIAgent, Policy
    >>> agent = PAMIAgent(policy=Policy(autonomy="full"))
    >>> result = agent.run(database="transactions.txt",
    ...                    spec={"family": "frequentPattern", "parameters": {"minSup": 0.3}})  # doctest: +SKIP
    >>> print(result.summary())  # doctest: +SKIP
    """

    def __init__(self, provider=None, policy=None, approve=None, folder=None):
        self.provider = provider
        self.policy = policy or Policy()
        self.approve = approve or terminalApproval
        self.folder = Path(folder) if folder else cacheFolder() / "experiments"

    # -- helpers ---------------------------------------------------------------------------------------------------
    def _new(self, objective):
        name = now().replace(":", "").replace("-", "")[:15] + "-" + uuid.uuid4().hex[:6]
        return Experiment(self.folder / name, objective)

    def _send(self, experiment, sender, kind, payload=None, receiver="orchestrator", evidence=None, status="ok"):
        return experiment.send(Message(sender, receiver, kind, payload or {}, status, evidence=evidence or []))

    def _stop(self, experiment, state, reason, **values):
        experiment.ledger.record("orchestrator", "stop", {"state": state}, {"reason": reason})
        experiment.move(state, reason)
        return Result(experiment, state, reason=reason, **values)

    def _gate(self, experiment, summary, details):
        """An approval gate; records the request and the decision."""
        request = {"summary": summary, "details": details}
        entry = experiment.ledger.record("orchestrator", "approvalRequest", details, None)
        self._send(experiment, "orchestrator", "approvalRequest", request, receiver="user", evidence=[entry])
        approved = bool(self.approve(request))
        experiment.ledger.record("user", "approval", {"request": entry}, {"approved": approved})
        return approved

    def _specification(self, experiment, objective, spec, profileOf):
        """The mining specification: the user's, or one the model derives from the request."""
        if spec is not None:
            spec = dict({"output": "all", "parameters": {}, "primary": "runtime", "missing": []}, **spec)
            problems = _providersValidate(spec)
            if problems:
                raise ValueError("invalid specification: " + "; ".join(problems))
            experiment.ledger.record("user", "specification", {}, spec)
            return spec
        if self.provider is None:
            raise ValueError("a request in natural language needs a provider; or give spec={...}")
        families = {name: FAMILIES[name][2][:200] for name in sorted({e["family"] for e in registry().values()})}
        context = {"request": objective, "families": families,
                   "database": {key: profileOf.get(key) for key in ("kind", "transactions", "items", "averageLength",
                                                                    "density", "temporal")}}
        found = self.provider.structured([{"role": "user", "content": json.dumps(context, default=str)}],
                                         specSchema(), system=_SPEC_SYSTEM)
        experiment.ledger.record("planner", "specification", {"request": objective, "provider":
                                 self.provider.metadata()}, found)
        return found

    # -- the workflow ----------------------------------------------------------------------------------------------
    def run(self, objective=None, database=None, spec=None, sep=None, kind=None):
        """Run an experiment; returns a :class:`Result` whatever its outcome.

        Parameters
        ----------
        objective : str or None
            The request in natural language.
        database : str
            The database file.
        spec : dict or None
            The mining specification, instead of a request: ``family`` (e.g. ``'frequentPattern'``), ``output``
            (``'all'`` by default), ``parameters`` (thresholds; a missing minSup is advised), ``primary``
            (``'runtime'`` or ``'memory'``).
        sep, kind : str or None
            The separator and the kind of the database, if the profiler should not infer them.
        """
        experiment = self._new(objective or json.dumps(spec))
        experiment.ledger.record("user", "request", {"objective": objective, "database": str(database),
                                                     "spec": spec, "policy": self.policy.__dict__}, None)
        # profile
        try:
            profileOf = _profile.profile(database, sep=sep, kind=kind)
        except _profile.ProfileError as error:
            return self._stop(experiment, "FAILED", str(error))
        profileEntry = experiment.ledger.record("profiler", "profile", {"database": str(database)}, profileOf)
        self._send(experiment, "profiler", "result", {"kind": profileOf["kind"], "transactions":
                   profileOf["transactions"]}, evidence=[profileEntry])
        # specification
        try:
            spec = self._specification(experiment, objective, spec, profileOf)
        except Exception as error:                  # noqa: BLE001 - every reason is reported
            return self._stop(experiment, "REQUIRES_USER_INPUT", f"no valid specification: {error}")
        experiment.move("PROFILED")
        family, output, parameters = spec["family"], spec["output"], dict(spec["parameters"])
        databaseKind = FAMILIES[family][1]
        readable = _READABLE.get(databaseKind)
        if readable and profileOf["kind"] not in readable:
            return self._stop(experiment, "REQUIRES_USER_INPUT",
                              f"{family} reads {databaseKind} databases, but the database looks "
                              f"{profileOf['kind']}; give kind= if the profile is wrong", spec=spec)
        candidates = compatible(family, output, self.policy.backends)
        if not candidates:
            return self._stop(experiment, "REQUIRES_USER_INPUT",
                              f"no available algorithm returns {output} {family} patterns on "
                              f"{', '.join(self.policy.backends)}", spec=spec)
        experiment.ledger.record("discovery", "candidates", {"family": family, "output": output},
                                 [entry["id"] for entry in candidates])
        # thresholds
        required = sorted({name for entry in candidates for name in entry["thresholds"]})
        missing = [name for name in required if name not in parameters
                   and all(name in entry["thresholds"] for entry in candidates)]
        if missing and missing != ["minSup"]:
            return self._stop(experiment, "REQUIRES_USER_INPUT",
                              f"give a value for {', '.join(missing)}; only minSup can be advised", spec=spec)
        workDir = experiment.folder
        record = lambda action, arguments, result: experiment.ledger.record("optimizer", action, arguments, result)
        if missing == ["minSup"]:
            advice = _select.adviseMinSup(candidates[0]["id"], database, profileOf, workDir,
                                          target=self.policy.targetPatterns, timeout=self.policy.trialSeconds,
                                          memoryLimitMB=self.policy.maxMemoryMB, extra=parameters, record=record)
            parameters["minSup"] = advice["minSup"]
            experiment.ledger.record("advisor", "minSup", {"target": list(self.policy.targetPatterns)}, advice)
        try:
            constraints.check(candidates[0]["id"], **parameters)
        except constraints.InvalidParameterError as error:
            return self._stop(experiment, "REQUIRES_USER_INPUT", str(error), spec=spec)
        # plan: trials on samples
        if self.policy.autonomy == "manual" and not self._gate(
                experiment, f"Run trial runs of {len(candidates)} algorithms on samples?", {"candidates": len(
                    candidates)}):
            return self._stop(experiment, "CANCELLED", "the trial runs were not approved", spec=spec)
        selection = _select.select(database, profileOf, family, parameters, workDir, output, self.policy.backends,
                                   timeout=self.policy.trialSeconds, memoryLimitMB=self.policy.maxMemoryMB,
                                   record=record)
        selectionEntry = experiment.ledger.record("optimizer", "selection", {"parameters": parameters},
                                                  {k: selection.get(k) for k in ("ranking", "front", "dropped",
                                                                                 "consistency")})
        if not selection["ranking"]:
            return self._stop(experiment, "FAILED", "no candidate algorithm finished on the samples: "
                              + "; ".join(f"{a.rsplit('.', 1)[-1]}: {why}" for a, why in selection["dropped"].items()),
                              spec=spec, selection=selection)
        key = "peakMemoryMB" if spec["primary"] == "memory" else "seconds"
        front = [row for row in selection["ranking"] if row["algorithm"] in selection["front"]]
        chosen = min(front, key=lambda row: (row[key], row["seconds"]))["algorithm"]
        experiment.move("PLANNED")
        self._send(experiment, "optimizer", "proposal", {"algorithm": chosen, "parameters": parameters},
                   evidence=[selectionEntry])
        # approval
        entry = registry()[chosen]
        needsApproval = self.policy.autonomy in ("semi", "manual") or entry["backend"] != "cpu"
        if needsApproval:
            experiment.move("AWAITING_APPROVAL")
            summary = (f"Plan: run {chosen} on {database} ({profileOf['transactions']} transactions) with "
                       f"{parameters}, at most {self.policy.maxSeconds} s and {self.policy.maxMemoryMB} MB.")
            if not self._gate(experiment, summary, {"algorithm": chosen, "parameters": parameters}):
                return self._stop(experiment, "CANCELLED", "the plan was not approved", spec=spec,
                                  selection=selection, algorithm=chosen)
        experiment.move("EXECUTING")
        output_ = workDir / "patterns.jsonl"
        result = _execute.run(chosen, database, parameters, output_, profileOf["separator"], self.policy.maxSeconds,
                              self.policy.maxMemoryMB)
        runEntry = experiment.ledger.record("executor", "run", {"algorithm": chosen, "parameters": parameters},
                                            result)
        if result["status"] != "ok":
            return self._stop(experiment, "FAILED", f"the run stopped: {result.get('message')}", spec=spec,
                              selection=selection, algorithm=chosen, run=result)
        experiment.move("EVALUATING")
        evaluation = _report.evaluate(output_)
        evaluationEntry = experiment.ledger.record("evaluator", "evaluate", {"patterns": str(output_)}, evaluation)
        experiment.move("VALIDATING")
        validation = None
        if self.policy.validate:
            others = [row["algorithm"] for row in selection["ranking"] if row["algorithm"] != chosen]
            other = otherName = None
            if others:
                second = _execute.run(others[0], database, parameters, workDir / "agreement.jsonl",
                                      profileOf["separator"], self.policy.maxSeconds, self.policy.maxMemoryMB)
                experiment.ledger.record("validator", "secondRun", {"algorithm": others[0]}, second)
                if second["status"] == "ok":
                    other, otherName = _execute.readPatterns(second["output"]), others[0]
            execute = lambda a, d, p, o: _execute.run(a, d, p, o, profileOf["separator"], self.policy.trialSeconds,
                                                      self.policy.maxMemoryMB)
            validation = _validate.validate(entry, result, database, parameters, workDir, execute, other, otherName)
            validationEntry = experiment.ledger.record("validator", "validate", {"algorithm": chosen}, validation)
        else:
            validationEntry = experiment.ledger.record("validator", "skipped", {}, {"status": "not validated"})
        state = "VALIDATION_FAILED" if validation and validation["status"] == "failed" else "COMPLETED"
        values = dict(spec=spec, selection=selection, algorithm=chosen, run=result, validation=validation,
                      patterns=str(output_))
        reportPath = _report.write(experiment, profileOf, spec, parameters, selection, chosen, result, evaluation,
                                   validation, {"profile": profileEntry, "selection": selectionEntry,
                                                "run": runEntry, "evaluation": evaluationEntry,
                                                "validation": validationEntry},
                                   provider=self.provider.metadata() if self.provider else None)
        experiment.move(state, "" if state == "COMPLETED" else "a validation check failed")
        return Result(experiment, state, report=str(reportPath), extra={"evaluation": evaluation}, **values)


def _providersValidate(spec):
    from PAMI.agent._providers import validate

    return validate(spec, specSchema())
