"""The Orchestrator of PAMI.agent: from a request to a validated, reproducible mining result.

An experiment moves through the states of :mod:`PAMI.agent._state`:

1. CREATED: the request becomes a typed mining specification, from the user (``spec=``) or, for a request in
   natural language, from the language model, whose answer is validated against a schema built from the registry; the
   model reads the request twice, at once and in steps, and patterns of the database decide between two readings
   (:mod:`PAMI.agent._deliberate`);
2. PROFILED: the Data Profiling agent describes the database; a kind of database that the family cannot read, or a
   missing threshold that cannot be advised, moves the experiment to REQUIRES_USER_INPUT with the reason;
3. PLANNED: the thresholds are checked against the validity constraints (``PAMI.constraints``), a missing minSup is
   advised from a sample, and the candidate algorithms are measured on samples (successive halving) or, if the
   database is small, on the whole database;
4. AWAITING_APPROVAL: in semi-autonomous mode the user approves the plan (algorithm, parameters, limits) before the
   full run; in manual mode the trial runs and minSup probes on samples are approved as well, and a GPU or Spark
   algorithm runs, in every mode, only after the user has approved it;
5. EXECUTING, EVALUATING and VALIDATING: the chosen algorithm runs on the whole database, with a goal
   (:mod:`PAMI.agent._goal`) repeatedly and within the approved budget until a run meets it; the result is summarised
   and checked by the Validation agent, independently of the algorithm and of the language model. If the
   certificate (:mod:`PAMI.agent._certify`) refutes it, the next algorithm of the ranking runs and is checked as well;
6. COMPLETED, or VALIDATION_FAILED, FAILED or CANCELLED with the reason. A completed experiment states its validation
   status: validated, partial (only partly validated, with the reason) or, when the policy disables the Validation
   agent (``Policy(validate=False)``), not validated; any unexpected error moves the experiment to FAILED.

Every tool call is in the ledger of the experiment folder, and every number of the report cites its ledger entry.
"""

import itertools
import json
import math
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from PAMI import _transactionRules, constraints
from PAMI._families import FAMILIES
from PAMI._thresholds import _plain
from PAMI.agent import (_certify, _conditions, _database, _definitions, _deliberate, _domain, _execute, _goal, _intent, _interpret, _memory,
                        _prepare, _profile, _report, _search, _select, _significance, _terms, _understand, _validate)
from PAMI.agent._registry import compatible, registry
from PAMI.agent._state import FINAL, TRANSITIONS, Experiment, Message, now, sha256, thisProcess

# kind of database of a family -> kinds of the profile it can read
_READABLE = {
    "transactional": {"transactional", "transactional or temporal"},
    "temporal": {"temporal", "transactional or temporal"},
    "utility": {"utility", "temporalUtility"},
    "fuzzy": {"fuzzy", "temporalFuzzy", "fuzzy or uncertain", "temporal fuzzy or uncertain"},
    "uncertain": {"uncertain", "temporalUncertain", "fuzzy or uncertain", "temporal fuzzy or uncertain"},
}


AUTONOMY = ("semi", "full", "manual")
TRY_SECONDS = 20                                   # of a run that only shows the model what a specification returns
MAX_REPAIRS = 2                                    # other algorithms that are tried after a refuted result
SHORT = 30                                             # seconds; for a task predicted to be shorter, one sample is enough
BACKENDS = ("cpu", "cuda", "spark")


@dataclass
class Policy:
    """What the agents may do without asking.

    Attributes
    ----------
    autonomy : str
        ``'semi'`` (default): the plan is approved before the full run; ``'full'``: runs within the budget start
        without approval; ``'manual'``: every run, trial runs included, needs approval.
    maxSeconds : float or None
        Time limit of the full run, 300 s by default, greater than 0, whether the run is approved or not; it also
        limits the run of a second algorithm that the Validation agent compares with the full run. None sets no
        limit.
    maxMemoryMB : float or None
        Memory limit of the full run, 4096 MB by default, greater than 0, whether the run is approved or not; it also
        limits every other run (the trial runs, the runs of the Parameter Advisor and of the Validation agent). None
        sets no limit.
    backends : tuple of str
        Backends that may be used (cpu, cuda, spark); GPU and Spark runs need approval in every mode: the user is asked
        once before the first such run, and the GPU and Spark algorithms are left out if the user refuses.
    targetPatterns : tuple of int
        The range of the number of patterns that the Parameter Advisor aims at when no minSup is given.
    validate : bool
        Run the Validation agent (always recommended). Without it the experiment still ends COMPLETED, but its
        reason, :meth:`Result.summary` and the report say that the result was not validated.
    trialSeconds : float
        Time limit, 60 s by default and greater than 0, of each of the short runs that precede or check the full run:
        a trial run of a candidate on a sample, a run of the Parameter Advisor that probes a minSup, and a run of the
        chosen algorithm on the sub-database of the completeness check.
    maxRounds : int
        With a goal, the largest number of runs on the whole database, 12 by default.
    budgetSeconds : float or None
        With a goal, the time limit of all these runs together, 1200 s by default; each run is also subject to
        ``maxSeconds``. The user approves the goal and this budget once, and not every run.
    certifySeconds : float or None
        Time limit, 60 s by default, of the checker that proves a result sound and complete on the full database. A
        refuted result is replaced by that of the next algorithm of the ranking that is certified. 0 or None makes no
        certificate, and only the other checks of the Validation agent remain.
    explore : bool
        Whether a request is also read in steps, in which the model tries specifications on the database, and whether
        patterns of the database decide between two readings. It needs about three times as many calls of the model.
        False reads the request at once.
    confirm : bool
        Whether the user is shown, before the mining, how a request in natural language was understood, in everyday words
        and with patterns of the database, and can correct it. Nobody is asked in the mode ``'full'``.
    tuner : bool
        Whether the knowledge of earlier runs (:mod:`PAMI.extras.tuning`) spares trials of algorithms that are predicted
        to be slow. It does not change the patterns. False measures every algorithm on samples.

    Raises
    ------
    ValueError
        If ``autonomy`` is not semi, full or manual, a limit is not a number greater than 0 (or None for
        ``maxSeconds`` and ``maxMemoryMB``), ``backends`` is empty or names another backend than cpu, cuda and
        spark, or ``targetPatterns`` is not a pair of ints ``(low, high)`` with ``1 <= low <= high``,
        or ``maxRounds`` is not an int of at least 1.
    """

    autonomy: str = "semi"
    maxSeconds: float = 300
    maxMemoryMB: float = 4096
    backends: tuple = ("cpu",)
    targetPatterns: tuple = (100, 10000)
    validate: bool = True
    trialSeconds: float = 60
    maxRounds: int = 12
    budgetSeconds: float = 1200
    certifySeconds: float = 60
    explore: bool = True
    confirm: bool = True
    tuner: bool = True

    def __post_init__(self):
        # a NumPy number (numpy.int64(300), numpy.float64(60.0)) stands for the Python int or float
        for name in ("maxSeconds", "maxMemoryMB", "trialSeconds", "maxRounds", "budgetSeconds",
                     "certifySeconds"):
            setattr(self, name, _plain(getattr(self, name)))
        if isinstance(self.targetPatterns, (tuple, list)):
            self.targetPatterns = type(self.targetPatterns)(_plain(v) for v in self.targetPatterns)
        if self.autonomy not in AUTONOMY:
            raise ValueError(f"autonomy={self.autonomy!r} is invalid: it must be one of {', '.join(AUTONOMY)}")
        for name, optional in (("maxSeconds", True), ("maxMemoryMB", True), ("trialSeconds", False),
                               ("budgetSeconds", True)):
            value = getattr(self, name)
            if value is None and optional:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"{name}={value!r} is invalid: it must be a number greater than 0"
                                 + (" (or None for no limit)" if optional else ""))
        value = self.certifySeconds = self.certifySeconds or 0
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
            raise ValueError(f"certifySeconds={value!r} is invalid: it must be a number of at least 0 (0 for no "
                             "certificate)")
        if isinstance(self.maxRounds, bool) or not isinstance(self.maxRounds, int) or self.maxRounds < 1:
            raise ValueError(f"maxRounds={self.maxRounds!r} is invalid: it must be an int of at least 1")
        backends = (self.backends,) if isinstance(self.backends, str) else tuple(self.backends)
        if not backends or set(backends) - set(BACKENDS):
            raise ValueError(f"backends={self.backends!r} is invalid: it must name one or more of "
                             f"{', '.join(BACKENDS)}")
        self.backends = backends
        target = self.targetPatterns
        if not (isinstance(target, (tuple, list)) and len(target) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in target)
                and 1 <= target[0] <= target[1]):
            raise ValueError(f"targetPatterns={target!r} is invalid: it must be a pair (low, high) of ints with "
                             "1 <= low <= high")
        self.targetPatterns = tuple(target)


def terminalApproval(request):
    """Ask for approval in the terminal; refuse when no one can answer (no interactive input)."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    print("\n" + request["summary"])
    return input("Approve? [y/N] ").strip().lower() in ("y", "yes")


def terminalChoice(asked):
    """Ask in the terminal which of two readings is meant: 1 or 2, or None if the user is not sure or cannot answer."""
    if not sys.stdin or not sys.stdin.isatty():
        return None
    print("\n" + _deliberate.questionText(asked))
    answer = input("1, 2, or Enter if you are not sure: ").strip()
    return int(answer) if answer in ("1", "2") else None


def terminalConfirm(asked):
    """Show in the terminal how the request was understood: True if the user agrees or nobody can answer, otherwise what the
    user corrects."""
    if not sys.stdin or not sys.stdin.isatty():
        return True
    print("\n" + _intent.questionText(asked))
    answer = input("Enter if it is right; otherwise say what is different: ").strip()
    return True if answer.lower() in ("", "y", "yes") else answer


class Found(dict):
    """Patterns that a search has found, ``{tuple(items): [values]}``; ``terms`` says how its terms were read."""

    terms = ()


@dataclass
class Result:
    """The outcome of :meth:`PAMIAgent.run`.

    Attributes
    ----------
    experiment : object
        The experiment (an instance of ``PAMI.agent._state.Experiment``), with its identifier ``id``, its folder
        ``folder`` and its provenance ledger ``ledger``.
    state : str
        The final state of the experiment: COMPLETED, VALIDATION_FAILED, FAILED, CANCELLED or REQUIRES_USER_INPUT.
    spec : dict or None
        The mining specification (family, output, parameters and primary objective), or None if the experiment
        stopped before one was established.
    algorithm : str or None
        The class path of the chosen algorithm, or None if none was chosen.
    patterns : str or None
        The path of the JSON Lines file with the patterns of the full run, or None if the full run did not end.
    run : dict or None
        The result of the full run (status, number of patterns, seconds, peak memory and output file), or None if
        it did not start.
    parameters : dict or None
        The parameters of that run: those of the specification, and the threshold that a goal has determined or the
        agent has advised.
    selection : dict or None
        The result of the trial runs: the ranking of the candidates, the Pareto front of runtime and memory, the
        candidates dropped with their reasons, and the consistency of their patterns on the samples.
    validation : dict or None
        The status (validated, partial or failed), the checks, the note and the numbers of recomputed and reported
        patterns, or None if the result was not validated.
    report : str or None
        The path of the report ``report.md``, written only when the full run has ended.
    reason : str
        Why the experiment stopped, or why a COMPLETED result was not validated; empty otherwise.
    extra : dict
        Further results; after a full run, ``extra["evaluation"]`` holds the statistics of the patterns and,
        if a goal was given, ``extra["goal"]`` the goal, whether it is ``met``, why the search ended and its rounds;
        if the request has conditions, ``extra["conditions"]`` holds how many patterns satisfy them;
        if the request was given in natural language, ``extra["intent"]`` holds its intent record, that is, the conditions
        of the request with their places in the specification;
        if significant patterns were requested, ``extra["significance"]`` holds alpha, the numbers of tested and
        significant patterns and the names of both files; if a raw table was prepared, ``extra["preparation"]`` lists
        the steps, and ``database.txt`` in ``folder`` is the database.
    folder : pathlib.Path
        The folder of the experiment (a read-only property, ``experiment.folder``).
    """

    experiment: Experiment
    state: str
    spec: dict = None
    algorithm: str = None
    patterns: str = None
    run: dict = None
    parameters: dict = None
    selection: dict = None
    validation: dict = None
    report: str = None
    reason: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def folder(self):
        return self.experiment.folder

    def getPatterns(self):
        """{tuple(items): [values]} of the result (empty if the experiment did not run).

        If significant patterns were requested, these are the significant ones; ``extra["significance"]`` names the
        file with their corrected p-values and the file with all patterns. If the request has conditions on the items,
        the length or the number of patterns, these are the patterns that satisfy them; ``run["output"]`` is the file
        with the complete result.
        """
        return _execute.readPatterns(self.patterns) if self.patterns else {}

    def search(self, query, knowledge=None):
        """The patterns with an item or with a combination of items.

        Parameters
        ----------
        query : str or dict
            ``"bread, milk"`` finds the patterns with both items, ``"bread | milk"`` with one of them, ``"bread, -beer"``
            without beer, ``"only: bread, milk"`` of no other items, ``"=bread, milk"`` exactly this one, ``"choc*"``
            items that begin so, and ``"bread => milk"`` rules with these sides or sequences in this order. A dict has
            the keys ``all``, ``any``, ``without``, ``only``, ``exactly`` and ``then``.
        knowledge : object or None
            What :meth:`PAMIAgent.knowledge` has returned; an item is then also found by its meaning. None takes the
            knowledge given to :meth:`PAMIAgent.run`.

        Returns
        -------
        Found
            A dict ``{tuple(items): [values]}`` in the order of the result, whose attribute ``terms`` says for which
            items every term of the query stands.
        """
        patterns = self.getPatterns()
        if not patterns:
            return Found()
        entry = registry()[self.algorithm]
        held = _search.Patterns([list(items) for items in patterns], _execute.form(entry), "uzzy" in entry["family"])
        knowledge = knowledge or self.extra.get("knowledge")
        positions, terms = held.search(query, knowledge.names() if knowledge else None)
        rows = list(patterns.items())
        found = Found(rows[position] for position in positions)
        found.terms = terms
        return found

    def summary(self):
        """A few lines on what happened."""
        lines = [f"Experiment {self.experiment.id}: {self.state}" + (f" ({self.reason})" if self.reason else "")]
        if self.spec:
            stated = ", ".join(f"{name} = {value}" for name, value in specParameters(
                self.spec.get("parameters") or {}).items())
            lines.append(f"Understood as: {self.spec.get('output', 'all')} patterns of the family "
                         f"{self.spec['family']}, with " + (stated or "no threshold given"))
        doubts = [row for row in self.extra.get("intent") or [] if row["status"] not in ("expressed", "remark")]
        if doubts:
            lines += ["Please check how the request was read:", *_intent.recordText(doubts)]
        if self.algorithm:
            lines.append(f"Algorithm: {self.algorithm}")
        if self.run and self.run.get("status") == "ok":
            lines.append(f"Patterns: {self.run['patterns']} in {self.run['seconds']:.3f} s, peak memory "
                         f"{self.run['peakMemoryMB']} MB")
        if self.extra.get("significance"):
            lines.append("Significance: " + _significance.describe(self.extra["significance"]))
        if self.extra.get("conditions"):
            lines.append("Shown: " + _conditions.outcome(self.extra["conditions"]))
        if self.extra.get("goal"):
            goal = self.extra["goal"]
            lines.append(f"Goal: {_goal.describe(goal['goal'])}: {'met' if goal['met'] else 'NOT met'} after "
                         f"{len(goal['rounds'])} rounds ({goal['why']})")
        if self.validation:
            lines.append(f"Validation: {self.validation['status']}, certificate: "
                         f"{self.validation.get('certificate', 'none')}"
                         + (f" ({self.validation['note']})" if self.validation.get("note") else ""))
        elif self.run and self.run.get("status") == "ok":
            lines.append("Validation: not validated (disabled by the policy)")
        if self.report:
            lines.append(f"Report: {self.report}")
        return "\n".join(lines)


def _excludedReasons(excluded):
    """The reasons why the candidates ``{class path: message}`` were left out, each reason given once with the
    names of the algorithms that it concerns, e.g. ``Apriori, FPGrowth: minSup=1.5 is invalid: ...``. A message that
    starts with the name of its algorithm, as that of :class:`PAMI.constraints.InvalidParameterError` does, loses
    the name and its final period, so that neither is repeated."""
    reasons = {}
    for algorithm, why in excluded.items():
        name = algorithm.rsplit(".", 1)[-1]
        text = str(why)
        if text.startswith(f"{name}: "):
            text = text[len(name) + 2:]
        reasons.setdefault(text.rstrip(". "), []).append(name)
    return "; ".join(f"{', '.join(names)}: {text}" for text, names in reasons.items())


# constructor parameters that are limits or options of a run, not thresholds of the mining task
_NOT_TASK = {"timeout", "memoryLimitMB", "keepCandidates", "verbose"}


def thresholdNames(entries=None):
    """The names of the parameters of the registry's algorithms that a specification may set."""
    from PAMI.agent._registry import NOT_THRESHOLDS

    entries = entries or registry()
    return sorted({p["name"] for entry in entries.values() for p in entry["parameters"]}
                  - set(NOT_THRESHOLDS) - set(_execute.DATABASE_PARAMETERS) - _NOT_TASK)


def _number(value):
    """A threshold as a number; the command line and the chat give it as a text."""
    value = _plain(value)
    if not isinstance(value, str):
        return value
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value                                   # the check of the thresholds says what is wrong


def _isFinite(value):
    """Whether a threshold is a number that can be multiplied; the check of the thresholds refuses every other value."""
    value = _number(value)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _whole(value):
    """An integer if ``value`` is one, up to the rounding of floating-point numbers."""
    return round(value) if math.isfinite(value) and abs(value - round(value)) < 1e-9 * max(1, abs(value)) else value


def specSchema():
    """The JSON Schema of a mining specification, with the families, outputs and threshold names of the registry.

    The thresholds are an array of ``{"name", "value"}`` objects rather than an object with free keys, since the
    structured outputs of a model API can produce only the properties that a schema declares, and every object must
    forbid other properties. :func:`specParameters` turns the array into a dict.
    """
    entries = registry()
    return {
        "type": "object",
        "properties": {
            "family": {"type": "string", "enum": sorted({e["family"] for e in entries.values()})},
            "output": {"type": "string", "enum": sorted({e["output"] for e in entries.values()})},
            "parameters": {"type": "array", "items": {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": thresholdNames(entries)},
                               "value": {"anyOf": [{"type": "number"}, {"type": "string"}]}},
                "required": ["name", "value"],
                "additionalProperties": False}},
            "primary": {"anyOf": [{"type": "string", "enum": ["runtime", "memory"]}, {"type": "null"}]},
            "goal": {"anyOf": [_goal.SCHEMA, {"type": "null"}]},
            "conditions": {"anyOf": [_conditions.SCHEMA, {"type": "null"}]},
            "significant": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
            "alpha": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "missing": {"type": "array", "items": {"type": "string"}},
            "unsupported": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "previous": {"type": "boolean"},
        },
        "required": ["family", "output", "parameters", "primary", "missing"],
        "additionalProperties": False,
    }


def specParameters(parameters):
    """The thresholds of a specification as a dict, from the array of :func:`specSchema` or from a dict.

    Raises
    ------
    ValueError
        If a threshold is given twice.
    """
    if isinstance(parameters, dict):
        return dict(parameters)
    found = {}
    for item in parameters:
        if item["name"] in found:
            raise ValueError(f"the threshold {item['name']} is given twice")
        found[item["name"]] = item["value"]
    return found


def plainParameters(parameters):
    """The thresholds with every NumPy number (``numpy.int64``, ``numpy.float32``, ...) replaced by the Python int or
    float it stands for, as the algorithms read it (:func:`PAMI._thresholds._plain`), so that the specification can
    be checked, recorded and passed to the run as JSON."""
    return {name: _plain(value) for name, value in parameters.items()}


_HEADER = "first line that may be a header"


def _userSpecSchema():
    """The schema of a specification given by the user, whose thresholds may also be a dict."""
    schema = specSchema()
    schema["properties"]["parameters"] = {"anyOf": [{"type": "object"}, schema["properties"]["parameters"]]}
    return schema


_SPEC_SYSTEM = """You turn a pattern-mining request into a mining specification for the PAMI library. Choose the \
family of patterns and the output (all, closed, maximal, topk) that the request asks for, from the lists given; \
put only the thresholds that the user states into "parameters", as a list of {"name", "value"} objects with PAMI's \
parameter names (minSup, maxPer, minPS, minUtil, k, ...); an int is a count and a float a proportion. Never \
invent a threshold: list a required threshold that the user did not state in "missing". "goal" is null unless the \
user says how many patterns the result should have, such as "about 20" (minPatterns 15, maxPatterns 25) or "at most \
50" (maxPatterns 50); minLength is the number of items that a counted pattern must have. A number of occurrences is a \
threshold and not a goal. "conditions" is null unless the user wants to see only some of the patterns; it selects from \
the complete result, so that the thresholds stay as they are. Its "items" is a search text, such as "bread, milk" (with \
both items), "bread | milk" (with one of them), "bread, -beer" (with bread, without beer) or "only: bread, milk" (no other \
items), with the names as the user writes them; "minLength" and "maxLength" are numbers of items; "top" is how many of the \
strongest patterns to show, among those that satisfy the thresholds. "unsupported" is null, unless the request limits \
which transactions or rows of the data are used, or combines several mining tasks: no other field can say this, so \
quote that part of the request here. A sentence that defines the patterns or a measure, that says what is counted or from \
when to when, or that describes the columns limits nothing and never belongs there. "significant" is true only if the \
request speaks of chance or of statistical significance; "alpha" is the significance level if the user states one, \
otherwise null. "primary" is memory if the \
user asks to save memory, otherwise runtime. "lastExperiment" is the last experiment of the user, if there is one. Set \
"previous" to true only if the request refers to it, such as "the same as last time, but ..."; then repeat its family \
and output unless the request changes them, and put only the thresholds that change into "parameters". In this case, \
null for "primary", "significant", "goal", "conditions" or "alpha" keeps the setting of that experiment; for example, "significant" is \
false only if the user no longer wants the restriction to significant patterns."""


class PAMIAgent:
    """A semi-autonomous, multi-agent pattern miner on top of PAMI.

    Parameters
    ----------
    provider : ModelProvider or None
        The language model that reads requests in natural language; not needed when the specification is given.
    policy : Policy or None
        What may run without approval.
    approve : collections.abc.Callable or None
        ``approve(request) -> bool`` for the approval gates; by default the terminal is asked, and without an
        interactive terminal every gated step is refused.
    choose : collections.abc.Callable or None
        ``choose(question) -> 1, 2 or None`` is asked if a request can be read in two ways, unless the autonomy is
        ``full``. The question has the two readings in words (``options``), the ``numbers`` of patterns that they return
        and ``cases``, patterns that only one of them returns. None means that the user is not sure; the language model
        then decides. By default the terminal is asked if ``approve`` is not given, and nobody otherwise.
    confirm : collections.abc.Callable or None
        ``confirm(question) -> True, None or str`` is asked before the mining whether a request in natural language was
        understood, unless the autonomy is ``full``. The question has a ``summary`` in everyday words, the ``record`` of the
        conditions of the request with their places in the specification, and ``examples``, patterns of the database that are
        shown or not shown only because of this reading. A text is a correction, which is read together with the request, at
        most twice; True or None continues. By default the terminal is asked if ``approve`` is not given, and nobody
        otherwise.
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

    def __init__(self, provider=None, policy=None, approve=None, folder=None, choose=None, confirm=None):
        self.provider = provider
        self.policy = policy or Policy()
        self.approve = approve or terminalApproval
        self.choose = choose or (None if approve else terminalChoice)
        self.confirm = confirm or (None if approve else terminalConfirm)
        self.folder = Path(folder) if folder else _memory.defaultFolder()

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

    @staticmethod
    def _others(selection, chosen):
        """The other candidates of the ranking, and then those that were only slower, that are defined to return the
        same patterns and measures."""
        entries = registry()
        return [a for a in [*(row["algorithm"] for row in selection["ranking"]), *selection.get("slower", [])]
                if a != chosen and _definitions.sameDefinition(entries[chosen], entries[a])]

    @staticmethod
    def _validationRuns(entry, others):
        """The runs of the validation of ``entry`` in words, or None if it makes none: the second implementation
        (``others[0]``) on the full database, and the algorithm on sub-databases, compared with plain enumeration."""
        runs = []
        if others:
            runs.append(f"a second implementation ({others[0].rsplit('.', 1)[-1]}) on the full database")
        if entry["family"] != "AssociationRules":                         # rules are checked without another run
            runs.append(f"{entry['name']} on sub-databases, compared with plain enumeration")
        if others and _certify.covers(entry):
            runs.append(f"if the exact check refutes the result, up to {min(len(others), MAX_REPAIRS)} other "
                        "algorithms on the full database")
        return ", and ".join(runs) or None

    def _gate(self, experiment, summary, details):
        """An approval gate; records the request and the decision."""
        request = {"summary": summary, "details": details}
        entry = experiment.ledger.record("orchestrator", "approvalRequest", details, None)
        self._send(experiment, "orchestrator", "approvalRequest", request, receiver="user", evidence=[entry])
        approved = bool(self.approve(request))
        experiment.ledger.record("user", "approval", {"request": entry}, {"approved": approved})
        return approved

    def _specification(self, experiment, objective, spec, profileOf, overrides=None, kept=None,
                       database=None, corrections=0):
        """The mining specification: the user's, or one the model derives from the request; the thresholds of
        ``overrides`` replace those of the model. ``kept`` is the last experiment, to which a request may refer,
        and ``database`` the file and the separator of a database that is no raw table."""
        overrides = plainParameters(overrides) if overrides else overrides
        if spec is not None:
            spec = dict({"output": "all", "parameters": {}, "primary": "runtime", "goal": None, "significant": False,
                         "alpha": None, "conditions": None, "missing": []}, **spec)
            if isinstance(spec["parameters"], dict):
                spec["parameters"] = plainParameters(spec["parameters"])
            else:
                spec["parameters"] = [dict(item, value=_plain(item["value"])) if isinstance(item, dict) else item
                                      for item in spec["parameters"]]
            problems = _providersValidate(spec, _userSpecSchema())
            if problems:
                raise ValueError("invalid specification: " + "; ".join(problems))
            spec["parameters"] = dict(specParameters(spec["parameters"]), **(overrides or {}))
            experiment.ledger.record("user", "specification", {}, spec)
            return spec
        if self.provider is None:
            raise ValueError("a request in natural language needs a provider; or give spec={...}")
        if not _terms.mayUse(self.provider):
            raise ValueError(_terms.notAllowed(self.provider))
        # the families come first, since they are the same in every request: a model can keep them in its cache
        context = {"families": _understand.menu(self.policy.backends), "outputs": _understand.OUTPUTS,
                   "database": {key: profileOf.get(key) for key in ("kind", "transactions", "items", "averageLength",
                                                                    "density", "temporal")}, "request": objective}
        if kept:
            context["lastExperiment"] = dict({name: kept["spec"].get(name) for name in (
                "family", "output", "goal", "conditions", "primary", "significant", "alpha")}, parameters={
                    name: value for name, value in kept["parameters"].items() if not isinstance(value, str)})
        first = {"role": "user", "content": json.dumps(context, default=str)}

        def ask(messages):
            asked = [dict(first, content=first["content"] + "\n\n" + messages)] if isinstance(messages, str) else \
                [first, *messages]
            answer = self.provider.structured(asked, specSchema(), system=_SPEC_SYSTEM)
            experiment.ledger.record("planner", "specification", {"request": objective, "provider":
                                     self.provider.metadata(), "messages": len(asked)}, answer)
            return answer

        def plain(answer):
            """The answer with a dict of thresholds, a length that is no threshold of the family as a condition, and
            without conditions that exclude nothing."""
            stated = {name: _understand.number(value) for name, value in plainParameters(specParameters(
                answer["parameters"])).items() if not _understand.isEmpty(value)}
            stated = _understand.asStated(stated, objective, profileOf.get("transactions"))
            wanted = {name: value if name == "items" else _understand.number(value) for name, value in dict(
                answer.get("conditions") or {}).items() if not _understand.isEmpty(value)}
            goal = answer.get("goal")
            if goal:                                                    # a goal without a number of patterns is none
                goal = {name: _understand.number(value) for name, value in goal.items()
                        if not _understand.isEmpty(value)}
                goal = goal if {"minPatterns", "maxPatterns"} & set(goal) else None
            thresholds = {parameter["name"] for entry in registry().values() if entry["family"] == answer["family"]
                          for parameter in entry["parameters"]}
            for name in ("minLength", "maxLength"):
                if name in stated and name not in thresholds:
                    value = stated.pop(name)
                    wanted[name] = wanted.get(name) or (_whole(value) if isinstance(value, (int, float)) else value)
            absent = _understand.reallyMissing(answer, stated, self.policy.backends)
            return dict(answer, parameters=stated, conditions=_conditions.normalize(wanted), goal=goal, missing=absent)

        def unfit(found):
            """Why a specification does not fit the database, for the model that has chosen it."""
            needs, kind = FAMILIES[found["family"]][1], profileOf.get("kind")
            why = []
            if _understand._reading(found) in experiment.rejected:
                why.append(_intent.refusal(found, self.policy.backends))
            if kind != "raw table" and needs in _READABLE and kind not in _READABLE[needs]:
                why.append(f"{found['family']} reads {needs} databases, but the kind of this database is {kind}: "
                           "choose the family whose definition and whose kind of database fit")
            if kind != "raw table" and database is not None:
                why += [f"no item of the database is called {term!r}, or has it as a part of its name. If it is no "
                        "item, leave it out" for term in _conditions.absent(found["conditions"], *database)]
            return why

        def read(answer):
            """The answer as it will be used, with the thresholds of the user."""
            answer = plain(answer)
            return dict(answer, parameters=dict(answer["parameters"], **(overrides or {})))

        # the thresholds that the user gave apart from the request stand before a correction, which may replace them
        said, mark, later = objective.partition(_intent.CORRECTION)
        request = said + "".join(f" {value}" for value in (overrides or {}).values()) + mark + later
        experiment.traces, experiment.results = {}, {}

        def direct():
            """The reading of the request at once."""
            answer = _understand.understand(
                ask, request, read, self.policy.backends, lambda problems, answer: experiment.ledger.record(
                    "orchestrator", "correction", {"problems": problems}, answer), unfit)
            return _understand.reread(
                ask, answer, read, self.policy.backends, lambda readings, answer: experiment.ledger.record(
                    "orchestrator", "readings", {"readings": readings}, answer))

        explore = self.policy.explore
        if explore and database is not None and self.policy.autonomy == "manual":     # it runs algorithms on the data
            explore = self._gate(experiment, "Read the request also in steps, in which the model tries specifications? "
                                 f"Each trial is a run on the whole database of at most {TRY_SECONDS} s.", {"explore": True})
        found = self._deliberated(experiment, direct, read, unfit, request, first, database, bool(kept)) \
            if explore else direct()
        found = plain(found)
        left = (found.pop("unsupported", None) or "").strip()
        limited = left if profileOf.get("selects") and not _understand.isEmpty(left) else None
        if not limited and not _understand.isEmpty(left):         # an answer without this part would look complete
            raise ValueError(f"PAMI Agent cannot do this part of the request: {left!r}. Prepare a file with only the "
                             "transactions that are meant, or make one request for every task")
        if found.pop("previous", False) and kept:
            # the model states only what changes: null and an empty list or object are no change
            changes = {name: value for name, value in found.items() if value not in (None, [], {})}
            changes.setdefault("parameters", {})
            found = _memory.merge(kept, changes, _goal.CONTROLS)
            experiment.ledger.record("orchestrator", "recall", {"experiment": kept["id"], "changes": changes}, found)
        elif profileOf.get("recalled"):
            raise ValueError("no database was given, and the request does not refer to the last experiment")
        found["primary"] = found.get("primary") or "runtime"
        if overrides:
            found["parameters"].update(overrides)
            found["missing"] = [name for name in found.get("missing", []) if name not in overrides]
            experiment.ledger.record("user", "thresholds", {"overrides": dict(overrides)}, found)
        rows = experiment.traces.get(_understand._reading(found)) or next(reversed(experiment.traces.values()), None)
        experiment.intent = _intent.record(found, rows, request)
        experiment.ledger.record("orchestrator", "intent", {"matched": rows is not None}, experiment.intent)
        corrected = self._confirmed(experiment, found, request, database) if spec is None else None
        if corrected:
            experiment.rejected.append(_understand._reading(found))     # it is not accepted a second time
        if corrected and corrections < _intent.CORRECTIONS:
            objective = f"{objective} {corrected}" if mark else objective + _intent.CORRECTION + corrected
            return self._specification(experiment, objective, None, profileOf, overrides, kept, database, corrections + 1)
        if corrected:
            raise _understand.Ambiguous(f"the request was not understood after {corrections} corrections. State the kind of "
                                        "patterns and every threshold, or give the specification")
        if limited:                               # the plan of what to read from the company database can say it
            found["selection"] = limited
        return found

    def _confirms(self):
        """Whether a user reads how the request was understood, and can correct it, before anything is mined."""
        return bool(self.confirm and self.policy.confirm and self.policy.autonomy != "full" and (
            self.confirm is not terminalConfirm or sys.stdin and sys.stdin.isatty()))

    def _confirmed(self, experiment, spec, request, database):
        """What the user corrects after reading how the request was understood, or None."""
        if not self._confirms():
            return None
        mine, others = None, []
        # in the mode manual, no algorithm runs on the data before it is approved
        if database and self.policy.autonomy != "manual" and not spec["missing"] and not spec.get("goal"):
            def tried(one):
                key = _understand._reading(one)
                if key not in experiment.results:
                    experiment.results[key] = self._tried(experiment, one, database, len(experiment.results) + 1)
                return experiment.results[key]
            mine = tried(spec)
            if isinstance(mine, dict):
                others = [(other, tried(other)) for other in _intent.neighbours(spec, request, self.policy.backends)]
        shown = _intent.examples(mine, [pair for pair in others if isinstance(pair[1], dict)]) if others else []
        asked = _intent.question(spec, experiment.intent, shown, len(mine["patterns"]) if isinstance(mine, dict) else None)
        reply = self.confirm(asked)
        experiment.ledger.record("user", "confirmation", {key: asked[key] for key in ("summary", "examples", "number")},
                                 {"reply": reply})
        return reply.strip() or None if isinstance(reply, str) else None

    def _tried(self, experiment, spec, database, number):
        """The patterns of a specification on the whole database, for a comparison of two readings: a dict with
        ``patterns``, ``columns``, ``of`` and the ``entry``, or a text that says why there are none."""
        parameters = dict(spec["parameters"])
        reason = "no algorithm accepts it"
        for entry in _deliberate.candidatesOf(spec, self.policy.backends)[:3]:
            target = experiment.path(f"reading-{number}.jsonl")
            try:
                result = _execute.run(entry["id"], database[0], parameters, target, database[1],
                                      min(self.policy.trialSeconds, TRY_SECONDS), self.policy.maxMemoryMB, keepKeys=True)
            except _execute.ExecutionError as error:
                reason = str(error)
                continue
            experiment.ledger.record("explorer", "try", {"algorithm": entry["id"], "parameters": parameters}, {
                key: result.get(key) for key in ("status", "patterns", "seconds", "message")})
            if result["status"] == "ok":
                of = result["patterns"]
                if spec.get("conditions"):
                    selected = target.with_name(f"reading-{number}-selected.jsonl")
                    _conditions.select(target, selected, spec["conditions"], entry, *database)
                    target = selected
                return {"patterns": _execute.readPatterns(target), "columns": result.get("columns"), "of": of,
                        "entry": entry}
            reason = f"the run ended with {result['status']}" + (f": {result['message']}" if result.get("message") else "")
        return reason

    def _deliberated(self, experiment, direct, read, unfit, request, first, database, repeated):
        """The answer of the model after a second, stepwise way to it (:mod:`PAMI.agent._deliberate`), and after a
        decision with patterns from the database if the two ways lead to different specifications."""
        note = lambda action, arguments, result: experiment.ledger.record("explorer", action, arguments, result)
        backends, results, raised = self.policy.backends, experiment.results, []

        def tried(spec):
            key = _understand._reading(spec)
            if key not in results:
                results[key] = self._tried(experiment, spec, database, len(results) + 1) if database else \
                    "it is a raw table, so that nothing can be tried before it is prepared"
            return results[key]

        def problemsOf(answer):
            """``(specification or None, problems, open)``; open: a value is missing or a part is not possible."""
            try:
                spec = read(answer)
            except ValueError as error:
                return None, [str(error)], False
            open_ = bool(spec.get("missing")) or not _understand.isEmpty(answer.get("unsupported"))
            return spec, _understand.problems(spec, backends) + unfit(spec), open_

        def trial(answer):
            spec, wrong, open_ = problemsOf(answer)
            if wrong:
                return False, "; ".join(wrong[:6])
            doubts = [doubt for doubt in _understand.unstated(spec, request) if doubt not in raised]
            if doubts:                                  # a question and no error: the number may be written as a word
                raised.extend(doubts)
                return None, "; ".join(doubts) + ". If it is stated, give the same specification again"
            idle = _understand.unused(spec, request)
            text = "it passes the checks" + (f", but does not use the numbers {', '.join(idle)} of the request" if idle
                                             else "")
            if open_:
                return True, text + "; it cannot be run, because it says that something is missing or not possible"
            result = tried(spec)
            return True, text + "; " + (_deliberate.outcome(result) if isinstance(result, dict) else result)

        schema = _deliberate.stepSchema(specSchema())
        ask = lambda messages, wanted=schema: self.provider.structured(
            [dict(first, content=first["content"] + "\n\n" + messages[0]["content"]), *messages[1:]], wanted,
            system=_SPEC_SYSTEM)
        fresh = lambda text, wanted: ask([{"role": "user", "content": text}], wanted)
        answer = self._settled(direct, ask, fresh, note, tried, trial, problemsOf, request, database, repeated)
        if answer.get("previous") and repeated:
            return answer                               # it states only what changes in the last experiment
        return self._reviewed(answer, fresh, note, tried, trial, problemsOf, request, database, experiment.traces)

    def _reviewed(self, answer, fresh, note, tried, trial, problemsOf, request, database, traces):
        """The answer after two checks: every condition of the request has its place in the specification, and no condition
        of the specification lacks words in the request; and a case confirms the choice between closed and maximal
        patterns. ``traces`` receives what the model has matched, for the intent record."""
        spec, wrong, open_ = problemsOf(answer)
        if spec is None or wrong or open_:
            return answer                               # the reason is reported, or the user is asked
        for rival in _deliberate.rivals(spec, request, self.policy.backends) if database else ():
            if problemsOf(dict(answer, family=rival["family"], parameters=[
                    {"name": name, "value": value} for name, value in rival["parameters"].items()]))[1]:
                continue                                # such as a reading that the user has rejected
            results = [tried(one) for one in (spec, rival)]
            if not all(isinstance(result, dict) for result in results) or \
                    results[0]["patterns"].keys() == results[1]["patterns"].keys():
                continue                                # it cannot be run, or makes no difference here
            chosen = self._judged((spec, rival), (None, None), fresh, note, tried, database)
            note("decision", {"reason": "the nearest other definition", "family": rival["family"]},
                 {"chosen": {0: "unchanged", 1: "corrected", None: "unchanged, not clear"}[chosen]})
            if chosen:
                answer = dict(answer, family=rival["family"], parameters=[
                    {"name": name, "value": value} for name, value in rival["parameters"].items()])
                spec = problemsOf(answer)[0] or spec
            break                                       # only the nearest one: every judgement costs two requests

        def traced(one):
            rows = _deliberate.traceRows(fresh, one, lambda found: note("trace", {}, found))
            traces[_understand._reading(one)] = rows
            return [row["quote"] for row in rows or [] if row["place"] == "nowhere"]

        left = traced(spec) + [f"the number {number}" for number in _understand.unused(spec, request)]
        added = _intent.additions(spec, traces[_understand._reading(spec)], request)
        if left or added:
            other, theirs, wrong = None, (None, [], False), []
            for _ in range(2):                          # the second time with the reason why the first cannot be run
                try:
                    other = fresh("The request was read as the specification " + json.dumps(answer) + ("\nThese conditions of "
                                  "the request have no place in it: " + "; ".join(map(repr, left)) + ". " + _understand.PLACES
                                  if left else "") + ("\nThese parts of it have no words in the request: " + "; ".join(added)
                                  + ". Leave out what the user has not asked for." if added else "")
                                  + " Answer with the complete JSON object of the specification that fulfils them as well, or "
                                  "with the same one if they follow from the definition of the family." + "".join(
                                      f" Your last answer {json.dumps(other)} cannot be run: {'; '.join(wrong)}."
                                      for _ in wrong[:1]), specSchema())
                    other.pop("previous", None)
                    theirs = problemsOf(other)
                except Exception:                       # noqa: BLE001 - the specification stays as it is
                    theirs = (None, [], False)
                    break
                wrong = theirs[1]
                note("correction", {"conditions": left, "additions": added, "problems": wrong}, other)
                if not wrong:
                    break
            if theirs[0] and not theirs[1] and not theirs[2] and trial(other)[0] is not False and \
                    _understand._reading(theirs[0]) != _understand._reading(spec):
                chosen = self._judged((spec, theirs[0]), (None, None), fresh, note, tried, database)
                if chosen is None and not left:
                    chosen = 0                          # nothing that the user has said is lost
                if chosen is None and len(traced(theirs[0]) + _understand.unused(theirs[0], request)) < len(left):
                    chosen = 1                          # it fulfils more of the request
                note("decision", {"reason": "a condition had no place", "conditions": left},
                     {"chosen": {0: "unchanged", 1: "corrected", None: "none"}[chosen]})
                if chosen is None and not self._confirms():
                    raise _understand.Ambiguous(f"the request can be read in more than one way: it is not clear whether "
                                                f"{'; '.join(left)!r} is fulfilled by " + _understand.meaning(
                                                    spec["family"], spec["output"], spec["parameters"], spec.get("conditions")))
                if chosen:
                    answer, spec = other, theirs[0]
        idle = _understand.unused(spec, request)
        if idle and not self._confirms():               # an answer without this number would look complete
            raise _understand.Ambiguous(f"the request has the number{'s' * (len(idle) > 1)} {', '.join(idle)}, but the "
                                        "specification does not use it: " + _understand.meaning(
                                            spec["family"], spec["output"], spec["parameters"], spec.get("conditions"))
                                        + " State what the number means, or leave it out")
        if _intent.CORRECTION in request:               # the user has seen the output, and a correction may exclude a term
            return answer
        named = [output for output in _deliberate.SIBLING if _deliberate.says(request, output)]
        if len(named) == 1 and spec["output"] in _deliberate.SIBLING:       # the request has the term itself
            answer = dict(answer, output=named[0])
        elif spec["output"] in _deliberate.SIBLING and _understand.thresholdsOf(
                spec["family"], _deliberate.SIBLING[spec["output"]], self.policy.backends):
            closed = tried(dict(spec, output="closed", conditions=None)) if database else None
            output = _deliberate.probe(fresh, spec["output"], closed if isinstance(closed, dict) else None,
                                       lambda case, found: note("probe", case, found))
            if output != spec["output"]:
                note("decision", {"reason": "a case speaks against the output"}, {"chosen": output})
                answer = dict(answer, output=output)
        return answer

    def _judged(self, specs, stops, fresh, note, tried, database, userFirst=False):
        """0 or 1, the specification that the user or the model chooses with patterns that only one of them returns, or
        None; ``stops`` are the parts of the request that the readings call impossible.

        The user knows the intention better than a model, but should not be asked too often: first if ``userFirst``, and
        otherwise only if the model gives two different answers to the question in both orders."""
        found = [tried(spec) if not spec["missing"] and not stop else None for spec, stop in zip(specs, stops)]
        both, models = all(isinstance(result, dict) for result in found), {}

        def measure(which, items):
            """The measures of a pattern under the definition of a reading, also if it does not satisfy it."""
            try:
                if which not in models:
                    entry = found[which]["entry"]
                    models[which] = _definitions.model(entry, *_definitions.read(entry, database[0], database[1]),
                                                       specs[which]["parameters"], database[1])
                verdict = models[which].evaluate(items)
                return verdict and verdict.values
            except Exception:                           # noqa: BLE001 - the witness is shown without them
                return None

        def user():
            """The answer of the user, or None."""
            if not self.choose or self.policy.autonomy == "full" or any(stops) or any(spec["missing"] for spec in specs):
                return None
            asked = _deliberate.question([_deliberate.reading(spec) for spec in specs], found if both else None, measure)
            choice = self.choose(asked)
            choice = choice - 1 if choice in (1, 2) and not isinstance(choice, bool) else None
            note("askUser", asked, {"chosen": choice})
            return choice

        if userFirst:
            chosen = user()
            if chosen is not None:
                return chosen
        lines = _deliberate.witnesses(*found, measure) if both else []
        chosen = _deliberate.decide(
            lambda text: fresh(text, _deliberate.CHOICE),
            [_deliberate.reading(spec, stop) for spec, stop in zip(specs, stops)],
            (lambda order: _deliberate.differences(*found, lines, order)) if both else None,
            lambda order, choice: note("judge", {"order": list(order), "witnesses": len(lines)}, choice))
        return user() if chosen is None and not userFirst else chosen

    def _settled(self, direct, ask, fresh, note, tried, trial, problemsOf, request, database, repeated):
        """The answer on which the reading at once and the stepwise one agree, or the one that the decision chooses."""
        failure, answer = None, None
        backends = self.policy.backends
        try:
            answer = direct()
        except Exception as error:                      # noqa: BLE001 - the other way may still lead to an answer
            failure = error
        if answer is not None and answer.get("previous") and repeated:
            return answer
        other = _deliberate.explore(ask, trial, backends, record=lambda step, seen: note("step", step, {"seen": seen}))
        if other is None:
            if failure:
                raise failure
            return answer
        other.pop("previous", None)
        mine = problemsOf(answer) if answer is not None else (None, ["none"], False)
        if mine[0] is None or mine[1]:                  # only the stepwise way led to a specification
            note("decision", {"reason": "the first reading cannot be run"}, {"chosen": "stepwise"})
            return other
        theirs = problemsOf(other)
        stops = [part if not _understand.isEmpty(part) else None for part in (
            answer.get("unsupported"), other.get("unsupported"))]
        same = _understand._reading(mine[0]) == _understand._reading(theirs[0])
        if same and bool(stops[0]) == bool(stops[1]) and set(mine[0]["missing"]) == set(theirs[0]["missing"]):
            note("decision", {"reason": "both readings agree"}, {"chosen": "both"})
            return answer
        if mine[0]["missing"] and theirs[0]["missing"]:  # whatever the family, the user is asked for a value
            note("decision", {"reason": "both readings lack a value"}, {"chosen": "direct"})
            return answer
        for one, two, value in ((mine, theirs, answer), (theirs, mine, other)):
            invented = [name for name in one[0]["missing"] if name in two[0]["parameters"]]
            if one[0]["family"] == two[0]["family"] and invented and all(any(f"for {name};" in doubt for doubt in
                                                                          _understand.unstated(two[0], request)) for name in invented):
                note("decision", {"reason": f"the request has no value for {', '.join(invented)}"}, {"chosen": "missing"})
                return value
        found = [tried(one[0]) if not one[2] else None for one in (mine, theirs)]
        both = all(isinstance(result, dict) for result in found)
        if both and found[0]["patterns"].keys() == found[1]["patterns"].keys() and found[0]["patterns"]:
            note("decision", {"reason": "both readings return the same patterns"}, {"chosen": "direct"})
            return answer
        chosen = self._judged((mine[0], theirs[0]), stops, fresh, note, tried, database, userFirst=True)
        if chosen is None and not any(stops) and not mine[2] and not theirs[2]:
            left = [_deliberate.trace(fresh, one[0], lambda found: note("trace", {}, found)) for one in (mine, theirs)]
            if None not in left and len(left[0]) != len(left[1]):       # the one that fulfils more of the request
                chosen = int(len(left[1]) < len(left[0]))
        note("decision", {"reason": "the readings differ"}, {"chosen": {0: "direct", 1: "stepwise", None: "none"}[chosen]})
        if chosen is None and self._confirms():         # the user reads one of them in plain words and corrects it
            for one, stop, value in ((mine, stops[0], answer), (theirs, stops[1], other)):
                if one[0] and not one[1] and not one[2] and not stop:
                    note("decision", {"reason": "neither reading is clearly right"}, {"chosen": "shown to the user"})
                    return value
        if chosen is None:
            raise _understand.Ambiguous("the request can be read in more than one way: " + "; or: ".join(
                _deliberate.reading(one[0], stop) for one, stop in zip((mine, theirs), stops)))
        return (answer, other)[chosen]

    def _goalStart(self, candidates, database, profileOf, folder, goal, control, high, parameters, record):
        """A first value of the control, found on a sample of at most 2000 transactions within ``trialSeconds`` per
        run; returns {"value", "probes"} or {"error"}."""
        algorithm = next((entry for entry in candidates if entry["backend"] == "cpu"), candidates[0])["id"]
        fraction = min(1.0, 2000 / profileOf["transactions"])
        path = database if fraction >= 1 else _profile.sample(database, folder, [fraction], profileOf)[fraction]
        failure, others = [], _select.inSample(algorithm, parameters, fraction, profileOf)

        def measure(value):
            result = _execute.run(algorithm, path, dict(others, **{control: value}), folder / "advice.jsonl",
                                  profileOf["separator"], self.policy.trialSeconds, self.policy.maxMemoryMB)
            record("thresholdProbe", {"algorithm": algorithm, control: value, "sample": fraction},
                   {key: result.get(key) for key in ("status", "patterns", "seconds", "message")})
            if result["status"] == "error":
                failure.append(f"{result.get('error')}: {result.get('message')}")
                raise StopIteration
            return _goal.count(result["output"], goal["minLength"]) if result["status"] == "ok" else None

        bound = max(1, round(high * fraction))
        _, trail, _ = _goal.search(measure, goal, max(1, bound // 2), bound, 30)
        if failure:
            return {"error": failure[0]}
        value = min(trail, key=lambda step: _goal.distance(goal, step[1]))[0]
        return {"value": min(high, max(1, round(value / fraction))), "sampleFraction": round(fraction, 6),
                "probes": [{control: value, "patterns": number} for value, number in trail]}

    def _counted(self, path, goal, tester, alpha):
        """The number of patterns of a run that count for the goal."""
        if tester:
            target = path.with_name(path.stem + "-significant.jsonl")
            _significance.select(tester, path, target, alpha, self.policy.maxSeconds)
            path = target
        return _goal.count(path, goal["minLength"])

    def _pursue(self, experiment, database, separator, goal, control, high, parameters, algorithms, output,
                tester=None, alpha=None):
        """Run on the whole database until the goal is met or the budget is spent; the best run becomes the result.

        Returns the run, its ledger entry, its algorithm and parameters, and the outcome for ``extra["goal"]``. With a
        ``tester``, only the significant patterns are counted; since the correction does not depend on minSup, their
        number does not increase with minSup either.
        """
        started, algorithms, rounds, runs = time.monotonic(), list(algorithms), [], []

        def measure(value):
            attempt = dict(parameters, **{control: value})
            while True:
                limits = [self.policy.maxSeconds]
                if self.policy.budgetSeconds is not None:
                    limits.append(self.policy.budgetSeconds - (time.monotonic() - started))
                limits = [limit for limit in limits if limit is not None]
                if limits and min(limits) <= 0:
                    raise StopIteration
                target = output.with_name(f"round-{len(runs) + 1}.jsonl")
                result = _execute.run(algorithms[0], database, attempt, target, separator,
                                      min(limits) if limits else None, self.policy.maxMemoryMB)
                entry = experiment.ledger.record("executor", "run", {
                    "algorithm": algorithms[0], "parameters": attempt, "round": len(rounds) + 1}, result)
                experiment.move("EVALUATING")
                number = self._counted(target, goal, tester, alpha) if result["status"] == "ok" else None
                runs.append((number, result, entry, algorithms[0], attempt))
                experiment.ledger.record("evaluator", "judge", {"goal": goal, "run": entry},
                                         {"patterns": number, "verdict": _goal.judge(goal, number)})
                experiment.move("EXECUTING")
                if result["status"] != "ok" and len(algorithms) > 1:   # another algorithm for this and the next runs
                    algorithms.pop(0)
                    if result["status"] == "error":
                        continue
                rounds.append({"algorithm": runs[-1][3], "parameters": attempt, "patterns": number,
                               "status": result["status"], "seconds": result.get("seconds")})
                if result["status"] == "error":
                    raise StopIteration(f"{runs[-1][3].rsplit('.', 1)[-1]} stopped with an error: "
                                        f"{result.get('message')}")
                return number

        if control == "k":
            met, _, why = _goal.searchTopK(measure, goal, parameters["k"], self.policy.maxRounds, lambda: (
                runs[-1][1].get("patterns") or 0) < runs[-1][4]["k"])
        else:
            met, _, why = _goal.search(measure, goal, parameters[control], high, self.policy.maxRounds)
        if not runs:                                                    # a budget too small for a single run
            runs.append((None, {"status": "timeout", "message": why}, None, algorithms[0], parameters))
        number, result, entry, algorithm, chosen = min(runs, key=lambda run: _goal.distance(goal, run[0]))
        if result["status"] == "ok":
            shutil.copyfile(result["output"], output)
            result = dict(result, output=str(output))
        return result, entry, algorithm, chosen, {"goal": goal, "met": met, "why": why, "rounds": rounds}

    # -- the workflow ----------------------------------------------------------------------------------------------
    def knowledge(self, result, sources):
        """Read what the user knows about the data and connect it with the items of a result.

        Parameters
        ----------
        result : Result
            The result of :meth:`run`.
        sources : str, pathlib.Path or list
            Files, folders, zip files or addresses of the web: tables with one row per item, such as a price list, and
            documents about the application.

        Returns
        -------
        object
            The knowledge (an instance of ``PAMI.agent._domain.Knowledge``), also kept in ``result.extra["knowledge"]``.
            Files that could not be read are named in its attribute ``skipped`` with the reason.
        """
        documents, skipped = {}, []
        for source in [sources] if isinstance(sources, (str, Path)) else sources:
            found, left = _domain.readSource(source)
            skipped += left
            for document in found:
                documents[f"B{len(documents) + 1}"] = document
        return self._connect(result, documents, skipped)

    @staticmethod
    def _connect(result, documents, skipped=()):
        entry = registry()[result.algorithm]
        held = _search.Patterns([list(items) for items in result.getPatterns()], _execute.form(entry),
                                "uzzy" in entry["family"])
        found = _domain.Knowledge(documents, held.vocabulary, held.fuzzy)
        found.skipped = list(skipped)
        result.extra["knowledge"] = found
        result.experiment.ledger.record("user", "knowledge", {}, {
            "documents": {key: {"name": document["name"], "passages": len(document["passages"])}
                          for key, document in documents.items()},
            "describedItems": len(found.meanings), "skipped": [list(one) for one in skipped]})
        return found

    def explain(self, result, patterns=None, knowledge=None, web=False, language="en", top=5):
        """Explain what patterns mean, from the user's knowledge about the data.

        Without ``knowledge`` and ``web`` the explanation can rest only on the names of the items. PAMI does not know
        the application, so give a source whenever the names are not ordinary words.

        Parameters
        ----------
        result : Result
            The result of :meth:`run`.
        patterns : dict, list or None
            The patterns, as :meth:`Result.search` returns them, or a list of tuples of items; None takes the ``top``
            strongest patterns among those of two or more items.
        knowledge : str, pathlib.Path, list or None
            The sources, as for :meth:`knowledge`.
        web : bool
            Look the items up in Wikipedia if no source describes them. The search terms leave the computer, so that the
            approval function is asked first, in every mode.
        language : str
            The language of the Wikipedia, such as ``en`` or ``ja``.
        top : int
            The number of patterns, at most 20.

        Returns
        -------
        str
            The explanation as Markdown, also written to ``explanation.md`` in the folder of the experiment. With a
            language model, every number and citation of its text was checked; without one, it lists the measures and
            what the sources say.
        """
        if not result.patterns:
            raise ValueError("the experiment has no patterns that could be explained")
        known, experiment = result.getPatterns(), result.experiment
        if patterns is None:
            chosen = [row for row in known.items() if len(row[0]) > 1] or list(known.items())
            chosen = sorted(chosen, key=lambda row: -(row[1][0] if row[1] and isinstance(row[1][0], (int, float)) else 0))
        else:
            sets = {frozenset(items): (items, values) for items, values in known.items()}
            chosen = [(tuple(items), known[tuple(items)]) if tuple(items) in known else sets.get(frozenset(items))
                      for items in patterns]
            if None in chosen:
                raise ValueError("a pattern to explain is not in the result")
        chosen = chosen[:max(1, min(20, top if patterns is None else 20))]
        held = self.knowledge(result, knowledge) if knowledge else result.extra.get("knowledge")
        items = list(dict.fromkeys(item for row in chosen for item in row[0] if item != "=>"))
        if web:
            held = self._lookUp(result, held, items, language) or held
        provider = self.provider
        if provider is not None and not (_terms.mayUse(provider) and _terms.mayUseDocuments(provider)):
            provider = None
            experiment.ledger.record("orchestrator", "explanation", {}, {"model": "not allowed by the user"})
        found = _interpret.interpret(result, chosen, held, provider, experiment.objective, lambda answer, problems:
                                     experiment.ledger.record("interpreter", "explanation", {
                                         "provider": provider.metadata()}, {"answer": answer, "rejected": problems}))
        text = _interpret.explanationText(found, held)
        experiment.path("explanation.md").write_text("# What the patterns mean\n\n" + text, encoding="utf-8")
        return text

    def _lookUp(self, result, held, items, language):
        """Ask for the approval to look up the items that nothing describes, and add the articles to the knowledge."""
        unknown = held.about(items)["unknown"] if held else items
        names = held.names() if held else {}
        terms = {item: term for item in unknown if (term := _domain.searchTerm(names.get(item, [item])[0]))}
        terms = dict(list(terms.items())[:20])
        if not terms or not self._gate(result.experiment, "Send these search terms to Wikipedia "
                                       f"({language}): " + ", ".join(terms.values()), {"lookUp": terms}):
            return None
        document, missing = _domain.lookUp(terms, language)
        result.experiment.ledger.record("interpreter", "lookUp", {"terms": terms, "language": language}, {
            "articles": [passage["address"] for passage in document["passages"]] if document else [], "missing": missing})
        if document is None:
            return None
        documents = dict(held.documents) if held else {}
        documents[f"B{len(documents) + 1}"] = document
        return self._connect(result, documents, getattr(held, "skipped", ()))

    def run(self, objective=None, database=None, spec=None, sep=None, kind=None, parameters=None,
            preparation=None):
        """Run an experiment; returns a :class:`Result` whatever its outcome.

        An unexpected error in any step (from an algorithm, a provider or the approval function) does not propagate:
        it moves the experiment to FAILED, with the type and message of the error as the reason. An interruption
        (``KeyboardInterrupt``, ``SystemExit``) is recorded in the ledger, moves the experiment to CANCELLED and is
        raised again; a run in progress is stopped first.

        Parameters
        ----------
        objective : str or None
            The request in natural language.
        database : str, pathlib.Path, pandas.DataFrame or DatabaseSource
            The database file, a :class:`PAMI.agent.DatabaseSource` or the address of a database, such as
            ``postgresql://user@host/shop``, whose rows are read after an approval, or a DataFrame in the form that PAMI's miners read (a column ``Transactions`` of
            lists of items or of strings of items joined by ``sep``, and a column ``TS`` for a temporal database),
            which is written to ``database.txt`` in the experiment folder with ``sep`` (tab by default) and used
            from there; the ledger records that it came from a DataFrame.
        spec : dict or None
            The mining specification, instead of a request: ``family`` (e.g. ``'frequentPattern'``), ``output``
            (``'all'`` by default), ``parameters`` (thresholds, as a dict; a missing minSup is advised), ``primary``
            (``'runtime'`` or ``'memory'``), and ``goal``, a dict with ``minPatterns``, ``maxPatterns`` or both and
            optionally ``minLength``: the agent then adjusts minSup, minPS or minUtil, whichever is not given, until
            the number of patterns with at least ``minLength`` items is within the bounds. ``conditions`` selects from
            the complete result, after it was checked: a dict with ``items`` (as for :meth:`Result.search`),
            ``minLength``, ``maxLength`` and ``top``, the number of the strongest patterns to show (those
            equal to the last one are kept as well). ``previous`` repeats an
            earlier experiment, the last one (True) or the one with this id: the rest of ``spec`` then states only
            what changes, and without ``database`` the same file is mined again.
        sep, kind : str or None
            The separator and the kind of the database, if the profiler should not infer them.
        parameters : dict or None
            Thresholds given by the user with a request in natural language; they are added to the thresholds that
            the language model reads from the request and replace those of the same name. With ``spec``, they are
            added to the thresholds of the specification in the same way.
        preparation : dict or None
            How to read a raw table, that is, a csv, xlsx or parquet file with a header, or a DataFrame without the
            column ``Transactions``. Such a table is recognised and turned into a database in steps, each of which
            needs an approval, also in the mode ``full``. The options replace the recognition: ``layout`` (long,
            binary, amounts, numbered, list or attributes), ``where`` (``site=station``, the rows to use), the columns
            ``transaction``, ``item``, ``time``, ``quantity`` and ``price``,
            ``bins``, the number of ranges of a column of numbers, ``header`` (``no`` if the first line is data; the
            columns are then ``column 1``, ``column 2``, ...) and ``encoding``; with them, a file is read as a table even
            if it was not recognised. ``kind`` states that the file is no raw table.
        """
        experiment = self._new(objective or json.dumps(spec, default=str))
        running = experiment.path(_memory.RUNNING)
        running.write_text(json.dumps(thisProcess()))                  # so that nobody deletes it during the run
        try:
            return self._run(experiment, objective, database, spec, sep, kind, parameters, preparation)
        except Exception as error:                  # noqa: BLE001 - every error ends the experiment with its reason
            if not experiment.folder.is_dir():
                return Result(experiment, "CANCELLED", reason="the folder of the experiment was deleted")
            reason = f"unexpected error: {type(error).__name__}: {error}"
            if experiment.state in FINAL or experiment.state == "REQUIRES_USER_INPUT":
                experiment.ledger.record("orchestrator", "error", {"state": experiment.state}, {"reason": reason})
                return Result(experiment, experiment.state, reason=reason)
            return self._stop(experiment, "FAILED", reason)
        except BaseException as error:              # KeyboardInterrupt, SystemExit: recorded, then propagated
            reason = f"interrupted: {type(error).__name__}"
            experiment.ledger.record("orchestrator", "interrupted", {"state": experiment.state}, {"reason": reason})
            if "CANCELLED" in TRANSITIONS.get(experiment.state, ()):
                experiment.move("CANCELLED", reason)
            raise
        finally:
            running.unlink(missing_ok=True)

    def _usable(self, experiment, candidates, database, parameters, separator):
        """The candidates whose constructor accepts ``parameters``; the others are recorded in the ledger."""
        usable, excluded = [], {}
        for entry in candidates:
            try:
                _execute.arguments(entry, database, parameters, separator)
            except _execute.ExecutionError as error:
                excluded[entry["id"]] = str(error)
            else:
                usable.append(entry)
        if excluded:
            experiment.ledger.record("discovery", "excluded", {"parameters": parameters}, excluded)
        return usable, excluded

    def _tuned(self, experiment, candidates, database, profileOf, family, output, parameters, separator):
        """The candidates worth a trial according to :class:`PAMI.extras.tuning.Tuner`, and whether the task is short.

        The tuner has learned from runs on synthetic databases, and from the earlier runs of the user. It only saves
        trials: it cannot add an algorithm, and it leaves at least two, so that two implementations are still compared.
        All candidates are kept if it does not know the task. For a short task, trials on one sample are enough, since
        more of them would take longer than they save.
        """
        kinds = {"transactional", "temporal", "utility", "uncertain", "fuzzy"}
        if not self.policy.tuner or len(candidates) < 3 or profileOf["kind"] not in kinds:
            return candidates, False
        from PAMI.extras.tuning import _forAgent

        try:
            advice = _forAgent.advise(database, family, output, parameters, separator, self.folder,
                                      self.policy.maxMemoryMB)
        except (ValueError, LookupError, TypeError, OSError) as error:   # a file that the tuner cannot read is measured as before
            advice = {"reliable": False, "reason": f"{type(error).__name__}: {error}", "keep": [], "seconds": None}
        kept = sorted((entry for entry in candidates if entry["id"] in advice["keep"]),
                      key=lambda entry: advice["keep"].index(entry["id"]))   # the one predicted to be the fastest first
        unknown = [entry for entry in candidates if entry["id"] not in advice.get("known", [])]
        used = len(kept) >= 2
        experiment.ledger.record("optimizer", "tuner", {"parameters": parameters}, dict(
            advice, used=used, left=[entry["id"] for entry in (kept + unknown if used else candidates)]))
        short = bool(used and advice["seconds"] <= SHORT)
        return (kept + unknown if used else candidates), short

    def _learned(self, experiment, algorithm, parameters, result):
        """Keep the runtime of the full run in the folder of the experiment, from which the tuner learns later."""
        from PAMI.extras.tuning import _forAgent

        _forAgent.remember(experiment, algorithm, parameters, result, self.policy.maxSeconds)

    def _prepared(self, experiment, table, target, options):
        """Turn a raw table into ``database.txt`` in the experiment folder, every step after an approval.

        Returns the file, its ledger entry, the steps and the scale of the utilities;
        :class:`PAMI.agent._prepare.Refused` and :class:`PAMI.agent._prepare.PreparationError` say why there is none.
        """
        path, number = experiment.path("database.txt"), itertools.count(1)

        def approve(step):
            place = next(number)
            return self._gate(experiment, f"Preparation of {table.source}, step {place} ({step.name}): {step.summary}",
                              {"preparation": {"step": step.name, "number": place, "summary": step.summary,
                                               "required": step.required}})

        steps, scale = _prepare.prepare(table, target, path, approve, options)
        entry = experiment.ledger.record("preparer", "prepare", {"table": table.source, "columns": table.columns,
                                         "rows": len(table.rows), "target": target, "options": options},
                                         {"database": str(path), "steps": steps, "scale": scale})
        return path, entry, steps, scale

    def _extracted(self, experiment, source, target, objective, spec, preparation, selection=None):
        """The raw table that a :class:`PAMI.agent.DatabaseSource` holds for a kind of database, with the options of its
        preparation. ``selection`` is the part of the request that limits the rows; a plan without a condition is then refused. The user approves what is read, and before it, that a remote model sees the names of the columns."""
        if target not in _prepare.TARGETS:
            raise _prepare.PreparationError(f"a table can be prepared as {', '.join(_prepare.TARGETS)} database, but not as "
                                            f"{target}; convert it with PAMI.extras")
        provider = self.provider if objective and source.given is None else None
        if provider is not None and not _terms.mayUse(provider):
            provider = None
        if provider is not None and provider.remote and not self._gate(experiment, (
                f"Send the names and types of the columns, the keys and the numbers of rows of {len(source.tables())} tables of "
                f"{source} to the remote model {provider.name}, so that it can plan what to read? No row is sent. Without it, "
                "rules make the plan."), {"schema": {"database": source.url, "tables": len(source.tables())}}):
            provider = None
        plan, author = source.plan(target, objective + (f"\n(This part limits the rows: {selection!r})" if selection else "")
                                   if objective else None, provider)
        if selection and not plan["where"]:
            raise _prepare.PreparationError(f"the request limits the rows ({selection!r}), but the plan of what to read has no "
                                            "condition for it; give a plan with where",
                                            "the plan of what to read has no condition for the part of the request that "
                                            "limits the rows")
        rows, notes = source.count(plan)
        if not rows:
            raise _prepare.PreparationError(f"the plan reads no rows: {source.summary(plan)}", "the plan reads no rows")
        path = experiment.path("program.py")
        path.write_text(source.program(plan, spec), encoding="utf-8")
        details = {"database": source.url, "plan": source.written(plan), "author": author, "query": source.query(plan),
                   "rows": rows, "notes": notes, "program": str(path)}
        if not self._gate(experiment, f"{source.summary(plan, rows, notes)}\n  The program {path} does the same.",
                          {"extraction": details}):
            raise _prepare.Refused(_prepare.Step("reading the database", source.summary(plan), True))
        frame = source.extract(plan)
        experiment.ledger.record("preparer", "extract", details, {"rows": len(frame), "columns": list(frame.columns)})
        table = _prepare.fromDataFrame(frame, str(source))
        if table is None:
            raise _prepare.PreparationError("the plan needs at least two columns and one row")
        return table, dict(source.options(plan) or {}, **(preparation or {})) or None

    def _run(self, experiment, objective, database, spec, sep, kind, overrides=None, preparation=None):
        if _database.isAddress(database):
            database = _database.DatabaseSource(database)
        source = database if isinstance(database, _database.DatabaseSource) else None
        frame = _profile.isDataFrame(database)
        experiment.ledger.record("user", "request", {"objective": objective, "database": _profile.describeDataFrame(
                                 database) if frame else str(database), "spec": spec, "parameters": overrides,
                                 "policy": self.policy.__dict__}, None)
        # the terms of use are asked for once per version, and the answer does not decide whether the agent runs
        experiment.ledger.record("user", "terms", {"version": _terms.TERMS_VERSION}, {"accepted": _terms.askOnce()})
        # memory
        kept = recalled = None
        databaseScale = 1
        if spec is None or spec.get("previous"):
            wanted = (spec or {}).get("previous")
            kept = _memory.Memory(self.folder).recall(wanted if isinstance(wanted, str) else None)
            if wanted and kept is None:
                return self._stop(experiment, "REQUIRES_USER_INPUT", "there is no earlier experiment to repeat" + (
                    f" with the id {wanted}" if isinstance(wanted, str) else ""))
            if wanted:
                changes = dict(spec, parameters=dict(plainParameters(specParameters(spec.get("parameters") or {})),
                                                     **(plainParameters(overrides) if overrides else {})))
                spec, overrides = _memory.merge(kept, changes, _goal.CONTROLS), None
                experiment.ledger.record("orchestrator", "recall", {"experiment": kept["id"], "changes": changes}, spec)
            if wanted and database is not None:
                # another file of the same form, such as the next month, is read as the first one was
                same = not frame and Path(kept["database"]).suffix == Path(database).suffix
                preparation = preparation or (kept["preparation"] if same or frame else None)
                sep, kind = (sep or kept["sep"], kind or kept["kind"]) if same else (sep, kind)
                experiment.ledger.record("orchestrator", "recallOptions", {"experiment": kept["id"]},
                                         {"sep": sep, "kind": kind, "preparation": preparation})
            if database is None and kept:
                databaseScale = kept.get("databaseScale", 1)
                database, recalled = kept["database"], kept["id"]
                sep, kind, preparation = sep or kept["sep"], kind or kept["kind"], preparation or kept["preparation"]
                changed = not Path(database).is_file() or sha256(database) != kept["sha256"]
                experiment.ledger.record("orchestrator", "recallDatabase", {"experiment": recalled},
                                         {"database": database, "changed": changed})
                recalled += ", since which the file has changed" if changed else ""
        # profile
        if database is None:
            return self._stop(experiment, "REQUIRES_USER_INPUT" if spec is None else "FAILED", "no database was given")
        given = dict(database=database, sep=sep, kind=kind, preparation=preparation)
        table = steps = preparationEntry = None
        if source is not None:
            table = source                          # its rows are read when the kind of patterns is known
        elif kind is None and (spec or {}).get("output") != "binary":    # a binary miner reads a 0/1 table as it is
            try:
                if not frame:
                    table = _prepare.openTable(database, sep, preparation)
                elif "Transactions" not in [str(name) for name in database.columns]:
                    table = _prepare.fromDataFrame(database)
            except _prepare.PreparationError as error:
                return self._stop(experiment, "REQUIRES_USER_INPUT", str(error))
        if preparation and table is None:
            return self._stop(experiment, "REQUIRES_USER_INPUT", "the options of a preparation need a raw table, but "
                              "the database is given as another kind")
        header = _prepare.seemsHeader(database, sep) if not frame and table is None and kind is None else None
        if table is not None:
            # the kind of patterns decides which database is needed, so that the specification comes first
            try:
                spec = self._specification(experiment, objective, spec, {"kind": "raw table", "transactions": None if source
                                           else len(table.rows), "recalled": recalled, "selects": source is not None}, overrides, kept)
            except Exception as error:              # noqa: BLE001 - every reason is reported
                return self._stop(experiment, "REQUIRES_USER_INPUT", f"no valid specification: {error}")
            target, selection = FAMILIES[spec["family"]][1], spec.pop("selection", None)
            try:
                if source is not None:
                    table, preparation = self._extracted(experiment, source, target, objective, spec, preparation, selection)
                database, preparationEntry, steps, scale = self._prepared(experiment, table, target, preparation)
            except _prepare.PreparationError as error:
                return self._stop(experiment, "REQUIRES_USER_INPUT", str(error), spec=spec)
            except _prepare.Refused as error:
                return self._stop(experiment, "CANCELLED", str(error), spec=spec)
            asked = dict(spec, parameters=dict(spec["parameters"]))     # what is remembered: the table is scaled again
            given["scale"] = scale
            if not isinstance(given["database"], (str, Path)):         # its utilities stay multiplied in database.txt
                databaseScale = scale
            if scale != 1 and _isFinite(spec["parameters"].get("minUtil")):          # stated by the step that the user approved
                spec["parameters"]["minUtil"] = _whole(_number(spec["parameters"]["minUtil"]) * scale)
                experiment.ledger.record("preparer", "minUtil", {"scale": scale}, spec["parameters"])
            frame, sep, kind = False, "\t", None if target == "sequence" else target
        if not isinstance(given["database"], (str, Path)):              # a DataFrame ends with the program
            given = dict(database=database if table is not None else experiment.path("database.txt"),
                         sep=sep or "\t", kind=kind, preparation=None,
                         **({"scale": given["scale"]} if "scale" in given else {}))
        if frame:
            # a DataFrame is written in PAMI's text format, which every miner reads, and that file is profiled
            path = experiment.path("database.txt")
            sep = sep or "\t"
            try:
                _profile.writeDataFrame(database, path, sep)
            except (TypeError, ValueError) as error:
                return self._stop(experiment, "FAILED", f"the DataFrame cannot be written as a PAMI database: {error}")
            experiment.ledger.record("orchestrator", "dataFrame", {"dataFrame": _profile.describeDataFrame(database),
                                                                    "sep": sep}, {"database": str(path)})
            database = path
        try:
            profileOf = _profile.profile(database, sep=sep, kind=kind)
        except _profile.ProfileError as error:
            return self._stop(experiment, "FAILED", str(error))
        separator = profileOf["separator"]
        profileEntry = experiment.ledger.record("profiler", "profile", {"database": str(database)}, profileOf)
        self._send(experiment, "profiler", "result", {"kind": profileOf["kind"], "transactions":
                   profileOf["transactions"]}, evidence=[profileEntry])
        # specification
        try:
            if table is None:
                spec = self._specification(experiment, objective, spec, dict(profileOf, recalled=recalled), overrides,
                                           kept, (str(database), separator))
        except Exception as error:                  # noqa: BLE001 - every reason is reported
            return self._stop(experiment, "REQUIRES_USER_INPUT", f"no valid specification: {error}")
        if "scale" not in given:
            asked = dict(spec, parameters=dict(spec["parameters"]))
            if databaseScale != 1 and _isFinite(spec["parameters"].get("minUtil")):
                spec["parameters"]["minUtil"] = _whole(_number(spec["parameters"]["minUtil"]) * databaseScale)
                experiment.ledger.record("preparer", "minUtil", {"scale": databaseScale}, spec["parameters"])
                given["scale"] = databaseScale
        goal = None
        if spec.get("goal"):
            try:
                goal = _goal.normalize(spec["goal"])
            except ValueError as error:
                return self._stop(experiment, "REQUIRES_USER_INPUT", str(error), spec=spec)
        try:
            conditions = _conditions.normalize(spec.get("conditions"))
        except ValueError as error:
            return self._stop(experiment, "REQUIRES_USER_INPUT", str(error), spec=spec)
        alpha = None
        if spec.get("significant"):
            try:
                alpha = _significance.checkAlpha(_significance.ALPHA if spec.get("alpha") is None else spec["alpha"])
            except ValueError as error:
                return self._stop(experiment, "REQUIRES_USER_INPUT", str(error), spec=spec)
        experiment.move("PROFILED")
        family, output, parameters = spec["family"], spec["output"], dict(spec["parameters"])
        sums = {name: _number(parameters[name]) for name in ("minUtil", "minWS") if isinstance(parameters.get(name), str)}
        parameters.update(sums)
        spec["parameters"] = dict(spec["parameters"], **sums)
        if alpha:
            reason = _significance.applicable(next(e for e in registry().values() if e["family"] == family))
            if reason:
                return self._stop(experiment, "REQUIRES_USER_INPUT", f"no significance test: {reason}", spec=spec)
        databaseKind = FAMILIES[family][1]
        if profileOf["kind"] not in _READABLE.get(databaseKind, {profileOf["kind"]}):      # an algorithm may differ from its family
            databaseKind = next((entry["database"] for entry in compatible(family, output, self.policy.backends)
                                 if profileOf["kind"] in _READABLE.get(entry["database"], ())), databaseKind)
        if databaseKind == "temporal" and profileOf["kind"] == "transactional or temporal":
            # the miners of the family read the first column as timestamps: the items, the lengths and the sampling
            # (by a prefix) are those of a temporal database
            try:
                profileOf = _profile.profile(database, sep=separator, kind="temporal")
            except _profile.ProfileError as error:
                return self._stop(experiment, "FAILED", str(error))
            profileEntry = experiment.ledger.record(
                "profiler", "profile", {"database": str(database), "kind": "temporal",
                                        "reason": f"the kind was ambiguous (transactional or temporal) and {family} "
                                                  "reads temporal databases, whose first column is the timestamp"},
                profileOf)
        entryOf = next((entry for entry in registry().values() if entry["family"] == family and entry["database"] == databaseKind), None)
        if entryOf and databaseKind != "transactional" and output != "binary" and _profile.readsNoTimestamps(entryOf, profileOf["kind"]):
            # the miners of the family would take the timestamps for items
            path = experiment.path("items.txt")
            _profile.withoutTimestamps(database, path, separator)
            kinds = {"temporalUtility": "utility", "temporalFuzzy": "fuzzy", "temporalUncertain": "uncertain",
                     "temporal fuzzy or uncertain": databaseKind, "temporal": "transactional"}
            original = {"file": profileOf["file"], "sha256": profileOf["sha256"]}
            profileOf = dict(_profile.profile(path, sep=separator, kind=kinds[profileOf["kind"]]), madeFrom=original)
            profileEntry = experiment.ledger.record(
                "profiler", "withoutTimestamps", {"database": str(database), "reason": f"{family} reads no timestamps"}, profileOf)
            database = path
        if (databaseKind == "graph") != (profileOf["kind"] == "graph"):
            if databaseKind != "graph":
                return self._stop(experiment, "REQUIRES_USER_INPUT", f"{family} reads {databaseKind} databases, but "
                                  "the database is a graph database", spec=spec)
            # a graph miner reads the file as graphs: the profile counts the graphs, and the samples are whole graphs
            try:
                profileOf = _profile.profile(database, kind="graph")
            except _profile.ProfileError as error:
                return self._stop(experiment, "REQUIRES_USER_INPUT", f"{family} reads graph databases: {error}",
                                  spec=spec)
            profileEntry = experiment.ledger.record(
                "profiler", "profile", {"database": str(database), "kind": "graph",
                                        "reason": f"{family} reads graph databases"}, profileOf)
            separator = profileOf["separator"]
        if profileOf.get("blankLinesNote"):
            experiment.ledger.record("profiler", "blankLines", {"kind": databaseKind},
                                     {"blankLines": profileOf["blankLines"], "note": profileOf["blankLinesNote"],
                                      "transactions": profileOf["transactions"]})
        readable = _READABLE.get(databaseKind)
        if readable and profileOf["kind"] not in readable:
            return self._stop(experiment, "REQUIRES_USER_INPUT",
                              f"{family} reads {databaseKind} databases, but the database looks "
                              f"{profileOf['kind']}; give kind= if the profile is wrong", spec=spec)
        try:
            _transactionRules.checkRepeated(database, separator, family, output == "binary", databaseKind == "fuzzy")
        except _transactionRules.RepeatedItemError as error:
            return self._stop(experiment, "REQUIRES_USER_INPUT", f"{error}\nCorrect the database first.", spec=spec)
        candidates = compatible(family, output, self.policy.backends)
        candidates = [entry for entry in candidates if entry["database"] == databaseKind] or candidates
        if not candidates:
            return self._stop(experiment, "REQUIRES_USER_INPUT",
                              f"no available algorithm returns {output} {family} patterns on "
                              f"{', '.join(self.policy.backends)}", spec=spec)
        unknown = _conditions.absent(conditions, database, separator)
        if unknown:                                                     # an empty answer would look like a finding
            return self._stop(experiment, "REQUIRES_USER_INPUT", "the database has no item "
                              f"{', '.join(map(repr, unknown))}, which the conditions name", spec=spec)
        if header:
            profileOf = dict(profileOf, problems=dict(profileOf.get("problems") or {}, **{_HEADER: 1}))
        experiment.ledger.record("discovery", "candidates", {"family": family, "output": output},
                                 [entry["id"] for entry in candidates])
        # thresholds
        required = sorted({name for entry in candidates for name in entry["thresholds"]})
        # a threshold given by a deprecated name, such as maxLA for maxLa, is given (_execute.canonicalParameters)
        missing = [name for name in required
                   if all(name in entry["thresholds"] and name not in _execute.canonicalParameters(entry, parameters)
                          for entry in candidates)]
        control = next((name for name in _goal.CONTROLS if name in missing), None) if goal else None
        unknown = [name for name in missing if name != (control if goal else "minSup")]
        if unknown:
            advised = "only minSup can be advised" if not goal else "the goal determines only one of " + \
                ", ".join(_goal.CONTROLS)
            return self._stop(experiment, "REQUIRES_USER_INPUT",
                              f"give a value for {', '.join(unknown)}; {advised}", spec=spec)
        if control == "k":                                             # it is the number of patterns itself
            parameters["k"] = goal["maxPatterns"] or goal["minPatterns"]
            missing, control = [], "k" if goal["minLength"] > 1 else None
        # the candidates that accept the thresholds (a placeholder stands for a minSup still to be advised)
        probe = dict(parameters, **({control: 1} if control else {"minSup": 0.5})) if missing else parameters
        candidates, excluded = self._usable(experiment, candidates, database, probe, separator)
        if not candidates:
            return self._stop(experiment, "REQUIRES_USER_INPUT", "no candidate algorithm accepts the parameters: "
                              + _excludedReasons(excluded), spec=spec)
        # approvals before any run on the user's data
        if self.policy.autonomy == "manual":
            what = f"trial runs of {len(candidates)} algorithms" + (f" and {missing[0]} probes" if missing else "")
            if not self._gate(experiment, f"Run {what} on samples?", {"candidates": [e["id"] for e in candidates],
                                                                       "advice": bool(missing)}):
                return self._stop(experiment, "CANCELLED", f"the {what} were not approved", spec=spec)
        accelerated = [entry["id"] for entry in candidates if entry["backend"] != "cpu"]
        if accelerated:
            summary = (f"Use the GPU or Spark algorithms {', '.join(a.rsplit('.', 1)[-1] for a in accelerated)} in "
                       "the trial runs on samples, in the full run and in the validation runs?")
            if not self._gate(experiment, summary, {"algorithms": accelerated}):
                candidates = [entry for entry in candidates if entry["backend"] == "cpu"]
                experiment.ledger.record("discovery", "excluded", {"reason": "GPU and Spark runs not approved"},
                                         {a: "the GPU or Spark run was not approved" for a in accelerated})
                if not candidates:
                    return self._stop(experiment, "CANCELLED", "the GPU and Spark runs were not approved", spec=spec)
        workDir = experiment.folder
        record = lambda action, arguments, result: experiment.ledger.record("optimizer", action, arguments, result)
        high = None
        if control and control != "k":                                 # k was already set to the goal
            high = _goal.upperBound(control, database, profileOf["transactions"], separator)
            advice = self._goalStart(candidates, database, profileOf, workDir, goal, control, high, parameters, record)
            experiment.ledger.record("advisor", control, {"goal": goal}, advice)
            if advice.get("error"):
                return self._stop(experiment, "FAILED", f"{control} could not be advised: {advice['error']}",
                                  spec=spec)
            parameters[control] = advice["value"]
        elif missing == ["minSup"]:
            adviser = next((entry for entry in candidates if entry["backend"] == "cpu"), candidates[0])
            advice = _select.adviseMinSup(adviser["id"], database, profileOf, workDir,
                                          target=self.policy.targetPatterns, timeout=self.policy.trialSeconds,
                                          memoryLimitMB=self.policy.maxMemoryMB, extra=parameters, record=record)
            experiment.ledger.record("advisor", "minSup", {"target": list(self.policy.targetPatterns)}, advice)
            if advice.get("error"):
                return self._stop(experiment, "FAILED", f"minSup could not be advised: {advice['error']}", spec=spec)
            parameters["minSup"] = advice["minSup"]
            candidates, excluded = self._usable(experiment, candidates, database, parameters, separator)
            if not candidates:
                return self._stop(experiment, "REQUIRES_USER_INPUT", "no candidate algorithm accepts the advised "
                                  "parameters: " + _excludedReasons(excluded), spec=spec)
        # plan: trials on samples, of the algorithms that earlier runs do not show to be slow
        candidates, short = self._tuned(experiment, candidates, database, profileOf, family, output, parameters,
                                        separator)
        selection = _select.select(database, profileOf, family, parameters, workDir, output, self.policy.backends,
                                   timeout=self.policy.trialSeconds, memoryLimitMB=self.policy.maxMemoryMB,
                                   record=record, candidates=[entry["id"] for entry in candidates],
                                   levels=1 if short else 3)
        selectionEntry = experiment.ledger.record("optimizer", "selection", {"parameters": parameters},
                                                  {k: selection.get(k) for k in ("ranking", "front", "dropped",
                                                                                 "failedLater", "slower", "consistency",
                                                                                 "disagreement")})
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
        tester = None
        if alpha:                                               # before any approval: the request may not be testable
            try:
                tester = _significance.Tester(entry, str(database), parameters, separator)
            except ValueError as error:
                return self._stop(experiment, "REQUIRES_USER_INPUT", str(error), spec=spec, selection=selection,
                                  algorithm=chosen)
        # the second implementation of the agreement check, the best-ranked other candidate
        others = self._others(selection, chosen)
        if selection.get("disagreement"):
            # the samples left a disagreement without a majority: compare with an implementation that disagreed
            own = next((group for group in selection["disagreement"] if chosen in group), [])
            others.sort(key=lambda algorithm: algorithm in own)
        validationRuns = self._validationRuns(entry, others) if self.policy.validate else None
        # a GPU or Spark algorithm was approved, for every run, before the trials: in full mode nothing is asked
        if self.policy.autonomy in ("semi", "manual"):
            experiment.move("AWAITING_APPROVAL")
            seconds = "no time limit" if self.policy.maxSeconds is None else f"at most {self.policy.maxSeconds} s"
            memory = "no memory limit" if self.policy.maxMemoryMB is None else f"at most {self.policy.maxMemoryMB} MB"
            unit = "graphs" if profileOf["kind"] == "graph" else "transactions"
            summary = (f"Plan: run {chosen} on {database} ({profileOf['transactions']} {unit}) with "
                       f"{parameters}, {seconds} and {memory}. You will get: "
                       + _understand.meaning(family, output, parameters) + ("" if control is None else
                       f" The agent chooses {control}."))
            if header:
                summary += (f" The first line ({header}) may be a header, but it is mined as a transaction: if the "
                            "file is a table, refuse, and give preparation options, such as layout=long.")
            if recalled:
                summary += f" The database is that of the experiment {recalled}."
            if goal:
                summary += f" The goal is {_goal.describe(goal)}."
            if alpha:
                summary += (f" Only the patterns that are statistically significant at alpha={alpha:g}, after the "
                            "correction for multiple testing, are then kept.")
            if conditions:
                summary += f" Of the result, only these patterns are shown: {_conditions.describe(conditions)}."
            if control:
                total = "" if self.policy.budgetSeconds is None else f" and {self.policy.budgetSeconds} s in all"
                summary += (f" Until it is met, the agent changes {control}, and the algorithm if one fails, in at "
                            f"most {self.policy.maxRounds} runs{total}; no other threshold is changed.")
            if profileOf.get("blankLinesNote"):
                summary += f" Blank lines: {profileOf['blankLinesNote']}."
            if validationRuns:
                exact = self.policy.certifySeconds and _certify.covers(entry)
                summary += ((" The exact check of the result on the full database follows; if it does not decide, the "
                             "validation runs " if exact else " The validation then runs ") + validationRuns
                            + (", after a separate approval." if self.policy.autonomy == "manual" else "."))
            if not self._gate(experiment, summary, {"algorithm": chosen, "parameters": parameters}):
                return self._stop(experiment, "CANCELLED", "the plan was not approved", spec=spec,
                                  selection=selection, algorithm=chosen)
        experiment.move("EXECUTING")
        output_ = workDir / "patterns.jsonl"
        outcome = None
        if control:
            result, runEntry, chosen, parameters, outcome = self._pursue(
                experiment, database, separator, goal, control, high, parameters, [chosen, *others], output_, tester,
                alpha)
            entry = registry()[chosen]
            others = self._others(selection, chosen)
        else:
            result = _execute.run(chosen, database, parameters, output_, separator, self.policy.maxSeconds,
                                  self.policy.maxMemoryMB)
            runEntry = experiment.ledger.record("executor", "run", {"algorithm": chosen, "parameters": parameters},
                                                result)
            if goal and result["status"] == "ok":
                number = self._counted(output_, goal, tester, alpha)
                met = _goal.judge(goal, number) == "met"
                outcome = {"goal": goal, "met": met, "rounds": [{"parameters": parameters, "patterns": number}],
                           "why": "the goal is met" if met else "every threshold was given, so that none was changed"}
        if result["status"] in ("ok", "timeout", "memory"):
            self._learned(experiment, chosen, parameters, result)
        if outcome:
            goalEntry = experiment.ledger.record("evaluator", "goal", {"goal": goal}, outcome)
        if result["status"] != "ok":
            return self._stop(experiment, "FAILED", f"the run stopped: {result.get('message')}", spec=spec,
                              selection=selection, algorithm=chosen, run=result)
        experiment.move("EVALUATING")
        evaluation = _report.evaluate(output_)
        evaluationEntry = experiment.ledger.record("evaluator", "evaluate", {"patterns": str(output_)}, evaluation)
        experiment.move("VALIDATING")
        validation, refuted = None, []
        if self.policy.validate:
            runsApproved = True
            if self.policy.autonomy == "manual" and validationRuns:
                # in manual mode every run needs approval, the validation runs included, in one request
                runsApproved = self._gate(experiment, f"Run {validationRuns} for the validation?",
                                          {"validationRuns": validationRuns, "second": others[:1]})

            def other():
                """The patterns and the name of a second implementation, which runs only if it is needed."""
                try:
                    second = _execute.run(others[0], database, parameters, workDir / "agreement.jsonl", separator,
                                          self.policy.maxSeconds, self.policy.maxMemoryMB)
                except _execute.ExecutionError as error:
                    # the agreement check is then skipped, with the reason in the ledger
                    second = {"status": "error", "error": "ExecutionError", "message": str(error)}
                experiment.ledger.record("validator", "secondRun", {"algorithm": others[0]}, second)
                if second["status"] != "ok":
                    return None, None
                return _execute.readPatterns(second["output"]), others[0]

            execute = lambda a, d, p, o: _execute.run(a, d, p, o, separator, self.policy.trialSeconds,
                                                      self.policy.maxMemoryMB)
            seconds = self.policy.certifySeconds
            validation = _validate.validate(entry, result, database, parameters, workDir, execute,
                                            other if others else None,
                                            sep=separator, runsApproved=runsApproved, certifySeconds=seconds)
            validationEntry = experiment.ledger.record("validator", "validate", {"algorithm": chosen}, validation)
            # repair: a refuted algorithm is replaced by the next one that is defined to return the same patterns
            for number, name in enumerate(others[:MAX_REPAIRS] if runsApproved else (), 1):
                if validation["certificate"] != "refuted":
                    break
                target = workDir / f"patterns-repair-{number}.jsonl"
                experiment.move("EXECUTING", f"the result of {chosen} was refuted")
                again = _execute.run(name, database, parameters, target, separator, self.policy.maxSeconds,
                                     self.policy.maxMemoryMB)
                entry_ = experiment.ledger.record("executor", "repair", {"algorithm": name, "parameters": parameters,
                                                                         "refuted": chosen}, again)
                experiment.move("EVALUATING")
                if again["status"] != "ok":
                    experiment.move("VALIDATING")
                    continue
                checked = _validate.validate(registry()[name], again, database, parameters, workDir, execute,
                                             sep=separator, runsApproved=runsApproved, certifySeconds=seconds)
                checkEntry = experiment.ledger.record("validator", "validate", {"algorithm": name}, checked)
                if checked["certificate"] == "certified":
                    refuted.append(chosen)
                    chosen, entry, result, runEntry, output_ = name, registry()[name], again, entry_, target
                    validation, validationEntry = checked, checkEntry
                    evaluation = _report.evaluate(output_)
                    evaluationEntry = experiment.ledger.record("evaluator", "evaluate", {"patterns": str(output_)},
                                                               evaluation)
                    if outcome:                               # the number of patterns may have changed with the repair
                        count = self._counted(output_, goal, tester, alpha)
                        outcome = dict(outcome, met=_goal.judge(goal, count) == "met", repaired=count)
                        goalEntry = experiment.ledger.record("evaluator", "goal", {"goal": goal}, outcome)
                experiment.move("VALIDATING")
        else:
            validationEntry = experiment.ledger.record("validator", "skipped", {}, {"status": "not validated"})
        significance = significanceEntry = None
        if alpha:
            target = workDir / "significant.jsonl"
            significance = _significance.select(tester, output_, target, alpha, self.policy.maxSeconds)
            significanceEntry = experiment.ledger.record("evaluator", "significance", {"alpha": alpha}, significance)
        selected = conditionsEntry = None
        if conditions:
            selected = _conditions.select(significance["patterns"] if significance else output_, workDir / "selected.jsonl",
                                          conditions, entry, str(database), separator)
            conditionsEntry = experiment.ledger.record("evaluator", "conditions", {"conditions": conditions}, selected)
        state = "VALIDATION_FAILED" if validation and validation["status"] == "failed" else "COMPLETED"
        if state == "VALIDATION_FAILED":
            reason = "a validation check failed"
            answer = next((check["answer"] for check in validation["checks"] if check.get("answer")), None)
            if answer:
                reason += (f"; the patterns that the exact checker has found are in {answer}, but no mining algorithm "
                           "has confirmed them")
        elif validation is None:
            reason = "not validated: the Validation agent is disabled by the policy"
        elif refuted:
            reason = (f"repaired: the certificate refuted the result of {', '.join(refuted)}, and the certified result "
                      f"of {chosen} replaced it")
        else:
            reason = ""
        values = dict(spec=spec, selection=selection, algorithm=chosen, run=result, validation=validation,
                      patterns=(selected or significance or {"patterns": str(output_)})["patterns"],
                      parameters=dict(parameters))
        reportPath = _report.write(experiment, profileOf, spec, parameters, selection, chosen, result, evaluation,
                                   validation, {"profile": profileEntry, "selection": selectionEntry,
                                                "run": runEntry, "evaluation": evaluationEntry,
                                                "validation": validationEntry,
                                                "goal": goalEntry if outcome else None,
                                                "significance": significanceEntry, "preparation": preparationEntry,
                                                "conditions": conditionsEntry},
                                   goal=outcome, significance=significance, preparation=steps, conditions=selected,
                                   intent=experiment.intent,
                                   provider=self.provider.metadata() if self.provider else None)
        used, scale = dict(parameters), given.pop("scale", 1)
        if scale != 1 and "minUtil" in used:
            used["minUtil"] = _whole(used["minUtil"] / scale)
        _memory.remember(experiment, spec=asked, databaseScale=databaseScale, parameters=used,
                         algorithm=chosen, patterns=result["patterns"], **given)
        experiment.move(state, reason)
        extra = {"evaluation": evaluation, **({"intent": experiment.intent} if experiment.intent else {}), **({"goal": outcome} if outcome else {}),
                 **({"significance": significance} if significance else {}),
                 **({"conditions": selected} if selected else {}),
                 **({"preparation": steps} if steps is not None else {})}
        return Result(experiment, state, report=str(reportPath), reason=reason, extra=extra, **values)


def _providersValidate(spec, schema=None):
    from PAMI.agent._providers import validate

    return validate(spec, schema or specSchema())
