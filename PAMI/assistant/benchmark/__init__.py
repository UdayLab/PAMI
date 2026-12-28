"""The benchmark of PAMI.assistant: questions on pattern mining and PAMI, graded by running PAMI.

The benchmark asks every model the questions of :mod:`PAMI.assistant.benchmark._questions` in three prompting styles
(zero-shot, one-shot and few-shot) and grades each answer by checks that run its code and inspect its files
(:mod:`PAMI.assistant.benchmark._grading`). The model with the best mean score on a machine is recorded for that
hardware, and :class:`PAMI.assistant.Assistant` uses it when no model is named.

Examples
--------
In a terminal::

    python -m PAMI.assistant.benchmark                         # the default model
    python -m PAMI.assistant.benchmark --models Qwen3.5-9B      # another one; a missing model is downloaded
    python -m PAMI.assistant.benchmark --styles zero-shot --tasks Q1-minRF Q4-import
    python -m PAMI.assistant.benchmark --url http://localhost:11434 --served qwen4:35b-a3b --served llama4:8b
"""

import json
import time
from datetime import datetime, timezone

from PAMI.assistant._download import cacheFolder
from PAMI.assistant._hardware import detect
from PAMI.assistant.benchmark._grading import grade
from PAMI.assistant.benchmark._questions import STYLES, TASKS, prompt

__all__ = ["TASKS", "STYLES", "evaluate", "bestModel", "hardwareKey", "rankingFile"]


def hardwareKey(hardware=None):
    """A name of the hardware class of this machine, under which the best model is recorded."""
    hardware = hardware or detect()
    gpus = "+".join(f"{name}-{round(memory / 1024 ** 3)}GiB" for name, memory in hardware.gpus) or "noGPU"
    return f"{hardware.system}-{round(hardware.totalMemory / 1024 ** 3)}GiB-{gpus}"


def rankingFile():
    """The file of the recorded rankings: ``~/.cache/pami/assistant/ranking.json``."""
    return cacheFolder() / "assistant" / "ranking.json"


def bestModel(hardware=None):
    """The best model recorded for this hardware by :func:`evaluate`, or None if the benchmark has not been run."""
    try:
        rankings = json.loads(rankingFile().read_text())
    except (OSError, ValueError):
        return None
    return rankings.get(hardwareKey(hardware), {}).get("best")


def _record(key, report):
    path = rankingFile()
    try:
        rankings = json.loads(path.read_text())
    except (OSError, ValueError):
        rankings = {}
    rankings[key] = report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rankings, indent=2))


def evaluate(assistants, tasks=None, styles=STYLES, grounded=True, record=True, progress=print):
    """Ask every assistant the benchmark questions, grade the answers, and rank the models.

    Parameters
    ----------
    assistants : dict
        ``{model name: PAMI.assistant.Assistant}``.
    tasks : list of str or None, default=None
        Identifiers of the tasks (such as ``'Q1-minRF'``); None asks all of them.
    styles : sequence of str, default=STYLES
        The prompting styles: ``'zero-shot'``, ``'one-shot'`` and ``'few-shot'``.
    grounded : bool, default=True
        Ask through the assistant, with the documentation of PAMI and its tools; False asks the bare model, to
        measure what the grounding adds.
    record : bool, default=True
        Record the best model for this hardware in :func:`rankingFile`.
    progress : callable or None, default=print
        Called with a line of progress after every answer.

    Returns
    -------
    dict
        ``best`` (the model with the highest mean score), ``models`` with, for every model, its ``mean`` score (0 to
        5), the mean score per area and per style, the mean ``seconds`` per answer and every graded answer, and the
        ``date`` and ``hardware`` of the run.

    Raises
    ------
    ValueError
        If a task or a style is unknown.
    """
    selected = [task for task in TASKS if tasks is None or task["id"] in tasks]
    unknown = set(tasks or ()) - {task["id"] for task in TASKS}
    if unknown:
        raise ValueError(f"Unknown tasks {', '.join(sorted(unknown))}; the tasks are "
                         f"{', '.join(task['id'] for task in TASKS)}.")
    for style in styles:
        if style not in STYLES:
            raise ValueError(f"Unknown style {style!r}; the styles are {', '.join(STYLES)}.")
    results = {}
    for name, assistant in assistants.items():
        answers = []
        for task in selected:
            for style in styles:
                started = time.monotonic()
                try:
                    text = assistant.ask(prompt(task, style), remember=False, grounded=grounded).text
                except Exception as error:                 # a failed answer scores 0, the run goes on
                    text = f"(no answer: {type(error).__name__}: {error})"
                seconds = time.monotonic() - started
                graded = grade(task, text)
                answers.append({"task": task["id"], "area": task["area"], "style": style, "seconds": round(seconds, 2),
                                "answer": text, **graded})
                if progress:
                    progress(f"{name} {task['id']} {style}: {graded['score']:.1f}/5 in {seconds:.0f} s")

        def mean(rows):
            return round(sum(row["score"] for row in rows) / len(rows), 3) if rows else None

        results[name] = {
            "mean": mean(answers),
            "areas": {area: mean([a for a in answers if a["area"] == area])
                      for area in dict.fromkeys(task["area"] for task in selected)},
            "styles": {style: mean([a for a in answers if a["style"] == style]) for style in styles},
            "seconds": round(sum(a["seconds"] for a in answers) / len(answers), 2) if answers else None,
            "answers": answers,
        }
    ranked = sorted(results, key=lambda model: (-(results[model]["mean"] or 0), results[model]["seconds"] or 0))
    report = {"best": ranked[0] if ranked else None, "ranking": ranked, "grounded": grounded,
              "hardware": hardwareKey(), "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "tasks": [task["id"] for task in selected], "styles": list(styles), "models": results}
    if record and ranked and grounded:
        _record(report["hardware"], {key: report[key] for key in ("best", "ranking", "date", "tasks", "styles")} |
                {"means": {model: results[model]["mean"] for model in ranked}})
    return report
