"""What PAMI remembers of a learner, so that the next lesson fits: the preferences and the results by concept.

It is kept in ``learner.json`` in the folder of the chats on this computer, which only the user can read. It holds no
answer in full, only how many questions on a concept were asked and how many were right. The user can see it and delete
it. A language model reads it only through a tool of the chat.
"""

import json
import os
import threading
import uuid

from PAMI.agent.teaching._lessons import LEVELS, TOPICS, levelOf
from PAMI.agent.teaching._questions import checkFormats
from PAMI.agent.teaching._steps import TeachingError
from PAMI.assistant._download import cacheFolder

_lock = threading.Lock()
_ENOUGH = 4


def _path():
    return cacheFolder() / "chat" / "learner.json"


def learner():
    """``{'preferences': {...}, 'results': {topic: {concept: [asked, points]}}}``."""
    try:
        found = json.loads(_path().read_text(encoding="utf-8"))
        return {"preferences": dict(found["preferences"]), "results": dict(found["results"])}
    except (OSError, ValueError, KeyError, TypeError):
        return {"preferences": {}, "results": {}}


def _write(value):
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=1)
    temporary.replace(path)


def prefer(level=None, formats=None, language=None, style=None):
    """Keep how the learner wants to be taught: the level, the formats of questions, the language and the style, such as
    'examples from medicine'. None leaves a preference as it is, and an empty text removes it."""
    changes = {}
    if level is not None:
        changes["level"] = levelOf(level) if level else None
    if formats is not None:
        changes["formats"] = checkFormats(formats)
    for key, value, size in (("language", language, 40), ("style", style, 300)):
        if value is not None:
            changes[key] = " ".join(str(value).split())[:size] or None
    with _lock:
        found = learner()
        found["preferences"] = {k: v for k, v in {**found["preferences"], **changes}.items() if v}
        _write(found)
    return found["preferences"]


def record(topic, results):
    """Add the results ``[(concept, points)]`` of a quiz; open questions, whose points are None, count only after the
    learner has judged them."""
    with _lock:
        found = learner()
        concepts = found["results"].setdefault(topic, {})
        for concept, points in results:
            if points is not None:
                asked, total = concepts.get(concept, [0, 0])
                concepts[concept] = [asked + 1, round(total + points, 3)]
        _write(found)


def forget():
    """Delete the preferences and the results."""
    with _lock:
        _path().unlink(missing_ok=True)


def weak(topic):
    """The concepts of a topic with less than 70 % of the points, the weakest first."""
    rows = [(points / asked, concept) for concept, (asked, points) in learner()["results"].get(topic, {}).items()]
    return [concept for share, concept in sorted(rows) if share < 0.7]


def advice(topic=None):
    """What to do next, as sentences: practise a weak concept, go up or down a level, or begin another topic."""
    found = learner()
    level, results, lines = found["preferences"].get("level", LEVELS[0]), found["results"], []
    for key in [topic] if topic else results:
        concepts = results.get(key, {})
        asked, points = (sum(row[i] for row in concepts.values()) for i in (0, 1))
        if asked < _ENOUGH:
            continue
        title, share = TOPICS[key]["title"] if key in TOPICS else key, points / asked
        text = f"{title}: {round(points, 2):g} of {asked} points."
        low = weak(key)
        if low:
            text += f" Practise {', '.join(low[:3])}."
        if share >= 0.8 and level != LEVELS[-1]:
            text += f" You can try the level {LEVELS[LEVELS.index(level) + 1]}."
        elif share < 0.5 and level != LEVELS[0]:
            text += f" The level {LEVELS[LEVELS.index(level) - 1]} may help you more at the moment."
        lines.append(text)
    fresh = [TOPICS[key]["title"] for key in TOPICS if key not in results]
    if lines and fresh and not topic:
        lines.append(f"Not started yet: {', '.join(fresh)}.")
    return lines or ["Not enough answers yet. Take a quiz after a lesson."]


__all__ = ["TeachingError", "advice", "forget", "learner", "prefer", "record", "weak"]
