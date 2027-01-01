"""Ask now and then how well PAMI works, and hand the answer to GitHub.

After a completed run, the programs of PAMI sometimes ask one question. Nobody has to answer: the Enter key, *Not now* or
simply going on skips it. An answer becomes a page of GitHub that is already filled in. Nothing is sent before the user
presses *Submit* there, with their own account. PyPI cannot store feedback, and a program that posted by itself would have
to contain a secret key, which everybody could copy.

- The question comes after the third completed run at the earliest, and then at most once in 30 days.
- It is never asked where nobody can answer: in scripts, notebooks, pipes and tests of a server. Python code that uses PAMI
  is never interrupted; call :func:`give` to say something.
- The page holds the answer, the version of PAMI and of Python, the operating system and the program, such as PAMI.gui.
  It never holds data, names of files or items, thresholds or patterns.
- ``PAMI_FEEDBACK=off`` in the environment, or the answer ``never``, switches the question off.

>>> from PAMI import feedback
>>> feedback.address("good", "Fast!").split("?")[0]
'https://github.com/UdayLab/PAMI/issues/new'

.. code-block:: console

   $ python -m PAMI.feedback
"""

import json
import os
import platform
import sys
import time
from urllib.parse import quote, urlencode

PAGE, TEMPLATE = "https://github.com/UdayLab/PAMI/issues/new", "feedback.yml"
RATINGS = ("bad", "fine", "good")
RUNS, DAYS, LENGTH = 3, 30, 2000                           # runs before the first question; days between; of a comment
PUBLIC = "It opens a public page on GitHub, which you can check before you submit it. Please write no confidential data."


def _file():
    from PAMI.assistant._download import cacheFolder

    return cacheFolder() / "feedback.json"


def _read():
    try:
        found = json.loads(_file().read_text(encoding="utf-8"))
        return {"runs": int(found.get("runs", 0)), "asked": float(found.get("asked", 0)), "off": found.get("off") is True}
    except (OSError, ValueError, TypeError, AttributeError):
        return {"runs": 0, "asked": 0.0, "off": False}


def _write(state):
    """Keep the state; False if this is impossible, such as on a read-only disk."""
    try:
        path = _file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state), encoding="utf-8")
        return True
    except OSError:
        return False


def _allowed():
    return os.environ.get("PAMI_FEEDBACK", "").lower() not in ("off", "0", "no", "false") and not os.environ.get("CI")


def due():
    """Count a completed run, and say whether to ask now. A question counts as asked even if nobody answers it."""
    if not _allowed():
        return False
    state = _read()
    if state["off"]:
        return False
    state["runs"] += 1
    now = state["runs"] >= RUNS and time.time() - state["asked"] >= DAYS * 86400
    if now:
        state.update(asked=time.time(), runs=0)
    return _write(state) and now                           # without a memory it would ask after every run


def never():
    """Do not ask again on this computer."""
    _write(dict(_read(), off=True))


def address(rating=None, comment="", part="PAMI"):
    """The address of the page on GitHub, filled in with the answer."""
    from PAMI import __version__

    if rating is not None and rating not in RATINGS:
        raise ValueError(f"the rating must be one of {', '.join(RATINGS)}")
    comment = str(comment or "")[:LENGTH]
    while len(quote(comment)) > 3 * LENGTH:                # a letter of another alphabet needs up to 12 signs in an address
        comment = comment[:-max(1, len(comment) // 20)]
    fields = {"template": TEMPLATE, "title": f"Feedback on {part}" + (f": {rating}" if rating else ""),
              "rating": rating or "", "comment": comment,
              "system": f"{part}, PAMI {__version__}, Python {platform.python_version()}, {platform.system()}"}
    return PAGE + "?" + urlencode({name: value for name, value in fields.items() if value})


def _open(link):
    """Open the page if this computer has a screen; a browser in a terminal would take over the window."""
    import webbrowser

    if sys.platform in ("win32", "darwin") or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        try:
            return webbrowser.open(link)
        except webbrowser.Error:
            pass
    return False


def give(part="PAMI", read=input, write=print):
    """Ask for feedback in the terminal and open the page on GitHub. Returns its address, or None if it was skipped."""
    try:
        answer = read("How well does PAMI work for you? 1 bad, 2 fine, 3 good, Enter to skip, never: ").strip().lower()
        if answer == "never":
            never()
            write("PAMI will not ask again. To say something later: python -m PAMI.feedback")
            return None
        rating = dict(zip("123", RATINGS)).get(answer, answer)
        if rating not in RATINGS:
            return None
        comment = read("What should we keep or improve? (Enter for nothing) ").strip()
    except (EOFError, KeyboardInterrupt):
        write()
        return None
    link = address(rating, comment, part)
    write(f"Thank you! {PUBLIC}")
    _open(link)
    write(link)
    return link


def interactive():
    """Whether a person sits at a terminal."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):                   # closed, or replaced by something else
        return False


def afterRun(part="PAMI", read=input, write=print):
    """To be called after a completed run in a terminal: asks if somebody is there and a question is due."""
    if interactive() and due():
        write()
        give(part, read, write)


if __name__ == "__main__":
    give()
