"""The questions that PAMI.agent asks its user: about the terms of use, once, and about sending data to a remote model.

The two questions are independent, because the code of PAMI is licensed under the AGPL-3.0, which allows anyone to run
it without accepting further terms:

- *Terms of use.* In a terminal, the agent shows a summary of the terms once, before its first run, and asks whether
  the user accepts them (:func:`askOnce`). The answer, yes or no, is recorded; the agent runs in either case, and asks
  again only when :data:`TERMS_VERSION` changes. :func:`acceptTerms` accepts them without the question.
- *Remote language models.* Before the first request to each remote provider, the agent asks whether the data may be
  sent to it (:func:`mayUse`). Without a yes nothing is sent, and the run stops with the ways to continue. A program
  that cannot answer a question, such as a scheduled job, gives the consent with :func:`allowRemote`.

The answers are kept in the folder ``answers`` in the cache folder of PAMI, one file each, and are sent to no one.
"""

import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

from PAMI.assistant._download import cacheFolder

#: The version of the terms: their effective date. Change it, with the date in the documents, when their meaning
#: changes.
TERMS_VERSION = "2026-12-27"

TERMS_URL = "https://github.com/UdayLab/PAMI/blob/main/CONSUMER_TERMS.md"

TERMS_SUMMARY = f"""PAMI.agent is free software under the AGPL-3.0; you may run it without accepting further terms.
  - It comes without warranty (AGPL-3.0, Sections 15 to 17). Check the results, including the text of a language
    model, before you rely on them: patterns can be found or missed because of defects, data, thresholds or bias.
  - We ask you to follow the usage policy and to make sure that you may process your data.
  - The online services of the project, such as the hosted datasets, have terms of use (version {TERMS_VERSION}):
    {TERMS_URL}"""


def _path(name):
    return cacheFolder() / "answers" / f"{name}.json"


def _read(name):
    try:
        answer = json.loads(_path(name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return answer if isinstance(answer, dict) else {}


def _write(name, **answer):
    # one file per answer, replaced as a whole, so that processes and threads that record answers at the same time
    # cannot overwrite each other's
    path = _path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(dict(answer, time=_now()), indent=1), encoding="utf-8")
    temporary.replace(path)
    return path


def _remoteName(name):
    return "remote-" + hashlib.sha256(name.encode()).hexdigest()[:16]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _interactive():
    return bool(sys.stdin and sys.stdin.isatty())


def _yes(question):
    return input(question + " [y/N] ").strip().lower() in ("y", "yes")


def termsAccepted():
    """The user's answer to the current version of the terms of use.

    Returns
    -------
    bool or None
        True if the user accepted them, False if the user declined them, and None if the user has not answered, or
        answered only for an earlier version.
    """
    answer = _read("terms")
    if answer.get("version") != TERMS_VERSION or not isinstance(answer.get("accepted"), bool):
        return None
    return answer["accepted"]


def acceptTerms(accept=True):
    """Record the user's answer to the current version of the terms of use, so that the agent does not ask.

    Parameters
    ----------
    accept : bool, default=True
        Whether the user accepts the terms.

    Returns
    -------
    pathlib.Path
        The file of the record.
    """
    return _write("terms", version=TERMS_VERSION, accepted=bool(accept))


def askOnce():
    """Show the summary of the terms in the terminal and record the answer, unless the user has already answered.

    Where no question can be answered (no interactive input), nothing is shown or recorded. The answer never decides
    whether the agent runs.

    Returns
    -------
    bool or None
        The answer, as :func:`termsAccepted` returns it.
    """
    if termsAccepted() is None and _interactive():
        print("\n" + TERMS_SUMMARY)
        acceptTerms(_yes("Do you accept the terms of use? The agent runs in either case."))
    return termsAccepted()


def providerId(provider):
    """The name under which the consent to a remote provider is recorded: its class and, for a server, its address.

    Parameters
    ----------
    provider : object
        A :class:`~PAMI.agent.ModelProvider`.

    Returns
    -------
    str
        For example ``'AnthropicProvider'`` or ``'OpenAICompatibleProvider http://192.0.2.1:8080'``.
    """
    url = getattr(getattr(provider, "server", None), "url", None)
    if not url:
        return type(provider).__name__
    parts = urlsplit(url)                               # without a user name, password or query, which may be secret
    address = urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))
    return f"{type(provider).__name__} {address}"


def allowRemote(provider):
    """Consent to sending requests to a remote provider, on behalf of the user.

    Parameters
    ----------
    provider : object
        The :class:`~PAMI.agent.ModelProvider`, or its name as :func:`providerId` gives it.

    Returns
    -------
    pathlib.Path
        The file of the record.
    """
    name = provider if isinstance(provider, str) else providerId(provider)
    return _write(_remoteName(name), provider=name)


def remoteAllowed(name):
    """Whether the user has allowed sending requests to the remote provider recorded under ``name``.

    Parameters
    ----------
    name : str
        The name given to :func:`allowRemote`.

    Returns
    -------
    bool
        True if a permission is recorded and has not been withdrawn.
    """
    return _read(_remoteName(name)).get("provider") == name


def withdrawRemote(name):
    """Withdraw the permission recorded under ``name``, so that nothing more is sent to that provider.

    Parameters
    ----------
    name : str
        The name given to :func:`allowRemote`.
    """
    _path(_remoteName(name)).unlink(missing_ok=True)


def mayUse(provider):
    """Whether a request may be sent to ``provider``, asking in the terminal before the first request to a remote one.

    Parameters
    ----------
    provider : object
        The :class:`~PAMI.agent.ModelProvider`.

    Returns
    -------
    bool
        True for a provider on this machine and for a remote provider that the user has allowed.
    """
    if not provider.remote:
        return True
    name = providerId(provider)
    if remoteAllowed(name):
        return True
    if not _interactive():
        return False
    print(f"""
The language model of {name} is remote. PAMI.agent will send to it your request as you wrote it, the names
and descriptions of the pattern families, and summary counts of the database (its kind, the numbers of transactions
and items, the average length and the density), but not its rows. While it reads your request, it also sees how many
patterns a specification returns, and the length and the measures of some of them, but no items. So that you can refer to your last experiment, its
pattern family, output, goal, settings and numerical thresholds are sent as well. The provider's own terms and
privacy policy apply, and the data may leave your country. Do not write personal or confidential information in the
request unless you may send it to this provider.""")
    if not _yes("Send these data to the provider?"):
        return False
    allowRemote(name)
    return True


def mayUseDocuments(provider):
    """Whether passages of the user's documents may be sent to ``provider``, asking in the terminal before the first time."""
    if not provider.remote:
        return True
    name = providerId(provider) + " documents"
    if remoteAllowed(name):
        return True
    if not _interactive():
        return False
    print(f"""
The language model of {providerId(provider)} is remote. To explain the patterns, PAMI.agent will send to it your request,
the patterns with the names of their items and their measures, and the passages of your documents that name these items.
Allow this only if you may share the documents and the names of the items.""")
    if not _yes("Send these data to the provider?"):
        return False
    allowRemote(name)
    return True


def notAllowed(provider):
    """The reason that a run stops when the user has not allowed ``provider``, with the ways to continue."""
    name = providerId(provider)
    return (f"nothing was sent, since sending data to the remote provider {name} has not been allowed; allow it with "
            f"PAMI.agent.allowRemote({name!r}) or --allow-remote, give the specification yourself (spec=... or "
            "--family), or use a local model (LocalProvider or --local)")
