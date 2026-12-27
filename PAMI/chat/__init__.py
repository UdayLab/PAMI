"""PAMI.chat: find patterns in your data in a conversation with a language model, in a terminal.

The user adds a dataset and says what to learn from it; the language model asks, advises and proposes an algorithm of
PAMI with its parameters; PAMI runs it when the user approves; the model explains the patterns, and the user saves
them to a file. The same chats, models and permissions are used by the graphical interface, :mod:`PAMI.gui`.

The language model never computes a pattern or a number: it calls functions of PAMI, which work on the data on this
computer. It sees the messages, the names, columns and statistics of the datasets and the patterns that it asks for,
but not the rows of a dataset, and nothing is sent to a model on another computer before the user allows it.

Models: an open-weight model on this computer, Claude, every service with the OpenAI chat API, and the vendors that
installed plugins add (see :class:`ChatProvider`).

Examples
--------
From a terminal::

    python -m PAMI.chat                        # start, or continue with /chats and /open
    python -m PAMI.chat transactions.txt       # start with a dataset
    python -m PAMI.gui                         # the same in the browser
"""

from PAMI.chat._providers import ChatError, ChatProvider, Setting, registerProvider

__all__ = ["ChatError", "ChatProvider", "Setting", "registerProvider"]
