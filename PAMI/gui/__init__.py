"""PAMI.gui: find patterns in your data in a conversation with a language model, in the browser.

``python -m PAMI.gui`` starts a small web server on this computer and opens its page. It offers what
:mod:`PAMI.chat` offers in a terminal, with the same chats, models and permissions, and in addition a table of the
patterns that can be sorted, filtered and saved. In a notebook, ``PAMI.gui.show()`` shows it below the cell.
"""

from PAMI.chat import ChatError, ChatProvider, Setting, registerProvider
from PAMI.gui._notebook import show
from PAMI.gui._server import launch

__all__ = ["launch", "show", "ChatError", "ChatProvider", "Setting", "registerProvider"]
