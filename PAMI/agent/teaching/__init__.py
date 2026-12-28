"""PAMI.agent.teaching: the agent as a teacher of pattern mining.

It is a part of the agent and of its chats, not a program of its own. In :mod:`PAMI.chat` and :mod:`PAMI.gui` the
language model calls it when the user wants to learn; from Python, use :func:`teach`, :func:`quiz` and
:func:`readDocument`.

- **Lessons** on five topics (frequent, closed and maximal, periodic-frequent, high-utility and sequential patterns), from
  the motivation to the discussion of the results. Every step is computed, also on the user's own data, and compared with
  the algorithm of PAMI. They need no language model.
- **Questions** in nine formats, computed and marked by PAMI, or written by a language model from the user's documents and
  accepted only with a quotation that the document holds.
- **Documents**: PDF, Word, PowerPoint, OpenDocument, EPUB, HTML, Markdown, LaTeX, RTF, notebooks and text.
- **The learner**: preferences and results by concept, on this computer, from which the next questions follow.
"""

from PAMI.agent.teaching._documents import Library, readDocument
from PAMI.agent.teaching._lessons import LEVELS, TOPICS, Lesson, teach
from PAMI.agent.teaching._questions import KINDS, Quiz, quiz
from PAMI.agent.teaching._steps import TeachingError

__all__ = ["KINDS", "LEVELS", "Lesson", "Library", "Quiz", "TOPICS", "TeachingError", "quiz", "readDocument", "teach"]
