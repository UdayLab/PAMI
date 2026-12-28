"""PAMI.assistant: a local language model that teaches pattern mining and helps to use PAMI.

The assistant explains the concepts and measures of pattern mining with worked examples, helps to choose an
algorithm, and reports the statistics of a database. It runs an open-weight model on this machine (on an NVIDIA GPU
when the model fits in its memory, otherwise on the CPU) with llama.cpp, or uses any OpenAI-compatible server. Its
answers are grounded in the docstrings of PAMI and in tools that run PAMI itself.

Examples
--------
>>> from PAMI.assistant import Assistant
>>> with Assistant() as assistant:                                          # doctest: +SKIP
...     print(assistant.ask("Explain support with an example", database="transactions.txt"))

In a terminal::

    python -m PAMI.assistant "Which algorithm mines high-utility patterns?"
    python -m PAMI.assistant --interactive
    python -m PAMI.assistant.find                # this machine and the language models on it
    python -m PAMI.assistant.setup               # choose, download or connect a language model
"""

from PAMI.assistant._assistant import Answer, Assistant
from PAMI.assistant._discover import Discovery, FoundModel, findModels
from PAMI.assistant._hardware import detect
from PAMI.assistant._registry import DEFAULT_MODEL, MODELS

__all__ = ["Answer", "Assistant", "DEFAULT_MODEL", "Discovery", "FoundModel", "MODELS", "detect", "findModels"]
