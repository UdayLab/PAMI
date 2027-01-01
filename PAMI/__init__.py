"""
PAMI

A PAttern MIning python library.
"""

__version__ = "2026.12.26.1"   # the version of setup.py
__author__ = 'RAGE Uday Kiran'
__credits__ = 'The University of Aizu'
from PAMI._thresholds import InvalidThresholdError  # noqa: E402,F401
from PAMI._transactionRules import EmptyTransactionWarning, RepeatedItemError  # noqa: E402,F401
from PAMI._feedbackHook import watch as _watch  # noqa: E402

_watch()                                   # an algorithm in a terminal may ask for feedback; does nothing elsewhere
