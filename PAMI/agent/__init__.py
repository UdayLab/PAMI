"""PAMI.agent: semi-autonomous, multi-agent pattern mining on top of PAMI.

A request, in natural language or as a typed specification, becomes a validated and reproducible mining result:

- the Data Profiling agent describes the database (:func:`profile`);
- the Algorithm Discovery agent finds the algorithms that return exactly the requested patterns, from a registry
  built from the code (:func:`registry`);
- the Parameter Advisor proposes a minSup when none is given, and every threshold is checked against the validity
  constraints of ``PAMI.constraints``;
- the Optimization agent measures the candidates on samples by successive halving and keeps the Pareto front of
  runtime and memory;
- the Execution agent runs only registered algorithms, in a separate process with time and memory limits;
- the Validation agent recomputes the measures from the database with an independent definition of every pattern
  family, compares with plain enumeration on a small or sub-database, and with a second implementation; for 34 families
  an exact checker proves the result sound and complete, or names every wrong and missing pattern
  (:func:`certifyResult`), and a refuted algorithm is replaced by the next one;
- the Reporting agent writes a report in which every number cites the ledger entry it comes from.

The agent also teaches: :func:`teach` makes a lesson whose steps are computed, :func:`quiz` makes and marks questions, and
:func:`readDocument` reads the user's own material, such as a PDF (:mod:`PAMI.agent.teaching`).

The Orchestrator (:class:`PAMIAgent`) asks for approval before the full run in the default semi-autonomous mode.
Language models (:class:`LocalProvider`, :class:`OpenAICompatibleProvider`, :class:`AnthropicProvider`) only read
requests and never see the rows of a database. Before its first run, the agent asks once
whether the user accepts the terms of use (:func:`acceptTerms`), and nothing is sent to a remote model before the user
allows it (:func:`allowRemote`).

Examples
--------
From a terminal::

    python -m PAMI.agent --database transactions.txt --family frequentPattern --minSup 0.3
    python -m PAMI.agent --database transactions.txt "find frequent patterns using little memory" --local
"""

from PAMI.agent._agent import PAMIAgent, Policy, Result, terminalApproval
from PAMI.agent._certify import certifyResult
from PAMI.agent._database import DatabaseSource
from PAMI.agent._explain import checkExplanation
from PAMI.agent._memory import Memory
from PAMI.agent._profile import ProfileError, profile
from PAMI.agent._providers import (AnthropicProvider, LocalProvider, ModelProvider, OpenAICompatibleProvider,
                                   ProviderError)
from PAMI.agent._registry import compatible, registry
from PAMI.agent._terms import acceptTerms, allowRemote, termsAccepted
from PAMI.agent.teaching import quiz, readDocument, teach

__all__ = ["AnthropicProvider", "DatabaseSource", "LocalProvider", "Memory", "ModelProvider", "OpenAICompatibleProvider", "PAMIAgent",
           "Policy", "ProfileError", "ProviderError", "Result", "acceptTerms", "allowRemote", "certifyResult",
           "checkExplanation", "compatible", "profile", "quiz", "readDocument", "registry", "teach", "termsAccepted",
           "terminalApproval"]
