.. _api-agent:

PAMI.constraints and PAMI.agent
===============================

This page documents the programming interface of the validity constraints, which every algorithm of PAMI states in
its *Validity constraints* section, and of PAMI.agent, which uses them to plan, run and validate an experiment. The
user guide describes them in :doc:`../user_guide/parameters` and :doc:`../user_guide/agent`, and
:doc:`constraints` lists the constraints of every algorithm.

Validity constraints
--------------------

.. automodule:: PAMI.constraints
   :members: InvalidParameterError, Rule, RULES, OVERRIDES, MINE_ARGUMENTS, rule, durationBase, constraints,
             mineArguments, check, describe, deprecatedNames, docstringSection

.. autoexception:: PAMI.InvalidThresholdError

The constructor check
---------------------

.. automodule:: PAMI._thresholds
   :members: isThreshold, checkThreshold, checkingThresholds
   :exclude-members: InvalidThresholdError

PAMI.agent
----------

.. automodule:: PAMI.agent
   :members:
   :exclude-members: PAMIAgent, Policy, Result, profile, registry, compatible, terminalApproval, acceptTerms, allowRemote, termsAccepted,
                     checkExplanation, Memory, ModelProvider,
                     LocalProvider, OpenAICompatibleProvider, AnthropicProvider, ProviderError, ProfileError

.. autoclass:: PAMI.agent.PAMIAgent
   :members: run

.. autoclass:: PAMI.agent.Policy
   :no-inherited-members:

.. autoclass:: PAMI.agent.Result
   :members: getPatterns, summary

.. autofunction:: PAMI.agent.profile

.. autofunction:: PAMI.agent.registry

.. autofunction:: PAMI.agent.compatible

.. autofunction:: PAMI.agent.terminalApproval

.. autofunction:: PAMI.agent.checkExplanation

.. autoclass:: PAMI.agent.Memory
   :members:

.. autofunction:: PAMI.agent.acceptTerms

.. autofunction:: PAMI.agent.allowRemote

.. autofunction:: PAMI.agent.termsAccepted

Language-model providers
~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: PAMI.agent.ModelProvider
   :members: chat, structured, metadata

.. autoclass:: PAMI.agent.LocalProvider

.. autoclass:: PAMI.agent.OpenAICompatibleProvider

.. autoclass:: PAMI.agent.AnthropicProvider
   :members: structured

.. autoexception:: PAMI.agent.ProviderError

.. autoexception:: PAMI.agent.ProfileError
