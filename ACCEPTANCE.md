# What You Should Know Before Using PAMI

*Effective 27 December 2026. This page summarises the licence and the [Consumer Terms of Use](CONSUMER_TERMS.md); where
it differs from them, they prevail.*

You may run PAMI under the AGPL-3.0 without accepting anything else. The terms of use concern the online services of the
project; PAMI.agent asks once whether you accept them, and it runs whatever you answer.

## What applies

- **The licence.** The code is free software under the [AGPL-3.0](LICENSE); if you distribute PAMI or a modified version,
  you must do so under that licence, with its source code. If you modify PAMI and let others use the modified version
  over a network, for example in a web service, you must offer them its source code as well (Section 13). Running PAMI
  for yourself, modified or not, carries no such duty.
- **No warranty and limited liability.** The software comes without warranty (AGPL-3.0, Sections 15 to 17), and our
  liability for the services is limited ([Consumer Terms](CONSUMER_TERMS.md), Section 7).
- **Results need checking.** Patterns can be found or missed because of bugs, data, parameters, the limits of the model,
  or the errors and bias of a language model; you decide whether to act on them
  ([Disclaimer of Results](DISCLAIMER.md)).
- **The Usage Policy.** It is a condition of the services, and we ask you to follow it when you use the software
  ([Usage Policy](USAGE_POLICY.md)).
- **Third-party terms.** Each language-model provider, model licence and online service that you use through PAMI is
  governed by its own terms ([Consumer Terms](CONSUMER_TERMS.md), Section 4).

## What you should do yourself

1. **Check your right to use the data.** Confirm that you may process each database, and comply with the
   data-protection law that applies, pseudonymising personal data where possible ([Privacy](PRIVACY.md), Section 4).
2. **Choose and record the parameters.** Read the validity constraints of the algorithm (`python -m PAMI.agent
   --constraints <Algorithm>`, or the "Validity constraints" section of its documentation), choose the thresholds
   for your data, and record the algorithm, its parameters and the PAMI version with every result.
3. **Verify results before relying on them.** Check the patterns against domain knowledge or a second method, and
   do not treat a pattern as a cause or as advice.
4. **Decide what may leave your machine.** Before using a remote provider with PAMI.agent, PAMI.chat, PAMI.gui or PAMI.assistant, decide
   whether your request and the summary statistics of your database may be sent to it, and use the local model
   otherwise ([Privacy](PRIVACY.md), Section 2).
5. **Accept the licence of a model before downloading it.** PAMI.assistant downloads open-weight models whose
   licences are set by their publishers.
6. **Protect your credentials.** Keep API keys in the environment or the provider's sign-in, never in a database,
   a report or a shared notebook.
7. **Manage the files PAMI writes.** Experiments are stored under `~/.cache/pami/experiments` unless you choose
   another folder; delete them when they are no longer needed, since they may contain a copy of your data.
8. **Keep PAMI up to date and report problems.** Install fixed versions, report bugs in the
   [issue tracker](https://github.com/UdayLab/PAMI/issues), and report vulnerabilities as described in
   [SECURITY.md](SECURITY.md).
9. **Please cite PAMI** in publications, as described in [CITATION.cff](CITATION.cff).
