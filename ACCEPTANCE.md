# What You Accept and What You Must Do

*Effective 27 December 2026. This checklist summarises the [Consumer Terms of Use](CONSUMER_TERMS.md); where the two
differ, the terms prevail.*

By installing or using PAMI, you accept the following points. Read the linked documents before your first use, and
again when you upgrade to a version in which they have changed.

## What you accept

- [ ] **The licence.** The code is free software under the [GPL-3.0](LICENSE); if you distribute PAMI or a modified
  version, you must do so under that licence, with its source code.
- [ ] **No warranty and no liability.** PAMI and its results are provided "as is", and its authors and contributors
  are not liable for damages arising from them, to the extent permitted by law ([Consumer Terms](CONSUMER_TERMS.md),
  Sections 6 and 7).
- [ ] **Results are your responsibility.** Patterns found or missed, whether because of bugs, data, parameters, the
  limits of the model, or the errors and bias of a language model, and every decision based on them, are your
  responsibility ([Disclaimer of Results](DISCLAIMER.md)).
- [ ] **The Usage Policy.** You will not use PAMI for the prohibited purposes, such as unlawful surveillance,
  re-identification or discrimination, or for significant decisions about people without human review
  ([Usage Policy](USAGE_POLICY.md)).
- [ ] **Third-party terms.** Each language-model provider, model licence and online service that you use through PAMI
  is governed by its own terms, which you accept with that provider ([Consumer Terms](CONSUMER_TERMS.md), Section 4).

## What you must do yourself

1. **Check your right to use the data.** Confirm that you may process each database, and comply with the
   data-protection law that applies, pseudonymising personal data where possible ([Privacy](PRIVACY.md), Section 4).
2. **Choose and record the parameters.** Read the validity constraints of the algorithm (`python -m PAMI.agent
   --constraints <Algorithm>`, or the "Validity constraints" section of its documentation), choose the thresholds
   for your data, and record the algorithm, its parameters and the PAMI version with every result.
3. **Verify results before relying on them.** Check the patterns against domain knowledge or a second method, and
   do not treat a pattern as a cause or as advice.
4. **Decide what may leave your machine.** Before using a remote provider with PAMI.agent or PAMI.assistant, decide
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
9. **Cite PAMI** in publications, as described in [CITATION.cff](CITATION.cff).
