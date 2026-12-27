# Disclaimer of Results

*Effective 27 December 2026. This disclaimer is part of the [Consumer Terms of Use](CONSUMER_TERMS.md).*

PAMI (PAttern MIning) is a library of algorithms that discover patterns in databases, together with two components,
PAMI.agent and PAMI.assistant, that use language models to plan experiments and to explain pattern mining. In this
document, "we" means the authors and contributors of PAMI, and "you" means any person or organisation that uses PAMI
or its results.

## 1. Patterns are statistical observations, not knowledge

A pattern that PAMI reports is a set of items, a sequence or a subgraph whose measures (support, periodicity, utility,
probability and the like) satisfy the thresholds that you specified on the database that you supplied. Such a pattern
is a statistical regularity of that database. It does not by itself establish a cause, a rule that holds outside the
database, or a fact about the real world. Whether a pattern is meaningful, useful, true, lawful to act upon or
appropriate for a decision is a judgement that only you can make, using knowledge of your domain.

## 2. Knowledge discovered and knowledge missed

We make no representation and give no warranty that the patterns which PAMI reports, or the patterns which it fails
to report, are complete, correct or suitable for any purpose. In particular, a result may be incomplete or wrong
because of:

1. defects (bugs) in an algorithm, in its implementation, or in a library on which PAMI depends;
2. errors, omissions, noise or bias in the input database, including its format, its encoding and the way in which
   it was collected or sampled;
3. the choice of thresholds, parameters, algorithm or hardware, including limits of time and memory that stop a run
   before it completes;
4. the inherent limits of the mining model, since every model finds only the kind of pattern that it defines and
   misses every other kind;
5. the behaviour of a language model used by PAMI.agent or PAMI.assistant, as described in Section 3.

Consequently, knowledge discovered with PAMI, knowledge missed by PAMI, and every consequence of acting or not acting
upon either are your responsibility and not ours. The validity constraints, error messages and validation checks of
PAMI reduce the risk of a misleading result, but they cannot eliminate it.

## 3. Language models

PAMI.agent and PAMI.assistant use language models, which may run on your machine or be provided by a third party.
Language models can produce text that is incorrect, incomplete, outdated, biased or inconsistent between runs, and
they can misread a request. A model may therefore choose an unsuitable algorithm or threshold, explain a concept
wrongly, or describe a result in a misleading way. Its output reflects the data on which it was trained and the
decisions of its provider, neither of which we control. PAMI.agent records every decision of a model in the ledger of
its experiment and computes every reported number with PAMI itself, so that you can verify them, but we do not
guarantee the correctness, neutrality or fitness of any text that a model produces.

## 4. No professional advice

Nothing that PAMI, PAMI.agent or PAMI.assistant produces is medical, legal, financial, safety, engineering or other
professional advice. Do not base a decision that affects the health, safety, rights, finances or legal position of a
person on a result of PAMI without independent verification by a qualified person.

## 5. No warranty and limitation of liability

PAMI is free software distributed under the [GNU General Public License, version 3](LICENSE). As Sections 15 and 16
of that licence state, the program is provided "as is", without warranty of any kind, and, unless required by
applicable law or agreed to in writing, no copyright holder or other party who modifies or conveys the program is
liable to you for damages, including any general, special, incidental or consequential damages arising out of the use
or inability to use the program, which includes the loss of data, data being rendered inaccurate, and losses that you
or third parties sustain. These terms apply equally to the patterns, reports, explanations and other results that
PAMI produces. Where applicable law does not permit the exclusion or limitation of a liability, that liability is
limited to the extent that the law permits.
