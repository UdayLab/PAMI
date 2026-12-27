# Disclaimer of Results

*Effective 27 December 2026. This disclaimer is part of the [Consumer Terms of Use](CONSUMER_TERMS.md).*

PAMI (PAttern MIning) is a library of algorithms that discover patterns in databases, together with two components,
PAMI.agent, PAMI.chat, PAMI.gui and PAMI.assistant, that use language models to plan experiments and to explain pattern mining. In this
document, "we" means the University of Aizu together with the authors and maintainers of PAMI, and "you" means any person or organisation that uses PAMI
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
5. the behaviour of a language model used by PAMI.agent, PAMI.chat, PAMI.gui or PAMI.assistant, as described in Section 3.

You decide how to use the patterns that PAMI reports, and you should check them, and allow for those that it missed,
before you act on them. The validity constraints, error messages and validation checks of PAMI reduce the risk of a
misleading result, but they cannot eliminate it. Our liability is governed only by Section 7 of the
[Consumer Terms](CONSUMER_TERMS.md) and by Sections 15 to 17 of the AGPL-3.0.

## 3. Language models

PAMI.agent, PAMI.chat, PAMI.gui and PAMI.assistant use language models, which may run on your machine or be provided by a third party.
Language models can produce text that is incorrect, incomplete, outdated, biased or inconsistent between runs, and
they can misread a request. A model may therefore choose an unsuitable algorithm or threshold, explain a concept
wrongly, or describe a result in a misleading way. Its output reflects the data on which it was trained and the
decisions of its provider, neither of which we control. PAMI.agent records every decision of a model in the ledger of
its experiment and computes every reported number with PAMI itself, so that you can verify them, but we do not
guarantee the correctness, neutrality or fitness of any text that a model produces.

## 4. No professional advice

Nothing that PAMI, PAMI.agent, PAMI.chat, PAMI.gui or PAMI.assistant produces is medical, legal, financial, safety, engineering or other
professional advice. Do not base a decision that affects the health, safety, rights, finances or legal position of a
person on a result of PAMI without independent verification by a qualified person.

## 5. Warranty and liability

PAMI is free software distributed under the [GNU Affero General Public License, version 3 or any later version](LICENSE), whose Sections 15 to 17
state that the program comes without warranty and limit the liability for it. For the online services of the project,
Sections 6 and 7 of the [Consumer Terms](CONSUMER_TERMS.md) apply.
