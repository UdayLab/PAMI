# Consumer Terms of Use

*Effective 27 December 2026.*

These terms govern your use of the online services of the PAMI (PAttern MIning) project, namely the hosted datasets,
the documentation site, the issue tracker and the discussion channels (the "Services"). They are not a licence of the
software. The software PAMI, including the Python package `pami`, PAMI.agent, PAMI.chat, PAMI.gui and PAMI.assistant (the "Software"), is
licensed to you under the [GNU Affero General Public License, version 3 or any later version](LICENSE)
(AGPL-3.0), and by nothing in these terms, and you may run it without
accepting these terms.

"We" and "us" mean the Public University Corporation, the University of Aizu (公立大学法人会津大学), Aizuwakamatsu,
Fukushima, Japan, together with the authors and maintainers of PAMI. "You" means the person or organisation that uses
the Services. A "consumer" is an individual who does not act as, or for the purposes of, a business. If you use the
Services on behalf of an organisation, you confirm that you are authorised to accept these terms for it. The platforms
on which the Services run, such as GitHub, PyPI and Read the Docs, have their own terms.

## 1. Agreement

You agree to these terms when you confirm them, for example in PAMI.agent, or when you use a Service after we have
shown you, at the point of use, that these terms form part of the contract for that Service. Installing or running the
Software does not mean that you accept these terms. The following documents form part of them:

- the [Usage Policy](USAGE_POLICY.md), which is a condition of the Services and, for the Software, a statement of the
  conduct that we ask for;
- the [Disclaimer of Results](DISCLAIMER.md), which explains why the patterns found or missed, and the output of
  language models, must be checked before they are used;
- the [Privacy and Data Handling](PRIVACY.md) statement, which states what data leaves your machine and when;
- the [Code of Conduct](CODE_OF_CONDUCT.md), for participation in the project's channels.

The summary in [ACCEPTANCE.md](ACCEPTANCE.md) lists what you should know and do.

## 2. Licence of the Software

Nothing in these terms restricts the rights that the AGPL-3.0 grants you to run, study, modify and distribute the
Software, and where these terms and the AGPL-3.0 conflict about the Software, the AGPL-3.0 prevails.

## 3. Your responsibilities

You are responsible for:

1. the databases that you mine, including your right to use them and their compliance with data-protection law;
2. the choice of algorithm, thresholds and other parameters, and the verification of every result before you rely on
   it;
3. every decision that you make, and every action that you take or omit, on the basis of patterns found or missed by
   PAMI or of text produced by a language model;
4. the security of your systems and of the credentials, such as API keys, that you give PAMI.agent, PAMI.chat, PAMI.gui or PAMI.assistant;
5. your compliance with the terms, policies and licences of third parties, as described in Section 4.

## 4. Third-party software and services

PAMI depends on third-party Python packages, each under its own licence. PAMI.agent, PAMI.chat, PAMI.gui and PAMI.assistant can use
language models and services provided by third parties, such as Anthropic, Hugging Face, an OpenAI-compatible server,
Discord or Google. Your use of each such service is governed by that provider's terms and privacy policy, which you
must accept with the provider; we are not party to that relationship, and we are not responsible for the availability,
cost, output or data handling of any third-party service. Any fees charged by a provider are yours.

## 5. Results, bugs and bias

The patterns that PAMI reports are statistical observations of the database that you supplied, under the parameters
that you chose. They may be incomplete or wrong because of defects in the software, problems in the data, the limits
of the mining model, or the errors and bias of a language model. As the [Disclaimer of Results](DISCLAIMER.md)
explains, it is for you to check the knowledge discovered with PAMI, and to allow for the knowledge that it missed,
before you act; our liability is governed by Section 7.

## 6. No promise of quality

We provide the Services free of charge and in the state in which they are at the time of use. We do not promise that
they are free of defects, complete, accurate, suitable for a particular purpose or continuously available, and we may
change or end them. The Software is provided without warranty, as stated in Section 15 of the AGPL-3.0. This section
describes what we promise; it does not limit liability for damage, which Section 7 governs.

## 7. Limitation of liability

1. **Intent and gross negligence.** Nothing in these terms excludes or limits our liability for damage caused by our
   intent or gross negligence, or by that of our representatives or of persons whom we employ or use.
2. **Consumers.** If you are a consumer and we cause you damage by negligence that is not gross negligence (slight
   negligence), we compensate the damage that ordinarily arises from our breach or unlawful act, but not lost profits
   or damage that arose from special circumstances. This limitation applies only to slight negligence, and it does not
   apply to injury to life or body.
3. **Organisations and persons acting for a business.** If you are not a consumer, we are not liable for damage caused
   by slight negligence. This exclusion does not apply to intent or gross negligence, or to injury to life or body.
4. **No fault.** We are not liable for damage that we did not cause by intent or negligence, for example damage caused
   by your choice of data, parameters or thresholds, by your reliance on a pattern without checking it, or by a
   third-party service.
5. **The Software.** Sections 15 to 17 of the AGPL-3.0 apply to the Software.
6. Mandatory rights that you have under the law of the country where you live remain unaffected.

## 8. Governing law and court

1. These terms are governed by the law of Japan, excluding the United Nations Convention on Contracts for the
   International Sale of Goods. If you are a consumer, you also keep the protection of the mandatory rules of the
   country where you habitually live.
2. If you are not a consumer, the Fukushima District Court, at its Aizuwakamatsu Branch where the allocation of cases
   of the court allows (福島地方裁判所会津若松支部), has exclusive jurisdiction in the first instance over disputes
   arising from these terms.
3. If you are a consumer, paragraph 2 does not apply. You may bring a claim before that court or before any other court
   that has jurisdiction by law, including one in the country where you live. We bring claims against you only before a
   court that has jurisdiction by law.
4. This section does not apply to disputes for which the law prescribes another exclusive jurisdiction, such as actions
   concerning the author's rights in a computer program under Article 6 of the Code of Civil Procedure of Japan, and it
   does not add any condition to the AGPL-3.0.

## 9. Contributions

Contributions to PAMI are licensed under the AGPL-3.0 as described in [CONTRIBUTING.md](CONTRIBUTING.md). By
contributing, you confirm that you have the right to submit the contribution under that licence.

## 10. Changes to these terms

1. We may change these terms under Article 548-4 of the Civil Code of Japan, without your individual consent, if the
   change suits the general interest of the users, or if it does not conflict with the purpose of the contract and is
   reasonable in view of the need for it, the appropriateness of the new content and the other circumstances, for
   example because the law, a Service or a security requirement has changed.
2. Before a change takes effect, we publish in the repository of the project that the terms will change, the new text
   and the effective date. Changes that are not to your advantage are published at least 30 days before that date,
   unless the law or an urgent security need requires a shorter period.
3. If you do not agree, you can stop using the Services at any time and without charge.
4. A change of these terms never changes the licence of the Software, and the licence that accompanies a release
   continues to apply to that release.

## 11. Severability and contact

If a provision of these terms is held invalid or unenforceable, the remaining provisions remain in effect. Questions
about these terms can be raised as an issue in the [GitHub repository](https://github.com/UdayLab/PAMI).
