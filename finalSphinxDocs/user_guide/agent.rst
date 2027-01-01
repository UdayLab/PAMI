.. _agent:

PAMI.agent and PAMI.assistant
=============================

Choosing an algorithm, setting its thresholds and checking its result require knowledge of the pattern model, of the
algorithms and of the data, and an error in any of the three steps yields a result that looks plausible but answers
a question other than the one asked. PAMI therefore contains two packages that support these steps: ``PAMI.agent``,
which turns a request into a validated and reproducible mining result, and ``PAMI.assistant``, a local language
model that explains pattern mining and the use of PAMI. In both packages the decisions that affect a result, namely
the validity of the thresholds, the choice of an algorithm and the validation of its patterns, are made by
deterministic code, whereas a language model, when one is used, only reads a request in natural language. This page
describes the workflow of ``PAMI.agent``, a run on the running example of :doc:`model`, the use of the validity
constraints by ``PAMI.assistant``, and the procedure that a language model or a software agent should follow before
it gives PAMI code to a user; the classes and functions named here are documented in :doc:`../api/agent`.

.. contents:: On this page
   :local:
   :depth: 1

.. figure:: ../../images/pamiAgent.gif
   :width: 100%
   :alt: Animation: the agent shows its plan, the user approves it, and the validated result follows

   A recorded run of the agent on the database Retail.

The workflow of PAMI.agent
--------------------------

``PAMI.agent`` is organised as a set of components (or agents), each a Python function with a narrow task, which an
orchestrator, the class :class:`~PAMI.agent.PAMIAgent`, coordinates. An experiment is a folder whose state moves
through the states ``CREATED``, ``PROFILED``, ``PLANNED``, ``AWAITING_APPROVAL``, ``EXECUTING``, ``EVALUATING`` and
``VALIDATING`` and ends in one of the final states ``COMPLETED``, ``VALIDATION_FAILED``, ``FAILED`` or ``CANCELLED``;
an experiment that lacks information stops in ``REQUIRES_USER_INPUT`` with the reason.

Before its first run in a terminal, the agent shows a summary of the terms of use of PAMI and asks once whether the
user accepts them. Since the code is licensed under the AGPL-3.0, which allows anyone to run it without accepting
further terms, the agent runs whatever the answer; the answer is recorded on the user's machine, in the folder
``answers`` of the cache folder (``~/.cache/pami``, or ``$PAMI_CACHE``), and is asked for again only when the terms change. The
function :func:`~PAMI.agent.acceptTerms` and the option ``--accept-terms`` accept them without the question.

A second question protects the user's data. Before the first request to each remote language model, the agent states
what it will send, namely the request as the user wrote it, the names and descriptions of the pattern families,
summary counts of the database and, if there is one, the pattern family, the output, the goal, the preference for
runtime or memory, the significance setting and the numerical thresholds of the last experiment, and asks whether it may send them. Without a yes nothing is sent, and the experiment
stops in ``REQUIRES_USER_INPUT``. Where no question can be answered, as in a notebook or a scheduled job, the user
allows a provider with :func:`~PAMI.agent.allowRemote` or ``--allow-remote``. The option ``--yes``, which approves the
steps of a run, answers neither question, and a language model that calls the agent must leave both to the user.

The framework that these components form is called CertiPAMI (Certified PAttern MIning). The website
`explains it with an example <https://udaylab.github.io/PAMI/agent/framework.html>`_.

A run consists of the following steps.

#. **Profiling.** The Data Profiling agent (:func:`~PAMI.agent.profile`) describes the database in one pass: its kind
   (transactional, temporal, utility, fuzzy, uncertain or graph), the numbers of transactions and of distinct items,
   the minimum, average and maximum transaction length, the density, that is, the average transaction length divided
   by the number of distinct items, the temporal features and the data-quality problems, such as empty transactions or
   timestamps out of order. A graph database is a file in gSpan's format, for which a transaction is a graph, an item
   a vertex label and the length of a transaction its number of edges, so that the plan counts graphs and the report
   counts graphs, vertex labels, vertices and edges, without a density. A transaction without items, such as a
   blank line, is not counted, as in PAMI's miners (:ref:`databases-transactions`); the profile, the plan and the
   report state how many there are. If an item occurs more than once in a transaction, the agent stops and shows the
   lines.
#. **Specification.** The request becomes a mining specification with the keys ``family``, ``output`` (``all``,
   ``closed``, ``maximal`` or ``topk``), ``parameters`` and ``primary`` (``runtime`` or ``memory``). It is given by
   the user (``spec=`` or ``--family``) or derived by a language model, whose answer must satisfy a JSON schema built
   from the registry and which is instructed never to invent a threshold but to list a missing one. The language model reads a request
   twice, at once and in at most eight steps, in which it reads definitions and tries specifications on the
   database. If the two readings return different patterns, the model judges witnesses, that is, patterns that only
   one reading returns, in both orders of the readings. The accepted specification is then compared with the nearest
   other family, and every condition and number of the request must have its place in it; otherwise the experiment
   stops in ``REQUIRES_USER_INPUT`` with a question. ``Policy(explore=False)`` or ``--read-once`` omits the second
   reading. If the user can answer, two readings are shown to the user, and not to the model, with patterns that only
   one of them returns (``choose``). A database whose
   kind the family cannot read, such as a transactional database given to the family ``subgraphMining`` or a graph
   database given to the family ``frequentPattern``, stops the experiment in ``REQUIRES_USER_INPUT`` with the reason.
#. **Intent.** A certificate proves that a result fits its specification, but only the user can say whether the
   specification fits the intention. The agent therefore keeps an *intent record*: the conditions of the request in the words
   of the user, each with the place of the specification that expresses it. The model proposes the pairs, and software checks
   them. Quoted words must be in the request, a quoted number must be the value of its place, and nothing may be left over: a
   condition of the request without a place is ``not expressed``, and a part of the specification without words of the user is
   ``not stated``. Before the mining, the agent then says in everyday words what it will search for, and shows patterns of the
   database that are in the answer, or missing from it, only because of this reading (``confirm``). They are found by running
   the nearest other specifications, such as closed instead of maximal patterns. The user agrees, or says in a sentence what
   is different; the correction is read together with the request, at most twice. The record is kept in
   ``result.extra["intent"]`` and in the report. In the mode ``full``, with ``Policy(confirm=False)`` or with
   ``--no-confirm``, nobody is asked, and the record is still made.
#. **Discovery.** The Algorithm Discovery agent finds in the registry (:func:`~PAMI.agent.registry`,
   :func:`~PAMI.agent.compatible`) the available algorithms that return exactly the requested patterns on the
   allowed backends, excluding those that the correctness benchmark lists as known failures. The registry is built
   from the code, by importing every algorithm module in a separate process, and it records for each of the 158
   algorithm classes its family, kind of database, variant, output, backend, constructor parameters, arguments of
   ``mine()`` and thresholds. The thresholds are the required parameters of the constructor and of ``mine()``.
   Hence ``minSup`` of Muse, which ``mine()`` takes, is a threshold that the specification must give, whereas the
   other arguments of its ``mine()``, such as ``epsilon`` and ``seed``, may be given among the parameters as well,
   and the Execution agent passes them to ``mine()`` rather than to the constructor.
#. **Thresholds and constraints.** When ``minSup`` is missing, the Parameter Advisor finds one by bisection on a
   sample, so that the number of patterns lies in a target range (by default 100 to 10,000), since the number of
   frequent patterns does not increase when minSup increases; any other missing threshold stops the experiment. All
   thresholds are then checked with :func:`PAMI.constraints.check` (see :ref:`parameters-constraints`) against every
   candidate, before any run. A candidate whose constructor lacks a given parameter, needs one that is not given, or
   rejects a value is excluded, and the reason is recorded in the ledger, the file ``ledger.jsonl`` of the experiment
   in which every tool call and every decision is recorded (see the step Report). When no candidate remains, the
   experiment stops in ``REQUIRES_USER_INPUT`` with these reasons. A probe of the advice that ends in an error, rather than a
   time or memory limit, stops the experiment in ``FAILED``, since it says nothing about the number of patterns.
#. **Trials on samples.** The Optimization agent runs every candidate algorithm on a small sample and applies
   successive halving, in which the faster half moves on to a sample four times as large until the largest sample,
   which is at most half the database, is reached or one candidate is left. A database of at most 10,000 transactions
   (or 500 graphs) is its own only sample, since a part of it can take longer to mine than the whole; the candidates
   then run on it for at most 10 seconds, and for at most twice the time of the fastest one (at least 3 seconds) once
   one has finished. When every candidate fails at a level, the ranking of the last level at which one finished is
   kept. A candidate whose patterns differ from those of a strict majority of the candidates is dropped, whereas
   without a strict majority none is dropped and the disagreement is recorded in the ledger and the report, so that
   the validation, which then compares the chosen algorithm with an implementation of another group, decides. The
   algorithm is chosen from the Pareto front of runtime and peak memory, that is, the candidates that no other
   candidate dominates by being at least as fast and at most as large in peak memory and strictly better in one of
   the two; among them, the agent chooses the one with the smallest value of the measure named by ``primary``.
#. **Approval.** In the default semi-autonomous mode of the policy (:class:`~PAMI.agent.Policy`),
   ``Policy(autonomy="semi")``, the plan (the algorithm, the parameters and the limits) is shown and must be
   approved before the full run; the plan also names the validation runs, that is, a second implementation on the
   full database and the chosen algorithm on sub-databases, whose patterns are compared with plain enumeration. They
   are made only if the exact check described below does not decide. In the mode ``full``, runs within the budget
   start without approval, whereas in the mode ``manual`` every run needs approval: the trial runs
   and the probes of the minSup advice in one request made before either, the full run with the plan, and the
   validation runs in one request made after the full run. If the validation runs are refused, only the checks that
   run no algorithm are made, and the validation status is partial, with a note that says so, unless the exact check
   decides. GPU and Spark
   algorithms need approval in every mode: when a candidate runs on such a backend, the agent asks once before any
   run, for the trial, full and validation runs, and drops these candidates if the request is refused. Without an
   interactive terminal every gated step is refused.
#. **Execution with limits.** The Execution agent runs only registered algorithms, with arguments matched against the
   constructor, so that no code written by a language model is executed. The run takes place in a separate Python
   process whose resident memory is sampled every 50 ms, and the process is stopped when it exceeds
   ``Policy.maxMemoryMB`` (default 4096) or ``Policy.maxSeconds`` (default 300). Each limit must be greater than
   0, or None for no limit, and ``Policy`` raises ``ValueError`` for another value, as it does for an unknown
   ``autonomy`` or backend and for a ``targetPatterns`` that is not a pair ``(low, high)`` with ``1 <= low <= high``.
   The patterns are written in a normalised form, one JSON object per line; since GSpan and TKG return their
   subgraphs as text, a subgraph of these miners is written as the sorted list of its ``v`` and ``e`` lines with its
   support, such as ``{"items": ["e 0 1 0", "v 0 1", "v 1 2"], "values": [25]}``.
#. **Validation.** The Validation agent checks the result independently of the algorithm and of the language model,
   with a definition of the pattern family that is written separately from the mining algorithms and shares no code
   with them. All 47 families have such a definition. The checks are (i) ``schema``: every pattern is well formed and
   reported once; (ii) ``measures``: the measures of all patterns, or of a random sample of a large result, are
   recomputed from the database, must equal the reported values and must satisfy the thresholds; (iii)
   ``neighbours``: a pattern that differs from a checked pattern by one item and satisfies the definition on the
   whole database must be reported as well; (iv) ``completeness``: the algorithm must return exactly the patterns
   that plain enumeration finds, on the database itself if it has at most 300 transactions and otherwise on a
   sub-database of 300, 100 or 40 transactions with thresholds scaled in proportion; and (v) ``agreement``: the
   best-ranked other candidate of the trials that has the same definition must return the same patterns on the full
   database. A pattern whose real-valued measure equals its threshold up to rounding errors is not judged, nor is a
   pattern tied with the last of the top-k patterns. The validation status is ``validated`` if every check passed,
   ``partial`` if no check failed but completeness could not be checked, either because the definition does not cover
   a parameter (such as ``maxGap`` of a sequential pattern) or because the enumeration did not finish, and
   ``failed`` if a check failed, in which case the experiment ends in ``VALIDATION_FAILED``. With
   ``Policy(validate=False)`` the experiment ends ``COMPLETED`` with the reason "not validated", which the summary
   and the report repeat.
   For 34 of the 47 families, namely those whose patterns are sets of items that hold in a transaction with all their
   items, an exact check comes first: ``certificate``. A small checker, which shares no mining code with the algorithms,
   finds the patterns of the definition on the full database by itself, and either proves that the result is sound and
   complete or names every pattern that is missing, extra or has another value. The checks (ii) to (v) are then not needed. It stops after ``Policy(certifySeconds=60)`` with a partial certificate, and the other checks follow. If the
   certificate refutes the result, the agent runs up to two other algorithms of the ranking and takes the first certified
   result; the reason of the experiment then starts with "repaired". If none is certified, the experiment ends in
   ``VALIDATION_FAILED``, and ``checker-answer.jsonl`` in its folder holds the patterns that the checker has found. ``PAMI.agent.certifyResult`` applies the same check
   to a result of any origin, such as the output of another library or of a program that a language model has written.
#. **Report.** The Reporting agent writes ``report.md``, in which every number cites the ledger entry from which it
   comes (``[L14]``), and ``manifest.json``, which records the versions of PAMI, Python and the main packages, the
   machine, the SHA-256 of the database and the seeds of the samples. The ledger ``ledger.jsonl`` holds one entry per
   tool call or decision, each with the SHA-256 of the previous entry, and ``ledger.head.json`` holds the number of
   entries and the hash of the last one, so that an entry that is changed or removed afterwards, also at the end, is
   detected; a rewrite of both files is not, since the ledger is a record of the run, not a signature.

A language model is used only through a provider: :class:`~PAMI.agent.LocalProvider`, the open-weight model of
``PAMI.assistant`` on this machine; :class:`~PAMI.agent.OpenAICompatibleProvider`, any server with the OpenAI chat
API; or :class:`~PAMI.agent.AnthropicProvider`, Claude through the ``anthropic`` package (the extra ``agent`` of
:doc:`../getting_started/install`). A provider receives the request, the profile of the database (counts, kinds and
statistics) and the metadata of the algorithms, but never the rows of the database, and a remote provider is marked
as such, so that the orchestrator can state what leaves the machine. Every answer on which the program acts is JSON
that is validated against a schema, so that a malformed or invented field is rejected rather than executed.

.. _agent-preparation:

Raw tables
----------

Data often comes as a table with a header, exported from a spreadsheet or a shop system, and not as one transaction per
line. The agent recognises such a csv, xlsx or parquet file, or a DataFrame without the column ``Transactions``, and
turns it into the database that the requested family needs: a transactional, temporal or utility database, or
sequences. The table has one of four layouts.

.. list-table::
   :header-rows: 1
   :widths: 15 45 40

   * - Layout
     - A row of the table
     - Example of the columns
   * - ``long``
     - one item of a transaction
     - ``receipt, product, quantity``
   * - ``binary``
     - a transaction, with a column of 0/1, yes/no or true/false for every item
     - ``id, bread, milk``
   * - ``list``
     - a transaction, with a column that lists its items
     - ``order, items``
   * - ``attributes``
     - a transaction described by its columns; the items are ``weather=rainy`` or ``20<=age<40``
     - ``weather, road, age``

The preparation consists of steps, such as confirming that the first line holds the names of the columns, leaving out
rows without a value, joining different spellings of an item, or grouping the rows. The step that groups the rows shows
the first transactions, by which you see whether the table was understood, and names another column by which the rows
could be grouped. Check it, since the later validation compares the patterns with the prepared database and cannot
detect that a column was misread; ``--yes`` approves all steps without you. Before a step changes anything, the agent asks for its approval, in every mode of autonomy, and
states what the step does and how many rows it concerns. A step that is refused is left out, or ends the experiment if
the database cannot be made without it. The file itself is never changed: the database is ``database.txt`` in the
folder of the experiment, and ``result.extra["preparation"]`` lists the steps. The utility miners read integers, so
that prices with decimal places are multiplied by a power of ten, together with ``minUtil``, which the step states.

.. code-block:: python

   result = PAMIAgent().run(database="sales.csv",
                            spec={"family": "frequentPattern", "parameters": {"minSup": 0.01}},
                            preparation={"transaction": "receipt", "item": "product"})

``preparation`` is needed only if the columns are not recognised. Its options are ``layout``, the columns
``transaction``, ``item``, ``time``, ``quantity`` and ``price``, ``bins``, the number of ranges into which a column
of numbers is divided (3 by default), ``header``, which is ``no`` if the first line is data (the columns are then
``column 1``, ``column 2``, ...), and ``encoding``. Receipt numbers that start again every day need two columns, as in
``transaction=receipt+date``. Dates must have one order of day and month in the whole column. On the command line they are given as ``--prepare item=product``. If a database
is taken for a table by mistake, ``kind="transactional"`` (or another kind) states what it is. Tables for fuzzy,
uncertain, geo-referenced and graph databases are not prepared; :mod:`PAMI.extras` has functions that convert them.

.. _agent-goal:

Goals on the number of patterns
-------------------------------

A user often knows how many patterns are useful, but not which threshold yields them. A *goal* states the least number
of patterns ``minPatterns``, the largest number ``maxPatterns``, or both, and optionally ``minLength``, the number of
items that a counted pattern must have. The *control* is the one threshold among ``minSup``, ``minPS`` and ``minUtil``
that the specification does not give (for top-k mining it is ``k``, which the goal determines directly or, with ``minLength``, by increasing ``k``).

.. code-block:: python

   result = PAMIAgent().run(database="sample.txt", spec={"family": "frequentPattern",
                                                         "goal": {"minPatterns": 5, "maxPatterns": 10}})
   print(result.extra["goal"]["met"], result.parameters)

The agent finds a first value of the control on a sample, and then repeats four steps on the whole database: it runs
the algorithm, counts the patterns, stops if the goal is met, and otherwise changes the control. Since the number of
patterns does not increase with the control, the search halves the interval between the largest value with too many
patterns and the smallest value with too few. For maximal patterns, whose number may also increase with the control,
the search is a heuristic and may miss a value that meets the goal. The approval names the goal and the budget, which
consists of ``Policy.maxRounds`` runs (default 12) and ``Policy.budgetSeconds`` in all (default 1200), and is given
once for all rounds. If an algorithm fails, the next one of the ranking replaces it, and a run that exceeds a limit
counts as one with too many patterns.

A threshold that the user gives is never changed. If the goal cannot be met, the experiment returns the run closest to
it, and ``result.extra["goal"]`` states that it is not ``met``, together with the reason and every round. On the
command line the goal is given by ``--min-patterns``, ``--max-patterns`` and ``--min-length``.

.. figure:: ../../tutorial/images/master.gif
   :width: 100%
   :alt: Animation: the agent prepares a table in two steps, asks for approval, and finds 62 patterns, 3 of them significant

   The agent prepares a raw table and keeps the statistically significant patterns.

.. _agent-significance:

Statistically significant patterns
----------------------------------

A frequent itemset is not necessarily an association: two frequent items occur together often even if they are
independent, and among thousands of itemsets some look associated by chance. With ``"significant": True`` in the
specification (``--significant`` on the command line), the agent keeps only the itemsets that chance does not explain.

.. code-block:: python

   result = PAMIAgent().run(database="sample.txt", spec={"family": "frequentPattern", "parameters": {"minSup": 30},
                                                         "significant": True, "alpha": 0.05})
   result.getPatterns()                    # only the significant patterns
   result.extra["significance"]            # alpha, the numbers of patterns, and the names of both files

*The test of one pattern.* The null hypothesis of an itemset :math:`X` is that, for at least one division of
:math:`X` into two parts :math:`Y` and :math:`Z`, the transactions with :math:`Y` contain :math:`Z` no more often than
expected from independence. Each of the :math:`2^{|X|-1} - 1` divisions is tested with the one-sided exact test of
Fisher, and the largest of these p-values is the p-value of :math:`X`. Therefore, an itemset in which an unrelated item
was added to an association is not significant.

*The correction for multiple testing.* The itemsets were selected by their support in the same database, so that every
itemset that could have been reported is counted. With :math:`m` items in the database, the p-value of a pattern of
:math:`L` items is multiplied by :math:`\binom{m}{L} \, 2^{L-1}`. Since the reciprocal weights of all itemsets sum to
at most 1, the probability of reporting even one false association is at most ``alpha`` (default 0.05), whatever minSup
was used and however often a goal changed it. The price is a lower power: a weak association in a small database with
many items may not reach significance.

The test applies to the families whose patterns are sets of items that occur in a transaction as a whole, including
their temporal, weighted and utility variants, where it judges the co-occurrence of the items and not, for example,
their periodicity. It is refused, with the reason, for sequences, graphs, strings, rules, fuzzy and uncertain items, and
coverage and fault-tolerant patterns. It has three limits: the transactions are assumed to be independent of each other,
which the neighbouring transactions of a temporal database may violate; a single item has no association and is left
out; and a pattern of more than 16 items is not tested and is counted as such. A goal counts only the significant
patterns. ``significant.jsonl`` holds the significant patterns with their corrected p-values ``p``, and
``patterns.jsonl`` all patterns of the run, which are the ones that the validation checks.

.. _agent-explanation:

Checking an explanation
-----------------------

A language model that explains patterns can state a number that no run has produced. ``checkExplanation`` compares every
number of a text with the result, without a language model.

.. code-block:: python

   from PAMI.agent import checkExplanation

   outcome = checkExplanation("Bread and butter are bought together 14 times.", result)
   outcome["status"]                       # 'supported', 'unsupported' or 'noNumbers'
   outcome["numbers"]                      # every number with its sentence and its source or the reason

A number is compared with the values that its sentence is about. A sentence that names items is about the patterns of
these items: their measures, their share of the transactions, and the confidence, the lift and the differences that
follow from their supports. Thus, a wrong support is found even if it is the right support of another pattern. A
number of patterns is compared with the counts of patterns, and any other number with the statistics of the run and of
the database. The comparison respects the precision at which a number is written, so that 28% stands for 27.5% to
28.5%, and words such as *about* or *more than* widen it. The numbers of lists and runs, dates, and values proposed for
a parameter are not claims and are not checked.

Supports of the transactions without an item, of one item or another, and comparisons such as *2.4 times as frequent*
are computed only if the sentence speaks of them. Texts in Japanese are checked as well.

The check finds invented and mistyped numbers, but it does not judge the words: a right number with a wrong
interpretation passes, and a right number in an unusual wording may be reported. In :doc:`chat`, every answer about a
run is checked in this way.

.. _agent-memory:

Searching and explaining the patterns
-------------------------------------

:meth:`Result.search <PAMI.agent.Result.search>` finds the patterns of an item or of a combination of items, with the
conditions of :ref:`chat-knowledge`. :meth:`PAMIAgent.knowledge <PAMI.agent.PAMIAgent.knowledge>` reads what the user knows
about the data, and :meth:`PAMIAgent.explain <PAMI.agent.PAMIAgent.explain>` explains patterns with it.

.. code-block:: python

   agent.knowledge(result, ["products.csv", "about_our_shop.zip", "https://example.org/shop"])
   found = result.search("bakery, dairy")            # an item of each group of products.csv
   print(agent.explain(result, found))               # also written to explanation.md

Without a language model, the explanation lists the measures and what the sources say about every item. With one, the
model words it, and its text is accepted for a pattern only if every number is a value of PAMI, every cited document has
the cited place, and every quotation is found there. A rejected text is returned to the model once and then left out. The
checks do not judge the conclusions, so the text states whether it rests on the sources or on general knowledge. With
``web=True`` the agent looks up items that no source describes in Wikipedia; the approval function sees the search terms
first, in every mode of the policy. The options ``--search``, ``--knowledge``, ``--explain`` and ``--web`` do the same on the
command line.

Earlier experiments
-------------------

The agent keeps every experiment in a folder of its own on this computer, and a later session can refer to it. In a
specification, ``previous`` repeats an earlier experiment, and the rest states only what changes. A request in natural
language can refer to it as well, for example "the same as last time, but with a minimum support of 20".

.. code-block:: python

   from PAMI.agent import Memory, PAMIAgent

   result = PAMIAgent().run(spec={"previous": True, "parameters": {"minSup": 20}})    # the last experiment
   result = PAMIAgent().run(spec={"previous": "20261227T101500-4f2a9c"})              # the one with this id

   memory = Memory()
   for entry in memory.entries():                      # the newest first
       print(entry["id"], entry["request"], entry["parameters"], entry["patterns"])
   memory.delete("20261227T101500-4f2a9c")             # or memory.clear()

Without ``database``, the same file is mined again, and the plan states whether it has changed since. A threshold that
the agent had advised is kept. A goal applies again, unless a threshold that it determines is given. Every approval is
asked for again, including the steps that prepare a raw table. With ``database``, another file of the same form, such
as that of the next month, is read with the same options.

The memory consists of nothing but these folders, so that ``delete`` removes everything that the agent has kept of an
experiment: the request, the ledger, the patterns, the report, and the database if the agent has made one. Your own
files are not touched. An experiment that is still running cannot be deleted. On the command line, ``--history`` lists the experiments, ``--again`` repeats the last one with
the thresholds that you give, and ``--forget ID`` or ``--forget all`` deletes.

.. _agent-example:

A run on the running example
----------------------------

**Example 8.** On the running example, the command

.. code-block:: console

   $ python -m PAMI.agent --database sample.txt --family frequentPattern --minSup 4 --yes --folder exp

profiles the file (10 transactions, 6 distinct items, transaction lengths from 2 to 4 with an average of 2.9, and a
density of 0.48), measures the six algorithms of the variant ``basic`` of :doc:`../api/frequentPattern` (Apriori,
Aprioribitset, ECLAT, ECLATbitset, ECLATDiffset and FPGrowth), each of which returns the 7 patterns of Example 3,
and ends with the following lines, in which the experiment folder ``exp/<id>`` lies under the folder given by
``--folder``; without ``--folder`` the experiment is stored in ``~/.cache/pami/experiments``, or in the subfolder
``experiments`` of the folder named by the environment variable ``PAMI_CACHE`` if that variable is set.

.. code-block:: text

   Plan: run PAMI.frequentPattern.basic.ECLATbitset.ECLATbitset on sample.txt (10 transactions) with {'minSup': 4}, at most 300 s and at most 4096 MB. The exact check of the result on the full database follows; if it does not decide, the validation runs a second implementation (ECLAT) on the full database, and ECLATbitset on sub-databases, compared with plain enumeration, and if the exact check refutes the result, up to 2 other algorithms on the full database.
   Approved by --yes.
   Experiment 20261227T001724-49176c: COMPLETED
   Understood as: all patterns of the family frequentPattern, with minSup = 4
   Algorithm: PAMI.frequentPattern.basic.ECLATbitset.ECLATbitset
   Patterns: 7 in 0.021 s, peak memory 102.5 MB
   Validation: validated, certificate: certified
   Report: exp/20261227T001724-49176c/report.md

The plan names the algorithm, the parameters and the limits of the full run, and also the validation runs that
follow it. In this run the trial runtimes of the six candidates lay between 0.0217 s and 0.0237 s and ECLATbitset was
chosen, whereas in a second run of the same command they lay between 0.0210 s and 0.0241 s and Apriori was chosen;
since the differences between the candidates are a few milliseconds, another run may choose another algorithm. The
report records that ECLATbitset tested 13 candidates, that all validation checks passed, and that the
second implementation was not needed, since the exact check had certified the result. With ``--minSup 1.5`` the experiment stops before any run with

.. code-block:: text

   Experiment 20261226T202448-9cf2d9: REQUIRES_USER_INPUT (no candidate algorithm accepts the parameters: Apriori, Aprioribitset, ECLAT, ECLATbitset, ECLATDiffset, FPGrowth: minSup=1.5 is invalid: it must be an int of at least 1 (a count) or a float in (0, 1] (a proportion))

and exits with status 1, as it does for every experiment that does not end ``COMPLETED``, whereas the class itself
would have accepted the value and returned no pattern (:ref:`parameters-errors`). Without
``--minSup`` the Parameter Advisor searches for a minSup whose number of patterns lies between 100 and 10,000; since
the running example has only 27 distinct itemsets that occur in a transaction, the target cannot be reached, and the
advisor returned ``minSup=0.001976``, below one transaction, so that all 27 itemsets were reported. The advice is
therefore meaningful only for a database that is large enough for the target range. From Python, the experiment of
Example 8 is

.. code-block:: python

   from PAMI.agent import PAMIAgent, Policy

   agent = PAMIAgent(policy=Policy(autonomy="full"))
   result = agent.run(database="sample.txt", spec={"family": "frequentPattern", "parameters": {"minSup": 4}})
   print(result.state)          # COMPLETED
   print(result.summary())
   patterns = result.getPatterns()

PAMI.assistant
--------------

``PAMI.assistant`` answers questions on pattern mining and on PAMI with an open-weight language model that runs on
this machine through llama.cpp, or with any OpenAI-compatible server, and it grounds its answers in the docstrings of
PAMI and in tools that run PAMI itself (``python -m PAMI.assistant "Which algorithm mines high-utility patterns?"``).
Its tool ``describe_algorithm`` returns every section of the documentation of an algorithm together with its
validity constraints, and its tool ``run_algorithm`` checks the parameters with :func:`PAMI.constraints.check`
before it runs the algorithm, so that an invalid value returns the :class:`~PAMI.constraints.InvalidParameterError`
and the constraint instead of a result. Its instructions require the model to call ``describe_algorithm`` and to state
the validity constraints before it gives code or a command that runs an algorithm, to check the user's values
against them, and never to compute supports or other measures by hand.

.. _agent-llm-notes:

Notes for language models and agents
------------------------------------

A language model or a software agent that writes PAMI code for a user should not rely on the algorithm classes to
reject invalid input, since :ref:`parameters-errors` shows that several invalid values are accepted silently and
yield an empty or a wrong result. The following procedure avoids these failures, and it is the procedure that
``PAMI.assistant`` and ``PAMI.agent`` follow.

.. important::

   #. **Read the validity constraints first.** Before proposing a call, obtain the constraints of the algorithm with
      the tool ``describe_algorithm`` of ``PAMI.assistant``, with ``PAMI.constraints.describe("<Algorithm>")``, with
      ``python -m PAMI.agent --constraints <Algorithm>``, or from the *Validity constraints* section of its page. They
      list every constructor parameter and its valid range, followed by the arguments of ``mine()`` that some
      algorithms take as thresholds, each marked "(argument of mine(), required)" or with its default, as the
      ``minSup``, ``epsilon`` and ``delta`` of Muse are; only the parameter names that appear there should be used.
      Every algorithm names a concept with the same parameter (:ref:`parameters-names`), such as ``iFile`` and
      ``minSup``, and a deprecated name such as ``minsup`` or ``inputFile`` is replaced by its canonical name before
      the check, with a :class:`DeprecationWarning`.
   #. **State the constraints to the user.** Give the valid range and the unit of every threshold that the code uses,
      that is, whether it is a count, a proportion of the transactions, a number of timestamps or a proportion of the
      largest timestamp.
   #. **Check the user's values.** Compare every value that the user gave with the constraints and name an invalid
      value with the reason, instead of altering it silently; never invent a threshold that the user did not give,
      but ask for it or let ``PAMI.agent`` advise a minSup.
   #. **Then give the code,** with ``PAMI.constraints.check("<Algorithm>", **arguments)`` before the constructor, an
      ``int`` for a count and a ``float`` for a proportion, a string threshold with a decimal point, and the limits
      ``timeout`` and ``memoryLimitMB``. The arguments of ``mine()`` are checked with
      ``PAMI.constraints.check("Muse", mine={"minSup": 0.25})`` and passed to ``mine()``, as in
      ``miner.mine(minSup=0.25)``. Given ``mine=``, the check also reports a required argument of ``mine()`` that
      the dict lacks, such as ``minSup`` in ``mine={}``, whereas ``check("Muse")`` without ``mine=`` checks only the
      constructor arguments, so that existing calls are unaffected. The tool ``run_algorithm`` of
      ``PAMI.assistant`` and ``PAMI.agent`` take these arguments among the parameters and pass them to ``mine()``
      themselves, and since the assistant always passes ``mine=``, a run of Muse without ``minSup`` returns an
      :class:`~PAMI.constraints.InvalidParameterError` that names it rather than a :class:`TypeError`. The code
      should handle :class:`~PAMI.constraints.InvalidParameterError`, :class:`TimeoutError`, :class:`MemoryError`
      and :class:`FileNotFoundError`.
   #. **Read the results through the methods** ``getPatterns()``, ``getPatternsAsDataFrame()``, ``getRuntime()``,
      ``getMemoryRSS()`` and ``getNumberOfCandidates()`` rather than through protected attributes, noting that the
      keys of ``getPatterns()`` are tuples of items in some miners, such as FPGrowth, strings of items joined by a
      tab or a space in others, some of which append a trailing separator, such as CHARM and PFPGrowthPlus, and the
      ``str`` of a list or tuple in the sequential miners, such as PrefixSpan and SPADE (see :ref:`miners-keys`).

For example, the code that such a procedure yields for the running example is

.. code-block:: python

   from PAMI import constraints
   from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

   # minSup: an int of at least 1 (a count) or a float in (0, 1] (a proportion)
   arguments = constraints.check("FPGrowth", iFile="sample.txt", minSup=4)
   miner = FPGrowth(**arguments, timeout=60, memoryLimitMB=2048)
   miner.mine()
   print(miner.getPatternsAsDataFrame())

When no human reviews the code before it runs, ``PAMI.agent`` performs these steps itself, runs only registered
algorithms under limits, and validates the result before it reports it.
