.. _terminal:

Terminal interfaces and help
============================

Every algorithm of PAMI can be run from a terminal as well as from Python, so that a single experiment needs no
program and a series of experiments can be scripted in a shell. This page describes, in this order, (i) the main
function of an algorithm module, its arguments and the usage message that it prints for a wrong number of arguments;
(ii) ``python -m PAMI``, which runs any algorithm module under a time and memory limit; (iii) the terminal interface of
:doc:`agent`; and (iv) the ways of obtaining help on an algorithm. The examples use the running example of
:doc:`model`, stored in ``sample.txt``.

.. contents:: On this page
   :local:
   :depth: 1

.. _terminal-main:

The main function of an algorithm module
----------------------------------------

Every algorithm module ends with a block ``if __name__ == "__main__":`` (see :ref:`miners-anatomy`), so that the
module can be run with ``python -m``. Its positional arguments are the input file, the output file, the thresholds in
the order of the constructor, and an optional separator:

.. code-block:: console

   $ python -m PAMI.frequentPattern.basic.FPGrowth inputFile outputFile minSup [sep]
   $ python -m PAMI.periodicFrequentPattern.basic.PFPGrowth inputFile outputFile minSup maxPer [sep]

Since every argument reaches the constructor as a string, a threshold is read by the rule of Definition 4 of
:doc:`model`, so that ``4`` is a count and ``0.4`` a proportion. On the running example the call and its output are

.. code-block:: console

   $ python -m PAMI.frequentPattern.basic.FPGrowth sample.txt out.txt 4
   Frequent patterns were generated successfully using frequentPatternGrowth algorithm
   Total number of Frequent Patterns: 7
   Total Memory in USS: 98996224
   Total Memory in RSS 106233856
   Total ExecutionTime in seconds: 0.0005309581756591797

and the file ``out.txt`` holds the seven patterns of Example 3, one per line, with the items separated by tabs and
followed by ``:`` and the support (``a:7``, ``b:7``, ``c:7``, ``e:4``, ``a<tab>b:5``, ``a<tab>c:4``, ``b<tab>c:5``).
The memory and the runtime depend on the machine.

With a wrong number of arguments the module prints its usage and exits with status 1, so that the usage line
documents the order of the arguments of every module:

.. code-block:: console

   $ python -m PAMI.frequentPattern.basic.FPGrowth sample.txt
   Error! The number of input parameters do not match the total number of parameters provided
   Usage: python -m PAMI.frequentPattern.basic.FPGrowth inputFile outputFile minSup [sep]
   $ python -m PAMI.periodicFrequentPattern.basic.PFPGrowth temporal.txt
   Error! The number of input parameters do not match the total number of parameters provided
   Usage: python -m PAMI.periodicFrequentPattern.basic.PFPGrowth inputFile outputFile minSup maxPer [sep]

Some older modules print only the usage line; EFIM, for example, prints
``Usage: python -m PAMI.highUtilityPattern.basic.EFIM inputFile outputFile minUtil [sep]``, and it converts
``minUtil`` with ``int()`` before calling the constructor, so that a non-integer utility given in a terminal raises
:class:`ValueError` there. An invalid threshold is rejected by the constructor as in :ref:`parameters-errors`, which
ends the module with a traceback and exit status 1; for example, ``python -m PAMI.frequentPattern.basic.FPGrowth
sample.txt out.txt 0`` ends with

.. code-block:: text

   PAMI._thresholds.InvalidThresholdError: FPGrowth: minSup must be greater than 0, but '0' was given. Use a value of
   at least 1, or, where FPGrowth reads minSup as a proportion, a decimal number between 0 and 1.

.. _terminal-limits:

Running a module under limits: ``python -m PAMI``
--------------------------------------------------

A run from a terminal is bounded by the default ``timeout`` of 2700 seconds, and the module ``PAMI`` itself runs any
algorithm module in a separate process under a time and a memory limit that the parent process enforces, including
the start of the interpreter and native code. Its help is

.. code-block:: console

   $ python -m PAMI --help
   usage: python -m PAMI [-h] [--timeout SECONDS|none] [--memory-limit-mb MiB] module ...

   Run an existing PAMI miner CLI under process-level time and memory limits.

   positional arguments:
     module                Fully qualified PAMI miner module
     arguments             Existing miner CLI arguments

   options:
     -h, --help            show this help message and exit
     --timeout SECONDS|none
                           Maximum wall-clock time of the miner process in seconds, or none for no
                           limit (default: 2700)
     --memory-limit-mb MiB
                           Maximum resident memory of the miner process in MiB (default: no limit)

The arguments after the module are those of the module itself. The default timeout is 2700 seconds, ``none``
disables it, and the memory is sampled every 50 ms. A run that exceeds a limit is killed, together with its process
group, and the module prints the reason and exits with status 124 for the time limit and 125 for the memory limit,
whereas a limit that is not positive and a module whose name does not start with ``PAMI.`` are rejected with exit
status 2. On a synthetic dense database of 60 transactions with 25 of 40 items each, for example,

.. code-block:: console

   $ python -m PAMI --timeout 5 PAMI.frequentPattern.basic.FPGrowth dense.txt out.txt 1
   PAMI.frequentPattern.basic.FPGrowth exceeded its 5-second timeout
   $ python -m PAMI --memory-limit-mb 150 PAMI.frequentPattern.basic.FPGrowth dense.txt out.txt 1
   PAMI.frequentPattern.basic.FPGrowth exceeded its 150 MiB RSS limit
   $ python -m PAMI --timeout 0 PAMI.frequentPattern.basic.FPGrowth dense.txt out.txt 1
   usage: python -m PAMI [-h] [--timeout SECONDS|none] [--memory-limit-mb MiB] module ...
   python -m PAMI: error: timeout must be positive and finite, or None to disable

.. _terminal-agent:

The terminal interface of PAMI.agent
------------------------------------

The package :doc:`agent` chooses, runs and validates an algorithm for a request, and its terminal interface,
``python -m PAMI.agent``, prints the following help:

.. code-block:: console

   $ python -m PAMI.agent --help
   usage: python -m PAMI.agent [-h] [--database DATABASE] [--schema SCHEMA] [--plan FILE]
                               [--store TABLE] [--family FAMILY] [--output OUTPUT] [--memory]
                               [--kind KIND] [--sep SEP] [--autonomy {semi,full,manual}] [--yes]
                               [--no-confirm]
                               [--max-seconds MAX_SECONDS] [--max-memory MAX_MEMORY] [--gpu]
                               [--spark] [--min-patterns MIN_PATTERNS] [--max-patterns MAX_PATTERNS]
                               [--min-length MIN_LENGTH] [--prepare NAME=VALUE] [--significant]
                               [--alpha ALPHA] [--max-rounds MAX_ROUNDS]
                               [--budget-seconds BUDGET_SECONDS] [--certify-seconds CERTIFY_SECONDS]
                               [--read-once] [--folder FOLDER] [--local] [--url URL] [--model MODEL]
                               [--anthropic] [--again [ID]] [--history] [--forget ID]
                               [--constraints ALGORITHM] [--search ITEMS] [--explain]
                               [--knowledge SOURCE] [--web] [--language LANGUAGE] [--teach TOPIC]
                               [--quiz TOPIC] [--level {beginner,intermediate,advanced}]
                               [--questions QUESTIONS] [--formats FORMATS] [--seed SEED]
                               [--save FILE] [--mcp] [--data FOLDER] [--accept-terms]
                               [--allow-remote]
                               [request]

   Terminal interface of PAMI.agent.

   Examples::

       python -m PAMI.agent --database Mushroom.tsv --family frequentPattern --minSup 0.3
       python -m PAMI.agent --database Mushroom.tsv --family frequentPattern            # minSup is advised
       python -m PAMI.agent --database T10I4D100K.txt "frequent patterns, use little memory" --local
       python -m PAMI.agent --database Mushroom.tsv "frequent patterns" --url http://127.0.0.1:8080
       python -m PAMI.agent --database shop.txt --family frequentPattern --minSup 0.1 --search "bread, milk"
       python -m PAMI.agent --database shop.txt --family frequentPattern --minSup 0.1 --explain --knowledge products.csv --local
       python -m PAMI.agent --constraints PFPGrowth                     # the validity constraints of an algorithm
       python -m PAMI.agent --teach periodic --level advanced --save lesson.docx
       python -m PAMI.agent --mcp --data ~/shop                          # a server for another agent, such as Claude Code
       python -m PAMI.agent --quiz frequent --questions 10 --formats choice,blank,match --save quiz.docx

   Thresholds are given as ``--name value`` after the options (``--minSup 0.3 --maxPer 100``), with the parameter names
   of PAMI (``--minSup``, ``--maxPer``, ``--minPS``, ...); a deprecated name, such as ``--minsup`` or ``--period``, is
   still accepted with a note and replaced by its canonical name. An int is a count and a float a proportion; with a
   request in natural language they replace the thresholds that the model reads from it. In the default semi-autonomous
   mode the plan is shown and must be approved before the full run; ``--yes`` approves every gated step, ``--autonomy
   full`` starts runs within the limits without asking. The agent asks once whether the user accepts the
   terms of use, and before the first request to a remote model whether the data may be sent to it; ``--accept-terms`` and
   ``--allow-remote`` answer these questions in advance, whereas ``--yes`` does not.

   positional arguments:
     request               the request in natural language (needs --local, --url or --anthropic)

   options:
     -h, --help            show this help message and exit
     --database DATABASE   the database file, or the address of a database, such as
                           postgresql://user@host/shop; its password is asked for, or taken from
                           PAMI_DATABASE_PASSWORD
     --schema SCHEMA       the schema of the tables of a SQL database, if not the default one
     --plan FILE           a JSON file that states what to read from a database: table, joins,
                           columns and where
     --store TABLE         write the patterns to this new table of the database
     --family FAMILY       the pattern family, e.g. frequentPattern (instead of a request)
     --output OUTPUT       all (the default), closed, maximal or topk
     --memory              prefer the algorithm that uses the least memory
     --kind KIND           the kind of the database, if the profile is wrong
     --sep SEP             the separator of the items
     --autonomy {semi,full,manual}
     --no-confirm          do not show how a request in natural language was understood
                           and ask whether it is right; --yes and --autonomy full do not
                           ask either
     --yes                 approve every gated step: the plan, the trial and validation runs of
                           --autonomy manual, the GPU or Spark algorithms, and the download of
                           --local
     --max-seconds MAX_SECONDS
     --max-memory MAX_MEMORY
                           MB
     --gpu                 allow CUDA algorithms (approved once, in every mode, before their first
                           run)
     --spark               allow Spark algorithms (approved once, in every mode, before their first
                           run)
     --min-patterns MIN_PATTERNS
                           goal: at least so many patterns; the agent adjusts the threshold that is
                           not given
     --max-patterns MAX_PATTERNS
                           goal: at most so many patterns
     --min-length MIN_LENGTH
                           goal: count only patterns with at least so many items
     --prepare NAME=VALUE  how to read a raw table with a header, such as transaction=receipt,
                           item=product, time=date, quantity=qty, price=price, bins=3, layout=long,
                           where=site=station (the rows to use), header=no or encoding=cp932; repeat
                           it for several options
     --significant         keep only the itemsets that are statistically significant after the
                           correction for multiple testing
     --alpha ALPHA         significance level of --significant (default 0.05)
     --max-rounds MAX_ROUNDS
                           with a goal, at most so many full runs
     --budget-seconds BUDGET_SECONDS
                           with a goal, the time of all full runs
     --certify-seconds CERTIFY_SECONDS
                           time limit of the exact check of the result; 0 leaves it out
     --read-once           read a request in natural language at once, without trying specifications
                           on the database: about a third of the calls of the model, more mistakes
     --folder FOLDER       where to store the experiment
     --local               use an open-weight model of PAMI.assistant on this computer: one that is
                           already downloaded, or else the largest that fits in the memory, whose
                           download must be approved
     --url URL             an OpenAI-compatible chat server
     --model MODEL         with --url, the model name sent to the server ('default' lets a server
                           that serves one model choose it); with --anthropic, the Claude model
                           (default: claude-opus-5-6); with --local, a model of PAMI.assistant, such
                           as Qwen3.5-4B
     --anthropic           use Claude through the anthropic package
     --again [ID]          repeat the last experiment, or the one with this id, with the thresholds
                           that you give; without --database on the same file
     --history             list the experiments that are kept on this computer
     --forget ID           delete the experiment with this id and all its files, or all experiments
                           (--forget all), after a question
     --constraints ALGORITHM
                           print the validity constraints and exit
     --search ITEMS        print the patterns with these items: "bread, milk" both, "bread | milk"
                           one of them, "bread, -beer" without beer, "only: bread, milk", "=bread,
                           milk" exactly, "bread => milk" for rules and sequences, "choc*"
     --explain             explain the found patterns, or the strongest ones, from what you know
                           about the data; with --local, --url or --anthropic a language model words
                           it, and its numbers and citations are checked
     --knowledge SOURCE    what the items mean: a file, a folder, a zip file or a web address; repeat
                           it for several sources
     --web                 with --explain, look up items that no source describes in Wikipedia, after
                           you have approved the search terms
     --language LANGUAGE   the language of --web, such as en or ja
     --teach TOPIC         a lesson: frequent, closed, periodic, utility or sequential; with
                           --database on the first 20 rows of a file
     --quiz TOPIC          questions with computed answers on one of these topics
     --level {beginner,intermediate,advanced}
                           of --teach and --quiz
     --questions QUESTIONS
                           the number of questions of --quiz
     --formats FORMATS     of --quiz, separated by commas: choice, choices, truefalse, blank, match,
                           order, number, short, open
     --seed SEED           of --quiz: the same number gives the same questions
     --save FILE           write the lesson or quiz to a docx, html, md or ipynb file, or a quiz to a
                           gift file for Moodle
     --mcp                 serve PAMI to another agent through the Model Context Protocol on the
                           standard input and output; the agent sees statistics and patterns, not the
                           rows of a dataset, and the text of the documents that it adds
     --data FOLDER         with --mcp, a folder whose files the agent may add; repeat it for several
                           folders
     --accept-terms        accept the terms of use without the question that the agent asks once
     --allow-remote        allow sending the request and summary counts of the database to the remote
                           model (--anthropic, or --url of another machine) without the question

Thresholds are given as ``--name value`` pairs whose name is not an option, as in ``--minSup 0.3 --maxPer 100``; a
value is read as an ``int``, else as a ``float``, else kept as a string, so that the convention of :doc:`model`
applies. With ``--family`` the thresholds form the parameters of the specification, whereas with a request in natural
language they are passed to :meth:`PAMIAgent.run <PAMI.agent.PAMIAgent.run>` as ``parameters`` and replace the
values that the language model reads from the request. The options ``--output`` and ``--memory`` apply only with
``--family``: with a request in natural language they are rejected with exit status 2 and the message "--output and
--memory apply only with --family; with a request in natural language, state the output (closed, maximal, ...) and
the preference for memory in the request".

Since the help does not show the defaults, they are stated here. ``--autonomy`` is ``semi``, so that the plan must be
approved before the full run, and ``--output`` is ``all``. Without ``--yes``, every gated step is asked in the
terminal and refused when no one can answer, whereas ``--yes`` approves every gated step, namely the plan, the trial
and validation runs of ``--autonomy manual`` and the GPU or Spark algorithms. These algorithms are allowed only by
``--gpu`` and ``--spark``, and they are approved once, in every mode, before their first run. The option
``--yes`` answers neither the question about the terms of use nor the one about sending data to a remote model;
``--accept-terms`` and ``--allow-remote`` answer them in advance. The limits of the full
run are ``--max-seconds``, 300 by default, and ``--max-memory``, 4096 MB by default, each of which must be greater
than 0, since another value is rejected with exit status 2.
The command exits with status 0 if the experiment ends ``COMPLETED`` and with status 1 in every other final state,
such as ``REQUIRES_USER_INPUT`` or ``VALIDATION_FAILED``.

The option ``--constraints`` prints the validity constraints of an algorithm (see :ref:`parameters-constraints`) and
exits with status 0, or prints the error and exits with status 2 for an unknown name:

.. code-block:: console

   $ python -m PAMI.agent --constraints FPGrowth
   - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
   - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
   - ``sep``: a non-empty str that does not occur inside an item.
   - ``verbose``: True or False.
   - ``timeout``: None (no limit) or a number greater than 0 (seconds).
   - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
   - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).
   $ python -m PAMI.agent --constraints NoSuch
   NoSuch: PAMI has no algorithm of that name.

A complete run of the agent on the running example is shown in :ref:`agent-example`.

.. _terminal-help:

Getting help on an algorithm
----------------------------

The documentation of an algorithm is available in four forms, all of which are generated from, or checked against,
the same source.

#. The page of the algorithm in the :doc:`../api/index`, which gives its parameters, validity constraints,
   attributes, a description of how it works, its references and examples.
#. The docstring of the class, which is the source of that page and is shown by ``help(FPGrowth)`` in Python or by
   ``python -m pydoc PAMI.frequentPattern.basic.FPGrowth`` in a terminal; ``FPGrowth.__doc__`` returns it as a
   string.
#. The validity constraints alone, returned by ``PAMI.constraints.describe("FPGrowth")`` or printed by
   ``python -m PAMI.agent --constraints FPGrowth``, which state the values that each parameter accepts without the
   remainder of the documentation. For an algorithm whose thresholds are arguments of ``mine()``, such as Muse, the
   list ends with these arguments, each marked "(argument of mine(), required)" or "(argument of mine(), default
   0.1)", since they are given to ``mine()`` in Python (``miner.mine(minSup=0.25)``) and not to the constructor.
#. The usage message of the module, printed by ``python -m <module>`` with no arguments, which gives the order of the
   terminal arguments.

.. code-block:: pycon

   >>> from PAMI import constraints
   >>> print(constraints.describe("PFPGrowth", parameters=["minSup", "maxPer"]))
   - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
   - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the largest timestamp); a str is read as a number.

A ``float`` maxPer is a proportion of the largest timestamp in every algorithm (Definition 5 of :doc:`model`).

In addition, ``python -m PAMI.assistant`` answers questions on pattern mining and on PAMI with a local language model
whose answers are grounded in these docstrings, as :doc:`agent` describes.
