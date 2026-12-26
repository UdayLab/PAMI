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
   at least 1, or, where FPGrowth reads minSup as a proportion of the database, a decimal number between 0 and 1.

.. _terminal-limits:

Running a module under limits: ``python -m PAMI``
--------------------------------------------------

A run from a terminal is bounded by the default ``timeout`` of 2700 seconds, and the module ``PAMI`` itself runs any
algorithm module in a separate process under a time and a memory limit that the parent process enforces, including
the start of the interpreter and native code. Its help is

.. code-block:: console

   $ python -m PAMI --help
   usage: __main__.py [-h] [--timeout SECONDS|none] [--memory-limit-mb MiB] module ...

   Run an existing PAMI miner CLI under a process-level time and memory limits.

   positional arguments:
     module                Fully qualified PAMI miner module
     arguments             Existing miner CLI arguments

   options:
     -h, --help            show this help message and exit
     --timeout SECONDS|none
     --memory-limit-mb MiB
                           Maximum resident memory of the miner process

The arguments after the module are those of the module itself. The default timeout is 2700 seconds, ``none``
disables it, and the memory is sampled every 50 ms. A run that exceeds a limit is killed, together with its process
group, and the module prints the reason and exits with status 124 for the time limit and 125 for the memory limit; a
limit that is not positive is rejected with exit status 2. On a synthetic dense database of 60 transactions with 25
of 40 items each, for example,

.. code-block:: console

   $ python -m PAMI --timeout 5 PAMI.frequentPattern.basic.FPGrowth dense.txt out.txt 1
   PAMI.frequentPattern.basic.FPGrowth exceeded its 5-second timeout
   $ python -m PAMI --memory-limit-mb 150 PAMI.frequentPattern.basic.FPGrowth dense.txt out.txt 1
   PAMI.frequentPattern.basic.FPGrowth exceeded its 150 MiB RSS limit
   $ python -m PAMI --timeout 0 PAMI.frequentPattern.basic.FPGrowth dense.txt out.txt 1
   usage: __main__.py [-h] [--timeout SECONDS|none] [--memory-limit-mb MiB] module ...
   __main__.py: error: timeout must be positive and finite, or None to disable

.. _terminal-agent:

The terminal interface of PAMI.agent
------------------------------------

The package :doc:`agent` chooses, runs and validates an algorithm for a request, and its terminal interface,
``python -m PAMI.agent``, prints the following help:

.. code-block:: console

   $ python -m PAMI.agent --help
   usage: python -m PAMI.agent [-h] [--database DATABASE] [--family FAMILY] [--output OUTPUT]
                               [--memory] [--kind KIND] [--sep SEP] [--autonomy {semi,full,manual}]
                               [--yes] [--max-seconds MAX_SECONDS] [--max-memory MAX_MEMORY] [--gpu]
                               [--spark] [--folder FOLDER] [--local] [--url URL] [--model MODEL]
                               [--anthropic] [--constraints ALGORITHM]
                               [request]
   
   Terminal interface of PAMI.agent.
   
   Examples::
   
       python -m PAMI.agent --database Mushroom.tsv --family frequentPattern --minSup 0.3
       python -m PAMI.agent --database Mushroom.tsv --family frequentPattern            # minSup is advised
       python -m PAMI.agent --database T10I4D100K.txt "frequent patterns, use little memory" --local
       python -m PAMI.agent --database Mushroom.tsv "frequent patterns" --url http://127.0.0.1:8080
       python -m PAMI.agent --constraints PFPGrowth                     # the validity constraints of an algorithm
   
   Thresholds are given as ``--name value`` after the options (``--minSup 0.3 --maxPer 100``); an int is a count and a
   float a proportion. In the default semi-autonomous mode the plan is shown and must be approved before the full run;
   ``--yes`` approves it, ``--autonomy full`` starts runs within the limits without asking.
   
   positional arguments:
     request               the request in natural language (needs --local, --url or --anthropic)
   
   options:
     -h, --help            show this help message and exit
     --database DATABASE   the database file
     --family FAMILY       the pattern family, e.g. frequentPattern (instead of a request)
     --output OUTPUT       all, closed, maximal or topk
     --memory              prefer the algorithm that uses the least memory
     --kind KIND           the kind of the database, if the profile is wrong
     --sep SEP             the separator of the items
     --autonomy {semi,full,manual}
     --yes                 approve the plan
     --max-seconds MAX_SECONDS
     --max-memory MAX_MEMORY
                           MB
     --gpu                 allow CUDA algorithms (each run needs approval)
     --spark               allow Spark algorithms (each run needs approval)
     --folder FOLDER       where to store the experiment
     --local               use the local open-weight model of PAMI.assistant
     --url URL             an OpenAI-compatible chat server
     --model MODEL         the model on --url, or the Claude model
     --anthropic           use Claude through the anthropic package
     --constraints ALGORITHM
                           print the validity constraints and exit

Thresholds are given as ``--name value`` pairs whose name is not an option, as in ``--minSup 0.3 --maxPer 100``; a
value is read as an ``int``, else as a ``float``, else kept as a string, so that the convention of :doc:`model`
applies. The option ``--constraints`` prints the validity constraints of an algorithm (see
:ref:`parameters-constraints`) and exits with status 0, or prints the error and exits with status 2 for an unknown
name:

.. code-block:: console

   $ python -m PAMI.agent --constraints FPGrowth
   - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under Parameters.
   - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
   - ``sep``: a non-empty str that does not occur inside an item.
   - ``verbose``: True or False.
   - ``timeout``: None (no limit) or a number greater than 0 (seconds).
   - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
   - ``keepCandidates``: True or False.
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
   ``python -m PAMI.agent --constraints FPGrowth``, which are the quickest answer to the question of which values a
   parameter accepts.
#. The usage message of the module, printed by ``python -m <module>`` with no arguments, which gives the order of the
   terminal arguments.

.. code-block:: pycon

   >>> from PAMI import constraints
   >>> print(constraints.describe("PFPGrowth", parameters=["minSup", "maxPer"]))
   - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
   - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion); a str is read as a number.

In addition, ``python -m PAMI.assistant`` answers questions on pattern mining and on PAMI with a local language model
whose answers are grounded in these docstrings, as :doc:`agent` describes.
