Mining in a conversation: PAMI.chat and PAMI.gui
================================================

In ``PAMI.chat`` and ``PAMI.gui`` the user finds patterns by talking to a language model. The model asks what the user
wants to learn, advises on the kind of pattern and its thresholds, and proposes a run of one of the algorithms of
PAMI; PAMI executes the run when the user approves it, and the model then explains the patterns.

.. code-block:: console

   $ python -m PAMI.chat transactions.txt     # in the terminal
   $ python -m PAMI.gui                       # in the browser

Both programs share their chats, so that a chat begun in the terminal can be continued in the browser. ``PAMI.gui`` is a
web page that a small server on the user's own computer delivers; it is reachable from that computer only, and only with
the address that the program prints. On a remote machine, start it with ``--no-browser --port 8765``, open a tunnel
with ``ssh -L 8765:127.0.0.1:8765 machine``, and open the printed address in the local browser.

.. figure:: ../../tutorial/images/beginner.gif
   :width: 100%
   :alt: Animation: a dataset is added in the browser, FPGrowth is run, and the patterns are searched and saved

   PAMI.gui without a language model: add a dataset, run an algorithm, search and save the patterns.

A session
---------

#. **Add a dataset.** Text files (txt, csv, tsv) and xlsx, parquet, feather, json and jsonl files are accepted. PAMI
   recognises the kind of the database and its separator, which the user can correct. A chat may hold several datasets;
   a file of neighbours or weights, which some algorithms need, is added as a further dataset.
#. **Prepare a table.** A file with a header, such as ``receipt, product, price``, is a raw table and not yet a database.
   The model proposes a preparation, or you start it with *Prepare* in the window of the dataset or with
   ``/prepare D1 transactional`` in the terminal. PAMI then shows every step with its effect, and you approve or refuse
   it (:ref:`agent-preparation`). The first step asks whether the first line names the columns; until you confirm it, a
   remote model does not see that line, which may be data. The result is a new dataset, and your file is not changed.
#. **Say what to learn from it.** The model sees the statistics of the dataset, searches the documentation of PAMI and
   can measure thresholds on a sample.
#. **Approve the run.** The proposal shows the algorithm, its parameters and the limits of time and memory, all of which
   can be changed. Nothing is run on the whole dataset without this approval, and a run can be stopped.
#. **Read the patterns.** PAMI checks the result against an independent definition of the pattern family. The table can be searched and sorted, and the model explains all or selected patterns.
#. **Trust the numbers.** Every number in an answer about a run is compared with the output of PAMI
   (:ref:`agent-explanation`), and a line below the answer states whether they agree or which ones do not.
#. **Test their significance** with *Test significance* in the browser or ``/significant R1`` in the terminal. The test
   (:ref:`agent-significance`) adds a corrected p-value to every pattern of two or more items and tells associations
   from combinations that are due to chance.
#. **Save them** as csv, tsv, xlsx or json. The filter of the table applies to the file. In csv and tsv files, an item
   that a spreadsheet would run as a formula, such as ``=A1``, is preceded by an apostrophe.
#. **Keep the chats in order.** A section holds the chats of one project, a description of its data and its files, which
   every chat of the section uses. Chats are moved with *Move to a section* or by dragging, and with ``/section NAME`` in
   the terminal. *Search chats*, or ``/chats WORDS``, finds a chat by its title, its messages or its files.
#. **Keep notes for later chats.** Ask the model to remember something, such as what your items mean, or add a note
   under *Memory* in the browser or with ``/remember`` in the terminal. The notes are given to the model at the start of
   every new chat. *Memory*, or ``/memory`` and ``/forget``, shows and deletes them.

An algorithm can also be run without a language model, with *Run an algorithm* in the browser and
``/run D1 FPGrowth minSup=0.1`` in the terminal, where ``/help`` lists the commands.

.. note::

   A language model can be wrong. The patterns and their measures are computed by PAMI, whereas the advice and the
   explanations are text of the model, which the user should compare with the table.

What the chat does with a message
---------------------------------

#. **It reads the intent.** The model first says of which kind the message is (a question, a fact of PAMI, a calculation, code, work on
   your data, a lesson, or talk) and lists every part that the answer must contain.
#. **PAMI looks the facts up.** For a question, a calculation or code, PAMI itself searches the names in the message, the documentation of every
   class, the guides and the list of datasets, and gives the model what it finds. If PAMI has nothing of a name, the
   model is told so. Sums are computed by the tool ``calculate``.
#. **It checks the answer.** PAMI looks for module paths that do not exist, and the model compares its draft with the parts. If something is
   wrong or missing, the answer is written once more; it then replaces the first one on the screen.

This needs up to three more calls of the model for a message. If the reading fails, the chat answers without it.

Studies, comparisons and reasons
--------------------------------

**The kind of pattern.** You need not name it. The model infers it from the conversation and the statistics of the dataset
and says which kind it chose; a kind that you name prevails.

**Studies.** For a question that needs several runs, such as two datasets or several thresholds, the model proposes a study
of two to eight runs. You approve the plan once with *Execute all runs* or ``/study S1``, PAMI executes the runs one after
another, and a run that fails does not end the others. *Save as*, or ``/report S1 report.docx``, writes the report: the
question, the data, the runs, their first patterns, the comparisons, the limits and Python code that repeats the runs.

**Comparisons.** *Compare with* below a result, or ``/compare R1 R2``, lists the patterns that only one run has and the
largest changes. The supports of two datasets are compared as shares of their transactions. Two algorithms with the same
question are expected to agree, and PAMI states whether they do. The comparison is not a statistical test.

**Reasons.** *Why was it found?* for one selected pattern, or ``/why R1 3``, computes its measures again from the database by
the definition of :mod:`PAMI.agent` and shows the thresholds, the support of each item, how many times more often the items
occur together than independent ones would, and the gaps between the occurrences in temporal data. It covers patterns that
are sets of items.

**PAMI for other agents.** The Model Context Protocol (MCP) lets another agent call PAMI:

.. code-block:: console

   $ python -m PAMI.agent --accept-terms
   $ claude mcp add pami -- python -m PAMI.agent --mcp --data ~/shop

The agent can add only files of the folders named with ``--data``. Of a dataset it sees statistics and patterns, not the
rows. It can, however, read the text of every document or table of these folders that it adds as domain knowledge, so keep
files that it must not read in another folder. What it reads goes to its own language model. A call of
``run_algorithm`` starts a run without a question of PAMI, since the program of the other agent asks for the permission of a call.

.. _chat-knowledge:

Searching patterns, and what they mean
--------------------------------------

The field above a table of patterns, ``/patterns R1 ITEMS`` in the terminal and the language model search for an item or a
combination of items:

=====================  ====================================================================
``bread, milk``        both items
``bread | milk``       at least one of them
``bread, -beer``       bread, but not beer
``only: bread, milk``  no other items than these
``=bread, milk``       exactly this pattern
``choc*``              an item that begins with *choc*
``bread => milk``      rules with these sides, or sequences with bread before milk
=====================  ====================================================================

A name is compared with the names of the items first, then with their meanings and then with parts of both, and PAMI states
how it read a name that is not that of an item. For a combination without a pattern, *Why was it not found?*, or
``/why R1 bread, caviar``, counts it in the database and names the threshold that it misses.

PAMI cannot know the application from which the data come. With *Domain knowledge*, or ``/knowledge SOURCE``, the user
gives a source: a table with one row per item (csv, tsv, xlsx, parquet, json), a document, the subtitles of a video (srt,
vtt), a picture with text (which needs the program ``tesseract``), a folder or a zip file of these, or a web address. The
column with the items is found by comparing the columns with the items of the data. An explanation cites the document and
the place, and PAMI checks that the place exists and that a quotation stands in the document. It cannot check whether a
conclusion is true.

If there is no source, the model asks for one once. *Look up the items*, or ``/lookup R1``, searches Wikipedia. The search
terms are shown first, and only those that the user approves are sent. A numeric code is not looked up, since no
encyclopedia explains it.

.. _chat-teaching:

Learning and teaching
---------------------

The agent also teaches. *Teach me periodic patterns* opens a lesson, and *ask me 10 questions on it, multiple choice and
matching* opens a quiz; *Learn* in the browser and ``/learn`` and ``/quiz`` in the terminal do the same without a
language model.

**Lessons.** The topics are frequent, closed and maximal, periodic-frequent, high-utility and sequential patterns, at
the levels *beginner*, *intermediate* and *advanced*. A lesson gives the motivation, the definitions, an example, every
step of the algorithm, the run of PAMI and a discussion of the result. PAMI computes the tables, mines the same data with
the algorithm of the library, and states whether both results agree.

**Quizzes.** The formats are multiple choice with one or several answers, true or false, fill in the blank, match the
following, put in order, calculate, short answer, and question and answer. The answers are computed or belong to the
lessons, PAMI marks them, and *Progress*, or ``/progress``, advises what to practise. The learner compares an open answer
with a model answer.

**Documents.** With *Add file* or ``/add book.pdf`` you add a PDF, Word, PowerPoint, LibreOffice, EPUB, HTML, Markdown,
LaTeX, RTF, notebook or text file. The model is not trained with it: it searches the document, reads the passages that fit
the question and names their place. A question that it writes must quote a sentence of the document, which PAMI looks up;
the question and its answer are still text of a language model, which a teacher should read. PDF files need the package
``pypdf`` (``pip install 'pami[documents]'``), and a scanned PDF needs a text recognition (OCR) first. The passages are
sent to a model on another computer only after a permission of its own.

**Files.** Lessons and quizzes are saved as docx, html, ipynb or md, with the solutions in a file of their own, and
quizzes also as ``gift`` for Moodle. The same is possible without a chat:

.. code-block:: console

   $ python -m PAMI.agent --teach periodic --level advanced --save lesson.docx
   $ python -m PAMI.agent --quiz frequent --questions 10 --formats choice,blank,match --save quiz.docx

:func:`PAMI.agent.teach` and :func:`PAMI.agent.quiz` do it in Python.

Language models
---------------

Two commands help to get a language model. The first one shows the operating system, the processor, the memory and the
GPUs of the computer, and the language models on it; the second one leads to a model step by step.

.. code-block:: console

   $ python -m PAMI.assistant.find                              # --json prints JSON, --folder adds a folder
   $ python -m PAMI.assistant.setup
   $ python -m PAMI.assistant.setup --model Qwen3.5-4B --yes    # without a question, for a script

The chats offer the same choice: ``/models`` in the terminal and *Language models* in the browser list the models that
were found, and one step selects any of them.

**Models on this computer.** PAMI asks the servers of Ollama, LM Studio, llama.cpp, vLLM, GPT4All and Jan at their usual
ports on the loopback interface, and it looks into the folders of these programs, the cache of Hugging Face and its own
cache. It starts and installs nothing, and it reads only the lists of models and the headers of the model files. The
variables ``OLLAMA_HOST``, ``OLLAMA_MODELS``, ``HF_HOME``, ``HF_HUB_CACHE`` and ``LLAMA_CACHE`` are respected, but a
server on another computer is not asked. Models that only compute embeddings, vision projectors and incomplete
downloads are left out. PAMI uses a running server as it is and runs a GGUF file with llama.cpp after you have chosen
it; the models of Ollama need the running program. Whether a model fits in the memory is an estimate. A *cloud* model of
Ollama appears on this computer but runs on the servers of Ollama, so that PAMI asks for your permission as for every
remote model.

**Free models to download.** PAMI can download an open-weight model and llama.cpp, the program that runs it, on Linux,
Windows and Macs with Apple silicon.

=================  ==================  ===================  ==========================
Model              Download            Free memory needed   Licence
=================  ==================  ===================  ==========================
Qwen3.5-4B         1.8 to 4.2 GiB      from 3.8 GiB         Apache 2.0
Qwen3.5-9B         4.7 to 8.9 GiB      from 7.4 GiB         Apache 2.0
Qwen4-35B-A3B      21.8 to 55.9 GiB    from 27.8 GiB        Apache 2.0
=================  ==================  ===================  ==========================

By default PAMI proposes the largest version of each model that fits. Before a download it shows the name, the licence,
the size, the target folder and the free disk space, and it waits for your yes. Every file is verified by its SHA-256,
an interrupted download is continued, and no administrator rights are needed. The two smaller models are meant for
computers with 8 and 16 GB of memory; the quality of their answers about PAMI has not been measured yet, which
``python -m PAMI.assistant.benchmark`` can do. PAMI does not install system-wide programs: Ollama and LM Studio come
from https://ollama.com/download and https://lmstudio.ai/download.

**Frontier models.** Claude, GPT and Gemini cannot be downloaded. They run at their provider and are used through an API
with the user's own account and key, and the provider bills the use. PAMI installs the package that Claude needs only
after a yes, reads the key without showing it, and never selects such a service by itself.

==========================  =========================================================================================
Vendor                      Requirements
==========================  =========================================================================================
Local model                 An open-weight model that PAMI has downloaded, or a GGUF file on this computer. It runs
                            without the Internet.
Claude                      ``pip install 'pami[agent]'`` and a sign-in with ``ant auth login`` or an API key.
OpenAI-compatible service   The API key of OpenAI, Google Gemini, Mistral, DeepSeek, Groq or OpenRouter, or a server
                            such as Ollama, LM Studio, vLLM or llama-server. The model must support calls of tools.
Plugin                      An installed package that adds a vendor, as described below.
==========================  =========================================================================================

Before anything is sent to a model on another computer, the user is asked once for each service. What is then sent are
the messages, the saved notes, the description of the section, the names, columns and statistics of the datasets, the outcomes of runs, and the patterns
that the model asks for, with the names of their items; the rows of a dataset are not sent. Passages of your
documents need a permission of their own (:ref:`chat-teaching`). When you add a service, PAMI
contacts it once for the list of its models. The permission can be withdrawn in the browser under
*Language models*.

Adding a language model with a plugin
-------------------------------------

As an extension adds a language model to an editor such as Visual Studio Code, a Python package adds one to PAMI. It
defines a subclass of ``PAMI.chat.ChatProvider``,

.. code-block:: python

   from PAMI.chat import ChatError, ChatProvider, Setting

   class MyProvider(ChatProvider):
       vendor = "mycompany"
       displayName = "My company"
       description = "The models of my company."
       settings = (Setting("apiKey", "API key", "secret", required=True),)

       def models(self):
           return [{"id": "model-1", "name": "Model 1"}]

       def stream(self, model, system, messages, tools, cancelled):
           text, calls = "", []
           for piece in myService(self.values["apiKey"], model, system, messages, tools):
               if cancelled():
                   return
               text += piece
               yield {"type": "text", "text": piece}
           yield {"type": "done", "message": {"role": "assistant", "content": text, "toolCalls": calls}}

and names it in its ``pyproject.toml``:

.. code-block:: toml

   [project.entry-points."pami.chat_providers"]
   mycompany = "my_package:MyProvider"

After ``pip install``, the vendor appears in both programs with a form made from its ``settings``. To let the model use
the tools of PAMI, the provider returns every call as ``{"id": ..., "name": ..., "arguments": {...}}`` in ``toolCalls``;
the results come back as messages with the role ``tool``. The property ``remote`` is True by default, so that the user
is asked for permission; a provider that runs on the same computer sets it to False. A plugin is ordinary Python code
with the rights of the user: install only packages that you trust.
