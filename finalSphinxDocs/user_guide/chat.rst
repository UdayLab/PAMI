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
#. **Keep notes for later chats.** Ask the model to remember something, such as what your items mean, or add a note
   under *Memory* in the browser or with ``/remember`` in the terminal. The notes are given to the model at the start of
   every new chat. *Memory*, or ``/memory`` and ``/forget``, shows and deletes them.

An algorithm can also be run without a language model, with *Run an algorithm* in the browser and
``/run D1 FPGrowth minSup=0.1`` in the terminal, where ``/help`` lists the commands.

.. note::

   A language model can be wrong. The patterns and their measures are computed by PAMI, whereas the advice and the
   explanations are text of the model, which the user should compare with the table.

Language models
---------------

==========================  =========================================================================================
Vendor                      Requirements
==========================  =========================================================================================
Local model                 The open-weight model of ``PAMI.assistant``. It is downloaded once, if the user allows it,
                            and then runs without the Internet.
Claude                      ``pip install 'pami[agent]'`` and a sign-in with ``ant auth login`` or an API key.
OpenAI-compatible service   The API key of OpenAI, Google Gemini, Mistral, DeepSeek, Groq or OpenRouter, or a server
                            such as Ollama, LM Studio, vLLM or llama-server. The model must support calls of tools.
Plugin                      An installed package that adds a vendor, as described below.
==========================  =========================================================================================

Before anything is sent to a model on another computer, the user is asked once for each service. What is then sent are
the messages, the saved notes, the names, columns and statistics of the datasets, the outcomes of runs, and the patterns
that the model asks for, with the names of their items; the rows of a dataset are not sent. When you add a service, PAMI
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
