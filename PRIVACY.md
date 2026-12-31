# Privacy and Data Handling

*Effective 27 December 2026. This document is part of the [Consumer Terms of Use](CONSUMER_TERMS.md).*

This document states what PAMI does with the data that you give it. "We" means the University of Aizu together with the authors and maintainers of PAMI.

## 1. PAMI runs on your machine

PAMI is a library that you install and run yourself. We operate no server that receives your databases, your results
or information about how you use PAMI. PAMI contains no telemetry, no analytics and no advertising, and it does not
send your databases anywhere unless you direct it to, as described in Section 2.

## 2. When data leaves your machine

Data leaves your machine only in the following cases, each of which you start yourself:

| Action | What is sent | To whom |
|---|---|---|
| Reading a database from a URL | an HTTP request for that URL | the server that you named |
| `PAMI.datasets` downloads a benchmark database | an HTTP request with the User-Agent `PAMI dataset loader` | the server that hosts the database: the University of Aizu, or, for Mushroom, T40I10D100K and Accidents, fimi.uantwerpen.be, and for Foodmart and Chainstore, www.philippe-fournier-viger.com |
| PAMI.assistant downloads a language model or the program llama.cpp that runs it | an HTTP request for the files | Hugging Face (models) and GitHub (llama.cpp), or the server that you configure |
| PAMI.assistant.setup, PAMI.chat or PAMI.gui installs the Python package of a service, after your yes | a request of pip for the package | PyPI, or the index that your pip uses |
| PAMI.chat or PAMI.gui with a *cloud* model of Ollama | the same as with every remote model, see below; Ollama on your computer passes it on | Ollama |
| Map plots of `PAMI.extras.graph` | requests for map tiles, which reveal the area shown | the servers of OpenStreetMap |
| PAMI.agent with a remote provider, such as `AnthropicProvider` or an `OpenAICompatibleProvider` on another machine | your request in natural language, the names and descriptions of the pattern families, and summary statistics of the database (its kind, the numbers of transactions (or of rows, for a raw table) and items, the average length, the density and whether it is temporal), and the pattern family, the output, the goal, the preference for runtime or memory, the significance setting and the numerical thresholds of your last experiment, so that the request can refer to it | the provider that you chose, under that provider's own terms and privacy policy |
| PAMI.chat or PAMI.gui: you add the service of a remote model | a request for its list of models, with your key | the service that you chose |
| PAMI.chat or PAMI.gui with a remote model | the messages of the chat, the notes that you keep for later chats, the description of its section, the names, kinds and summary statistics of its datasets, the names of the columns of a raw table after you have confirmed that its first line holds names and not data, the parameters and outcomes of its runs, and the patterns that the model asks for, with the names of their items and their measures | the service that you chose, under that service's own terms and privacy policy |
| `python -m PAMI.agent --mcp`, which you register with another agent | the names, kinds and statistics of the datasets that the agent adds from the folders that you name, the outcomes of runs, and the patterns that it asks for | the other agent on your computer, and through it the service of its language model |
| PAMI.chat or PAMI.gui with a remote model, when you learn or add a document | the lessons and quizzes with your answers and marks, your results and preferences as a learner, and, after a separate permission, the names of your documents and the passages that fit your questions | the same service |
| You approve a lookup of items (*Send these terms*, `/lookup`, `--web` or `PAMIAgent.explain(web=True)`) | the search terms that PAMI has shown you, which are names of items or the words that you or the model chose for them | Wikipedia (Wikimedia Foundation) |
| You give a web address as knowledge about your data | a request for this page; the User-Agent names PAMI | the server of that address |
| `PAMIAgent.explain` or `--explain` with a remote provider, after a separate permission | your request, the patterns to explain with the names of their items and their measures, the number of transactions, and what your documents say about these items | the provider that you chose |
| A chat plugin of another package | what its author decides; the code of a plugin runs with your rights | see the documentation of the plugin |
| PAMI.assistant with a remote server | your question and the answers of PAMI's tools that the model asks for | the server that you configure |
| `PAMI.extras.messaging` (Discord, Gmail) | the message that you compose | the service that you use |

The search for language models (`python -m PAMI.assistant.find`, and the choice of a model in the chats) asks the usual
ports of your own computer only and sends nothing to another one.

If PAMI.agent mines a company database (`DatabaseSource`), it may also send the names of the tables and columns, their types, the keys and the numbers of rows to the model, so that the model can plan what to read. For a remote model, it asks before this in every run.

The rows of a database are never sent to a language model by PAMI.agent, PAMI.chat or PAMI.gui. Note, however, that your request in natural
language is sent as you wrote it, so that anything confidential that you write in it reaches the provider. With the
`LocalProvider` of PAMI.agent, or the default local model of PAMI.assistant, no text leaves your machine. PAMI.agent, PAMI.chat
and PAMI.gui state what they will send and ask for your permission before they send it to a remote provider for the first time. An error message that
quotes a cell of your data is shown to you only; the model is told the reason without the cell.

The servers that host the datasets, the documentation, the repository and the packages (the University of Aizu, Read
the Docs, GitHub and PyPI) receive your IP address when you use them and may log it under their operators' policies. The
documentation site counts visits with GoatCounter (pami.goatcounter.com), which receives the address of the page and
your IP address.

## 3. What PAMI stores on your machine

- PAMI.agent keeps every experiment in a folder, by default under `~/.cache/pami/experiments`: the specification, a
  ledger of every decision and measurement, the patterns found, and, when the database was given as a pandas
  DataFrame or as a raw table, the database made from it. You can choose another folder with `--folder`.
  `python -m PAMI.agent --history` lists the experiments, and `--forget ID` or `--forget all` deletes them completely;
  nothing else is kept of them.
- PAMI.agent records your answers about the terms of use and about each remote provider in the folder
  `answers` of its cache folder; they are sent to no one.
- PAMI.chat and PAMI.gui keep every chat, with copies of the datasets that you add and the patterns found, under
  `~/.cache/pami/chat`, which only you can read, until you delete the chat. A section keeps its description and the text of its files
  in the same way, in the folder `sections` beside the chats, until you delete it. The notes for later
  chats are kept in the file `notes.json` of that folder until you delete them under *Memory* or with `/forget`; a chat
  that has already received a note still contains it. An API key is kept in memory until the
  program ends, or, if you ask for it, in the file `secrets.json` of that folder, unencrypted but readable by you only.
- PAMI.chat and PAMI.gui keep the text of the documents and tables that you add and of the articles that a lookup found, not the files, in the folder of the chat until you
  remove the document or delete the chat; text that the model has already read also stays in the messages of the chat. Your results in quizzes and your preferences as a learner are kept in
  `learner.json` of the same cache folder until you delete them under *Progress* or with `/progress`.
- `PAMI.datasets` keeps downloaded databases in `~/.cache/pami/datasets`. The environment variable `PAMI_CACHE` moves
  the folder `~/.cache/pami` of all these files.
- PAMI.assistant stores downloaded models and its registry of algorithms in its cache folder.
- The `save()` methods of the miners write only the files that you name.

## 4. Your responsibilities

You are responsible for the data that you mine. If a database contains personal data, you must have a lawful basis to
process it, you must comply with the data-protection law that applies to you (such as Japan's Act on the Protection of
Personal Information or the EU General Data Protection Regulation), and you should remove or pseudonymise identifiers
that the analysis does not need. Before you use a remote language-model provider, read its terms and privacy policy
and decide whether your request and the summary statistics of your database may be sent to it. Under Japan's Act on the Protection of Personal Information (Article 28), giving personal data to a
provider abroad requires, in principle, the prior consent of the persons concerned, with exceptions such as recipients
in the EU and the United Kingdom.

## 5. Changes and contact

We will record changes to this document in the history of the repository. Questions about privacy can be raised as an
issue in the [GitHub repository](https://github.com/UdayLab/PAMI); security problems should be reported as described
in [SECURITY.md](SECURITY.md).
