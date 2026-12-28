# Help

## The set-up

??? failure "`No module named PAMI`, or `No module named PAMI.gui`"

    Activate the private folder first: `pami-env\Scripts\activate` on Windows, `source pami-env/bin/activate` on macOS and Linux. If the first part works and `PAMI.gui` is missing, you have an older version: [install the newest one](../start/install.md#step-3-install-pami).

??? failure "PAMI finds no language model, but I have Ollama"

    Start Ollama, and test it with `ollama list`. If the list is empty, load a model. Then type `python -m PAMI.assistant.find` again.

??? failure "The model does not support tools"

    The conversation needs a model that can use tools. Choose another one: the pages of Ollama and LM Studio mark them with *tools*.

??? failure "The service refuses my API key (401 or 403)"

    The key was copied incompletely, has expired, or belongs to another service. Create a new one and add the service again.

??? failure "Too many requests or no credit (429)"

    Your account at the service has no credit, or you have reached a limit. A subscription to an app, such as ChatGPT, usually does not include the use through a key.

## The conversation

??? failure "The answer takes minutes"

    A model on a computer without a graphics card is slow. Choose a smaller model, close other programs, or begin a new chat, since long chats take longer.

??? failure "The model talks, but proposes no run"

    Ask for it: *"Please propose a run."* Small models sometimes forget it. You can always use **Run an algorithm**.

??? failure "PAMI says that a number does not agree"

    The model has written a number that is not in the result. Use the number in the table.

## The run

??? failure "No patterns"

    The minimum support is too high, or the separator is wrong. If PAMI shows only as many items as lines, a whole line is read as one item: in Python, give `sep=","`.

??? failure "Millions of patterns, or the time limit"

    Raise the minimum support, or ask for maximal or closed patterns.

??? failure "`REQUIRES_USER_INPUT`"

    Something is missing, and the message says what, for example *give a value for maxPer*. Write it into your request, or add the option, here `--maxPer 7`.

??? failure "Nothing happens after the plan in a script"

    The agent waits for a *yes*, and refuses if nobody can answer. In a script, use `--yes`, or `Policy(autonomy="full")` in Python.

## Common questions

??? question "Can I use it in my own language?"

    You can write in the languages that your model knows. The buttons and reports of PAMI are in English.

??? question "Can I use the ChatGPT or Claude app instead?"

    An app cannot run PAMI on your computer. It can explain ideas and write programs with PAMI, and you can [check the results of such programs](build.md#check-a-program-that-a-language-model-has-written).

??? question "Is the result the same every time?"

    The patterns are, for the same data and thresholds. The words of the model differ.

??? question "Where are my chats and results?"

    On your computer. `python -m PAMI.agent --history` lists the experiments of the agent. In the browser, **Delete** removes a chat with its data and results.

Not solved? Ask in the [discussions](https://github.com/UdayLab/PAMI/discussions). Add what you typed and the whole message, but never an API key.
