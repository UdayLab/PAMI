# How Agent-AI is built

This page is for people who want to change the agent or the chats. The [guide for users](../agent/index.md) explains how to use them.

![Architecture of PAMI in four layers. 1: ways to use it, the browser, the chat, the agent, other AI programs and Python code. 2: Agent-AI in three parts. Intent handling reads what you want and asks if something is missing. ReAct reasons, calls a tool and observes the result until it can answer. Agentic mining prepares, plans, waits for your approval, mines, certifies and explains. A language model only reads and advises. 3: the PAMI library with 158 algorithms in 47 pattern families. 4: the data, from files to company databases](../img/readme/pamiArchitecture.jpg)

## Four packages

| Package | Task |
|---|---|
| `PAMI.assistant` | finds, downloads and starts a language model; searches PAMI's documentation |
| `PAMI.agent` | plans, runs, checks and reports an experiment, with or without a language model |
| `PAMI.chat` | holds a conversation; calls `PAMI.agent` for the work on data |
| `PAMI.gui` | shows the same chats in the browser |

One rule holds everywhere: **the language model proposes, and software decides.** It fills in forms and calls functions. Every value it gives is checked, and it computes no pattern.

## From a message to an answer

1. `_conversation.answer` receives the message.
2. `_intent.py` asks the model for the kind of the message and for what the answer must contain. Software checks this reading, and looks the facts up. If the reading fails, the chat goes on without it.
3. For work on data, `_request.py` reads the conditions of the user: limits, items, length, kind of result.
4. The ReAct loop: the model answers or calls functions of `_tools.py`, and reads what they return. It has up to 12 rounds. A function that would start a run only proposes it. A proposal that contradicts the user's words is sent back once.
5. After the user's approval, `_mining.py` runs the algorithm in a separate process, checks the result and compares it with the conditions.
6. `_intent.py` compares the draft of the answer with the request, once, and checks the names of PAMI in it.

## The three parts in the code

| Part | `PAMI.agent` | `PAMI.chat` |
|---|---|---|
| **Intent handling** | `_understand.py`, `_deliberate.py`, `_intent.py` | `_intent.py`, `_request.py` |
| **ReAct** | `explore` in `_deliberate.py` | `_conversation.py`, `_tools.py` |
| **Agentic mining**: prepare | `_profile.py`, `_prepare.py`, `_extract.py`, `_database.py` | `_mining.py` |
| plan | `_select.py`, `_registry.py`, `_goal.py`, `_advise.py` | `_tools.py` |
| approve | `_agent.py`, `_terms.py` | `_terminal.py`, `PAMI.gui` |
| mine | `_execute.py` | `_mining.py` |
| certify | `_validate.py`, `_certify.py`, `_definitions.py`, `_stability.py` | `_mining.py` |
| explain | `_explain.py`, `_interpret.py`, `_domain.py`, `_significance.py` | `_conversation.py`, `_studies.py` |
| Memory and records | `_report.py`, `_state.py`, `_memory.py` | `_record.py`, `_store.py`, `_sections.py` |

Every module begins with a description of what it does and what it does not do.

## Add a function for the language model

Functions live in `PAMI/chat/_tools.py`: a description that the model reads, and a Python function of the same name in `_FUNCTIONS`. Three rules:

- It starts no run on the user's data without approval.
- It returns numbers computed by PAMI, never text for the model to complete.
- If the call is wrong, it says what is wrong and what would be right, so that the model can correct itself.

## Test it

```shell
python -m pytest tests/test_chat.py tests/test_chat_intent.py tests/test_chat_workflow.py
```

The tests replace the language model by fixed replies, so they need no model.
