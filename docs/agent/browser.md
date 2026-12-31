# 🌱 Beginner: a conversation in the browser

<!-- video: browser -->
??? example "Watch the video: PAMI in the browser (0:43)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/008_browser.jpg" aria-label="Video: PAMI in the browser"><source src="../videos/008_browser.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/008_browser.vtt" default></video>

<!-- /video -->

**You will** find out what the customers of a shop buy together, by asking.
**You need** [PAMI and a language model](setup.md), and the practice data [baskets.csv](../files/baskets.csv): 60 receipts of an invented shop.

![Animation: the whole conversation of this page](images/conversation.gif)

*Your model will use other words than this one. The numbers will be the same, since they come from PAMI.*

## Step 1: start PAMI

```bash
python -m PAMI.gui
```

A page opens in your browser. It comes from your own computer. Read the notice of the first start, and click **I accept**.

## Step 2: add your data

Click **Add file** and choose `baskets.csv`. PAMI recognises what kind of data it is, and shows it above the text field: *D1 baskets.csv (transactional)*.

## Step 3: choose the model and ask

Choose your language model in the list beside **Send**. Then write:

> What do my customers buy together?

The model looks at the *statistics* of your data, such as the number of receipts. It cannot see the receipts themselves.

## Step 4: read the proposal

A card appears. Nothing has been run yet. Read three things:

| On the card | Ask yourself |
|---|---|
| **Frequent patterns in D1** | Is this what I meant? |
| **minSup = 12** | Is "on at least 12 receipts" a sensible limit? You can type another number |
| **Time limit, memory limit** | You can leave them |

Click **Run** if you agree. If you do not, write what should be different: *"Only products that are on at least 20 receipts, please."*

## Step 5: look at the result

PAMI finds 22 patterns, and says: **The result agrees with the definition.** This line comes from the checker, not from the language model.

You can search the table, sort it, and tick patterns to have them explained.

## Step 6: ask on

> What can I learn about sugar?

The model reads the patterns with sugar and explains them. Below its answer, PAMI states whether every number in it agrees with the result. If it says that a number does not agree, trust the table and not the text.

More questions to try:

- *Which of these patterns could be chance?*
- *Show me only the largest groups.*
- *Explain "support" to me as you would to a child.*
- *Which other kinds of patterns could I look for in this data?*

## Step 7: save

Choose `csv` or `xlsx` beside **Save** and click it. **Chart** draws the strongest patterns as bars, and saves the picture. The conversation is kept as well: you find it at the left when you start PAMI again.

## Keep your chats in order

![The list of the chats with two sections. The open chat belongs to the section Bakery](images/sections.jpg)

| You want to | Do this |
|---|---|
| find a chat | write a word into **Search chats** (Ctrl K). It looks in titles, messages and names of files; `*` stands for any letters |
| collect the chats of one project | click **+ New** beside *Sections*, and give the section a name |
| move a chat into a section | drag it onto the section, or click **⋯** and then *Move to a section* |
| rename, pin or delete a chat | click **⋯** beside it |
| change or delete a section | click **⋯** beside its name. PAMI keeps the chats of a deleted section, unless you tick that they go, too |

A section has two more uses. Describe your data once, and the language model knows it in every chat of the section. Add your files to the section, and [every chat can explain its patterns with them](meaning.md#tell-pami-what-your-items-mean).

## Ask again

Below each message, **Copy** copies its text. **Edit** below your own message changes it and sends it again: the answer is replaced, and later messages are removed. **Try again** asks the last question once more. Your datasets and finished runs stay in any case.

!!! info "It also works without a language model"

    Click **Run an algorithm** and fill in the form yourself.

    ![Animation: an example dataset is added, an algorithm is run from a form, and the patterns are searched](../img/readme/pamiChat.gif)

## In a notebook

In Jupyter on your own computer, write in a cell:

```python
import PAMI.gui
PAMI.gui.show()
```

The page appears below the cell, and you can run other cells meanwhile. Your chats are the same as in the browser.

| You want to | Write |
|---|---|
| a higher page | `PAMI.gui.show(height=900)` |
| the page in a tab of its own | `print(PAMI.gui.show().url)`, and open this address within five minutes; it works once |
| end it | `PAMI.gui.show().close()`, or stop the kernel |

- **After you open a saved notebook again**, run the cell again. The notebook file does not contain anything that opens your chats.
- **JupyterHub on another computer:** the hub needs the extension [jupyter-server-proxy](https://jupyter-server-proxy.readthedocs.io/). Then write `PAMI.gui.show(url="https://hub.example.org/user/me/proxy/{port}/")` with the address of your hub and your name on it. Leave `{port}` as it is.
- **Google Colab:** `PAMI.gui.show()` is the same. PAMI then runs on a computer of Google: your data, chats and API keys are there and not on your own computer, and they are deleted with the runtime.
- **Interrupting a cell** can also stop an algorithm that runs in the page. Start it again there.

## Check yourself

- [ ] I know what I approve when I click **Run**.
- [ ] I can say which part comes from the language model and which from PAMI.
- [ ] I know what to do if the model gives a wrong number.

**Next:** [how to ask](ask.md), or [use your own data](../data/index.md).
