# Get a language model

152 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome to PAMI. Get a language model. |  |
| A language model reads your question, and explains the result. It computes no patterns, and all algorithms also work without it. | `# What a language model does`<br>`- It reads your question, and explains the result`<br>`- It computes no patterns`<br>`- PAMI works without it, too` |
| First, I look for models that are already on my computer. This command installs nothing. | `python -m PAMI.assistant.find` |
| This computer has none. So I start the setup. It leads me to a free model, step by step. | `python -m PAMI.assistant.setup` |
| I choose number one. It shows the name, the licence and the size, and it asks before it downloads anything. A small model needs at least four gigabytes of free memory. | `1` |
| You can also use a service, such as Claude, with your own account. The provider may charge you. | `pip install -q "pami[agent]"` |
| And your data? The model never sees the rows of your data. Before anything is sent to another computer, PAMI asks you. And a model can be wrong, so compare its words with the patterns. | `# Your data`<br>`- No rows of your data are sent`<br>`- PAMI asks before it sends anything`<br>`- Compare the words with the patterns` |
| Thank you for watching. |  |
