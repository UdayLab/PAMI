# The agent and the terminal chat

142 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome to PAMI. The agent and the terminal chat. |  |
| The agent plans the work for me. I give it a file, and the kind of pattern. I give no threshold here, so it proposes one from trial runs on my data. | `python -m PAMI.agent --database database.txt --family frequentPattern` |
| This is its plan. I read it, because nothing runs on my full data before I agree. Then I say yes. | `y` |
| Afterwards, it checks the result. Here, the certificate says that nothing is wrong, and nothing is missing. It can prove this for 34 of the 47 families. |  |
| There is also a chat. I can ask in my own words, or use commands. Run starts an algorithm of my choice. | `python -m PAMI.chat database.txt`<br>`/run D1 FPGrowth minSup=3` |
| I say yes, and here are the patterns. | `y` |
| Save writes them into a file, which Excel can also open. And help lists all other commands. | `/save R1 patterns.csv`<br>`/help` |
| Thank you for watching. |  |
