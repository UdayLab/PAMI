# WFRIMiner: weighted frequent regular patterns

338 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you W F R I Miner. |  |
| It is an algorithm of the Python library PAMI, and it finds weighted frequent regular patterns. | `# WFRIMiner: weighted frequent regular patterns` |
| What are weighted frequent regular patterns? Here items have weights. A pattern needs a large weighted support, and its occurrences must never be too far apart. Rare but valuable items can then form patterns, as long as they return regularly. |  |
| So how does it work? This algorithm compresses the database into a tree, and grows the patterns from its parts. Every pattern is checked for its weighted support, and for its longest gap. | `#` <br> `# How it works`<br>`# - This algorithm compresses the database into a tree, and grows the patterns` <br> `#   from its parts.`<br>`# - Every pattern is checked for its weighted support, and for its longest gap.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| This second file holds the weight of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.weightedFrequentRegularPattern.basic.WFRIMiner import WFRIMiner` |
| Then I create the miner, and give it my file, a file of weights, the minimum weighted support and the maximum period. | `miner = WFRIMiner("database.txt"`<br>`,` <br> `                  wFile="weights.txt"`<br>`,` <br> `                  minWS=0.5`<br>`,` <br> `                  maxPer=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| Now I click Run an algorithm. I choose the patterns, and W F R I Miner. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family weightedFrequentRegularPattern --wFile weights.txt --minWS 0.5 --maxPer 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
