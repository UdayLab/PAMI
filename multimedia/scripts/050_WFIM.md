# WFIM: weighted frequent patterns

349 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you W F I M. |  |
| It is an algorithm of the Python library PAMI, and it finds weighted frequent patterns. | `# WFIM: weighted frequent patterns` |
| What are weighted frequent patterns? Here every item has a weight, such as its price or importance, and a pattern must be frequent enough after weighting. Combinations of valuable products can then stand out against combinations of cheap ones. |  |
| So how does it work? The weighted support of a pattern is its support times the average weight of its items. It can rise when an item is added, so W F I M searches safely with the largest weight of the database, and grows the patterns from a tree. | `#` <br> `# How it works`<br>`# - The weighted support of a pattern is its support times the average weight of` <br> `#   its items.`<br>`# - It can rise when an item is added, so WFIM searches safely with the largest` <br> `#   weight of the database, and grows the patterns from a tree.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| This second file holds the weight of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.weightedFrequentPattern.basic.WFIM import WFIM` |
| Then I create the miner, and give it my file, a file of weights, the minimum support and the minimum weight. | `miner = WFIM("database.txt"`<br>`, wFile="weights.txt"`<br>`, minSup=2`<br>`, minWeight=0.5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| Now I click Run an algorithm. I choose the patterns, and W F I M. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family weightedFrequentPattern --wFile weights.txt --minSup 2 --minWeight 0.5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
