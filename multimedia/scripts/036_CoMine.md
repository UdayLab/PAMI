# CoMine: correlated patterns

324 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you Co Mine. |  |
| It is an algorithm of the Python library PAMI, and it finds correlated patterns. | `# CoMine: correlated patterns` |
| What are correlated patterns? A correlated pattern is a set of items that occur together often, and also often compared with how frequent each item is on its own. This removes combinations that are frequent only because one of their items, such as milk, is in almost every basket. |  |
| So how does it work? CoMine grows patterns from a compressed tree, as F P growth does. It uses two limits during the search: the minimum support, and the minimum all-confidence, which measures how strongly the items belong together. | `#` <br> `# How it works`<br>`# - CoMine grows patterns from a compressed tree, as FP growth does.`<br>`# - It uses two limits during the search: the minimum support, and the minimum` <br> `#   all-confidence, which measures how strongly the items belong together.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.correlatedPattern.basic.CoMine import CoMine` |
| Then I create the miner, and give it my file, the minimum support and the minimum all-confidence. | `miner = CoMine("database.txt"`<br>`, minSup=2`<br>`, minAllConf=0.5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 6 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and Co Mine. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 6 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family correlatedPattern --minSup 2 --minAllConf 0.5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
