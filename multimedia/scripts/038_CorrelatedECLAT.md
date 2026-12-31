# CorrelatedECLAT: correlated patterns

325 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you Correlated ECLAT. |  |
| It is an algorithm of the Python library PAMI, and it finds correlated patterns. | `# CorrelatedECLAT: correlated patterns` |
| What are correlated patterns? A correlated pattern is a set of items that occur together often, and also often compared with how frequent each item is on its own. This removes combinations that are frequent only because one of their items, such as milk, is in almost every basket. |  |
| So how does it work? This algorithm finds the same patterns as CoMine in another way. As ECLAT does, it keeps the list of transactions of every pattern, and intersects two lists to get the support of a larger pattern. | `#` <br> `# How it works`<br>`# - This algorithm finds the same patterns as CoMine in another way.`<br>`# - As ECLAT does, it keeps the list of transactions of every pattern, and` <br> `#   intersects two lists to get the support of a larger pattern.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.correlatedPattern.basic.CorrelatedECLAT import CorrelatedECLAT` |
| Then I create the miner, and give it my file, the minimum support and the minimum all-confidence. | `miner = CorrelatedECLAT("database.txt"`<br>`, minSup=2`<br>`, minAllConf=0.5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 6 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and Correlated ECLAT. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 6 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family correlatedPattern --minSup 2 --minAllConf 0.5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
