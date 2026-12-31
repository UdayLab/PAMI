# UFGrowth: uncertain frequent patterns

341 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you U F growth. |  |
| It is an algorithm of the Python library PAMI, and it finds uncertain frequent patterns. | `# UFGrowth: uncertain frequent patterns` |
| What are uncertain frequent patterns? Here every item has a probability of really being there. The support of a pattern is therefore an expected value. This suits data from sensors, image recognition or medical tests, which are never completely certain. |  |
| So how does it work? U F growth builds a tree in which transactions share a node only if the item has the same probability. The expected support can then be computed from the tree, without reading the database again. | `#` <br> `# How it works`<br>`# - UFGrowth builds a tree in which transactions share a node only if the item has` <br> `#   the same probability.`<br>`# - The expected support can then be computed from the tree, without reading the` <br> `#   database again.` |
| This is my example file. Each line is one transaction. It holds the items, and the probability of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.uncertainFrequentPattern.basic.UFGrowth import UFGrowth` |
| Then I create the miner, and give it my file and the minimum support. | `miner = UFGrowth("database.txt"`<br>`, minSup=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and U F growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family uncertainFrequentPattern --kind uncertain --minSup 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
