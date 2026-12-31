# WUFIM: weighted uncertain frequent patterns

362 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you W U F I M. |  |
| It is an algorithm of the Python library PAMI, and it finds weighted uncertain frequent patterns. | `# WUFIM: weighted uncertain frequent patterns` |
| What are weighted uncertain frequent patterns? Here every item has a probability and a weight. A pattern must be likely enough, and important enough. This helps when observations are uncertain, and some of them matter more than others. |  |
| So how does it work? This algorithm checks two limits: the expected support, and the expected support after weighting. It grows candidates from a tree with upper limits, and then counts them exactly. | `#` <br> `# How it works`<br>`# - This algorithm checks two limits: the expected support, and the expected` <br> `#   support after weighting.`<br>`# - It grows candidates from a tree with upper limits, and then counts them` <br> `#   exactly.` |
| This is my example file. Each line is one transaction. It holds the items, and the probability of every item. |  |
| This second file holds the weight of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.weightedUncertainFrequentPattern.basic.WUFIM import WUFIM` |
| Then I create the miner, and give it my file, a file of weights, the minimum expected support and the minimum weighted expected support. | `miner = WUFIM("database.txt"`<br>`, wFile="weights.txt"`<br>`, expSup=2`<br>`, expWSup=0.25)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and W U F I M. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family weightedUncertainFrequentPattern --kind uncertain --wFile weights.txt --expSup 2 --expWSup 0.25` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
