# SWFPGrowth: weighted frequent neighbourhood patterns

371 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you S W F P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds weighted frequent neighbourhood patterns. | `# SWFPGrowth: weighted frequent neighbourhood patterns` |
| What are weighted frequent neighbourhood patterns? Here the items are places, and every occurrence has a weight. A pattern is a set of neighbouring places with a large total weight. This finds areas where the measured values are high in total, not only areas that are often active. |  |
| So how does it work? A larger pattern can weigh more than a smaller one, so the weight alone cannot stop the search. This algorithm uses a safe upper limit, grows candidates from a tree of neighbours, and then counts their exact weights. | `#` <br> `# How it works`<br>`# - A larger pattern can weigh more than a smaller one, so the weight alone cannot` <br> `#   stop the search.`<br>`# - This algorithm uses a safe upper limit, grows candidates from a tree of` <br> `#   neighbours, and then counts their exact weights.` |
| This is my example file. Each line is one transaction. It holds the items, and the probability of every item. |  |
| This second file says which items are neighbours. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth import SWFPGrowth` |
| Then I create the miner, and give it my file, a file of neighbours and the minimum weighted support. | `miner = SWFPGrowth("database.txt"`<br>`, nFile="neighbours.txt"`<br>`, minWS=8)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 6 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and S W F P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 6 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family weightedFrequentNeighbourhoodPattern --kind utility --nFile neighbours.txt --minWS 8` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
