# HDSHUIM: high-utility spatial patterns

358 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you H D S H U I M. |  |
| It is an algorithm of the Python library PAMI, and it finds high-utility spatial patterns. | `# HDSHUIM: high-utility spatial patterns` |
| What are high-utility spatial patterns? Here the items are places with values. A pattern is a set of neighbouring places with a high total value. This can show the areas with the highest total rainfall or pollution. |  |
| So how does it work? This algorithm is made for databases with many places. It uses compact lists of utilities, combines only common neighbours, and limits the search with the highest utility that a place can reach with its neighbours. | `#` <br> `# How it works`<br>`# - This algorithm is made for databases with many places.`<br>`# - It uses compact lists of utilities, combines only common neighbours, and` <br> `#   limits the search with the highest utility that a place can reach with its` <br> `#   neighbours.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| This second file says which items are neighbours. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.highUtilitySpatialPattern.basic.HDSHUIM import HDSHUIM` |
| Then I create the miner, and give it my file, a file of neighbours and the minimum utility. | `miner = HDSHUIM("database.txt"`<br>`, nFile="neighbours.txt"`<br>`, minUtil=20)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 2 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and H D S H U I M. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 2 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family highUtilitySpatialPattern --kind utility --nFile neighbours.txt --minUtil 20` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
