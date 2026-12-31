# CPPG: coverage patterns

327 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you C P P G. |  |
| It is an algorithm of the Python library PAMI, and it finds coverage patterns. | `# CPPG: coverage patterns` |
| What are coverage patterns? A coverage pattern is a set of items that together reach many transactions, while the transactions of its items overlap little. An advertiser can choose a few banners that reach many different visitors, instead of the same visitors again and again. |  |
| So how does it work? C P P G grows each pattern from the transactions that the pattern does not yet cover. The number of times an item occurs there is exactly the gain in coverage, so no lists have to be intersected. | `#` <br> `# How it works`<br>`# - CPPG grows each pattern from the transactions that the pattern does not yet` <br> `#   cover.`<br>`# - The number of times an item occurs there is exactly the gain in coverage, so` <br> `#   no lists have to be intersected.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.coveragePattern.basic.CPPG import CPPG` |
| Then I create the miner, and give it my file, the minimum relative frequency, the minimum coverage support and the maximum overlap ratio. | `miner = CPPG("database.txt"`<br>`, minRF=0.2`<br>`, minCS=0.8`<br>`, maxOR=0.5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and C P P G. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family coveragePattern --minRF 0.2 --minCS 0.8 --maxOR 0.5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
