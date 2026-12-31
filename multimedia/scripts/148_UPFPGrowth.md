# UPFPGrowth: uncertain periodic-frequent patterns

344 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you U P F P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds uncertain periodic-frequent patterns. | `# UPFPGrowth: uncertain periodic-frequent patterns` |
| What are uncertain periodic-frequent patterns? Here every item has a probability. A pattern needs a high expected support, and its occurrences must never be too far apart. This finds regular behaviour in uncertain measurements, for example from sensors. |  |
| So how does it work? This algorithm grows patterns from a tree that stores times, and upper limits of the expected support. Items that are too unlikely or too irregular are removed. The candidates are then counted exactly. | `#` <br> `# How it works`<br>`# - This algorithm grows patterns from a tree that stores times, and upper limits` <br> `#   of the expected support.`<br>`# - Items that are too unlikely or too irregular are removed.`<br>`# - The candidates are then counted exactly.` |
| This is my example file. Each line is one transaction. It holds the items, and the probability of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.uncertainPeriodicFrequentPattern.basic.UPFPGrowth import UPFPGrowth` |
| Then I create the miner, and give it my file, the minimum support and the maximum period. | `miner = UPFPGrowth("database.txt"`<br>`, minSup=1`<br>`, maxPer=6)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 6 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and U P F P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 6 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family uncertainPeriodicFrequentPattern --kind uncertain --minSup 1 --maxPer 6` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
