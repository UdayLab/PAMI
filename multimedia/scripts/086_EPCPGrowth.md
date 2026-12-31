# EPCPGrowth: periodic-correlated patterns

323 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you E P C P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds periodic-correlated patterns. | `# EPCPGrowth: periodic-correlated patterns` |
| What are periodic-correlated patterns? A periodic-correlated pattern is frequent and periodic, and its items also have similar supports and similar periods. This removes patterns that look regular only because they contain one very common item. |  |
| So how does it work? This algorithm compresses the database into a tree, and grows the patterns from its parts. It uses four limits: the support, the longest gap, and one measure of correlation for each of them. | `#` <br> `# How it works`<br>`# - This algorithm compresses the database into a tree, and grows the patterns` <br> `#   from its parts.`<br>`# - It uses four limits: the support, the longest gap, and one measure of` <br> `#   correlation for each of them.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.periodicCorrelatedPattern.basic.EPCPGrowth import EPCPGrowth` |
| Then I create the miner, and give it my file, the minimum support, the minimum all-confidence, the maximum period and the maximum periodic all-confidence. | `miner = EPCPGrowth("database.txt"`<br>`,` <br> `                   minSup=3`<br>`,` <br> `                   minAllConf=0.7`<br>`,` <br> `                   maxPer=3`<br>`,` <br> `                   maxPerAllConf=1.5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and E P C P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family periodicCorrelatedPattern --minSup 3 --minAllConf 0.7 --maxPer 3 --maxPerAllConf 1.5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
