# PPPGrowth: partial periodic patterns

321 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you three P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds partial periodic patterns. | `# PPPGrowth: partial periodic patterns` |
| What are partial periodic patterns? A partial periodic pattern returns within a chosen period many times, but it may also pause for longer. Real behaviour is rarely perfect. A customer who shops every week, except during holidays, is still found. |  |
| So how does it work? Three P growth compresses the database into a tree whose nodes remember the times of the transactions. The patterns are grown from parts of the tree, and every short gap between two occurrences is counted. | `#` <br> `# How it works`<br>`# - Three P growth compresses the database into a tree whose nodes remember the` <br> `#   times of the transactions.`<br>`# - The patterns are grown from parts of the tree, and every short gap between two` <br> `#   occurrences is counted.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.partialPeriodicPattern.basic.PPPGrowth import PPPGrowth` |
| Then I create the miner, and give it my file, the minimum periodic support and the maximum period. | `miner = PPPGrowth("database.txt"`<br>`, minPS=2`<br>`, maxPer=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and three P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family partialPeriodicPattern --minPS 2 --maxPer 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
