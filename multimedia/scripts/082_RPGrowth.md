# RPGrowth: recurring patterns

322 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you R P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds recurring patterns. | `# RPGrowth: recurring patterns` |
| What are recurring patterns? A recurring pattern is periodic in several separate intervals of time, and you choose how many intervals are needed. This describes seasonal behaviour, such as products that sell together every winter. |  |
| So how does it work? R P growth compresses the database into a tree whose last nodes remember the times of the transactions. It grows the patterns from parts of this tree, and counts the intervals in which each pattern is periodic. | `#` <br> `# How it works`<br>`# - RPGrowth compresses the database into a tree whose last nodes remember the` <br> `#   times of the transactions.`<br>`# - It grows the patterns from parts of this tree, and counts the intervals in` <br> `#   which each pattern is periodic.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.recurringPattern.basic.RPGrowth import RPGrowth` |
| Then I create the miner, and give it my file, the maximum period, the minimum periodic support and the minimum number of intervals. | `miner = RPGrowth("database.txt"`<br>`, maxPer=1`<br>`, minPS=2`<br>`, minRec=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and R P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family recurringPattern --maxPer 1 --minPS 2 --minRec 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
