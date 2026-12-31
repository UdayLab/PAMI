# PPGrowth: partial periodic patterns in multiple time series

338 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you P P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds partial periodic patterns in multiple time series. | `# PPGrowth: partial periodic patterns in multiple time series` |
| What are partial periodic patterns in multiple time series? Several time series are turned into events with a time. A pattern is a set of events, from different series, that returns within a chosen period many times. This can relate, for example, high temperature at one station to high pollution at another. |  |
| So how does it work? P P growth stores all events that were observed at the same time as one transaction. It compresses them into a tree, grows the patterns from its parts, and counts the gaps that are short enough. | `#` <br> `# How it works`<br>`# - PPGrowth stores all events that were observed at the same time as one` <br> `#   transaction.`<br>`# - It compresses them into a tree, grows the patterns from its parts, and counts` <br> `#   the gaps that are short enough.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.partialPeriodicPatternInMultipleTimeSeries.PPGrowth import PPGrowth` |
| Then I create the miner, and give it my file, the minimum periodic support and the maximum period. | `miner = PPGrowth("database.txt"`<br>`, minPS=2`<br>`, maxPer=1)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and P P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family partialPeriodicPatternInMultipleTimeSeries --minPS 2 --maxPer 1` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
