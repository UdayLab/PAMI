# F3PMiner: fuzzy partial periodic patterns

350 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you F three P Miner. |  |
| It is an algorithm of the Python library PAMI, and it finds fuzzy partial periodic patterns. | `# F3PMiner: fuzzy partial periodic patterns` |
| What are fuzzy partial periodic patterns? Here time series are split into periods, such as days. A pattern is a set of fuzzy events that return in many of these periods. This can show that a high temperature at noon often comes with high power use in the afternoon. |  |
| So how does it work? This algorithm reads the degrees of all events in every period. It keeps the strongest regions of every event, and grows the patterns in depth over lists of degrees. | `#` <br> `# How it works`<br>`# - This algorithm reads the degrees of all events in every period.`<br>`# - It keeps the strongest regions of every event, and grows the patterns in depth` <br> `#   over lists of degrees.` |
| This is my example file. Each line is one transaction. It holds the items, their total utility, and the utility of every item. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.fuzzyPartialPeriodicPatterns.basic.F3PMiner import F3PMiner` |
| Then I create the miner, and give it my file and the minimum support. | `miner = F3PMiner("database.txt"`<br>`, minSup=1)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and F three P Miner. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family fuzzyPartialPeriodicPatterns --kind fuzzy --minSup 1` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
