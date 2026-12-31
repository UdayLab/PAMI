# LPPGrowth: local periodic patterns

324 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you L P P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds local periodic patterns. | `# LPPGrowth: local periodic patterns` |
| What are local periodic patterns? A local periodic pattern is regular during certain stretches of time, and these stretches are not fixed in advance. It can show that certain products are bought together regularly, but only during the summer. |  |
| So how does it work? This algorithm compresses the transactions into a tree and grows the patterns from its parts, as F P growth does. For every pattern it finds the stretches of time in which the pattern is regular. | `#` <br> `# How it works`<br>`# - This algorithm compresses the transactions into a tree and grows the patterns` <br> `#   from its parts, as FP growth does.`<br>`# - For every pattern it finds the stretches of time in which the pattern is` <br> `#   regular.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.localPeriodicPattern.basic.LPPGrowth import LPPGrowth` |
| Then I create the miner, and give it my file, the maximum period, the tolerated delay and the minimum duration. | `miner = LPPGrowth("database.txt"`<br>`, maxPer=2`<br>`, maxSoPer=1`<br>`, minDur=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and L P P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family localPeriodicPattern --maxPer 2 --maxSoPer 1 --minDur 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
