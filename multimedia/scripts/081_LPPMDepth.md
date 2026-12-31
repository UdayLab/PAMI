# LPPMDepth: local periodic patterns

316 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you L P P M Depth. |  |
| It is an algorithm of the Python library PAMI, and it finds local periodic patterns. | `# LPPMDepth: local periodic patterns` |
| What are local periodic patterns? A local periodic pattern is regular during certain stretches of time, and these stretches are not fixed in advance. It can show that certain products are bought together regularly, but only during the summer. |  |
| So how does it work? This algorithm stores the rows of every pattern as bits. It searches in depth: a pattern is extended completely before the next one is started. | `#` <br> `# How it works`<br>`# - This algorithm stores the rows of every pattern as bits.`<br>`# - It searches in depth: a pattern is extended completely before the next one is` <br> `#   started.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.localPeriodicPattern.basic.LPPMDepth import LPPMDepth` |
| Then I create the miner, and give it my file, the maximum period, the tolerated delay and the minimum duration. | `miner = LPPMDepth("database.txt"`<br>`, maxPer=2`<br>`, maxSoPer=1`<br>`, minDur=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and L P P M Depth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family localPeriodicPattern --maxPer 2 --maxSoPer 1 --minDur 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
