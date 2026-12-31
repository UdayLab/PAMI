# PFPMC: periodic-frequent patterns

326 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you P F P M C. |  |
| It is an algorithm of the Python library PAMI, and it finds periodic-frequent patterns. | `# PFPMC: periodic-frequent patterns` |
| What are periodic-frequent patterns? A periodic-frequent pattern occurs often and regularly: the gap between two occurrences is never longer than the maximum period that you choose. This shows which products are bought together every week, or which streets are congested together at regular intervals. |  |
| So how does it work? P F P M C works level by level and joins the transaction sets of two patterns. With every pattern it reports the difference set: the times at which the pattern does not occur. | `#` <br> `# How it works`<br>`# - PFPMC works level by level and joins the transaction sets of two patterns.`<br>`# - With every pattern it reports the difference set: the times at which the` <br> `#   pattern does not occur.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.periodicFrequentPattern.basic.PFPMC import PFPMC` |
| Then I create the miner, and give it my file, the minimum support and the maximum period. | `miner = PFPMC("database.txt"`<br>`, minSup=3`<br>`, maxPer=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and P F P M C. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family periodicFrequentPattern --minSup 3 --maxPer 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
