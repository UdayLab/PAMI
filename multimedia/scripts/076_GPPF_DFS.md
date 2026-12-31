# GPPF_DFS: partial periodic-frequent patterns

339 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you G P P F D F S. |  |
| It is an algorithm of the Python library PAMI, and it finds partial periodic-frequent patterns. | `# GPPF_DFS: partial periodic-frequent patterns` |
| What are partial periodic-frequent patterns? A partial periodic-frequent pattern occurs often, and a chosen share of its gaps is short enough. A few longer gaps are allowed. This finds habits that are mostly regular, such as purchases or machine alarms with a few exceptions. |  |
| So how does it work? This algorithm searches in depth, and joins patterns by the transactions that contain them. Several transactions may have the same time. It prunes with the support, and also with an upper limit of the share of short gaps. | `#` <br> `# How it works`<br>`# - This algorithm searches in depth, and joins patterns by the transactions that` <br> `#   contain them.`<br>`# - Several transactions may have the same time.`<br>`# - It prunes with the support, and also with an upper limit of the share of short` <br> `#   gaps.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.partialPeriodicFrequentPattern.basic.GPPF_DFS import GPPF_DFS` |
| Then I create the miner, and give it my file, the minimum support, the maximum period and the minimum periodic ratio. | `miner = GPPF_DFS("database.txt"`<br>`, minSup=3`<br>`, maxPer=2`<br>`, minPR=0.75)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and G P P F D F S. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family partialPeriodicFrequentPattern --minSup 3 --maxPer 2 --minPR 0.75` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
