# TSPIN: stable periodic-frequent patterns

322 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you TSPIN. |  |
| It is an algorithm of the Python library PAMI, and it finds top k stable periodic-frequent patterns. | `# TSPIN: top k stable periodic-frequent patterns` |
| What are stable periodic-frequent patterns? A stable pattern is frequent, and its rhythm never drifts too far from the maximum period. The accumulated delay is called lability. It accepts small delays, but it rejects patterns whose rhythm really breaks down. |  |
| So how does it work? TSPIN finds the stable patterns with the highest support. You choose how many patterns you want, instead of a minimum support. Its own threshold rises with every better pattern that it finds. | `#` <br> `# How it works`<br>`# - TSPIN finds the stable patterns with the highest support.`<br>`# - You choose how many patterns you want, instead of a minimum support.`<br>`# - Its own threshold rises with every better pattern that it finds.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.stablePeriodicFrequentPattern.topK.TSPIN import TSPIN` |
| Then I create the miner, and give it my file, the maximum period, the maximum lability and the number of patterns that you want. | `miner = TSPIN("database.txt"`<br>`, maxPer=2`<br>`, maxLa=1`<br>`, k=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and TSPIN. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family stablePeriodicFrequentPattern --output topk --maxPer 2 --maxLa 1 --k 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
