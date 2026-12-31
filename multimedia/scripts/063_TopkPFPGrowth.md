# TopkPFPGrowth: periodic-frequent patterns

332 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you Topk P F P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds top k periodic-frequent patterns. | `# TopkPFPGrowth: top k periodic-frequent patterns` |
| What are periodic-frequent patterns? A periodic-frequent pattern occurs often and regularly: the gap between two occurrences is never longer than the maximum period that you choose. This shows which products are bought together every week, or which streets are congested together at regular intervals. |  |
| So how does it work? This algorithm finds the periodic patterns with the highest support. You choose the maximum period and the number of patterns, and need no minimum support. The best patterns found so far limit the search. | `#` <br> `# How it works`<br>`# - This algorithm finds the periodic patterns with the highest support.`<br>`# - You choose the maximum period and the number of patterns, and need no minimum` <br> `#   support.`<br>`# - The best patterns found so far limit the search.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.periodicFrequentPattern.topk.TopkPFP.TopkPFP import TopkPFPGrowth` |
| Then I create the miner, and give it my file, the number of patterns that you want and the maximum period. | `miner = TopkPFPGrowth("database.txt"`<br>`, k=3`<br>`, maxPer=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 3 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and Topk P F P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 3 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family periodicFrequentPattern --output topk --k 3 --maxPer 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
