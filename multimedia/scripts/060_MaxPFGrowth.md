# MaxPFGrowth: periodic-frequent patterns

327 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you Max P F growth. |  |
| It is an algorithm of the Python library PAMI, and it finds maximal periodic-frequent patterns. | `# MaxPFGrowth: maximal periodic-frequent patterns` |
| What are periodic-frequent patterns? A periodic-frequent pattern occurs often and regularly: the gap between two occurrences is never longer than the maximum period that you choose. This shows which products are bought together every week, or which streets are congested together at regular intervals. |  |
| So how does it work? This algorithm returns only maximal patterns: periodic-frequent patterns that cannot be made larger. The result is very short, but the values of the smaller patterns are lost. A second tree remembers the maximal patterns found so far. | `#` <br> `# How it works`<br>`# - This algorithm returns only maximal patterns: periodic-frequent patterns that` <br> `#   cannot be made larger.`<br>`# - The result is very short, but the values of the smaller patterns are lost.`<br>`# - A second tree remembers the maximal patterns found so far.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.periodicFrequentPattern.maximal.MaxPFGrowth import MaxPFGrowth` |
| Then I create the miner, and give it my file, the minimum support and the maximum period. | `miner = MaxPFGrowth("database.txt"`<br>`, minSup=3`<br>`, maxPer=2)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 1 pattern. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and Max P F growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see the pattern. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family periodicFrequentPattern --output maximal --minSup 3 --maxPer 2` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
