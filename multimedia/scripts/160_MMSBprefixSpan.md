# MMSBprefixSpan: sequential patterns with multiple minimum supports

344 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you M M S B prefix span. |  |
| It is an algorithm of the Python library PAMI, and it finds sequential patterns with multiple minimum supports. | `# MMSBprefixSpan: sequential patterns with multiple minimum supports` |
| What are sequential patterns with multiple minimum supports? These are sequential patterns in which every item has its own minimum support. Orders that contain rare but important items are then found as well. |  |
| So how does it work? This algorithm derives a minimum support for every item from its own support. It then grows sequences as PrefixSpan does, and reports a pattern if it reaches the lowest minimum support of its items. | `#` <br> `# How it works`<br>`# - This algorithm derives a minimum support for every item from its own support.`<br>`# - It then grows sequences as PrefixSpan does, and reports a pattern if it` <br> `#   reaches the lowest minimum support of its items.` |
| This is my example file. Each line is one sequence. Minus one ends a step, and minus two ends the sequence. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan import MMSBprefixSpan` |
| Then I create the miner, and give it my file, the minimum support and the margin for the supports of the items. | `miner = MMSBprefixSpan("database.txt"`<br>`, minSup=2`<br>`, X=0)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 7 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and M M S B prefix span. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 7 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family multipleMinimumSupportBasedSequentialPattern --kind sequence --minSup 2 --X 0` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
