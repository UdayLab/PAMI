# GenMax: frequent patterns

327 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you Gen Max. |  |
| It is an algorithm of the Python library PAMI, and it finds maximal frequent patterns. | `# GenMax: maximal frequent patterns` |
| What are frequent patterns? A frequent pattern is a set of items that occur together in many transactions. The number of these transactions is called the support, and you choose the minimum support. A shop can see which products are bought together, and a hospital which symptoms appear together. |  |
| So how does it work? GenMax returns only maximal patterns: frequent patterns that cannot be made larger. This is a very short result, but the supports of the smaller patterns are lost. A branch is skipped if a known maximal pattern already covers it. | `#` <br> `# How it works`<br>`# - GenMax returns only maximal patterns: frequent patterns that cannot be made` <br> `#   larger.`<br>`# - This is a very short result, but the supports of the smaller patterns are` <br> `#   lost.`<br>`# - A branch is skipped if a known maximal pattern already covers it.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.frequentPattern.maximal.GenMax import GenMax` |
| Then I create the miner, and give it my file and the minimum support. | `miner = GenMax("database.txt"`<br>`, minSup=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 2 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and Gen Max. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 2 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family frequentPattern --output maximal --minSup 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
