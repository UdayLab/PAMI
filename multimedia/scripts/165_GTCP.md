# GTCP: graph transactional coverage patterns

337 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you G T C P. |  |
| It is an algorithm of the Python library PAMI, and it finds graph transactional coverage patterns. | `# GTCP: graph transactional coverage patterns` |
| What are graph transactional coverage patterns? Such a pattern is a small set of graphs that together contain a large part of the frequent structures, with little overlap. This helps to choose a few representative molecules from a large collection. |  |
| So how does it work? This algorithm first finds the frequent structures with g Span. It then notes which graph contains which structures, and searches level by level for small sets of graphs that cover many of them. | `#` <br> `# How it works`<br>`# - This algorithm first finds the frequent structures with g Span.`<br>`# - It then notes which graph contains which structures, and searches level by` <br> `#   level for small sets of graphs that cover many of them.` |
| This is my example file. A line with T starts a new graph. The lines with V are its nodes, and the lines with E are its edges. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.graphTransactionalCoveragePattern.basic.GTCP import GTCP` |
| Then I create the miner, and give it my file, the minimum support, the minimum graph coverage, the minimum coverage of a pattern and the maximum overlap ratio. | `miner = GTCP("graphs.txt"`<br>`, minSup=0.3`<br>`, minGTC=0.4`<br>`, minGTPC=1.0`<br>`, maxOR=0.5)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 1 pattern. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. |  |
| Now I click Run an algorithm. I choose the patterns, and G T C P. |  |
| I type the values, and click Run. |  |
| After a moment, I see the pattern. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database graphs.txt --family graphTransactionalCoveragePattern --kind graph --minSup 0.3 --minGTC 0.4 --minGTPC 1.0 --maxOR 0.5` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
