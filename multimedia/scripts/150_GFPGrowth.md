# GFPGrowth: uncertain georeferenced frequent patterns

362 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you G F P growth. |  |
| It is an algorithm of the Python library PAMI, and it finds uncertain geo-referenced frequent patterns. | `# GFPGrowth: uncertain georeferenced frequent patterns` |
| What are uncertain geo-referenced frequent patterns? Here the items are places, and every observation has a probability. A pattern is a set of neighbouring places with a high expected support. This suits uncertain observations on a map, such as signals of sensors in a city. |  |
| So how does it work? This algorithm grows patterns from a tree with upper limits of the expected support. When it studies a place, it keeps only the neighbours, so distant places are never combined. | `#` <br> `# How it works`<br>`# - This algorithm grows patterns from a tree with upper limits of the expected` <br> `#   support.`<br>`# - When it studies a place, it keeps only the neighbours, so distant places are` <br> `#   never combined.` |
| This is my example file. Each line is one transaction. It holds the items, and the probability of every item. |  |
| This second file says which items are neighbours. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.uncertainGeoreferencedFrequentPattern.basic.GFPGrowth import GFPGrowth` |
| Then I create the miner, and give it my file, a file of neighbours and the minimum support. | `miner = GFPGrowth("database.txt"`<br>`, nFile="neighbours.txt"`<br>`, minSup=0.25)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 5 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and G F P growth. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 5 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family uncertainGeoreferencedFrequentPattern --kind uncertain --nFile neighbours.txt --minSup 0.25` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
