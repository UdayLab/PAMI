# PGeoBitGrowth1: georeferenced frequent patterns

340 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you P Geo Bit growth one. |  |
| It is an algorithm of the Python library PAMI, and it finds geo-referenced frequent patterns. | `# PGeoBitGrowth1: georeferenced frequent patterns` |
| What are geo-referenced frequent patterns? Here the items are places, such as sensors. A pattern is a set of places that are all neighbours of each other, and that are often active together. This shows which neighbouring roads are congested together, or where air pollution covers a whole area. |  |
| So how does it work? This is the parallel GeoBit growth with only one thread. It finds the same patterns, and it serves as the baseline that shows how much several threads help. | `#` <br> `# How it works`<br>`# - This is the parallel GeoBit growth with only one thread.`<br>`# - It finds the same patterns, and it serves as the baseline that shows how much` <br> `#   several threads help.` |
| This is my example file. Each line is one transaction. It holds the items. |  |
| This second file says which items are neighbours. |  |
| First, I install PAMI. I need the option fast. | `pip install -q "pami[fast]"` |
| Now I write the program. I import the class. | `from PAMI.georeferencedFrequentPattern.basic.PGeoBitGrowth import PGeoBitGrowth1` |
| Then I create the miner, and give it my file, a file of neighbours and the minimum support. | `miner = PGeoBitGrowth1("database.txt"`<br>`, nFile="neighbours.txt"`<br>`, minSup=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 9 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| Now I click Run an algorithm. I choose the patterns, and P Geo Bit growth one. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 9 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family georeferencedFrequentPattern --nFile neighbours.txt --minSup 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
