# GPFPMiner: georeferenced periodic-frequent patterns

327 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you G P F P Miner. |  |
| It is an algorithm of the Python library PAMI, and it finds geo-referenced periodic-frequent patterns. | `# GPFPMiner: georeferenced periodic-frequent patterns` |
| What are geo-referenced periodic-frequent patterns? These are sets of neighbouring places that are active together often, and at regular intervals. This shows neighbouring roads that are congested together again and again, without a long pause. |  |
| So how does it work? This algorithm extends ECLAT. It keeps the transactions of every place, and joins two patterns only if the places are neighbours. It then checks the support and the longest gap. | `#` <br> `# How it works`<br>`# - This algorithm extends ECLAT.`<br>`# - It keeps the transactions of every place, and joins two patterns only if the` <br> `#   places are neighbours.`<br>`# - It then checks the support and the longest gap.` |
| This is my example file. Each line starts with the time. Then come the items. |  |
| This second file says which items are neighbours. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.geoReferencedPeriodicFrequentPattern.basic.GPFPMiner import GPFPMiner` |
| Then I create the miner, and give it my file, a file of neighbours, the minimum support and the maximum period. | `miner = GPFPMiner("database.txt"`<br>`,` <br> `                  nFile="neighbours.txt"`<br>`,` <br> `                  minSup=3`<br>`,` <br> `                  maxPer=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 6 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| Now I click Run an algorithm. I choose the patterns, and G P F P Miner. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 6 patterns. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family geoReferencedPeriodicFrequentPattern --nFile neighbours.txt --minSup 3 --maxPer 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
