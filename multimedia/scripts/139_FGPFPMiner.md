# FGPFPMiner: fuzzy georeferenced periodic-frequent patterns

366 words. The left column is spoken; the right column is typed at the same time.

| Spoken | On the screen |
|---|---|
| Hello, and welcome. Today I show you F G P F P Miner. |  |
| It is an algorithm of the Python library PAMI, and it finds fuzzy geo-referenced periodic-frequent patterns. | `# FGPFPMiner: fuzzy georeferenced periodic-frequent patterns` |
| What are fuzzy geo-referenced periodic-frequent patterns? These patterns describe the values of neighbouring places in words. They must be frequent, and they must return without a long pause. This can show neighbouring stations whose pollution is high together at regular intervals. |  |
| So how does it work? This algorithm joins two others. It combines only neighbouring places, as F F S P Miner does, and it checks the longest gap, as F P F P Miner does. | `#` <br> `# How it works`<br>`# - This algorithm joins two others.`<br>`# - It combines only neighbouring places, as FFSP Miner does, and it checks the` <br> `#   longest gap, as FPFP Miner does.` |
| This is my example file. Each line is one transaction. It holds the fuzzy items, and the degree of every item. |  |
| This second file says which items are neighbours. |  |
| First, I install PAMI. | `pip install -q pami` |
| Now I write the program. I import the class. | `from PAMI.fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner import FGPFPMiner` |
| Then I create the miner, and give it my file, a file of neighbours, the minimum support and the maximum period. | `miner = FGPFPMiner("database.txt"`<br>`,` <br> `                   nFile="neighbours.txt"`<br>`,` <br> `                   minSup=1`<br>`,` <br> `                   maxPer=3)` |
| I call mine, and PAMI does the work. | `miner.mine()` |
| At the end, I print the patterns, and save them in a file. | `print(miner.getPatternsAsDataFrame())`<br>`miner.save("patterns.txt")` |
| Let us run it. It works, and PAMI finds 4 patterns. | `python tutorial.py` |
| And this is the file that I have saved. | `head -5 patterns.txt` |
| I can do this without a program, too. I start PAMI in my browser. | `python -m PAMI.gui` |
| I click Add file, and choose my file. Then I add the second file. |  |
| PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply. |  |
| Now I click Run an algorithm. I choose the patterns, and F G P F P Miner. |  |
| I type the values, and click Run. |  |
| After a moment, I see all 4 patterns. PAMI has also checked them. I can search or save them. |  |
| There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values. | `python -m PAMI.agent --database database.txt --family fuzzyGeoreferencedPeriodicFrequentPattern --kind fuzzy --nFile neighbours.txt --minSup 1 --maxPer 3` |
| It shows me its plan. I read it, and I agree. | `y` |
| It has mined the patterns, and checked them. Nothing is wrong, and nothing is missing. |  |
| That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching. | `# Documentation: pami-1.readthedocs.io`<br>`# Notebooks: github.com/UdayLab/PAMI` |
